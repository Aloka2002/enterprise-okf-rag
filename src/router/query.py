import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import List, Tuple

from dotenv import load_dotenv
from google import genai
from google.genai import types
from qdrant_client.models import (
    FieldCondition,
    Filter,
    Fusion,
    FusionQuery,
    MatchValue,
    Prefetch,
)

sys.path.append(str(Path(__file__).resolve().parents[2]))
from src.okf.loader import load_authorized_okf_docs
from src.rag.sparse import query_sparse_vector
from src.rag.store import (
    COLLECTION_NAME,
    DENSE_VECTOR,
    PROJECT_ROOT,
    SPARSE_VECTOR,
    embed_texts,
    get_qdrant,
)

load_dotenv()

OKF_BUNDLE = PROJECT_ROOT / "okf_bundle"


@lru_cache(maxsize=1)
def get_llm_client() -> genai.Client:
    """Fail fast (1 attempt, 15s timeout) so fallback switches models immediately.
    Created on first use, so importing this module never needs the API key."""
    return genai.Client(
        api_key=os.getenv("GEMINI_API_KEY"),
        http_options=types.HttpOptions(
            retry_options=types.HttpRetryOptions(attempts=1),
            timeout=15 * 1000,
        ),
    )


FALLBACK_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-3.6-flash",
    "gemini-3.7-flash",
    "gemini-3.8-flash",
]


def retrieve_points(
    question: str, user_role: str, top_k: int = 3, prefetch_k: int = 20
) -> List[dict]:
    """Hybrid retrieval: dense (Gemini) + sparse (BM25) search, merged with
    Reciprocal Rank Fusion. The RBAC filter is applied inside BOTH prefetch
    branches, so restricted chunks are never candidates for either search."""
    qdrant = get_qdrant()
    if not qdrant.collection_exists(COLLECTION_NAME):
        return []
    rbac_filter = Filter(
        must=[FieldCondition(key="allowed_roles", match=MatchValue(value=user_role))]
    )
    dense_query = embed_texts([question], task_type="RETRIEVAL_QUERY")[0]
    results = qdrant.query_points(
        collection_name=COLLECTION_NAME,
        prefetch=[
            Prefetch(query=dense_query, using=DENSE_VECTOR, filter=rbac_filter, limit=prefetch_k),
            Prefetch(
                query=query_sparse_vector(question),
                using=SPARSE_VECTOR,
                filter=rbac_filter,
                limit=prefetch_k,
            ),
        ],
        query=FusionQuery(fusion=Fusion.RRF),
        query_filter=rbac_filter,  # defence in depth on the fused result
        limit=top_k,
        with_payload=True,
    )
    return [pt.payload for pt in results.points]


def retrieve_rag_context(question: str, user_role: str, top_k: int = 3) -> List[Tuple[str, str]]:
    """(source_file, text) pairs for the prompt."""
    return [(p["source_file"], p["text"]) for p in retrieve_points(question, user_role, top_k)]


def generate_with_fallback(prompt: str) -> str:
    """Tries each Gemini model in order until one succeeds."""
    last_error = None
    for model_name in FALLBACK_MODELS:
        try:
            response = get_llm_client().models.generate_content(model=model_name, contents=prompt)
            return response.text
        except Exception as e:
            last_error = e
            print(f"[Fallback] {model_name} failed ({e}), trying next...")
    raise RuntimeError(f"All fallback models failed. Last error: {last_error}")


def answer_with_sources(question: str, user_role: str) -> dict:
    """Routes a query across authorized OKF policies and Qdrant RAG chunks.
    Returns the answer plus the policies and documents it was grounded on."""
    okf_docs = load_authorized_okf_docs(str(OKF_BUNDLE), user_role=user_role)
    okf_context = "\n\n".join(
        f"[OKF Policy: {doc.title} | Dept: {doc.department}]\n{doc.content}"
        for doc in okf_docs
    )

    rag_chunks = retrieve_rag_context(question, user_role=user_role)
    rag_context = "\n\n".join(f"[RAG Document: {src}]\n{text}" for src, text in rag_chunks)

    prompt = f"""You are the NorthSea Energy Ltd. Enterprise AI Assistant.
Answer the user's question ONLY using the authorized context below.
If the answer is not present in the authorized context, reply:
"I cannot answer this because the required information is either unavailable or restricted for your role ({user_role})."
Always cite the source document or policy name in your answer.

--- AUTHORIZED OKF POLICIES ---
{okf_context or "None"}

--- AUTHORIZED RAG DOCUMENTS ---
{rag_context or "None"}

USER QUESTION: {question}
"""
    return {
        "answer": generate_with_fallback(prompt),
        "policies": [doc.id or doc.title for doc in okf_docs],
        "documents": sorted({src for src, _ in rag_chunks}),
    }


def answer_query(question: str, user_role: str) -> str:
    """Answer text only (used by the Streamlit app)."""
    return answer_with_sources(question, user_role)["answer"]
