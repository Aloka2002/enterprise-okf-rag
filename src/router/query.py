import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import List, Tuple

from dotenv import load_dotenv
from google import genai
from google.genai import types
from qdrant_client.models import FieldCondition, Filter, MatchValue

sys.path.append(str(Path(__file__).resolve().parents[2]))
from src.okf.loader import load_authorized_okf_docs
from src.rag.store import COLLECTION_NAME, PROJECT_ROOT, embed_texts, get_qdrant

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


def retrieve_rag_context(question: str, user_role: str, top_k: int = 3) -> List[Tuple[str, str]]:
    """Queries Qdrant with hard RBAC metadata filtering applied before similarity search."""
    qdrant = get_qdrant()
    if not qdrant.collection_exists(COLLECTION_NAME):
        return []
    query_vector = embed_texts([question], task_type="RETRIEVAL_QUERY")[0]
    rbac_filter = Filter(
        must=[FieldCondition(key="allowed_roles", match=MatchValue(value=user_role))]
    )
    results = qdrant.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        query_filter=rbac_filter,
        limit=top_k,
        with_payload=True,
    )
    return [(pt.payload["source_file"], pt.payload["text"]) for pt in results.points]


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


def answer_query(question: str, user_role: str) -> str:
    """Routes a query across authorized OKF policies and Qdrant RAG chunks."""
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
    return generate_with_fallback(prompt)