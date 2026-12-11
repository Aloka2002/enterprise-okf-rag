"""Shared Qdrant client and Gemini embedding helpers."""
import atexit
import os
from functools import lru_cache
from pathlib import Path
from typing import List

from dotenv import load_dotenv
from google import genai
from google.genai import types
from qdrant_client import QdrantClient

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[2]
QDRANT_PATH = PROJECT_ROOT / "data" / "qdrant_db"
COLLECTION_NAME = "enterprise_docs"
DENSE_VECTOR = "dense"
SPARSE_VECTOR = "bm25"
EMBED_MODEL = "gemini-embedding-001"


@lru_cache(maxsize=1)
def get_qdrant() -> QdrantClient:
    """One client per process. Local Qdrant locks its folder, so opening a new
    client on every query fails as soon as two requests overlap."""
    client = QdrantClient(path=str(QDRANT_PATH))
    atexit.register(client.close)  # release the folder lock cleanly on exit
    return client


@lru_cache(maxsize=1)
def get_genai() -> genai.Client:
    return genai.Client(api_key=os.getenv("GEMINI_API_KEY"))


def embed_texts(texts: List[str], task_type: str) -> List[List[float]]:
    """task_type: RETRIEVAL_DOCUMENT for stored chunks, RETRIEVAL_QUERY for questions."""
    response = get_genai().models.embed_content(
        model=EMBED_MODEL,
        contents=texts,
        config=types.EmbedContentConfig(task_type=task_type),
    )
    return [emb.values for emb in response.embeddings]