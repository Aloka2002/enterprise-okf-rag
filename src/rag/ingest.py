import os
import time
import uuid
from pathlib import Path
from typing import List
import pymupdf
from dotenv import load_dotenv
from google import genai
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
COLLECTION_NAME = "enterprise_docs"

# Maps each subfolder to its Department and RBAC allowed_roles
FOLDER_RBAC_CONFIG = {
    "finance": {"department": "Finance", "allowed_roles": ["analyst", "executive"]},
    "legal": {"department": "Legal", "allowed_roles": ["legal", "executive"]},
}


def extract_text_from_pdf(pdf_path: Path, max_pages: int = 15) -> str:
    """Extracts text page-by-page from a PDF up to max_pages."""
    doc = pymupdf.open(pdf_path)
    full_text = []
    for page_num, page in enumerate(doc, start=1):
        if page_num > max_pages:
            break
        text = page.get_text("text").strip()
        if text:
            full_text.append(f"[Page {page_num}]\n{text}")
    doc.close()
    return "\n\n".join(full_text)


def chunk_text(text: str, chunk_size: int = 1200, overlap: int = 150) -> List[str]:
    """Splits text into overlapping chunks."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks


def get_embeddings_batch(texts: List[str], batch_size: int = 20) -> List[List[float]]:
    """Embeds chunks in batches to stay fast and avoid free-tier rate limits."""
    all_vectors: List[List[float]] = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        response = client.models.embed_content(
            model="gemini-embedding-001",
            contents=batch,
        )
        all_vectors.extend(emb.values for emb in response.embeddings)
        if i + batch_size < len(texts):
            time.sleep(1)  # Gentle pause between batches
    return all_vectors


def ensure_collection(qdrant: QdrantClient, vector_size: int):
    existing = [c.name for c in qdrant.get_collections().collections]
    if COLLECTION_NAME not in existing:
        qdrant.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )


def ingest_pdf(
    qdrant: QdrantClient,
    pdf_path: Path,
    department: str,
    allowed_roles: List[str],
    max_pages: int = 15,
) -> int:
    raw_text = extract_text_from_pdf(pdf_path, max_pages=max_pages)
    chunks = chunk_text(raw_text)
    if not chunks:
        print(f"Skipping '{pdf_path.name}' (no extractable text).")
        return 0

    vectors = get_embeddings_batch(chunks)
    ensure_collection(qdrant, vector_size=len(vectors[0]))

    points = [
        PointStruct(
            id=str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{department}_{pdf_path.name}_{idx}")),
            vector=vec,
            payload={
                "text": chunk,
                "source_file": pdf_path.name,
                "department": department,
                "allowed_roles": allowed_roles,
                "chunk_index": idx,
            },
        )
        for idx, (chunk, vec) in enumerate(zip(chunks, vectors))
    ]

    qdrant.upsert(collection_name=COLLECTION_NAME, points=points)
    print(f"Ingested {len(points)} chunks from '{pdf_path.name}' (Dept: {department} | Roles: {allowed_roles})")
    return len(points)


def ingest_all(base_dir: str = "data/raw_pdfs", max_pages: int = 15):
    qdrant = QdrantClient(path="data/qdrant_db")
    try:
        root = Path(base_dir)
        for folder_name, cfg in FOLDER_RBAC_CONFIG.items():
            folder_path = root / folder_name
            if not folder_path.exists():
                continue
            for pdf_file in sorted(folder_path.glob("*.pdf")):
                ingest_pdf(
                    qdrant=qdrant,
                    pdf_path=pdf_file,
                    department=cfg["department"],
                    allowed_roles=cfg["allowed_roles"],
                    max_pages=max_pages,
                )
    finally:
        qdrant.close()


if __name__ == "__main__":
    ingest_all()
