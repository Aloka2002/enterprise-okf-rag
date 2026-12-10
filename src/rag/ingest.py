import sys
import time
import uuid
from pathlib import Path
from typing import List

import pymupdf
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    MatchValue,
    Modifier,
    PointStruct,
    SparseVectorParams,
    VectorParams,
)

sys.path.append(str(Path(__file__).resolve().parents[2]))
from src.rag.cache import EmbeddingCache, sha256_file, sha256_text
from src.rag.sparse import document_sparse_vector
from src.rag.store import (
    COLLECTION_NAME,
    DENSE_VECTOR,
    PROJECT_ROOT,
    SPARSE_VECTOR,
    embed_texts,
    get_qdrant,
)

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
        chunks.append(text[start : start + chunk_size])
        start += chunk_size - overlap
    return chunks


def get_embeddings_batch(
    texts: List[str], cache: EmbeddingCache, batch_size: int = 20
) -> List[List[float]]:
    """Embeds chunks in batches (cache first) to avoid free-tier rate limits."""
    all_vectors: List[List[float]] = []
    for i in range(0, len(texts), batch_size):
        all_vectors.extend(
            cache.embed(texts[i : i + batch_size], "RETRIEVAL_DOCUMENT", embed_texts)
        )
        if i + batch_size < len(texts):
            time.sleep(1)  # Gentle pause between batches
    return all_vectors


def _source_filter(department: str, source_file: str) -> Filter:
    return Filter(
        must=[
            FieldCondition(key="department", match=MatchValue(value=department)),
            FieldCondition(key="source_file", match=MatchValue(value=source_file)),
        ]
    )


def stored_file_hash(qdrant: QdrantClient, department: str, source_file: str):
    """The file_hash already stored for this PDF, or None if not ingested yet."""
    if not qdrant.collection_exists(COLLECTION_NAME):
        return None
    points, _ = qdrant.scroll(
        collection_name=COLLECTION_NAME,
        scroll_filter=_source_filter(department, source_file),
        limit=1,
        with_payload=["file_hash"],
    )
    return points[0].payload.get("file_hash") if points else None


def ensure_collection(qdrant: QdrantClient, vector_size: int):
    if not qdrant.collection_exists(COLLECTION_NAME):
        qdrant.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config={DENSE_VECTOR: VectorParams(size=vector_size, distance=Distance.COSINE)},
            sparse_vectors_config={SPARSE_VECTOR: SparseVectorParams(modifier=Modifier.IDF)},
        )


def ingest_pdf(
    qdrant: QdrantClient,
    pdf_path: Path,
    department: str,
    allowed_roles: List[str],
    cache: EmbeddingCache,
    max_pages: int = 15,
) -> int:
    file_hash = sha256_file(pdf_path)
    if stored_file_hash(qdrant, department, pdf_path.name) == file_hash:
        print(f"Unchanged, skipped: '{pdf_path.name}'")
        return 0

    raw_text = extract_text_from_pdf(pdf_path, max_pages=max_pages)
    chunks = chunk_text(raw_text)
    if not chunks:
        print(f"Skipping '{pdf_path.name}' (no extractable text).")
        return 0

    vectors = get_embeddings_batch(chunks, cache)
    ensure_collection(qdrant, vector_size=len(vectors[0]))

    # File changed (or is new): remove its old chunks so none are left orphaned
    qdrant.delete(
        collection_name=COLLECTION_NAME,
        points_selector=FilterSelector(filter=_source_filter(department, pdf_path.name)),
    )

    points = [
        PointStruct(
            id=str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{department}_{pdf_path.name}_{idx}")),
            vector={DENSE_VECTOR: vec, SPARSE_VECTOR: document_sparse_vector(chunk)},
            payload={
                "text": chunk,
                "source_file": pdf_path.name,
                "department": department,
                "allowed_roles": allowed_roles,
                "chunk_index": idx,
                "file_hash": file_hash,
                "content_hash": sha256_text(chunk),
            },
        )
        for idx, (chunk, vec) in enumerate(zip(chunks, vectors))
    ]

    qdrant.upsert(collection_name=COLLECTION_NAME, points=points)
    print(f"Ingested {len(points)} chunks from '{pdf_path.name}' (Dept: {department} | Roles: {allowed_roles})")
    return len(points)


def ingest_all(base_dir: Path = PROJECT_ROOT / "data" / "raw_pdfs", max_pages: int = 15):
    qdrant = get_qdrant()
    cache = EmbeddingCache()
    for folder_name, cfg in FOLDER_RBAC_CONFIG.items():
        folder_path = Path(base_dir) / folder_name
        if not folder_path.exists():
            continue
        for pdf_file in sorted(folder_path.glob("*.pdf")):
            ingest_pdf(
                qdrant=qdrant,
                pdf_path=pdf_file,
                department=cfg["department"],
                allowed_roles=cfg["allowed_roles"],
                cache=cache,
                max_pages=max_pages,
            )
    print(f"Embedding cache: {cache.hits} hits, {cache.misses} misses")
    cache.close()


if __name__ == "__main__":
    ingest_all()