import hashlib
import os
import time
import uuid
from typing import List
from dotenv import load_dotenv
from google import genai
from google.genai.errors import ClientError
from huggingface_hub import HfApi, hf_hub_download
import pyarrow.parquet as pq
from qdrant_client import QdrantClient, models

load_dotenv()

REPO_ID = "onyx-dot-app/EnterpriseRAG-Bench"
COLLECTION_NAME = "enterprise_rag_bench"
MAX_DOCS = 200
BATCH_SIZE = 20

SOURCE_ROLE_MAP = {
    "confluence": ["employee", "analyst", "legal", "hr_manager", "executive"],
    "slack": ["employee", "analyst", "executive"],
    "gmail": ["hr_manager", "legal", "executive"],
}

genai_client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
qdrant = QdrantClient(
    url=os.getenv("QDRANT_URL"),
    api_key=os.getenv("QDRANT_API_KEY"),
    prefer_grpc=False,
    timeout=60,
)


def init_collection():
    if not qdrant.collection_exists(COLLECTION_NAME):
        qdrant.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config={
                "dense": models.VectorParams(size=3072, distance=models.Distance.COSINE)
            },
            sparse_vectors_config={
                "sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)
            },
        )
        for field in ["allowed_roles", "source_type", "doc_id"]:
            qdrant.create_payload_index(
                collection_name=COLLECTION_NAME,
                field_name=field,
                field_schema=models.PayloadSchemaType.KEYWORD,
            )


def get_first_parquet_file() -> str:
    api = HfApi()
    files = api.list_repo_files(repo_id=REPO_ID, repo_type="dataset")
    doc_files = [f for f in files if f.endswith(".parquet") and "doc" in f.lower()]
    if not doc_files:
        doc_files = [f for f in files if f.endswith(".parquet")]
    target = sorted(doc_files)[0]
    print(f"2. Using cached shard: {target} ...", flush=True)
    return hf_hub_download(repo_id=REPO_ID, filename=target, repo_type="dataset")


def deterministic_id(doc_id: str, content: str) -> str:
    content_hash = hashlib.sha256(f"{doc_id}:{content}".encode("utf-8")).hexdigest()
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, content_hash))


def get_dense_embeddings(texts: List[str]) -> List[List[float]]:
    while True:
        try:
            res = genai_client.models.embed_content(
                model="gemini-embedding-001",
                contents=texts,
            )
            return [e.values for e in res.embeddings]
        except ClientError as e:
            if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
                print("   Rate limit hit (30k TPM). Waiting 62s before retrying...", flush=True)
                time.sleep(62)
            else:
                raise


def upsert_new_only(batch_docs, total_so_far):
    ids = [item[0] for item in batch_docs]
    existing = qdrant.retrieve(collection_name=COLLECTION_NAME, ids=ids, with_payload=False)
    existing_ids = {str(p.id) for p in existing}

    new_items = [item for item in batch_docs if item[0] not in existing_ids]
    if not new_items:
        print(f"[{total_so_far}/{MAX_DOCS}] Skipped (already exists)", flush=True)
        return

    print(f"[{total_so_far}/{MAX_DOCS}] Embedding {len(new_items)} docs with Gemini...", flush=True)
    texts = [item[2] for item in new_items]
    dense_vecs = get_dense_embeddings(texts)

    points = []
    for (point_id, row, text), d_vec in zip(new_items, dense_vecs):
        source = str(row.get("source_type", "confluence")).lower()
        points.append(
            models.PointStruct(
                id=point_id,
                vector={
                    "dense": d_vec,
                    "sparse": models.Document(text=text, model="Qdrant/bm25"),
                },
                payload={
                    "doc_id": str(row.get("doc_id", point_id)),
                    "title": str(row.get("title", "")),
                    "source_type": source,
                    "allowed_roles": SOURCE_ROLE_MAP.get(source, ["executive"]),
                    "text": text,
                },
            )
        )

    print(f"[{total_so_far}/{MAX_DOCS}] Uploading to Qdrant Cloud...", flush=True)
    qdrant.upsert(collection_name=COLLECTION_NAME, points=points, wait=True)
    print(f"[{total_so_far}/{MAX_DOCS}] Uploaded successfully.", flush=True)


def run_ingestion():
    print("1. Connecting to Qdrant Cloud...", flush=True)
    init_collection()

    parquet_path = get_first_parquet_file()
    pf = pq.ParquetFile(parquet_path)

    processed = 0
    batch_docs = []

    for record_batch in pf.iter_batches(batch_size=BATCH_SIZE):
        for row in record_batch.to_pylist():
            if processed >= MAX_DOCS:
                break
            text = f"{row.get('title', '')}\n\n{row.get('content', '')}"[:4000]
            doc_id = str(row.get("doc_id", processed))
            point_id = deterministic_id(doc_id, text)
            batch_docs.append((point_id, row, text))
            processed += 1

            if len(batch_docs) >= BATCH_SIZE:
                upsert_new_only(batch_docs, processed)
                batch_docs.clear()

        if processed >= MAX_DOCS:
            break

    if batch_docs:
        upsert_new_only(batch_docs, processed)

    print(f"Ingestion complete. Checked {processed} documents.")


if __name__ == "__main__":
    run_ingestion()
