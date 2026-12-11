# Enterprise Permission-Aware OKF + RAG Assistant

A secure enterprise AI assistant for a fictional company, **NorthSea Energy Ltd.**, that combines
**deterministic policy-as-code (OKF)** with **hybrid vector + keyword retrieval (Qdrant)** under
strict **role-based access control (RBAC)**.

It tackles two enterprise AI problems:
1. **Zero cross-department data leakage.** RBAC is enforced in the policy loader and *inside the
   vector search itself*, so restricted content never reaches the LLM.
2. **Governance and freshness.** Policies must be verified and in date (Pydantic-validated YAML
   frontmatter); unverified, expired or malformed policies are rejected.

---

## Architecture

```mermaid
flowchart TD
    User([Question + Role]) --> API[FastAPI / Streamlit]
    API --> OKF[OKF Policy Loader<br/>Pydantic: verified + fresh + role]
    API --> Hybrid[Hybrid Retrieval]
    Hybrid --> Dense[Dense: Gemini embeddings<br/>RBAC pre-filter]
    Hybrid --> Sparse[Sparse: BM25 with Qdrant IDF<br/>RBAC pre-filter]
    Dense --> RRF[Reciprocal Rank Fusion]
    Sparse --> RRF
    OKF --> Prompt[Grounded prompt]
    RRF --> Prompt
    Prompt --> LLM[Gemini, fail-fast model fallback]
    LLM --> Answer([Cited answer + sources])
```

## RBAC access matrix

| Role | HR policies (OKF) | Exec compensation (OKF) | Finance PDFs (RAG) | Legal PDFs (RAG) |
| :--- | :---: | :---: | :---: | :---: |
| `employee`   | ✅ | ❌ | ❌ | ❌ |
| `analyst`    | ✅ | ❌ | ✅ | ❌ |
| `legal`      | ❌ | ❌ | ❌ | ✅ |
| `hr_manager` | ✅ | ✅ | ❌ | ❌ |
| `executive`  | ✅ | ✅ | ✅ | ✅ |

## Engineering highlights

* **Hybrid retrieval:** Gemini dense embeddings (`RETRIEVAL_DOCUMENT` / `RETRIEVAL_QUERY` task types)
  plus BM25 sparse vectors (Qdrant `Modifier.IDF`), fused with Reciprocal Rank Fusion.
* **RBAC in every prefetch branch:** the role filter runs inside both the dense and the sparse
  search, not only on the fused result, so restricted chunks never even become candidates.
* **Idempotent ingestion:** SHA-256 file hashes skip unchanged PDFs; changed files have their old
  chunks deleted before re-ingest; deterministic UUIDv5 point IDs.
* **Embedding cache:** SQLite cache keyed by `sha256(model | task | text)`, so re-running ingest on
  unchanged data makes zero embedding API calls.
* **Fail-closed governance:** malformed policy files are logged and skipped, never served.
* **Resilience:** fail-fast Gemini model fallback chain with a 15 s timeout per model.

## Evaluation

`python -m src.eval.evaluate` runs a golden question set as **every role** and writes
`reports/eval_results.json`. Leakage is checked against the folder RBAC config, independently of
the payload field the search filter uses.

| Metric | Result |
| :--- | :--- |
| Role x query pairs | 50 (10 questions x 5 roles) |
| Recall@5 (authorised roles) | **1.00** |
| MRR | **0.88** |
| Retrieval latency p50 / p95 | 419 ms / 558 ms (includes the Gemini query-embedding call) |
| RBAC leakage | **0 / 110 chunks (0%)** |

Small demo corpus (3 PDFs, ~52 chunks); the harness is designed to scale with a larger golden set.

## Project structure

```
src/okf/loader.py      Policy-as-code loader (Pydantic validation, freshness, RBAC)
src/rag/store.py       Shared Qdrant client + Gemini embedding helper
src/rag/sparse.py      BM25 sparse vectors
src/rag/cache.py       SHA-256 hashing + SQLite embedding cache
src/rag/ingest.py      PDF -> chunks -> dense + sparse vectors -> Qdrant
src/router/query.py    Hybrid RRF retrieval + grounded generation
src/api/main.py        FastAPI REST API
src/eval/evaluate.py   Recall@k, MRR, latency, leakage
app.py                 Streamlit UI with role simulator
tests/                 24 pytest tests (unit, API, and Qdrant/Gemini integration)
```

## Quickstart

```bash
git clone https://github.com/Aloka2002/enterprise-okf-rag.git
cd enterprise-okf-rag
python -m venv .venv
# Windows: .venv\Scripts\activate   |   macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Create `.env` in the project root:
```env
GEMINI_API_KEY=your_gemini_api_key_here
```

Put finance PDFs in `data/raw_pdfs/finance/` and legal PDFs in `data/raw_pdfs/legal/`
(sample files are included), then:

```bash
python src/rag/ingest.py              # ingest (re-runs skip unchanged files)
pytest -v                             # 24 tests; integration tests skip without key/DB
python -m src.eval.evaluate           # retrieval metrics -> reports/eval_results.json
uvicorn src.api.main:app --reload     # REST API, docs at http://127.0.0.1:8000/docs
streamlit run app.py                  # web UI
```

### API example

```bash
curl -X POST http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" -H "X-User-Role: analyst" \
  -d "{\"question\": \"What was Q4 2026 EBITDA?\"}"
```

> Demo note: the role is passed in the `X-User-Role` header. In production it would come from a
> verified identity token (e.g. an OAuth/Entra ID JWT claim).
