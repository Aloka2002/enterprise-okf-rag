# 🛡️ Enterprise Permission-Aware OKF + RAG Assistant

A secure, hybrid enterprise AI assistant built for **NorthSea Energy Ltd.** that combines **deterministic Policy-as-Code (OKF)** with **vector-based RAG (Qdrant)** under strict **Role-Based Access Control (RBAC)**.

Designed to solve two core enterprise AI challenges:
1. **Zero Cross-Department Data Leakage:** Enforces hard RBAC pre-filtering at both the policy loader and vector database layers before any context reaches the LLM.
2. **Governance & Freshness:** Automatically rejects unverified or expired (stale) corporate policies using Pydantic schema validation.

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    User([User Query + Role]) --> Router[Hybrid Query Router]
    
    Router --> OKF[OKF Policy Loader<br/>YAML/Markdown + Pydantic]
    Router --> Qdrant[(Qdrant Vector DB<br/>Hard RBAC Pre-Filter)]
    
    OKF -->|Verified, Fresh & Role-Authorized| Context[Grounded Prompt Context]
    Qdrant -->|Top-K Authorized Chunks| Context
    
    Context --> LLM[Gemini Flash Engine<br/>Fail-Fast Multi-Model Fallback]
    LLM --> Response([Cited, Role-Scoped Response])


@'
# 🛡️ Enterprise Permission-Aware OKF + RAG Assistant

A secure, hybrid enterprise AI assistant built for **NorthSea Energy Ltd.** that combines **deterministic Policy-as-Code (OKF)** with **vector-based RAG (Qdrant)** under strict **Role-Based Access Control (RBAC)**.

Designed to solve two core enterprise AI challenges:
1. **Zero Cross-Department Data Leakage:** Enforces hard RBAC pre-filtering at both the policy loader and vector database layers before any context reaches the LLM.
2. **Governance & Freshness:** Automatically rejects unverified or expired (stale) corporate policies using Pydantic schema validation.

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    User([User Query + Role]) --> Router[Hybrid Query Router]
    
    Router --> OKF[OKF Policy Loader<br/>YAML/Markdown + Pydantic]
    Router --> Qdrant[(Qdrant Vector DB<br/>Hard RBAC Pre-Filter)]
    
    OKF -->|Verified, Fresh & Role-Authorized| Context[Grounded Prompt Context]
    Qdrant -->|Top-K Authorized Chunks| Context
    
    Context --> LLM[Gemini Flash Engine<br/>Fail-Fast Multi-Model Fallback]
    LLM --> Response([Cited, Role-Scoped Response])
```

---

## 🔐 RBAC Access Matrix

| Role | HR Policies (`OKF`) | Exec Compensation (`OKF`) | Finance Reports (`Qdrant RAG`) | Legal Contracts (`Qdrant RAG`) |
| :--- | :---: | :---: | :---: | :---: |
| **`employee`** | ✅ | ❌ | ❌ | ❌ |
| **`analyst`** | ✅ | ❌ | ✅ | ❌ |
| **`legal`** | ❌ | ❌ | ❌ | ✅ |
| **`hr_manager`** | ✅ | ✅ | ❌ | ❌ |
| **`executive`** | ✅ | ✅ | ✅ | ✅ |

---

## ✨ Key Engineering Highlights

* **Hybrid Retrieval:** Fuses structured, deterministic Markdown/YAML policies (`okf_bundle/`) with unstructured PDF chunks (`data/raw_pdfs/`) in a single cited response.
* **Hard Pre-Filtering:** Qdrant metadata filters (`FieldCondition` on `allowed_roles`) execute *before* vector similarity search—restricted documents are never retrieved into memory.
* **Production Resilience:** Implements a fail-fast Gemini model fallback chain (`gemini-3.5-flash-lite` → `3.5-flash` → `3.6-flash` → `3.7-flash` → `3.8-flash`) with capped retries to handle API traffic spikes gracefully.
* **Automated Security Verification:** Includes a `pytest` suite (`tests/test_security_rbac.py`) that verifies 0% data leakage across all 5 roles and tests stale/unverified policy rejection.

---

## 🚀 Quickstart

### 1. Clone & Setup Environment
```bash
git clone [https://github.com/](https://github.com/)<your-username>/enterprise-okf-rag.git
cd enterprise-okf-rag
python -m venv .venv
# Windows: .venv\Scripts\activate | macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure API Key
Create a `.env` file in the project root:
```env
GEMINI_API_KEY=your_gemini_api_key_here
```

### 3. Ingest Documents into Qdrant
Drop Finance PDFs into `data/raw_pdfs/finance/` and Legal PDFs into `data/raw_pdfs/legal/`, then run:
```bash
python src/rag/ingest.py
```

### 4. Run the Security Test Suite
```bash
pytest -v
```

### 5. Launch the Interactive Web UI
```bash
streamlit run app.py
```
