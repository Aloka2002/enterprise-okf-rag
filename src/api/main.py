"""REST API for the permission-aware OKF + RAG assistant.

Run:   uvicorn src.api.main:app --reload
Docs:  http://127.0.0.1:8000/docs

The caller's role comes from the X-User-Role header. That keeps the demo simple;
in production the role would come from a verified identity token (e.g. an Entra
ID / OAuth JWT claim), never from a value the client can set freely.
"""
import sys
from pathlib import Path
from typing import List, Literal

from fastapi import FastAPI, Header
from pydantic import BaseModel, Field

sys.path.append(str(Path(__file__).resolve().parents[2]))
from src.okf.loader import load_authorized_okf_docs
from src.router import query as router

Role = Literal["employee", "analyst", "legal", "hr_manager", "executive"]

app = FastAPI(
    title="NorthSea Energy - Permission-Aware OKF + RAG API",
    version="1.0.0",
    description="Hybrid policy + document retrieval with role-based access control.",
)


class QuestionIn(BaseModel):
    question: str = Field(min_length=3, max_length=1000)


class Chunk(BaseModel):
    source_file: str
    department: str
    chunk_index: int
    text: str


class RetrieveOut(BaseModel):
    role: Role
    chunks: List[Chunk]


class AnswerOut(BaseModel):
    role: Role
    answer: str
    policies: List[str]
    documents: List[str]


class PolicyOut(BaseModel):
    id: str | None
    title: str
    department: str | None
    stale_after: str


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/policies", response_model=List[PolicyOut])
def policies(x_user_role: Role = Header(...)):
    """Verified, in-date OKF policies this role may read."""
    docs = load_authorized_okf_docs(str(router.OKF_BUNDLE), user_role=x_user_role)
    return [
        PolicyOut(id=d.id, title=d.title, department=d.department, stale_after=d.stale_after.isoformat())
        for d in docs
    ]


@app.post("/retrieve", response_model=RetrieveOut)
def retrieve(body: QuestionIn, top_k: int = 5, x_user_role: Role = Header(...)):
    """Hybrid search only (no LLM call): the chunks this role is allowed to see."""
    payloads = router.retrieve_points(body.question, x_user_role, top_k=max(1, min(top_k, 20)))
    return RetrieveOut(
        role=x_user_role,
        chunks=[
            Chunk(
                source_file=p["source_file"],
                department=p["department"],
                chunk_index=p["chunk_index"],
                text=p["text"],
            )
            for p in payloads
        ],
    )


@app.post("/query", response_model=AnswerOut)
def query(body: QuestionIn, x_user_role: Role = Header(...)):
    """Grounded, cited answer from authorized policies and documents."""
    result = router.answer_with_sources(body.question, x_user_role)
    return AnswerOut(role=x_user_role, **result)