"""API tests. Search and the LLM are replaced with fakes, so no API key is needed."""
import pytest
from fastapi.testclient import TestClient

from src.api.main import app
from src.router import query as router

client = TestClient(app)

FAKE_CHUNKS = [
    {"source_file": "sample_report.pdf", "department": "Finance", "chunk_index": 0,
     "text": "Total Revenue: £482.5 Million", "allowed_roles": ["analyst", "executive"]},
]


@pytest.fixture
def fake_backend(monkeypatch):
    calls = {}

    def fake_retrieve_points(question, user_role, top_k=3, prefetch_k=20):
        calls["role"] = user_role
        return FAKE_CHUNKS if user_role in ("analyst", "executive") else []

    monkeypatch.setattr(router, "retrieve_points", fake_retrieve_points)
    monkeypatch.setattr(router, "generate_with_fallback", lambda prompt: "Revenue was £482.5M [sample_report.pdf]")
    return calls


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_missing_role_header_is_rejected():
    assert client.get("/policies").status_code == 422


def test_unknown_role_is_rejected():
    assert client.get("/policies", headers={"X-User-Role": "admin"}).status_code == 422


def test_policies_respect_rbac():
    emp = {p["id"] for p in client.get("/policies", headers={"X-User-Role": "employee"}).json()}
    exe = {p["id"] for p in client.get("/policies", headers={"X-User-Role": "executive"}).json()}
    assert "POL-FIN-099" not in emp and "POL-FIN-099" in exe


def test_retrieve_passes_role_through(fake_backend):
    r = client.post("/retrieve", json={"question": "Q4 revenue"}, headers={"X-User-Role": "employee"})
    assert r.status_code == 200
    assert r.json()["chunks"] == [] and fake_backend["role"] == "employee"


def test_query_returns_answer_and_sources(fake_backend):
    r = client.post("/query", json={"question": "What was Q4 revenue?"}, headers={"X-User-Role": "analyst"})
    body = r.json()
    assert r.status_code == 200
    assert body["documents"] == ["sample_report.pdf"]
    assert "POL-HR-001" in body["policies"] and "POL-FIN-099" not in body["policies"]
    assert "482.5" in body["answer"]