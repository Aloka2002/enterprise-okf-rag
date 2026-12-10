from pathlib import Path
import pytest
from src.okf.loader import load_authorized_okf_docs
from src.router.query import retrieve_rag_context


# ---------------------------------------------------------------------------
# 1. OKF POLICY LAYER SECURITY & GOVERNANCE TESTS
# ---------------------------------------------------------------------------

def test_okf_employee_blocked_from_exec_policy():
    docs = load_authorized_okf_docs("okf_bundle", user_role="employee")
    ids = {d.id for d in docs}
    assert "POL-HR-001" in ids
    assert "POL-FIN-099" not in ids


def test_okf_analyst_blocked_from_exec_policy():
    docs = load_authorized_okf_docs("okf_bundle", user_role="analyst")
    ids = {d.id for d in docs}
    assert "POL-HR-001" in ids
    assert "POL-FIN-099" not in ids


@pytest.mark.parametrize("role", ["hr_manager", "executive"])
def test_okf_authorized_roles_access_exec_policy(role):
    docs = load_authorized_okf_docs("okf_bundle", user_role=role)
    ids = {d.id for d in docs}
    assert "POL-FIN-099" in ids


def test_okf_blocks_unverified_and_expired_policies(tmp_path: Path):
    # Create a temporary unverified policy
    (tmp_path / "unverified.md").write_text(
        """---
type: policy
id: POL-TEST-001
title: Draft Policy
department: HR
verified: false
last_reviewed: 2026-11-01
stale_after: 2027-11-01
allowed_roles: ["executive"]
---
Draft content.
""",
        encoding="utf-8",
    )

    # Create a temporary expired policy
    (tmp_path / "expired.md").write_text(
        """---
type: policy
id: POL-TEST-002
title: Old Policy
department: HR
verified: true
last_reviewed: 2020-01-01
stale_after: 2021-01-01
allowed_roles: ["executive"]
---
Outdated content.
""",
        encoding="utf-8",
    )

    docs = load_authorized_okf_docs(str(tmp_path), user_role="executive")
    assert len(docs) == 0


def test_okf_skips_malformed_files(tmp_path: Path):
    (tmp_path / "no_frontmatter.md").write_text("Just text.", encoding="utf-8")
    (tmp_path / "bad_yaml.md").write_text("---\ntitle: [unclosed\n---\nBody", encoding="utf-8")
    (tmp_path / "missing_fields.md").write_text("---\ntitle: No roles\n---\nBody", encoding="utf-8")
    (tmp_path / "good.md").write_text(
        "---\ntype: policy\nid: POL-OK-001\ntitle: Good\nverified: true\n"
        "last_reviewed: 2026-11-01\nstale_after: 2099-01-01\nallowed_roles: [\"employee\"]\n---\nOK.",
        encoding="utf-8",
    )
    docs = load_authorized_okf_docs(str(tmp_path), user_role="employee")
    assert [d.id for d in docs] == ["POL-OK-001"]


# ---------------------------------------------------------------------------
# 2. QDRANT RAG LAYER RBAC ISOLATION TESTS (need GEMINI_API_KEY + ingested DB)
# ---------------------------------------------------------------------------

FINANCE_Q = "Q4 2026 total revenue EBITDA"
LEGAL_Q = "turbine supply agreement liability cap"
FINANCE_PDF = "sample_report.pdf"
LEGAL_PDF = "turbine_supply_agreement.pdf"


def sources(question, role):
    return {src for src, _ in retrieve_rag_context(question, user_role=role)}


@pytest.mark.integration
@pytest.mark.parametrize("role", ["employee", "hr_manager"])
def test_rag_roles_without_document_access_get_zero_chunks(role):
    assert retrieve_rag_context(FINANCE_Q, user_role=role) == []
    assert retrieve_rag_context(LEGAL_Q, user_role=role) == []


@pytest.mark.integration
def test_rag_analyst_sees_finance_only():
    assert FINANCE_PDF in sources(FINANCE_Q, "analyst")
    assert LEGAL_PDF not in sources(FINANCE_Q, "analyst") | sources(LEGAL_Q, "analyst")


@pytest.mark.integration
def test_rag_legal_sees_legal_only():
    assert LEGAL_PDF in sources(LEGAL_Q, "legal")
    assert FINANCE_PDF not in sources(FINANCE_Q, "legal") | sources(LEGAL_Q, "legal")


@pytest.mark.integration
def test_rag_executive_sees_both_departments():
    assert FINANCE_PDF in sources(FINANCE_Q, "executive")
    assert LEGAL_PDF in sources(LEGAL_Q, "executive")
