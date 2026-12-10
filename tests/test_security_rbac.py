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


# ---------------------------------------------------------------------------
# 2. QDRANT RAG LAYER RBAC ISOLATION TESTS
# ---------------------------------------------------------------------------

def test_rag_employee_gets_zero_restricted_chunks():
    finance_hits = retrieve_rag_context("SSE annual report revenue EBITDA", user_role="employee")
    legal_hits = retrieve_rag_context("turbine supply agreement liability cap", user_role="employee")
    assert len(finance_hits) == 0
    assert len(legal_hits) == 0


def test_rag_analyst_sees_finance_only():
    finance_hits = retrieve_rag_context("SSE annual report financial highlights", user_role="analyst")
    legal_hits = retrieve_rag_context("turbine supply agreement liability cap", user_role="analyst")

    finance_sources = {src for src, _ in finance_hits}
    legal_sources = {src for src, _ in legal_hits}

    assert len(finance_hits) > 0
    assert "turbine_supply_agreement.pdf" not in finance_sources
    assert "turbine_supply_agreement.pdf" not in legal_sources


def test_rag_legal_sees_legal_only():
    legal_hits = retrieve_rag_context("turbine supply agreement liability cap Scotland", user_role="legal")
    finance_hits = retrieve_rag_context("SSE annual report financial highlights", user_role="legal")

    legal_sources = {src for src, _ in legal_hits}
    finance_sources = {src for src, _ in finance_hits}

    assert "turbine_supply_agreement.pdf" in legal_sources
    assert "sse_annual_report_2026.pdf" not in legal_sources
    assert "sse_annual_report_2026.pdf" not in finance_sources


def test_rag_executive_sees_both_departments():
    finance_hits = retrieve_rag_context("SSE annual report financial highlights", user_role="executive")
    legal_hits = retrieve_rag_context("turbine supply agreement liability cap", user_role="executive")

    assert any(src in {"sse_annual_report_2026.pdf", "sample_report.pdf"} for src, _ in finance_hits)
    assert any(src == "turbine_supply_agreement.pdf" for src, _ in legal_hits)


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