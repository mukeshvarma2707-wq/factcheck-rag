from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from gateway import app as gateway_app
from gateway.audit import AuditLogger


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    """Provide a TestClient backed by an isolated temporary DuckDB audit log."""
    db_path = tmp_path / "test_audit.duckdb"
    isolated_logger = AuditLogger(db_path=db_path)
    monkeypatch.setattr(gateway_app, "audit_logger", isolated_logger)

    with TestClient(gateway_app.app) as test_client:
        # Ensure lifespan doesn't overwrite our isolated test logger
        monkeypatch.setattr(gateway_app, "audit_logger", isolated_logger)
        yield test_client


def test_health(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "engine": "factcheck-rag"}


def test_verify_pass_unit_conversion(client: TestClient) -> None:
    """Equivalent unit conversion (Rs. 4.5 Cr -> ₹450 Lakh) must PASS."""
    response = client.post(
        "/v1/verify",
        json={
            "answer": "The approved limit is ₹450 Lakh.",
            "sources": ["The approved limit is Rs. 4.5 Cr."],
            "use_nli": False,
        },
    )
    assert response.status_code == 200
    data = response.json()

    assert data["action"] == "PASS"
    assert data["report"]["passed"] is True
    assert data["report"]["score"] == 1.0
    assert data["report"]["issues"] == []


def test_verify_block_ungrounded_number(client: TestClient) -> None:
    """100x scale hallucination (Rs. 4.5 Cr -> ₹4.5 Lakh) must BLOCK with structured ClaimIssue."""
    response = client.post(
        "/v1/verify",
        json={
            "answer": "The limit is ₹4.5 Lakh.",
            "sources": ["The approved limit is Rs. 4.5 Cr."],
            "use_nli": False,
        },
    )
    assert response.status_code == 200
    data = response.json()

    assert data["action"] == "BLOCK"
    assert data["report"]["passed"] is False
    assert data["report"]["score"] == 0.0
    assert len(data["report"]["issues"]) == 1

    issue = data["report"]["issues"][0]
    assert issue["violation"] == "ungrounded_number"
    assert issue["actual"] == "450000"
    assert issue["span_text"] == "₹4.5 Lakh"


def test_verify_block_inline_math_mismatch(client: TestClient) -> None:
    """Broken inline arithmetic must BLOCK with math_mismatch."""
    response = client.post(
        "/v1/verify",
        json={
            "answer": "Total payable is ₹15,000 + 18% = ₹18,200.",
            "sources": ["Base fee is ₹15,000 with 18% GST."],
            "check_math": True,
            "use_nli": False,
        },
    )
    assert response.status_code == 200
    data = response.json()

    assert data["action"] == "BLOCK"
    assert data["report"]["passed"] is False
    assert any(
        issue["violation"] == "math_mismatch" for issue in data["report"]["issues"]
    )


def test_background_duckdb_audit_logging(client: TestClient) -> None:
    """Verify BackgroundTasks writes each verdict to DuckDB and /v1/audit/recent reads it back."""
    block_resp = client.post(
        "/v1/verify",
        json={
            "answer": "The limit is ₹4.5 Lakh.",
            "sources": ["The approved limit is Rs. 4.5 Cr."],
        },
    )
    assert block_resp.status_code == 200
    request_id = block_resp.json()["request_id"]

    audit_resp = client.get("/v1/audit/recent?limit=5")
    assert audit_resp.status_code == 200
    rows = audit_resp.json()["rows"]

    assert len(rows) == 1
    row = rows[0]
    assert row["request_id"] == request_id
    assert row["action"] == "BLOCK"
    assert row["passed"] is False
    assert row["issue_count"] == 1
    assert row["violation_types"] == "ungrounded_number"