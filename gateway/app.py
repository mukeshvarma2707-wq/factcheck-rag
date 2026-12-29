from __future__ import annotations

import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any, Literal

from fastapi import BackgroundTasks, FastAPI
from pydantic import BaseModel, Field

from factcheck_rag import verify
from factcheck_rag.models import VerificationReport
from gateway.audit import AuditLogger
from gateway.telemetry import (
    init_telemetry,
    record_verdict_on_span,
    start_verify_span,
)

audit_logger: AuditLogger | None = None


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    global audit_logger
    init_telemetry()
    audit_logger = AuditLogger()
    yield


app = FastAPI(
    title="factcheck-gateway",
    version="0.1.0",
    description="Deterministic-first RAG verification proxy powered by factcheck-rag.",
    lifespan=lifespan,
)


class VerifyRequest(BaseModel):
    answer: str = Field(..., min_length=1, description="LLM-generated answer to verify.")
    sources: list[str] = Field(
        ..., min_length=1, description="Retrieved source chunks (with metadata headers)."
    )
    check_math: bool = True
    allow_derived_numbers: bool = True
    use_nli: bool = False


class VerifyResponse(BaseModel):
    request_id: str
    action: Literal["PASS", "BLOCK"]
    report: VerificationReport


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "engine": "factcheck-rag"}


@app.post("/v1/verify", response_model=VerifyResponse)
def verify_endpoint(
    payload: VerifyRequest,
    background_tasks: BackgroundTasks,
) -> VerifyResponse:
    request_id = str(uuid.uuid4())

    with start_verify_span(
        request_id=request_id,
        use_nli=payload.use_nli,
        check_math=payload.check_math,
        allow_derived_numbers=payload.allow_derived_numbers,
        source_count=len(payload.sources),
    ) as span:
        report = verify(
            payload.answer,
            payload.sources,
            check_math=payload.check_math,
            allow_derived_numbers=payload.allow_derived_numbers,
            use_nli=payload.use_nli,
        )

        action: Literal["PASS", "BLOCK"] = "PASS" if report.passed else "BLOCK"
        violation_types = [issue.violation.value for issue in report.issues]
        issues_dicts: list[dict[str, Any]] = [
            issue.model_dump(mode="json") for issue in report.issues
        ]

        record_verdict_on_span(
            span,
            action=action,
            passed=report.passed,
            score=report.score,
            issue_count=len(report.issues),
            latency_ms=report.latency_ms,
            violation_types=violation_types,
        )

    if audit_logger is not None:
        background_tasks.add_task(
            audit_logger.log,
            request_id=request_id,
            action=action,
            passed=report.passed,
            score=report.score,
            issue_count=len(report.issues),
            latency_ms=report.latency_ms,
            use_nli=payload.use_nli,
            violation_types=violation_types,
            issues=issues_dicts,
            answer=payload.answer,
        )

    return VerifyResponse(request_id=request_id, action=action, report=report)


@app.get("/v1/audit/recent")
def recent_audits(limit: int = 20) -> dict[str, Any]:
    if audit_logger is None:
        return {"rows": []}
    return {"rows": audit_logger.fetch_recent(limit=min(max(limit, 1), 100))}