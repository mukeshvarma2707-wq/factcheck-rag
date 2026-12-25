from enum import Enum

from pydantic import BaseModel, Field


class ViolationType(str, Enum):
    UNGROUNDED_NUMBER = "ungrounded_number"
    UNGROUNDED_DATE = "ungrounded_date"
    MATH_MISMATCH = "math_mismatch"
    NLI_CONTRADICTION = "nli_contradiction"


class ClaimIssue(BaseModel):
    sentence: str
    span_text: str
    violation: ViolationType
    expected: str | None = None
    actual: str | None = None
    reason: str


class VerificationReport(BaseModel):
    passed: bool
    score: float = Field(ge=0.0, le=1.0)
    total_claims_checked: int
    grounded_claims: int
    issues: list[ClaimIssue] = Field(default_factory=list)
    latency_ms: float