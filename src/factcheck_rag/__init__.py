import re
import time
from decimal import Decimal

from factcheck_rag.math_checker import check_inline_equations
from factcheck_rag.models import ClaimIssue, VerificationReport, ViolationType
from factcheck_rag.nli_verifier import check_sentences_entailment_batch
from factcheck_rag.normalizer import (
    extract_canonical_numbers,
    find_citation_mismatches,
    find_currency_mismatches,
    format_decimal,
)
from factcheck_rag.numeric_grounder import build_source_number_pool, is_number_grounded

_SENTENCE_SPLIT = re.compile(
    r"(?<!\bNo\.)(?<!\bRs\.)(?<!\bDr\.)(?<!\bMr\.)(?<!\bMrs\.)(?<!\bLtd\.)(?<!\bSec\.)(?<!\be\.g\.)(?<!\bi\.e\.)(?<=[.!?])\s+",
    re.IGNORECASE,
)


def verify(
    answer: str,
    sources: list[str],
    check_math: bool = True,
    allow_derived_numbers: bool = True,
    use_nli: bool = False,
    rel_tol: float = 0.001,
) -> VerificationReport:
    """Deterministically verifies numeric grounding, inline math, currency consistency, legal citations, and optional NLI consistency."""
    start = time.perf_counter()
    sentences = [s.strip() for s in _SENTENCE_SPLIT.split(answer.strip()) if s.strip()]
    source_pool = build_source_number_pool(sources, allow_derived=allow_derived_numbers)
    tol = Decimal(str(rel_tol))

    issues: list[ClaimIssue] = []
    total_checks = 0
    passed_checks = 0
    math_verified_sentences: set[str] = set()

    for sentence in sentences:
        text_for_number_scan = sentence

        if check_math:
            mismatches, verified_spans = check_inline_equations(sentence)
            if verified_spans and not mismatches:
                math_verified_sentences.add(sentence)
            for span in verified_spans:
                total_checks += 1
                passed_checks += 1
                text_for_number_scan = text_for_number_scan.replace(span, " ")
            for span, expected_str, stated_str in mismatches:
                total_checks += 1
                text_for_number_scan = text_for_number_scan.replace(span, " ")
                issues.append(
                    ClaimIssue(
                        sentence=sentence,
                        span_text=span,
                        violation=ViolationType.MATH_MISMATCH,
                        expected=expected_str,
                        actual=stated_str,
                        reason=f"Expression evaluates to {expected_str}, but answer states {stated_str}.",
                    )
                )

        for raw_span, canonical_val, _ in extract_canonical_numbers(text_for_number_scan):
            total_checks += 1
            clean_val = format_decimal(canonical_val)
            if is_number_grounded(canonical_val, source_pool, rel_tol=tol):
                passed_checks += 1
            else:
                issues.append(
                    ClaimIssue(
                        sentence=sentence,
                        span_text=raw_span,
                        violation=ViolationType.UNGROUNDED_NUMBER,
                        actual=clean_val,
                        reason=f"Value '{raw_span}' ({clean_val}) not found or derivable from sources.",
                    )
                )

    for claim_curr, expected_curr, val, span in find_currency_mismatches(answer, sources):
        total_checks += 1
        issues.append(
            ClaimIssue(
                sentence=span,
                span_text=span,
                violation=ViolationType.UNGROUNDED_NUMBER,
                expected=f"{expected_curr} {val}",
                actual=f"{claim_curr} {val}",
                reason=(
                    f"Currency mismatch: claim uses {claim_curr} for {val}, "
                    f"but source specifies {expected_curr}."
                ),
            )
        )

    for bad_cite in find_citation_mismatches(answer, sources):
        total_checks += 1
        issues.append(
            ClaimIssue(
                sentence=answer,
                span_text=bad_cite,
                violation=ViolationType.UNGROUNDED_NUMBER,
                actual=bad_cite,
                reason=f"Ungrounded legal citation: '{bad_cite}' not found in sources.",
            )
        )

    if use_nli and sentences:
        nli_sentences = [s for s in sentences if s not in math_verified_sentences]
        if nli_sentences:
            nli_results = check_sentences_entailment_batch(nli_sentences, sources)
            for sentence, (is_valid, reason) in zip(nli_sentences, nli_results, strict=False):
                total_checks += 1
                if is_valid:
                    passed_checks += 1
                else:
                    issues.append(
                        ClaimIssue(
                            sentence=sentence,
                            span_text=sentence,
                            violation=ViolationType.NLI_CONTRADICTION,
                            reason=reason or "Sentence contradicts retrieved source.",
                        )
                    )

    score = 1.0 if total_checks == 0 else round(passed_checks / total_checks, 4)
    latency_ms = round((time.perf_counter() - start) * 1000, 2)

    return VerificationReport(
        passed=len(issues) == 0,
        score=score,
        total_claims_checked=total_checks,
        grounded_claims=passed_checks,
        issues=issues,
        latency_ms=latency_ms,
    )