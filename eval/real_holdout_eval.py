from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from factcheck_rag import verify


@dataclass(frozen=True)
class HoldoutCase:
    id: str
    domain: str  # e.g., "rbi_sebi" | "gst_invoice" | "credit_note" | "multi_currency"
    sources: list[str]
    answer: str
    should_pass: bool  # True = grounded/accurate, False = contains real error/hallucination
    notes: str = ""


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    idx = min(len(ordered) - 1, int(round((pct / 100.0) * (len(ordered) - 1))))
    return ordered[idx]


def _load_cases(path: Path) -> list[HoldoutCase]:
    cases: list[HoldoutCase] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            row = json.loads(line)
            try:
                cases.append(
                    HoldoutCase(
                        id=str(row["id"]),
                        domain=str(row.get("domain", "general")),
                        sources=list(row["sources"]),
                        answer=str(row["answer"]),
                        should_pass=bool(row["should_pass"]),
                        notes=str(row.get("notes", "")),
                    )
                )
            except KeyError as exc:
                raise ValueError(f"{path}:{line_no} missing required key: {exc}") from exc
    return cases


def _compute_metrics(tp: int, fp: int, tn: int, fn: int) -> tuple[float, float, float, float]:
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    return precision, recall, f1, fpr


def run_eval(dataset_path: Path, use_nli: bool, max_failures: int = 20) -> None:
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Holdout dataset not found: {dataset_path}\n"
            "Create it as JSONL with keys: id, domain, sources, answer, should_pass, notes (optional)."
        )

    cases = _load_cases(dataset_path)
    if not cases:
        raise ValueError(f"No cases loaded from {dataset_path}")

    if use_nli:
        # Warm up CrossEncoder so p50/p95 reflect steady-state CPU inference
        verify("Warmup ₹1 Cr.", ["Warmup ₹1 Cr."], use_nli=True)

    # Positive class = hallucination/error caught (report.passed is False)
    overall = {"tp": 0, "fp": 0, "tn": 0, "fn": 0}
    by_domain: dict[str, dict[str, int]] = defaultdict(lambda: {"tp": 0, "fp": 0, "tn": 0, "fn": 0})
    latencies: list[float] = []
    failures: list[str] = []

    for case in cases:
        report = verify(case.answer, case.sources, check_math=True, use_nli=use_nli)
        latencies.append(report.latency_ms)

        error_expected = not case.should_pass
        error_predicted = not report.passed

        if error_expected and error_predicted:
            bucket = "tp"
        elif not error_expected and error_predicted:
            bucket = "fp"
            reasons = [i.reason for i in report.issues]
            failures.append(f"[FP] ({case.domain}) {case.id}: {reasons}")
        elif not error_expected and not error_predicted:
            bucket = "tn"
        else:
            bucket = "fn"
            failures.append(f"[FN] ({case.domain}) {case.id}: MISSED -> {case.answer[:120]!r}")

        overall[bucket] += 1
        by_domain[case.domain][bucket] += 1

    p, r, f1, fpr = _compute_metrics(overall["tp"], overall["fp"], overall["tn"], overall["fn"])
    mean_ms = statistics.mean(latencies)
    p50_ms = _percentile(latencies, 50)
    p95_ms = _percentile(latencies, 95)

    mode = "Deterministic + NLI" if use_nli else "Deterministic Only"
    print(f"\n=== factcheck-rag Real Holdout Eval ({mode}) ===")
    print(f"Dataset   : {dataset_path} ({len(cases)} cases)")
    print(f"Counts    : TP={overall['tp']}  FP={overall['fp']}  TN={overall['tn']}  FN={overall['fn']}")
    print(f"Precision : {p:.3f}")
    print(f"Recall    : {r:.3f}")
    print(f"F1 Score  : {f1:.3f}")
    print(f"FPR       : {fpr:.3f}")
    print(f"Latency   : mean={mean_ms:.2f} ms | p50={p50_ms:.2f} ms | p95={p95_ms:.2f} ms")

    if len(by_domain) > 1:
        print("\nPer-Domain Breakdown:")
        print(f"  {'Domain':<20} {'N':>4} {'TP':>4} {'FP':>4} {'TN':>4} {'FN':>4} {'P':>7} {'R':>7} {'F1':>7}")
        for domain, c in sorted(by_domain.items()):
            dp, dr, df1, _ = _compute_metrics(c["tp"], c["fp"], c["tn"], c["fn"])
            n = c["tp"] + c["fp"] + c["tn"] + c["fn"]
            print(
                f"  {domain:<20} {n:>4} {c['tp']:>4} {c['fp']:>4} {c['tn']:>4} {c['fn']:>4}"
                f" {dp:>7.3f} {dr:>7.3f} {df1:>7.3f}"
            )

    if failures:
        print(f"\nFailures ({len(failures)} total, showing up to {max_failures}):")
        for line in failures[:max_failures]:
            print(f"  {line}")
    else:
        print("\nNo failures on this holdout file.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run factcheck-rag untuned on a real JSONL holdout set.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("eval/real_holdout.jsonl"),
        help="Path to frozen JSONL holdout file.",
    )
    parser.add_argument("--nli", action="store_true", help="Enable CrossEncoder NLI verification.")
    parser.add_argument(
        "--max-failures",
        type=int,
        default=20,
        help="Max FP/FN lines to print.",
    )
    args = parser.parse_args()
    run_eval(args.dataset, use_nli=args.nli, max_failures=args.max_failures)