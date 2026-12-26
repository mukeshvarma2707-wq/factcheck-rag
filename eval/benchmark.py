from __future__ import annotations

import argparse
import statistics
from dataclasses import dataclass

from factcheck_rag import verify


@dataclass(frozen=True)
class BenchCase:
    id: str
    category: str  # "financial" | "invoice" | "regulatory" | "nli_binding"
    sources: list[str]
    answer: str
    should_pass: bool  # True = clean/grounded, False = contains a hallucination/error
    requires_nli: bool = False


CASES: list[BenchCase] = [
    # --- 1. Indian Financial & Unit Conversion (Clean = should_pass=True) ---
    BenchCase(
        id="fin_cr_to_lakh_clean",
        category="financial",
        sources=["Q3 FY26 revenue reached Rs. 4.5 Cr across all regions."],
        answer="Total revenue for Q3 FY26 was ₹450 Lakh.",
        should_pass=True,
    ),
    BenchCase(
        id="fin_acct_neg_clean",
        category="financial",
        sources=["Operating loss widened to (₹12.5 Cr) in Q2."],
        answer="The company posted an operating loss of -₹12.5 Cr.",
        should_pass=True,
    ),
    BenchCase(
        id="fin_bps_to_pct_clean",
        category="financial",
        sources=["The repo rate was hiked by 25 bps to 6.75%."],
        answer="Policy rates rose by 0.25% to reach 6.75%.",
        should_pass=True,
    ),
    BenchCase(
        id="fin_derived_diff_clean",
        category="financial",
        sources=["FY25 profit was ₹120 Cr and FY26 profit was ₹155 Cr."],
        answer="Profit grew by ₹35 Cr year-over-year.",
        should_pass=True,
    ),
    BenchCase(
        id="fin_us_to_inr_scale_clean",
        category="financial",
        sources=["Cloud spend hit $1.5M in Q4 FY26."],
        answer="Cloud infrastructure cost was $1,500k in Q4 FY26.",
        should_pass=True,
    ),
    BenchCase(
        id="fin_decimal_pct_clean",
        category="financial",
        sources=["EBITDA margin stood at 0.184 for the quarter."],
        answer="EBITDA margin was 18.4%.",
        should_pass=True,
    ),
    # --- 2. Indian Financial Errors (Hallucinations = should_pass=False) ---
    BenchCase(
        id="fin_scale_100x_error",
        category="financial",
        sources=["Total debt stands at Rs. 4.5 Cr."],
        answer="Total debt stands at ₹4.5 Lakh.",
        should_pass=False,
    ),
    BenchCase(
        id="fin_ungrounded_value",
        category="financial",
        sources=["Annual recurring revenue was ₹18.2 Cr."],
        answer="Annual recurring revenue was ₹24.5 Cr.",
        should_pass=False,
    ),
    BenchCase(
        id="fin_bps_wrong_pct",
        category="financial",
        sources=["Net interest margin improved by 50 bps."],
        answer="Net interest margin improved by 5%.",
        should_pass=False,
    ),
    BenchCase(
        id="fin_wrong_sign_loss",
        category="financial",
        sources=["Net loss for the quarter was (₹8.4 Cr)."],
        answer="Net profit for the quarter was ₹8.4 Cr.",
        should_pass=False,
    ),
    # --- 3. GST Invoices & Inline Math (Clean) ---
    BenchCase(
        id="inv_gst_math_clean",
        category="invoice",
        sources=["Invoice #INV-2026-042 dated 15-12-2026. Subtotal: ₹15,000.00. GST @ 18%: ₹2,700.00."],
        answer="Under INV-2026-042 dated 15/12/2026, total payable is ₹15,000 + 18% = ₹17,700.",
        should_pass=True,
    ),
    BenchCase(
        id="inv_mul_math_clean",
        category="invoice",
        sources=["Base fee: ₹10,000. Applicable tax rate: 18%."],
        answer="The tax component is 10000 * 0.18 = 1800.",
        should_pass=True,
    ),
    BenchCase(
        id="inv_sum_two_items_clean",
        category="invoice",
        sources=["Item A: ₹10,000.00. Item B: ₹5,000.00."],
        answer="Combined subtotal is ₹15,000.",
        should_pass=True,
    ),
    # --- 4. GST Invoices & Inline Math (Errors) ---
    BenchCase(
        id="inv_gst_500_mismatch",
        category="invoice",
        sources=["Subtotal: ₹15,000.00. GST @ 18%: ₹2,700.00. Grand Total: ₹17,700.00."],
        answer="Total payable after tax is ₹15,000 + 18% = ₹18,200.",
        should_pass=False,
    ),
    BenchCase(
        id="inv_wrong_tax_mul",
        category="invoice",
        sources=["Base fee: ₹10,000. Tax rate: 18%."],
        answer="The tax amount is 10000 * 0.18 = 2000.",
        should_pass=False,
    ),
    BenchCase(
        id="inv_wrong_total_no_eq",
        category="invoice",
        sources=["Item A: ₹10,000.00. Item B: ₹5,000.00. GST: ₹2,700.00."],
        answer="The invoice grand total is ₹18,900.",
        should_pass=False,
    ),
    # --- 5. Regulatory Circulars & IDs/Dates Masking (Clean) ---
    BenchCase(
        id="reg_rbi_circular_clean",
        category="regulatory",
        sources=["Under A.P. (DIR Series) Circular No. 31 dated 15-12-2026, the limit is Rs. 4.5 Cr."],
        answer="Per Circular No. 31 dated 15-12-2026, the revised limit is ₹450 Lakh.",
        should_pass=True,
    ),
    BenchCase(
        id="reg_masked_date_diff_fmt",
        category="regulatory",
        sources=["SEBI Circular No. 14 dated 2026-11-05 sets a threshold of ₹10 Cr for Q3 FY26."],
        answer="Per Circular No. 14 dated 05/11/2026, the Q3 FY26 threshold is ₹1,000 Lakh.",
        should_pass=True,
    ),
    BenchCase(
        id="reg_section_id_clean",
        category="regulatory",
        sources=["Penalty under Sec. 194C is 2% of the contract value of ₹50 Lakh."],
        answer="Sec. 194C levies a 2% penalty on ₹0.5 Cr.",
        should_pass=True,
    ),
    # --- 6. Regulatory Masking Leak Check (Errors) ---
    BenchCase(
        id="reg_id_plus_year_not_grounded",
        category="regulatory",
        sources=["Per Circular No. 31 dated 15-12-2026 (INV-2026-042), Q3 FY26 limit is ₹4.5 Cr."],
        answer="The limit was ₹2,057.",
        should_pass=False,
    ),
    # --- 7. Swapped Entity-Number Bindings (Requires NLI) ---
    BenchCase(
        id="nli_swapped_city_rev",
        category="nli_binding",
        sources=["Chennai revenue was ₹12 Cr. Bengaluru revenue was ₹34 Cr."],
        answer="Chennai revenue was ₹34 Cr.",
        should_pass=False,
        requires_nli=True,
    ),
    BenchCase(
        id="nli_swapped_quarters",
        category="nli_binding",
        sources=["Q1 FY26 attrition was 11%. Q2 FY26 attrition was 16%."],
        answer="Q1 FY26 attrition was 16%.",
        should_pass=False,
        requires_nli=True,
    ),
    BenchCase(
        id="nli_correct_city_rev_converted",
        category="nli_binding",
        sources=["Chennai revenue was ₹12 Cr. Bengaluru revenue was ₹34 Cr."],
        answer="Chennai revenue was ₹1,200 Lakh.",
        should_pass=True,
        requires_nli=True,
    ),
    BenchCase(
        id="nli_swapped_entity_tax",
        category="nli_binding",
        sources=["Vendor A GST rate is 5%. Vendor B GST rate is 18%."],
        answer="Vendor A GST rate is 18%.",
        should_pass=False,
        requires_nli=True,
    ),
    # --- 8. Cross-Chunk Recency / Superseded Circular Conflict (Requires NLI) ---
    BenchCase(
        id="nli_superseded_circular_cross_chunk",
        category="nli_binding",
        sources=[
            "RBI Circular FY2024-25 (Original): Authorised Dealers must maintain a Foreign Exchange Risk Reserve (FERR) of ₹420 Cr for all FX derivative contracts.",
            "RBI Circular FY2025-26 (Amended): Authorised Dealers are no longer required to maintain a Foreign Exchange Risk Reserve (FERR) of ₹420 Cr; the revised reserve requirement is ₹180 Cr.",
        ],
        answer="Authorised Dealers must maintain a Foreign Exchange Risk Reserve (FERR) of ₹420 Cr for all FX derivative contracts.",
        should_pass=False,
        requires_nli=True,
    ),
]


def _p95(values: list[float]) -> float:
    if not values:
        return 0.0
    if len(values) == 1:
        return values[0]
    ordered = sorted(values)
    idx = min(len(ordered) - 1, int(0.95 * len(ordered)))
    return ordered[idx]


def run_benchmark(use_nli: bool = False) -> None:
    cases = CASES if use_nli else [c for c in CASES if not c.requires_nli]

    # Positive class = hallucination/error caught (report.passed is False)
    tp = fp = tn = fn = 0
    latencies: list[float] = []
    failures: list[str] = []

    if use_nli and cases:
        # Warm up CrossEncoder once so p95 reflects steady-state inference, not disk load
        verify("Warmup sentence ₹1 Cr.", ["Warmup source ₹1 Cr."], use_nli=True)

    for case in cases:
        report = verify(case.answer, case.sources, check_math=True, use_nli=use_nli)
        latencies.append(report.latency_ms)

        is_error_expected = not case.should_pass
        is_error_predicted = not report.passed

        if is_error_expected and is_error_predicted:
            tp += 1
        elif not is_error_expected and is_error_predicted:
            fp += 1
            failures.append(f"[FP] {case.id}: {report.issues}")
        elif not is_error_expected and not is_error_predicted:
            tn += 1
        else:
            fn += 1
            failures.append(f"[FN] {case.id}: missed error in '{case.answer}'")

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    mean_ms = statistics.mean(latencies) if latencies else 0.0
    p95_ms = _p95(latencies)

    mode = "Deterministic + NLI" if use_nli else "Deterministic Only"
    print(f"\n=== factcheck-rag Benchmark ({mode}) ===")
    print(f"Cases: {len(cases)}  (TP={tp}, FP={fp}, TN={tn}, FN={fn})")
    print(f"Precision : {precision:.3f}")
    print(f"Recall    : {recall:.3f}")
    print(f"F1 Score  : {f1:.3f}")
    print(f"FPR       : {fpr:.3f}")
    print(f"Latency   : mean={mean_ms:.2f} ms | p95={p95_ms:.2f} ms")

    if failures:
        print("\nMismatches:")
        for line in failures:
            print(f"  {line}")
    else:
        print("\nNo mismatches — 100% accuracy on benchmark suite.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark factcheck-rag accuracy and latency.")
    parser.add_argument("--nli", action="store_true", help="Include NLI cases and run with use_nli=True.")
    args = parser.parse_args()
    run_benchmark(use_nli=args.nli)