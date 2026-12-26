from __future__ import annotations

import statistics
from dataclasses import dataclass

from factcheck_rag import verify


@dataclass(frozen=True)
class HardCase:
    id: str
    category: str
    sources: list[str]
    answer: str
    should_pass: bool
    requires_nli: bool = False


HARD_CASES: list[HardCase] = [
    # 1. Indian lakh/crore comma grouping & trailing "/-"
    HardCase(
        id="inr_lakh_comma_clean",
        category="grouping",
        sources=["Invoice total payable: Rs. 1,25,000/- only."],
        answer="The total amount payable is ₹1.25 Lakh.",
        should_pass=True,
    ),
    HardCase(
        id="inr_crore_comma_clean",
        category="grouping",
        sources=["Sanctioned corpus: INR 1,25,00,000/-."],
        answer="The sanctioned corpus is ₹1.25 Cr.",
        should_pass=True,
    ),
    HardCase(
        id="inr_wrong_lakh_comma",
        category="grouping",
        sources=["Invoice total payable: Rs. 1,25,000/- only."],
        answer="The total amount payable is ₹12.5 Lakh.",
        should_pass=False,
    ),
    # 2. Markdown tables & swapped cells
    HardCase(
        id="md_table_swapped_cell",
        category="table",
        sources=[
            "| City | Q1 Revenue | Q2 Revenue |\n"
            "|---|---|---|\n"
            "| Chennai | ₹12 Cr | ₹15 Cr |\n"
            "| Bengaluru | ₹34 Cr | ₹40 Cr |"
        ],
        answer="In Q2, Chennai generated ₹40 Cr in revenue.",
        should_pass=False,
        requires_nli=True,
    ),
    HardCase(
        id="md_table_valid_cell",
        category="table",
        sources=[
            "| City | Q1 Revenue | Q2 Revenue |\n"
            "|---|---|---|\n"
            "| Chennai | ₹12 Cr | ₹15 Cr |\n"
            "| Bengaluru | ₹34 Cr | ₹40 Cr |"
        ],
        answer="In Q2, Chennai generated ₹1,500 Lakh in revenue.",
        should_pass=True,
        requires_nli=True,
    ),
    # 3. Implicit % change (no '=' sign)
    HardCase(
        id="implicit_pct_change_wrong",
        category="pct_change",
        sources=["Revenue was ₹100 Cr in FY25 and ₹125 Cr in FY26."],
        answer="Revenue grew from ₹100 Cr to ₹125 Cr, a 30% increase.",
        should_pass=False,
    ),
    # 4. Rounding drift & flipped sign (no parentheses)
    HardCase(
        id="rounding_drift_caught",
        category="rounding",
        sources=["Gross profit stood at ₹18.4 Cr."],
        answer="Gross profit stood at ₹19 Cr.",
        should_pass=False,
    ),
    HardCase(
        id="flipped_profit_loss_no_parens",
        category="sign",
        sources=["The company reported a net loss of ₹8.4 Cr in Q3 FY26."],
        answer="The company reported a net profit of ₹8.4 Cr in Q3 FY26.",
        should_pass=False,
        requires_nli=True,
    ),
    # 5. Stale FY swap
    HardCase(
        id="stale_fy_swap",
        category="fy_binding",
        sources=["FY25 CAPEX was ₹420 Cr. FY26 CAPEX is ₹510 Cr."],
        answer="FY26 CAPEX was ₹420 Cr.",
        should_pass=False,
        requires_nli=True,
    ),
    # 6. Multi-chunk noise (testing false negatives from accidental a+b)
    HardCase(
        id="noise_chunks_hallucinated_num",
        category="noise",
        sources=[
            "Board headcount: 14 members across 3 committees.",
            "Mumbai office floor area: 45,000 sq ft.",
            "Average ticket size: ₹1,200 across 120 orders.",
            "Regulatory reserve ratio: 4.5% per Circular No. 31 dated 15-12-2026.",
            "Server uptime: 99.95% in Q3 FY26.",
            "Total penalty waived: ₹2,500.",
            "Hyderabad team grew by 18 engineers.",
            "Vendor deposit: ₹75,000 refundable.",
        ],
        answer="The total compliance penalty paid was ₹1,214.",
        should_pass=False,
    ),
]


def run(use_nli: bool = True) -> None:
    cases = HARD_CASES if use_nli else [c for c in HARD_CASES if not c.requires_nli]
    if use_nli and cases:
        verify("Warmup ₹1 Cr.", ["Warmup ₹1 Cr."], use_nli=True)

    tp = fp = tn = fn = 0
    latencies: list[float] = []
    failures: list[str] = []

    for c in cases:
        r = verify(c.answer, c.sources, check_math=True, use_nli=use_nli)
        latencies.append(r.latency_ms)
        exp_err = not c.should_pass
        pred_err = not r.passed

        if exp_err and pred_err:
            tp += 1
        elif not exp_err and pred_err:
            fp += 1
            failures.append(f"[FP] ({c.category}) {c.id}: {r.issues}")
        elif not exp_err and not pred_err:
            tn += 1
        else:
            fn += 1
            failures.append(f"[FN] ({c.category}) {c.id}: MISSED -> '{c.answer}'")

    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    print(f"\n=== HARD Adversarial Benchmark ({len(cases)} cases, use_nli={use_nli}) ===")
    print(f"TP={tp} FP={fp} TN={tn} FN={fn} | P={prec:.3f} R={rec:.3f} F1={f1:.3f}")
    print(f"Mean latency: {statistics.mean(latencies):.2f} ms")
    if failures:
        print("\nEXPOSED BLIND SPOTS:")
        for line in failures:
            print(f"  {line}")


if __name__ == "__main__":
    run(use_nli=True)