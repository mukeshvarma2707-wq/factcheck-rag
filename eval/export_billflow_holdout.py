from __future__ import annotations

import argparse
import json
import sqlite3
from decimal import Decimal, InvalidOperation
from pathlib import Path


def _to_decimal(val: object) -> Decimal | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        return Decimal(str(val).replace(",", "").strip())
    except InvalidOperation:
        return None


def _currency_symbol(code: str) -> str:
    c = (code or "INR").strip().upper()
    if c in {"INR", "RS", "RS.", "₹"}:
        return "₹"
    if c in {"USD", "$"}:
        return "$"
    if c in {"EUR", "€"}:
        return "€"
    if c in {"GBP", "£"}:
        return "£"
    return f"{c} "


def _alt_currency(code: str) -> str:
    c = (code or "INR").strip().upper()
    return "$" if c in {"INR", "RS", "RS.", "₹"} else "₹"


def export_holdout(db_path: Path, out_path: Path, limit: int = 50) -> None:
    if not db_path.exists():
        raise FileNotFoundError(f"Database not found: {db_path}")

    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT id, vendor_name, vendor_tax_id, invoice_number, invoice_date,
                   currency, subtotal, tax_amount, grand_total, audit_status
            FROM invoices
            LIMIT ?
            """,
            (limit,),
        ).fetchall()

    cases: list[dict[str, object]] = []

    for row in rows:
        inv_num = str(row["invoice_number"] or row["id"])
        vendor = str(row["vendor_name"] or "Vendor")
        tax_id = str(row["vendor_tax_id"] or "").strip()
        inv_date = str(row["invoice_date"] or "").strip()
        curr_code = str(row["currency"] or "INR").strip()
        sym = _currency_symbol(curr_code)
        alt_sym = _alt_currency(curr_code)

        subtotal = _to_decimal(row["subtotal"])
        tax_amount = _to_decimal(row["tax_amount"])
        grand_total = _to_decimal(row["grand_total"])

        if grand_total is None:
            continue

        # Build rich source string from actual invoices.db columns
        parts = [f"Invoice {inv_num}", f"Vendor: {vendor}"]
        if tax_id:
            parts.append(f"Tax ID: {tax_id}")
        if inv_date:
            parts.append(f"Date: {inv_date}")
        parts.append(f"Currency: {curr_code}")
        if subtotal is not None:
            parts.append(f"Subtotal: {sym}{subtotal}")
        if tax_amount is not None:
            parts.append(f"Tax Amount: {sym}{tax_amount}")
        parts.append(f"Grand Total: {sym}{grand_total}")
        source = " | ".join(parts)

        domain = "credit_note" if grand_total < 0 else "gst_invoice"

        # 1. Clean grounded claim
        clean_bits = [f"Invoice {inv_num} from {vendor}"]
        if subtotal is not None and tax_amount is not None:
            clean_bits.append(
                f"has subtotal {sym}{subtotal}, tax {sym}{tax_amount}, and grand total {sym}{grand_total}."
            )
        else:
            clean_bits.append(f"has a grand total of {sym}{grand_total}.")

        cases.append(
            {
                "id": f"{inv_num}_clean",
                "domain": domain,
                "sources": [source],
                "answer": " ".join(clean_bits),
                "should_pass": True,
                "notes": "Clean grounded statement from invoices.db",
            }
        )

        # 2. Clean inline math check (if subtotal + tax_amount == grand_total)
        if (
            subtotal is not None
            and tax_amount is not None
            and subtotal + tax_amount == grand_total
        ):
            cases.append(
                {
                    "id": f"{inv_num}_clean_math",
                    "domain": "invoice_math",
                    "sources": [source],
                    "answer": f"The total is {sym}{subtotal} + {sym}{tax_amount} = {sym}{grand_total}.",
                    "should_pass": True,
                    "notes": "Valid inline addition of subtotal + tax_amount",
                }
            )

        # 3. Subtotal / Grand Total swap (only when tax makes them differ)
        if subtotal is not None and subtotal != grand_total:
            cases.append(
                {
                    "id": f"{inv_num}_subtotal_swap",
                    "domain": "entity_swap",
                    "sources": [source],
                    "answer": f"Invoice {inv_num} from {vendor} has a grand total of {sym}{subtotal}.",
                    "should_pass": False,
                    "notes": f"Swapped subtotal ({subtotal}) into grand_total ({grand_total})",
                }
            )

        # 4. Tax amount mismatch (only when tax_amount is present and non-zero)
        if tax_amount is not None and tax_amount != 0:
            bad_tax = (tax_amount * Decimal("1.5")).quantize(Decimal("0.01"))
            cases.append(
                {
                    "id": f"{inv_num}_tax_mismatch",
                    "domain": "tax_error",
                    "sources": [source],
                    "answer": f"Invoice {inv_num} from {vendor} lists tax amount as {sym}{bad_tax}.",
                    "should_pass": False,
                    "notes": f"Perturbed tax_amount from {tax_amount} to {bad_tax}",
                }
            )

        # 5. Dual-currency symbol swap without conversion
        cases.append(
            {
                "id": f"{inv_num}_currency_swap",
                "domain": "dual_currency",
                "sources": [source],
                "answer": f"Invoice {inv_num} from {vendor} has a grand total of {alt_sym}{grand_total}.",
                "should_pass": False,
                "notes": f"Swapped currency symbol from {sym} ({curr_code}) to {alt_sym} without conversion",
            }
        )

        # 6. Credit-note sign flip (negative -> positive)
        if grand_total < 0:
            cases.append(
                {
                    "id": f"{inv_num}_sign_flip",
                    "domain": "credit_note",
                    "sources": [source],
                    "answer": f"Invoice {inv_num} from {vendor} has a grand total of {sym}{abs(grand_total)}.",
                    "should_pass": False,
                    "notes": "Flipped negative credit note total to positive",
                }
            )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for case in cases:
            fh.write(json.dumps(case, ensure_ascii=False) + "\n")

    print(f"Exported {len(cases)} holdout cases from {len(rows)} invoices to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Export billflow-ai invoices.db into harder real_holdout.jsonl perturbations."
    )
    parser.add_argument("--db", type=Path, required=True, help="Path to billflow-ai invoices.db")
    parser.add_argument("--out", type=Path, default=Path("eval/real_holdout.jsonl"))
    parser.add_argument("--limit", type=int, default=50, help="Max invoice rows to export.")
    args = parser.parse_args()
    export_holdout(args.db, args.out, limit=args.limit)