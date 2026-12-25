import re
from decimal import Decimal, InvalidOperation

SCALE_MULTIPLIERS: dict[str, Decimal] = {
    "k": Decimal(1000),
    "thousand": Decimal(1000),
    "lakh": Decimal(100000),
    "lakhs": Decimal(100000),
    "lac": Decimal(100000),
    "m": Decimal(1000000),
    "mn": Decimal(1000000),
    "million": Decimal(1000000),
    "cr": Decimal(10000000),
    "crore": Decimal(10000000),
    "crores": Decimal(10000000),
    "b": Decimal(1000000000),
    "bn": Decimal(1000000000),
    "billion": Decimal(1000000000),
}

# Ordered from most specific to least specific to avoid partial matches.
_MASK_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Dates: 15-12-2026, 15/12/2026, 2026-12-15, 15 Dec 2026, December 15, 2026
    re.compile(r"\b\d{4}[-/]\d{1,2}[-/]\d{1,2}\b"),
    re.compile(r"\b\d{1,2}[-/]\d{1,2}[-/]\d{2,4}\b"),
    re.compile(
        r"\b\d{1,2}(?:st|nd|rd|th)?\s+"
        r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?\s+\d{2,4}\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?\s+"
        r"\d{1,2}(?:st|nd|rd|th)?,?\s+\d{2,4}\b",
        re.IGNORECASE,
    ),
    # Fiscal years & quarters: FY26, FY 2025-26, FY2025-2026, Q3 FY26, Q4
    re.compile(r"\bFY\s*\d{2,4}(?:[-/]\d{2,4})?\b", re.IGNORECASE),
    re.compile(r"\bQ[1-4]\b", re.IGNORECASE),
    # Invoice / Reference / Circular IDs: INV-2026-042, Circular No. 31, Ref: #1234
    re.compile(r"\b(?:INV|PO|REF|DOC|GSTIN)[-#:\s]*[A-Z0-9]+(?:[-/][A-Z0-9]+)*\b", re.IGNORECASE),
    re.compile(r"\b(?:Circular|Notification|Order|Notice|Rule|Clause|Article|Section|Sec\.?|Para\.?)\s+(?:No\.?\s*)?\d+[A-Z]?(?:\(\d+\))*\b", re.IGNORECASE),
    # Accounting/hash IDs like #INV-2026-042 or #42
    re.compile(r"#\s*[A-Z0-9]+(?:[-/][A-Z0-9]+)*", re.IGNORECASE),
)

_NUM_PATTERN = re.compile(
    r"(?P<neg_paren>\()?\s*"
    r"(?P<sign_pre>-)?\s*"
    r"(?P<currency>[$₹€£]|Rs\.?|INR)?\s*"
    r"(?P<num>-?\d{1,3}(?:,\d{2,3})*(?:\.\d+)?|-?\d+(?:\.\d+)?)"
    r"\s*(?P<unit>%|percent|bps?|basis\s+points?|k|thousand|lakhs?|lac|mn|million|m|crores?|cr|bn|billion|b)?(?!\w)"
    r"(?P<close_paren>\))?",
    re.IGNORECASE,
)


def mask_non_numeric_tokens(text: str) -> str:
    """Replaces dates, fiscal years, quarters, and document IDs with equal-length spaces."""
    masked = text
    for pattern in _MASK_PATTERNS:
        masked = pattern.sub(lambda m: " " * len(m.group(0)), masked)
    return masked


def format_decimal(value: Decimal) -> str:
    """Formats a Decimal cleanly without trailing zeros or scientific notation."""
    normalized = value.normalize()
    text = format(normalized, "f")
    return "0" if text == "-0" else text


def extract_canonical_numbers(text: str) -> list[tuple[str, Decimal, bool]]:
    """
    Extracts real quantitative values from text after masking dates, FY years, and IDs.
    Returns list of (raw_span, canonical_decimal, is_percentage).
    """
    masked = mask_non_numeric_tokens(text)
    results: list[tuple[str, Decimal, bool]] = []

    for match in _NUM_PATTERN.finditer(masked):
        raw_num = match.group("num").replace(",", "")
        try:
            val = Decimal(raw_num)
            # Handle leading minus before currency (-₹12.5 Cr) or accounting parens ((₹12.5 Cr))
            if match.group("sign_pre") and val > 0 or match.group("neg_paren") and match.group("close_paren") and val > 0:
                val = -val
        except InvalidOperation:
            continue

        # Treat balanced parentheses around a number as accounting negative: (₹12.5 Cr)
        if match.group("neg_paren") and match.group("close_paren") and val > 0:
            val = -val

        unit = (match.group("unit") or "").lower().strip()
        is_pct = unit in {"%", "percent"}
        is_bps = unit in {"bp", "bps"} or unit.startswith("basis")

        if is_pct:
            val = val / Decimal(100)
        elif is_bps:
            val = val / Decimal(10000)
        elif unit in SCALE_MULTIPLIERS:
            val = val * SCALE_MULTIPLIERS[unit]

        raw_span = match.group(0).strip()
        results.append((raw_span, val, is_pct))

    return results