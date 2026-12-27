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
    # Legal citations: Section 2(87), Para 4.2.3.(iii)(c), Paragraph 3.4 (ii), Circular No. 31
    re.compile(
        r"\b(?:Circular|Notification|Order|Notice|Rule|Clause|Article|Section|Sec\.?|Paragraph|Para\.?)"
        r"\s+(?:No\.?\s*)?\d+[A-Z]?(?:\.\d+[A-Z]?)*(?:\.?\s*\([a-z0-9ivx]+\))*",
        re.IGNORECASE,
    ),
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






# Zero-width characters, soft hyphens, BOM, and non-breaking spaces from PDF extractors
_INVISIBLE_CHARS_RE = re.compile(r"[\u200b\u200c\u200d\ufeff\u00ad]")
_NBSP_RE = re.compile(r"[\u00a0\u202f]")

# Hyphenated line wraps inside words: "regu-\nlatory" -> "regulatory"
_HYPHEN_WRAP_RE = re.compile(r"([A-Za-z])-\s*\r?\n\s*([A-Za-z])")

# Currency symbol/prefix split from its number across a newline: "Rs.\n4.5 Cr" -> "Rs. 4.5 Cr"
_SPLIT_CURRENCY_RE = re.compile(
    r"(₹|\bRs\.?|\bINR|\bUSD|\bEUR|\$)\s*\r?\n\s*(\d)",
    re.IGNORECASE,
)

# Stray footnote marker after a statutory year before punctuation: "Act, 2006 1 ." -> "Act, 2006."
_ACT_FOOTNOTE_RE = re.compile(
    r"(\b(?:19|20)\d{2})\s+\d{1,2}\s*([.,;:])"
)

# Extra space before Indian trailing "/-" terminator: "1,25,000 /-" -> "1,25,000/-"
_TRAILING_SLASH_DASH_RE = re.compile(r"(\d)\s+/-")

# Collapse repeated horizontal spaces/tabs (preserving newlines for Markdown tables)
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")


def sanitize_pdf_ocr_text(text: str) -> str:
    """
    Cleans common PDF extraction and OCR artifacts before numeric/math verification
    without destroying newline boundaries needed for Markdown tables.
    """
    if not text:
        return text

    cleaned = _INVISIBLE_CHARS_RE.sub("", text)
    cleaned = _NBSP_RE.sub(" ", cleaned)
    cleaned = _HYPHEN_WRAP_RE.sub(r"\1\2", cleaned)
    cleaned = _SPLIT_CURRENCY_RE.sub(r"\1 \2", cleaned)
    cleaned = _ACT_FOOTNOTE_RE.sub(r"\1\2", cleaned)
    cleaned = _TRAILING_SLASH_DASH_RE.sub(r"\1/-", cleaned)
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned)
    return cleaned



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
_CURRENCY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("INR", re.compile(r"(?:₹|\bRs\.?|\bINR)\s*(-?\d[\d,]*(?:\.\d+)?)", re.IGNORECASE)),
    ("USD", re.compile(r"(?:\$|\bUSD)\s*(-?\d[\d,]*(?:\.\d+)?)", re.IGNORECASE)),
    ("EUR", re.compile(r"(?:€|\bEUR)\s*(-?\d[\d,]*(?:\.\d+)?)", re.IGNORECASE)),
    ("GBP", re.compile(r"(?:£|\bGBP)\s*(-?\d[\d,]*(?:\.\d+)?)", re.IGNORECASE)),
    ("ZAR", re.compile(r"\bZAR\s*(-?\d[\d,]*(?:\.\d+)?)", re.IGNORECASE)),
    ("NAD", re.compile(r"\bNAD\s*(-?\d[\d,]*(?:\.\d+)?)", re.IGNORECASE)),
)


def extract_currency_amounts(text: str) -> list[tuple[str, Decimal, str]]:
    """Returns (currency_code, decimal_amount, matched_span) for explicit currency values."""
    cleaned = sanitize_pdf_ocr_text(text)
    found: list[tuple[str, Decimal, str]] = []
    for code, pat in _CURRENCY_PATTERNS:
        for match in pat.finditer(cleaned):
            raw_num = match.group(1).replace(",", "")
            try:
                val = Decimal(raw_num)
            except InvalidOperation:
                continue
            found.append((code, val, match.group(0)))
    return found


def find_currency_mismatches(answer: str, sources: list[str]) -> list[tuple[str, str, Decimal, str]]:
    """
    Detects claims where an explicit amount matches a source number ONLY under a
    different explicit currency (e.g., claim says '$25960.0' while source has '₹25960.0').
    Returns list of (claim_curr, source_curr, amount, span_text).
    """
    source_map: dict[Decimal, set[str]] = {}
    for src in sources:
        for code, val, _ in extract_currency_amounts(src):
            source_map.setdefault(val.normalize(), set()).add(code)

    mismatches: list[tuple[str, str, Decimal, str]] = []
    for claim_code, val, span in extract_currency_amounts(answer):
        norm_val = val.normalize()
        src_codes = source_map.get(norm_val)
        if src_codes and claim_code not in src_codes:
            expected_code = min(src_codes)
            mismatches.append((claim_code, expected_code, val, span))
    return mismatches


_LEGAL_CITATION_RE = re.compile(
    r"\b(?:Circular|Notification|Order|Notice|Rule|Clause|Article|Section|Sec\.?|Paragraph|Para\.?)"
    r"\s+(?:No\.?\s*)?(\d+[A-Z]?(?:\.\d+[A-Z]?)*(?:\.?\s*\([a-z0-9ivx]+\))*)",
    re.IGNORECASE,
)


def extract_legal_citations(text: str) -> set[str]:
    """Returns normalized citation identifiers like '4.2.3(iii)(c)' or '3.4(ii)'."""
    citations: set[str] = set()
    for match in _LEGAL_CITATION_RE.finditer(text):
        norm = re.sub(r"[\s.]+(?=\()", "", match.group(1)).lower().replace(" ", "")
        citations.add(norm)
    return citations


def find_citation_mismatches(answer: str, sources: list[str]) -> list[str]:
    """Returns legal citations present in the answer that do not appear in any source chunk."""
    source_citations: set[str] = set()
    for src in sources:
        source_citations |= extract_legal_citations(src)

    if not source_citations:
        return []

    return sorted(c for c in extract_legal_citations(answer) if c not in source_citations)