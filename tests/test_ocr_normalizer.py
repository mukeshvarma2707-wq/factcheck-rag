from decimal import Decimal

from factcheck_rag.normalizer import extract_canonical_numbers, sanitize_pdf_ocr_text


def test_invisible_chars_and_nbsp_removed() -> None:
    raw = "Total\u00a0payable:\u200b Rs.\ufeff 1,25,000\u00ad/-"
    cleaned = sanitize_pdf_ocr_text(raw)
    assert "\u200b" not in cleaned
    assert "\ufeff" not in cleaned
    assert "\u00ad" not in cleaned
    assert "\u00a0" not in cleaned
    assert "Total payable: Rs. 1,25,000/-" in cleaned


def test_split_currency_across_newline_stitched() -> None:
    raw = "Minimum reserve ratio amount is Rs.\n4.5 Cr effective today."
    cleaned = sanitize_pdf_ocr_text(raw)
    assert "Rs. 4.5 Cr" in cleaned
    nums = extract_canonical_numbers(raw)
    assert any(val == Decimal(45000000) for _, val, _ in nums)


def test_rupee_symbol_split_across_newline() -> None:
    raw = "Sanctioned limit:\n₹\n1,25,000 /-"
    cleaned = sanitize_pdf_ocr_text(raw)
    assert "₹ 1,25,000/-" in cleaned
    nums = extract_canonical_numbers(raw)
    assert any(val == Decimal(125000) for _, val, _ in nums)


def test_act_year_footnote_digit_stripped() -> None:
    raw = "as defined in the Micro, Small and Medium Enterprises Development (MSED) Act, 2006 1 ."
    cleaned = sanitize_pdf_ocr_text(raw)
    assert "MSED) Act, 2006." in cleaned
    assert "2006 1" not in cleaned


def test_hyphenated_line_wrap_joined() -> None:
    raw = "This regu-\nlatory circular supersedes earlier directions."
    cleaned = sanitize_pdf_ocr_text(raw)
    assert "regulatory circular" in cleaned


def test_markdown_table_newlines_preserved() -> None:
    raw = "| City | Q1 |\n|---|---|\n| Chennai | ₹12 Cr |"
    cleaned = sanitize_pdf_ocr_text(raw)
    assert cleaned.count("\n") == 2