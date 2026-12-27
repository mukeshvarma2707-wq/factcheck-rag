
from factcheck_rag import verify


def test_rbi_circular_abbreviations_and_ids():
    sources = [
        "Under A.P. (DIR Series) Circular No. 31 dated 15-12-2026, the limit is Rs. 4.5 Cr."
    ]
    answer = "Per Circular No. 31 dated 15-12-2026, the revised limit is ₹450 Lakh."
    report = verify(answer, sources)
    assert report.passed is True, report.issues


def test_basis_points_normalization():
    sources = ["The repo rate was hiked by 25 bps to 6.50%."]
    answer = "The policy rate increased by 0.25% to 6.5%."
    report = verify(answer, sources)
    assert report.passed is True, report.issues


def test_accounting_negative_parentheses():
    sources = ["Net loss widened to (₹12.5 Cr) in Q3."]
    answer = "The company reported a net loss of -₹12.5 Cr."
    report = verify(answer, sources)
    assert report.passed is True, report.issues


def test_percentage_and_currency_in_inline_math():
    sources = ["Subtotal is ₹10,000. Applicable GST is 18%."]
    answer = "Total payable: ₹10,000 + 18% = ₹12,500."
    report = verify(answer, sources)
    assert report.passed is False
    assert any(i.violation == "math_mismatch" for i in report.issues)



def test_swapped_entity_numbers_caught():
    sources = ["Chennai revenue was ₹12 Cr. Bengaluru revenue was ₹34 Cr."]
    answer = "Chennai revenue was ₹34 Cr."
    report = verify(answer, sources, use_nli=True)
    assert report.passed is False
    assert any(i.violation == "nli_contradiction" for i in report.issues)


def test_dates_fy_and_ids_masked_from_number_pool():
    sources = [
        "Per Circular No. 31 dated 15-12-2026 (INV-2026-042), Q3 FY26 limit is ₹4.5 Cr."
    ]
    # Dates/IDs in answer differ slightly or appear alongside valid amount -> should NOT pollute or fail
    answer = "Under Circular No. 31 dated 15/12/2026, Q3 FY26 limit is ₹450 Lakh."
    report = verify(answer, sources)
    assert report.passed is True, report.issues

    # Make sure masked ID (31) + year (2026) cannot accidentally ground a hallucinated 2057
    bad_answer = "The limit was ₹2,057."
    bad_report = verify(bad_answer, sources)
    assert bad_report.passed is False


def test_legal_citation_extraction_and_swap_detection() -> None:
    from factcheck_rag import verify
    from factcheck_rag.normalizer import (
        extract_canonical_numbers,
        extract_legal_citations,
        find_citation_mismatches,
    )

    source = ["Para 4.2.2.(iii)(c) shall be inserted as under: KYC norms apply."]
    swapped_answer = "Para 4.2.3.(iii)(c) shall be inserted as under:."
    exact_answer = "Para 4.2.2.(iii)(c) shall be inserted as under:."

    # 1. Masked cleanly so '.2.3' never leaks into the numeric Decimal pool
    assert extract_canonical_numbers(swapped_answer) == []

    # 2. Normalized exact-set citation extraction
    assert extract_legal_citations(source[0]) == {"4.2.2(iii)(c)"}
    assert extract_legal_citations(swapped_answer) == {"4.2.3(iii)(c)"}

    # 3. Exact mismatch detection catches swaps and passes identical citations
    assert find_citation_mismatches(swapped_answer, source) == ["4.2.3(iii)(c)"]
    assert find_citation_mismatches(exact_answer, source) == []

    # 4. End-to-end verify() fails deterministically on the swapped citation
    report = verify(swapped_answer, source, use_nli=False)
    assert not report.passed
    assert any("4.2.3(iii)(c)" in issue.reason for issue in report.issues)