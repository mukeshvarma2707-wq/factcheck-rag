from factcheck_rag import verify
from factcheck_rag.models import ViolationType


def test_indian_unit_normalization_and_derived_diff():
    sources = ["Q3 FY26 revenue stood at ₹4.5 Cr, up from ₹4.0 Cr in Q2."]
    answer = "Revenue grew to ₹450 Lakh in Q3, representing a ₹50 Lakh increase."
    report = verify(answer, sources)

    assert report.passed is True
    assert report.score == 1.0
    assert report.issues == []


def test_inline_math_mismatch_without_duplicate_ungrounded():
    sources = ["Applicable GST is 18%."]
    answer = "Tax calculation: 10000 * 0.18 = 2000."
    report = verify(answer, sources)

    assert report.passed is False
    assert len(report.issues) == 1
    assert report.issues[0].violation == ViolationType.MATH_MISMATCH
    assert report.issues[0].expected == "1800"
    assert report.issues[0].actual == "2000"


def test_percentage_grounding_from_decimal():
    sources = ["Applicable GST rate is 18%."]
    answer = "The tax factor applied is 0.18."
    report = verify(answer, sources)

    assert report.passed is True
    assert report.score == 1.0


def test_ungrounded_number_caught():
    sources = ["Total penalty was ₹2.5 Lakh."]
    answer = "The regulator imposed a ₹7.5 Lakh penalty."
    report = verify(answer, sources)

    assert report.passed is False
    assert len(report.issues) == 1
    assert report.issues[0].violation == ViolationType.UNGROUNDED_NUMBER