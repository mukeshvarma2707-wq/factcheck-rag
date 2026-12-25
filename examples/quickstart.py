from factcheck_rag import verify

sources = [
    "Q3 FY26 revenue stood at ₹4.5 Cr, up from ₹4.0 Cr in Q2. Applicable GST is 18%."
]
answer = (
    "Revenue grew to ₹450 Lakh in Q3, representing a ₹50 Lakh increase. "
    "Tax calculation: 10000 * 0.18 = 2000."
)

report = verify(answer, sources)
print(report.model_dump_json(indent=2))