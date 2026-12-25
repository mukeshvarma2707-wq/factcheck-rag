from factcheck_rag import verify

# Simulated OCR/extracted text from a GST invoice (with the ₹500 mismatch)
source_invoice = """
Invoice #INV-2026-042
Item A: ₹10,000.00
Item B: ₹5,000.00
Subtotal: ₹15,000.00
GST @ 18%: ₹2,700.00
Grand Total: ₹17,700.00
"""

# 1. Clean LLM summary (should PASS)
good_answer = "The invoice subtotal is ₹15,000 + 18% = ₹17,700."
print("GOOD:", verify(good_answer, [source_invoice]).model_dump_json(indent=2))

# 2. Bad LLM summary with the ₹500 mismatch (should FAIL with math_mismatch)
bad_answer = "Total payable after tax is ₹15,000 + 18% = ₹18,200."
print("BAD:", verify(bad_answer, [source_invoice]).model_dump_json(indent=2))