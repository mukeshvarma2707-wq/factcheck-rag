# factcheck-rag

A lightweight, framework-agnostic verification gate for financial, tax, and regulatory RAG outputs. Catches **unit/scale hallucinations**, **broken inline arithmetic**, and **swapped entity-number bindings** before an answer reaches your users.

## Why Not Just LLM-as-a-Judge?
* **Deterministic first (`< 1 ms`):** Exact `Decimal` math and AST evaluation—zero GPU, zero API cost, zero non-determinism.
* **Indian & global financial formats:** Handles `Cr`, `Lakh`, `k`, `M`, `B`, `%`, `bps`, and accounting negatives `(₹12.5 Cr)` out of the box.
* **Optional local NLI:** Lazy-loads `cross-encoder/nli-deberta-v3-small` (`use_nli=True`) with batched inference and canonicalized numbers so it catches swapped entities (*"Chennai ₹34 Cr"* vs *"Chennai ₹12 Cr"*) without tripping on unit conversions (*"₹450 Lakh"* vs *"Rs. 4.5 Cr"*).

## Quickstart

```bash
pip install -e .
# Optional local NLI support:
pip install -e ".[nli]"