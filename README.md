## Benchmarks (v0.4.0)

`factcheck-rag` is evaluated across three tiers: unit-level synthetic cases, hard adversarial cases (Markdown tables, compound regulatory amendments), and an untuned real-world holdout exported from [`billflow-ai`](https://github.com/mukeshvarma2707-wq/billflow-ai) (`invoices.db`).

| Suite | Cases | Mode | Precision | Recall | F1 | FPR | Mean Latency |
|---|---:|---|---:|---:|---:|---:|---:|
| **Synthetic** (`eval/benchmark.py`) | 25 | Deterministic + NLI | 1.000 | 1.000 | **1.000** | 0.000 | 156.10 ms |
| **Hard Adversarial** (`eval/hard_benchmark.py`) | 10 | Deterministic + NLI | 1.000 | 1.000 | **1.000** | 0.000 | 166.34 ms |
| **Real Holdout** (`eval/real_holdout_eval.py`) | 39 | Deterministic Only | 1.000 | 0.667 | **0.800** | 0.000 | 2.02 ms |
| **Real Holdout** (`eval/real_holdout_eval.py`) | 39 | Deterministic + NLI | 1.000 | 0.958 | **0.979** | 0.000 | 102.80 ms |

### Real Holdout Per-Domain Breakdown (Deterministic + NLI, n=39)

* **`dual_currency` (n=8):** `P=1.000 | R=1.000 | F1=1.000` — caught via deterministic currency-code tagging (`INR`, `USD`, `EUR`, `GBP`, `ZAR`, `NAD`)
* **`tax_error` (n=8):** `P=1.000 | R=1.000 | F1=1.000` — caught deterministically
* **`invoice_math` (n=7):** `7/7 TN (0 FP)` — verified via AST equation checker with ISO currency prefix stripping; verified equations bypass NLI
* **`gst_invoice` (n=8):** `8/8 TN (0 FP)`
* **`entity_swap` (n=8):** `P=1.000 | R=0.875 | F1=0.933` — single-line pipe-delimited (` | `) field isolation

### Known Limitations

* **Small subtotal vs. grand-total deltas (`1/39` FN):** On the real holdout, `CN-2026-0974_subtotal_swap` (`ZAR 5081.3` vs. `ZAR 5843.5`) slipped past `cross-encoder/nli-deberta-v3-small`. Rather than overfitting thresholds or adding brittle rules for a single invoice ID, this is kept as an honest baseline for small CPU NLI models.
* **NLI arithmetic:** Small cross-encoders are unreliable on multi-operand arithmetic; `factcheck-rag` mitigates this by running deterministic AST checks first and skipping NLI on verified equations.
* **Holdout scope:** Current real holdout cases are exported from structured `billflow-ai` SQLite records (`invoices.db`). Expanding `eval/real_holdout.jsonl` with raw multi-page OCR/PDF regulatory circulars is planned for v0.5.0.

### Reproduce

```bash
python eval/benchmark.py --nli
python eval/hard_benchmark.py
python eval/real_holdout_eval.py --dataset eval/real_holdout.jsonl
python eval/real_holdout_eval.py --dataset eval/real_holdout.jsonl --nli