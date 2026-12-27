import argparse
import json
import time
import tracemalloc
from pathlib import Path

from factcheck_rag import verify


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark CPU throughput and peak memory.")
    parser.add_argument("--dataset", default="eval/real_holdout.jsonl")
    parser.add_argument("--runs", type=int, default=3, help="Number of passes over dataset")
    parser.add_argument("--nli", action="store_true", help="Include Cross-Encoder NLI verifier")
    args = parser.parse_args()

    rows = [
        json.loads(line)
        for line in Path(args.dataset).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    # Warm-up (loads NLI weights once if --nli is enabled)
    verify(rows[0]["answer"], rows[0]["sources"], use_nli=args.nli)

    tracemalloc.start()
    start = time.perf_counter()

    total = 0
    for _ in range(args.runs):
        for r in rows:
            verify(r["answer"], r["sources"], use_nli=args.nli)
            total += 1

    elapsed = time.perf_counter() - start
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    qps = total / elapsed
    mean_ms = (elapsed / total) * 1000
    peak_mb = peak_bytes / (1024 * 1024)

    mode = "Deterministic + NLI" if args.nli else "Deterministic Only"
    print(f"=== factcheck-rag Throughput Benchmark ({mode}) ===")
    print(f"Dataset    : {args.dataset} ({len(rows)} cases x {args.runs} runs = {total} queries)")
    print(f"Total time : {elapsed:.2f} s")
    print(f"Throughput : {qps:.2f} queries/sec")
    print(f"Mean/query : {mean_ms:.2f} ms")
    print(f"Peak RAM   : {peak_mb:.2f} MB (Python traced)")


if __name__ == "__main__":
    main()