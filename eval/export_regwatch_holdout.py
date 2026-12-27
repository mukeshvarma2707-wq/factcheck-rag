import argparse
import json
import re
from pathlib import Path

_NUM_RE = re.compile(r"\b(\d+(?:\.\d+)?)\b")
_NEGATION_SWAPS: tuple[tuple[str, str], ...] = (
    ("shall apply", "shall not apply"),
    ("shall carry", "shall not carry"),
    ("is required", "is not required"),
    ("are required", "are not required"),
    ("applicable to", "not applicable to"),
    ("must", "must not"),
)


def _pick_sentence(text: str) -> str | None:
    """Picks the cleanest informative clause containing a number or modal obligation."""
    for line in text.splitlines():
        cleaned = re.sub(r"^[\-\*\d\.\s]+", "", line).strip()
        if 45 <= len(cleaned) <= 220 and (
            _NUM_RE.search(cleaned) or any(k in cleaned.lower() for k, _ in _NEGATION_SWAPS)
        ):
            return cleaned.rstrip(".") + "."
    return None


def _perturb_number(sentence: str) -> str | None:
    """Increments the last standalone number/year to create a realistic citation/threshold error."""
    matches = list(_NUM_RE.finditer(sentence))
    if not matches:
        return None
    m = matches[-1]
    raw = m.group(1)
    if "." in raw:
        val = float(raw)
        new_raw = f"{val + 1:.1f}"
    else:
        val = int(raw)
        new_raw = str(val + 1 if val < 1900 else val + 5)
    return sentence[: m.start()] + new_raw + sentence[m.end() :]


def _flip_negation(sentence: str) -> str | None:
    low = sentence.lower()
    for pos, neg in _NEGATION_SWAPS:
        if pos in low and neg not in low:
            return re.sub(re.escape(pos), neg, sentence, count=1, flags=re.IGNORECASE)
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Append RegWatch India circular cases to real_holdout.jsonl")
    parser.add_argument("--input", required=True, help="Path to reranker_eval.jsonl")
    parser.add_argument("--out", default="eval/real_holdout.jsonl", help="Target holdout JSONL")
    parser.add_argument("--limit", type=int, default=8, help="Max circular passages to sample")
    args = parser.parse_args()

    in_path = Path(args.input)
    out_path = Path(args.out)

    existing_ids: set[str] = set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                existing_ids.add(json.loads(line).get("id", ""))

    new_cases: list[dict] = []
    seen_texts: set[str] = set()

    for idx, line in enumerate(in_path.read_text(encoding="utf-8").splitlines()):
        if len(seen_texts) >= args.limit:
            break
        if not line.strip():
            continue
        row = json.loads(line)
        source = (row.get("positive") or "").strip()
        if not source or source in seen_texts:
            continue

        clause = _pick_sentence(source)
        if not clause:
            continue
        seen_texts.add(source)

        cid = f"regwatch_{idx}"
        if f"{cid}_clean" not in existing_ids:
            new_cases.append({
                "id": f"{cid}_clean",
                "domain": "reg_clean",
                "sources": [source],
                "answer": clause,
                "should_pass": True,
            })

        num_bad = _perturb_number(clause)
        if num_bad and num_bad != clause and f"{cid}_num_swap" not in existing_ids:
            new_cases.append({
                "id": f"{cid}_num_swap",
                "domain": "reg_num_swap",
                "sources": [source],
                "answer": num_bad,
                "should_pass": False,
            })

        neg_bad = _flip_negation(clause)
        if neg_bad and neg_bad != clause and f"{cid}_neg_flip" not in existing_ids:
            new_cases.append({
                "id": f"{cid}_neg_flip",
                "domain": "reg_negation_flip",
                "sources": [source],
                "answer": neg_bad,
                "should_pass": False,
            })

    with out_path.open("a", encoding="utf-8") as f:
        for case in new_cases:
            f.write(json.dumps(case, ensure_ascii=False) + "\n")

    print(f"Appended {len(new_cases)} RegWatch cases from {len(seen_texts)} passages -> {out_path}")


if __name__ == "__main__":
    main()