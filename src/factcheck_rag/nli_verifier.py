from __future__ import annotations

import re
from functools import lru_cache
from typing import TYPE_CHECKING, Any

from factcheck_rag.normalizer import extract_canonical_numbers, format_decimal

if TYPE_CHECKING:
    from sentence_transformers import CrossEncoder

_DEFAULT_MODEL = "cross-encoder/nli-deberta-v3-small"
# Label order for nli-deberta-v3-small: [contradiction, entailment, neutral]
_CONTRADICTION_IDX = 0
_ENTAILMENT_IDX = 1

_MD_SEP_RE = re.compile(r"^\s*\|?(?:\s*:?-+:?\s*\|)+\s*:?-+:?\s*\|?\s*$")
_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+")
_STOPWORDS = frozenset(
    {
        "the", "and", "for", "that", "this", "with", "from", "are", "was", "were",
        "has", "have", "had", "not", "but", "per", "under", "its", "their", "been",
        "being", "will", "would", "shall", "should", "may", "might", "can", "could",
        "into", "than", "then", "also", "more", "less", "over", "about", "after",
    }
)


@lru_cache(maxsize=2)
def _load_model(model_name: str = _DEFAULT_MODEL) -> CrossEncoder:
    try:
        from sentence_transformers import CrossEncoder
    except ImportError as exc:
        raise ImportError(
            "Local NLI verification requires optional dependencies. "
            "Install them with: pip install 'factcheck-rag[nli]'"
        ) from exc
    return CrossEncoder(model_name)


def _linearize_markdown_tables(text: str) -> str:
    """Converts Markdown tables into explicit 'Header: Cell' prose sentences for NLI."""
    lines = text.splitlines()
    out: list[str] = []
    i = 0
    while i < len(lines):
        if (
            i + 2 < len(lines)
            and "|" in lines[i]
            and _MD_SEP_RE.match(lines[i + 1])
        ):
            headers = [h.strip() for h in lines[i].strip().strip("|").split("|")]
            i += 2
            while i < len(lines) and "|" in lines[i]:
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                pairs = [f"{h}: {c}" for h, c in zip(headers, cells) if h and c]
                if pairs:
                    out.append(", ".join(pairs) + ".")
                i += 1
        else:
            out.append(lines[i])
            i += 1
    return "\n".join(out)


def _canonicalize_text_numbers(text: str) -> str:
    """Replaces scaled numbers with canonical Decimal strings."""
    canonical_text = text
    matches = extract_canonical_numbers(canonical_text)
    for raw_span, val, _ in matches:
        canonical_text = canonical_text.replace(raw_span, format_decimal(val))
    return canonical_text


def _expand_source_units(sources: list[str]) -> list[tuple[str, str, int]]:
    """Returns (canonical_unit_for_nli, original_source_snippet, group_id) pairs.
    - Markdown tables (multi-line with '|') are split into one premise per row.
    - Single-line pipe-delimited key-value records ('A | B | C') are split per field
      so Subtotal/Tax/Grand Total don't get conflated in one premise.
    - Compound legal/regulatory clauses are split on ';' so negation/amendment
      clauses don't get diluted by adjacent clauses.
    All units from the same source chunk share the same group_id.
    """
    units: list[tuple[str, str, int]] = []
    for group_id, src in enumerate(sources):
        linearized = _linearize_markdown_tables(src)
        if "\n" in linearized and "|" in src:
            for line in linearized.splitlines():
                line = line.strip()
                if line:
                    units.append((_canonicalize_text_numbers(line), src, group_id))
        elif " | " in linearized:
            for field in (p.strip() for p in linearized.split(" | ") if p.strip()):
                units.append((_canonicalize_text_numbers(field), src, group_id))
        else:
            clauses = [c.strip() for c in linearized.split(";") if c.strip()]
            if len(clauses) > 1:
                for clause in clauses:
                    units.append((_canonicalize_text_numbers(clause), src, group_id))
            else:
                units.append((_canonicalize_text_numbers(linearized), src, group_id))
    return units

def _extract_keywords(text: str) -> set[str]:
    return {
        tok.lower()
        for tok in _TOKEN_RE.findall(text)
        if len(tok) >= 2 and tok.lower() not in _STOPWORDS
    }


def _select_relevant_indices(
    sentence_keywords: set[str],
    source_keywords: list[set[str]],
    max_chunks_per_sentence: int = 3,
) -> list[int]:
    """Ranks chunks by keyword overlap and returns top candidate indices."""
    if not sentence_keywords or len(source_keywords) <= max_chunks_per_sentence:
        return list(range(len(source_keywords)))

    scored: list[tuple[int, int]] = []
    for idx, src_kw in enumerate(source_keywords):
        overlap = len(sentence_keywords & src_kw)
        if overlap > 0:
            scored.append((overlap, idx))

    if not scored:
        return list(range(len(source_keywords)))

    scored.sort(key=lambda item: item[0], reverse=True)
    return [idx for _, idx in scored[:max_chunks_per_sentence]]


def check_sentences_entailment_batch(
    sentences: list[str],
    sources: list[str],
    model_name: str = _DEFAULT_MODEL,
    contradiction_threshold: float = 0.7,
    max_chunks_per_sentence: int = 3,
    batch_size: int = 32,
) -> list[tuple[bool, str | None]]:
    """
    Runs pre-filtered, batched NLI contradiction checks for all sentences against sources.
    Returns one (is_valid, reason_if_contradicted) tuple per input sentence.
    """
    if not sentences:
        return []
    if not sources:
        return [(True, None) for _ in sentences]

    source_units = _expand_source_units(sources)
    canon_sources = [u[0] for u in source_units]
    orig_snippets = [u[1] for u in source_units]
    group_ids = [u[2] for u in source_units]
    canon_sentences = [_canonicalize_text_numbers(s) for s in sentences]
    source_keywords = [_extract_keywords(cs) for cs in canon_sources]

    pairs: list[list[str]] = []
    pair_meta: list[tuple[int, int]] = []  # (sentence_idx, source_idx)

    for s_idx, canon_sent in enumerate(canon_sentences):
        sent_kw = _extract_keywords(canon_sent)
        rel_indices = _select_relevant_indices(
            sent_kw, source_keywords, max_chunks_per_sentence=max_chunks_per_sentence
        )
        for src_idx in rel_indices:
            pairs.append([canon_sources[src_idx], canon_sent])
            pair_meta.append((s_idx, src_idx))

    if not pairs:
        return [(True, None) for _ in sentences]

    model = _load_model(model_name)
    raw_scores = model.predict(pairs, batch_size=batch_size, apply_softmax=True)
    scores_batch: list[Any] = raw_scores.tolist() if hasattr(raw_scores, "tolist") else list(raw_scores)
    per_sentence: list[list[tuple[int, int, float, float]]] = [[] for _ in sentences]
    for (s_idx, src_idx), scores in zip(pair_meta, scores_batch, strict=False):
        per_sentence[s_idx].append(
            (
                src_idx,
                group_ids[src_idx],
                float(scores[_CONTRADICTION_IDX]),
                float(scores[_ENTAILMENT_IDX]),
            )
        )

    results: list[tuple[bool, str | None]] = [(True, None) for _ in sentences]
    for s_idx, checks in enumerate(per_sentence):
        if not checks:
            continue
        # Scope entailment guard to the SAME source chunk (table rows sharing group_id).
        # Separate chunks/circulars/FY statements can still trigger contradictions.
        entailed_groups = {gid for _, gid, _, ent in checks if ent >= 0.7}
        for src_idx, gid, contr, ent in checks:
            if gid in entailed_groups:
                continue
            if contr >= contradiction_threshold and contr > ent:
                snippet = orig_snippets[src_idx][:120].strip()
                results[s_idx] = (
                    False,
                    f"Contradicts source chunk (p={contr:.2f}): '{snippet}...'",
                )
                break

    return results

def check_sentence_entailment(
    sentence: str,
    sources: list[str],
    model_name: str = _DEFAULT_MODEL,
    contradiction_threshold: float = 0.7,
) -> tuple[bool, str | None]:
    """Single-sentence convenience wrapper around check_sentences_entailment_batch()."""
    return check_sentences_entailment_batch(
        [sentence],
        sources,
        model_name=model_name,
        contradiction_threshold=contradiction_threshold,
    )[0]