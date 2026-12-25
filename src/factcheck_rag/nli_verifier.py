from __future__ import annotations

import re
from functools import lru_cache
from typing import TYPE_CHECKING

from factcheck_rag.normalizer import extract_canonical_numbers, format_decimal

if TYPE_CHECKING:
    from sentence_transformers import CrossEncoder

_DEFAULT_MODEL = "cross-encoder/nli-deberta-v3-small"
# Label order for nli-deberta-v3-small: [contradiction, entailment, neutral]
_CONTRADICTION_IDX = 0
_ENTAILMENT_IDX = 1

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


def _canonicalize_for_nli(text: str) -> str:
    """Replaces scaled numbers and percentages with canonical Decimal strings for NLI."""
    matches = extract_canonical_numbers(text)
    canonical_text = text
    for raw_span, val, _ in matches:
        canonical_text = canonical_text.replace(raw_span, format_decimal(val))
    return canonical_text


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

    canon_sources = [_canonicalize_for_nli(chunk) for chunk in sources]
    canon_sentences = [_canonicalize_for_nli(s) for s in sentences]
    source_keywords = [_extract_keywords(cs) for cs in canon_sources]

    pairs: list[tuple[str, str]] = []
    pair_meta: list[tuple[int, int]] = []  # (sentence_idx, source_idx)

    for s_idx, canon_sent in enumerate(canon_sentences):
        sent_kw = _extract_keywords(canon_sent)
        rel_indices = _select_relevant_indices(
            sent_kw, source_keywords, max_chunks_per_sentence=max_chunks_per_sentence
        )
        for src_idx in rel_indices:
            pairs.append((canon_sources[src_idx], canon_sent))
            pair_meta.append((s_idx, src_idx))

    if not pairs:
        return [(True, None) for _ in sentences]

    model = _load_model(model_name)
    scores_batch = model.predict(pairs, batch_size=batch_size, apply_softmax=True)

    results: list[tuple[bool, str | None]] = [(True, None) for _ in sentences]
    for (s_idx, src_idx), scores in zip(pair_meta, scores_batch, strict=False):
        if not results[s_idx][0]:
            continue  # Already flagged a contradiction for this sentence
        contradiction_prob = float(scores[_CONTRADICTION_IDX])
        entailment_prob = float(scores[_ENTAILMENT_IDX])
        if contradiction_prob >= contradiction_threshold and contradiction_prob > entailment_prob:
            snippet = sources[src_idx][:120].strip()
            results[s_idx] = (
                False,
                f"Contradicts source chunk (p={contradiction_prob:.2f}): '{snippet}...'",
            )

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