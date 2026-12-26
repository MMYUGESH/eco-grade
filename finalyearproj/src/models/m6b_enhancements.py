"""M6b Enhancement Modules: Salient-First Compaction, Cache Keys, Soft Clusters, and Origin Cues."""

from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from typing import Any

import numpy as np

from src.models.m6a_ingredient_features import parse_ingredients

# Origin-related ingredient-text cues (descriptive subgroup analysis; NOT inferred from metadata).
ORIGIN_CUE_TERMS: list[str] = [
    "origine france",
    "origine ue",
    "origine non-ue",
    "origine ue/non-ue",
    "france",
    "italie",
    "espagne",
    "suisse",
    "allemagne",
    "belgique",
    "ue",
    "non-ue",
    "ue / non ue",
    "eu",
    "non-eu",
    "origin",
    "herkunft",
    "origen",
    "made in",
    "fabriqué en",
    "produit en",
]


def _compile_boundary_regex(terms: list[str]) -> re.Pattern[str]:
    escaped = [re.escape(t.lower()) for t in terms]
    joined = "|".join(sorted(escaped, key=len, reverse=True))
    return re.compile(rf"(?<!\w)(?:{joined})(?!\w)", flags=re.UNICODE)


_ORIGIN_PATTERN = _compile_boundary_regex(ORIGIN_CUE_TERMS)


def has_origin_cue(text: str) -> bool:
    """Return True if literal origin-related wording appears in normalized ingredient text."""
    s = unicodedata.normalize("NFC", text or "").lower()
    return bool(_ORIGIN_PATTERN.search(s))


def compute_text_cache_key(
    texts: list[str],
    *,
    variant: str,
    encoder_model_id: str,
    pinned_revision: str,
    max_seq_length: int,
    embedding_dim: int,
    normalize_embeddings: bool,
    preprocessing_version: str = "m6b_v1",
) -> str:
    """Compute a stable SHA-256 cache key distinguishing original vs compacted text and encoder config."""
    h = hashlib.sha256()
    meta = (
        f"{variant}|{encoder_model_id}|{pinned_revision}|{max_seq_length}|"
        f"{embedding_dim}|{normalize_embeddings}|{preprocessing_version}|n={len(texts)}"
    )
    h.update(meta.encode("utf-8"))
    for t in texts:
        h.update(b"\n")
        h.update(t.encode("utf-8"))
    return h.hexdigest()


def fit_salience_idf(train_texts: list[str]) -> dict[str, float]:
    """Fit label-free training-only ingredient IDF scores from parsed training ingredients."""
    n_docs = len(train_texts)
    df: dict[str, int] = {}
    for txt in train_texts:
        items, _ = parse_ingredients(txt)
        seen = {it.lower() for it in items}
        for it in seen:
            df[it] = df.get(it, 0) + 1
    return {
        it: math.log((n_docs + 1.0) / (cnt + 1.0)) + 1.0
        for it, cnt in df.items()
    }


def compact_ingredient_list(
    text: str,
    idf_map: dict[str, float],
    *,
    token_budget: int = 180,
    salient_fraction: float = 0.5,
) -> tuple[str, dict[str, Any]]:
    """Deterministically compact an ingredient list by prioritizing salient ingredients.

    - Scores each parsed ingredient i using training IDF * sqrt(word_count) (label-free).
    - Ties broken deterministically by original 0-based position.
    - Selects top `ceil(len * salient_fraction)` salient items (preserving their relative order),
      then appends remaining items (in original relative order) until `token_budget` whitespace
      tokens is reached (conservative proxy for <=256 subword tokens).
    """
    s = unicodedata.normalize("NFC", text or "").strip()
    items, ok = parse_ingredients(s)
    if not ok or len(items) <= 1:
        wc = len(s.split())
        return s, {
            "changed": False,
            "orig_tokens": wc,
            "compacted_tokens": wc,
            "orig_items": len(items),
            "retained_items": len(items),
            "truncated": wc > token_budget,
        }

    orig_tokens = len(s.split())
    if orig_tokens <= token_budget:
        return s, {
            "changed": False,
            "orig_tokens": orig_tokens,
            "compacted_tokens": orig_tokens,
            "orig_items": len(items),
            "retained_items": len(items),
            "truncated": False,
        }

    default_idf = max(idf_map.values(), default=1.0)
    scored: list[tuple[float, int, str]] = []
    for idx, it in enumerate(items):
        idf = idf_map.get(it.lower(), default_idf)
        w_cnt = max(1, len(it.split()))
        score = idf * math.sqrt(float(w_cnt))
        scored.append((-score, idx, it))

    k_salient = max(1, min(len(items), math.ceil(len(items) * salient_fraction)))
    top_indices = {idx for _, idx, _ in sorted(scored)[:k_salient]}

    ordered_salient = [(idx, items[idx]) for idx in range(len(items)) if idx in top_indices]
    ordered_rest = [(idx, items[idx]) for idx in range(len(items)) if idx not in top_indices]
    candidates = ordered_salient + ordered_rest

    chosen: list[str] = []
    used_tokens = 0
    for _, it in candidates:
        it_toks = len(it.split())
        if chosen and used_tokens + it_toks > token_budget:
            continue
        chosen.append(it)
        used_tokens += it_toks

    compacted = ", ".join(chosen)
    return compacted, {
        "changed": compacted != s,
        "orig_tokens": orig_tokens,
        "compacted_tokens": len(compacted.split()),
        "orig_items": len(items),
        "retained_items": len(chosen),
        "truncated": len(chosen) < len(items),
    }


def distances_to_soft_probs(distances: np.ndarray, temperature: float = 0.1) -> np.ndarray:
    """Convert KMeans centroid distances (N, K) into temperature-scaled soft probabilities."""
    d = np.asarray(distances, dtype=np.float64)
    scaled = -d / max(1e-6, float(temperature))
    scaled = scaled - np.max(scaled, axis=1, keepdims=True)
    exps = np.exp(scaled)
    probs = exps / np.sum(exps, axis=1, keepdims=True)
    return probs.astype(np.float32)
