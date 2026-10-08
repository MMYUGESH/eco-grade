"""LaBSE text encoding helpers — salient ingredient reordering + hybrid max-pool."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from eco_predict import parse_ingredients
from prepare_mtl_dataset import build_stage1_text, clean_text

# High LCA-impact / eco-relevant tokens — surfaced first so LaBSE sees them before truncation.
HIGH_IMPACT_HINTS = (
    "palm",
    "kernel",
    "beef",
    "lamb",
    "pork",
    "butter",
    "cream",
    "cheese",
    "milk",
    "whey",
    "cocoa",
    "chocolate",
    "coffee",
    "tuna",
    "salmon",
    "shrimp",
    "fish",
    "gelatin",
    "lard",
    "duck",
    "chicken",
    "egg",
    "honey",
    "sugar",
    "glucose",
    "fructose",
    "coconut",
    "soy",
    "soya",
    "sunflower",
    "rapeseed",
    "olive",
    "organic",
    "bio",
    "fair trade",
    "vegetable oil",
    "emulsifier",
    "e471",
    "e322",
)

MAX_INGREDIENT_TOKENS = 32
MAX_INGREDIENT_CHARS = 420


def _impact_score(token: str) -> int:
    t = token.lower()
    score = 0
    for i, hint in enumerate(HIGH_IMPACT_HINTS):
        if hint in t:
            score += len(HIGH_IMPACT_HINTS) - i
    return score


def compact_ingredients_text(ingredients_text: str) -> str:
    """Reorder salient tokens first and cap length — reduces LaBSE dilution on long lists."""
    clean = clean_text(ingredients_text)
    tokens = parse_ingredients(clean) or ([clean] if clean else [])
    if not tokens:
        return clean

    ranked = sorted(tokens, key=lambda t: (-_impact_score(t), len(t), t))
    # De-duplicate while preserving salience order
    seen: set[str] = set()
    ordered: list[str] = []
    for tok in ranked:
        key = tok.lower()
        if key not in seen:
            seen.add(key)
            ordered.append(tok)

    compact: list[str] = []
    total = 0
    for tok in ordered[:MAX_INGREDIENT_TOKENS]:
        if total + len(tok) + 2 > MAX_INGREDIENT_CHARS:
            break
        compact.append(tok)
        total += len(tok) + 2
    return ", ".join(compact) if compact else clean


def build_labse_stage1_text(ingredients_text: str, packaging_text: str) -> str:
    """Stage-1-style text with compact ingredients for LaBSE encoding."""
    return build_stage1_text(compact_ingredients_text(ingredients_text), clean_text(packaging_text))


def _encode_unique_tokens(
    encoder: SentenceTransformer,
    token_lists: list[list[str]],
    batch_size: int = 256,
) -> dict[str, np.ndarray]:
    unique = sorted({t for row in token_lists for t in row if t})
    if not unique:
        return {}
    emb_map: dict[str, np.ndarray] = {}
    for i in range(0, len(unique), batch_size):
        batch = unique[i : i + batch_size]
        vecs = encoder.encode(batch, show_progress_bar=False, normalize_embeddings=True)
        for tok, vec in zip(batch, vecs):
            emb_map[tok] = np.asarray(vec, dtype=np.float32)
    return emb_map


def max_pool_token_embeddings(
    token_lists: list[list[str]],
    emb_map: dict[str, np.ndarray],
    dim: int = 768,
) -> np.ndarray:
    out = np.zeros((len(token_lists), dim), dtype=np.float32)
    for i, tokens in enumerate(token_lists):
        vecs = [emb_map[t] for t in tokens if t in emb_map]
        if vecs:
            out[i] = np.max(np.stack(vecs), axis=0)
    return out


def encode_labse_hybrid(
    encoder: SentenceTransformer,
    df,
    cache_prefix: Path,
    *,
    ingredients_col: str = "clean_ingredients",
    packaging_col: str = "clean_packaging",
    use_compact: bool = True,
    use_max_pool: bool = True,
) -> np.ndarray:
    """Sentence LaBSE + optional per-ingredient max-pool (concatenated)."""
    cache_prefix.parent.mkdir(parents=True, exist_ok=True)
    sent_cache = Path(f"{cache_prefix}_sent.npy")
    max_cache = Path(f"{cache_prefix}_max.npy")
    meta_cache = Path(f"{cache_prefix}_meta.npy")

    if sent_cache.exists() and (not use_max_pool or max_cache.exists()):
        sent = np.load(sent_cache)
        if use_max_pool:
            return np.concatenate([sent, np.load(max_cache)], axis=1).astype(np.float32)
        return sent.astype(np.float32)

    if use_compact and ingredients_col in df.columns:
        texts = [
            build_labse_stage1_text(str(row.get(ingredients_col, "")), str(row.get(packaging_col, "")))
            for _, row in df.iterrows()
        ]
    else:
        texts = df["stage1_text"].fillna("").tolist()

    sent = encoder.encode(texts, batch_size=64, show_progress_bar=True, normalize_embeddings=True)
    sent = np.asarray(sent, dtype=np.float32)
    np.save(sent_cache, sent)

    if not use_max_pool:
        return sent

    token_lists = [
        parse_ingredients(str(row.get(ingredients_col, ""))) or []
        for _, row in df.iterrows()
    ]
    emb_map = _encode_unique_tokens(encoder, token_lists)
    max_emb = max_pool_token_embeddings(token_lists, emb_map, dim=sent.shape[1])
    np.save(max_cache, max_emb)
    np.save(meta_cache, np.array([use_compact, use_max_pool]))

    return np.concatenate([sent, max_emb], axis=1).astype(np.float32)
