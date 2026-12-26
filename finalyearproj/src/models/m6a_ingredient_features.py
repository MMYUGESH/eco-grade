"""M6a Ingredient Parser, Multilingual Indicators, Numerical Features, and Pooling."""

from __future__ import annotations

import re
import unicodedata
from typing import Any

import numpy as np

EMBEDDING_DIM = 768

NUMERICAL_FEATURE_NAMES: list[str] = [
    "total_ingredient_count",
    "unique_ingredient_count",
    "unique_to_total_ratio",
    "avg_ingredient_token_count",
    "max_ingredient_token_count",
    "avg_ingredient_char_len",
    "max_ingredient_char_len",
    "total_list_char_len",
    "total_list_token_count",
]

# Word-boundary-aware multilingual presence indicators (FR / EN / DE / ES).
# Independent of Eco-Grade labels; preserves accented and unaccented variants.
MULTILINGUAL_INDICATORS: dict[str, dict[str, Any]] = {
    "palm_oil": {
        "languages": ["fr", "en", "de", "es"],
        "terms": ["huile de palme", "graisse de palme", "palm oil", "palm fat", "palmkernöl", "palmöl", "palmfett", "aceite de palma", "grasa de palma"],
    },
    "beef": {
        "languages": ["fr", "en", "de", "es"],
        "terms": ["bœuf", "boeuf", "beef", "rindfleisch", "rind", "carne de vacuno", "vacuno", "ternera"],
    },
    "butter": {
        "languages": ["fr", "en", "de", "es"],
        "terms": ["beurre", "butter", "mantequilla"],
    },
    "milk": {
        "languages": ["fr", "en", "de", "es"],
        "terms": ["lait", "milk", "milch", "leche"],
    },
    "sugar": {
        "languages": ["fr", "en", "de", "es"],
        "terms": ["sucre", "sucres", "sugar", "sugars", "zucker", "azúcar", "azucar"],
    },
    "cocoa": {
        "languages": ["fr", "en", "de", "es"],
        "terms": ["cacao", "cocoa", "kakao"],
    },
    "soy": {
        "languages": ["fr", "en", "de", "es"],
        "terms": ["soja", "soy", "soya"],
    },
    "sunflower_oil": {
        "languages": ["fr", "en", "de", "es"],
        "terms": ["huile de tournesol", "sunflower oil", "sonnenblumenöl", "sonnenblumenol", "aceite de girasol"],
    },
    "olive_oil": {
        "languages": ["fr", "en", "de", "es"],
        "terms": ["huile d'olive", "huile d’olive", "olive oil", "olivenöl", "olivenol", "aceite de oliva"],
    },
    "corn": {
        "languages": ["fr", "en", "de", "es"],
        "terms": ["maïs", "mais", "corn", "maize", "maíz", "maiz"],
    },
    "wheat": {
        "languages": ["fr", "en", "de", "es"],
        "terms": ["blé", "ble", "froment", "wheat", "weizen", "trigo"],
    },
    "rice": {
        "languages": ["fr", "en", "de", "es"],
        "terms": ["riz", "rice", "reis", "arroz"],
    },
    "oats": {
        "languages": ["fr", "en", "de", "es"],
        "terms": ["avoine", "oats", "oat", "hafer", "avena"],
    },
    "honey": {
        "languages": ["fr", "en", "de", "es"],
        "terms": ["miel", "honey", "honig"],
    },
    "sweeteners": {
        "languages": ["fr", "en", "de", "es"],
        "terms": ["édulcorant", "edulcorant", "édulcorants", "sweetener", "sweeteners", "süßungsmittel", "suessungsmittel", "edulcorante", "edulcorantes"],
    },
    "preservatives": {
        "languages": ["fr", "en", "de", "es"],
        "terms": ["conservateur", "conservateurs", "preservative", "preservatives", "konservierungsstoff", "konservierungsstoffe", "conservante", "conservantes"],
    },
    "emulsifiers": {
        "languages": ["fr", "en", "de", "es"],
        "terms": ["émulsifiant", "emulsifiant", "émulsifiants", "emulsifier", "emulsifiers", "emulgator", "emulgatoren", "emulsionante", "emulgente"],
    },
    "colour_additives": {
        "languages": ["fr", "en", "de", "es"],
        "terms": ["colorant", "colorants", "colouring", "coloring", "farbstoff", "farbstoffe", "colorante", "colorantes"],
    },
    "nuts": {
        "languages": ["fr", "en", "de", "es"],
        "terms": ["noix", "noisette", "noisettes", "amande", "amandes", "pistache", "nuts", "almond", "almonds", "hazelnut", "hazelnuts", "nüsse", "nuss", "mandeln", "haselnüsse", "frutos secos", "almendras", "avellanas"],
    },
    "legumes": {
        "languages": ["fr", "en", "de", "es"],
        "terms": ["légumineuses", "legumineuses", "lentilles", "pois chiche", "pois chiches", "haricots", "legumes", "lentils", "chickpeas", "hülsenfrüchte", "linsen", "legumbres", "lentejas", "garbanzos"],
    },
    "fish": {
        "languages": ["fr", "en", "de", "es"],
        "terms": ["poisson", "poissons", "thon", "saumon", "cabillaud", "fish", "tuna", "salmon", "fisch", "thunfisch", "lachs", "pescado", "atún", "salmón"],
    },
    "seafood": {
        "languages": ["fr", "en", "de", "es"],
        "terms": ["fruits de mer", "crevette", "crevettes", "moule", "moules", "crustacés", "seafood", "shrimp", "prawns", "shellfish", "meeresfrüchte", "garnelen", "mariscos", "gambas"],
    },
    "meat": {
        "languages": ["fr", "en", "de", "es"],
        "terms": ["viande", "viandes", "porc", "poulet", "dinde", "meat", "pork", "chicken", "turkey", "fleisch", "schweinefleisch", "hähnchen", "carne", "cerdo", "pollo"],
    },
    "fruit": {
        "languages": ["fr", "en", "de", "es"],
        "terms": ["fruit", "fruits", "pomme", "fraise", "citron", "orange", "banane", "obst", "frucht", "fruta", "frutas"],
    },
    "vegetables": {
        "languages": ["fr", "en", "de", "es"],
        "terms": ["légume", "légumes", "legume", "legumes", "tomate", "carotte", "oignon", "pomme de terre", "vegetable", "vegetables", "gemüse", "verdura", "verduras"],
    },
}

INDICATOR_NAMES: list[str] = list(MULTILINGUAL_INDICATORS.keys())

# Descriptive-only organic/agricultural-production cues (NOT used as M6a model features).
ORGANIC_CUE_TERMS: list[str] = [
    "bio",
    "biologique",
    "issu de l'agriculture biologique",
    "issu de l’agriculture biologique",
    "agriculture biologique",
    "organic",
    "biologisch",
    "ökologisch",
    "okologisch",
    "ecológico",
    "ecologico",
    "aus kontrolliert biologischem anbau",
]


def _compile_word_boundary_pattern(terms: list[str]) -> re.Pattern[str]:
    escaped = [re.escape(t.lower()) for t in terms]
    joined = "|".join(sorted(escaped, key=len, reverse=True))
    return re.compile(rf"(?<!\w)(?:{joined})(?!\w)", flags=re.UNICODE)


_INDICATOR_PATTERNS: dict[str, re.Pattern[str]] = {
    name: _compile_word_boundary_pattern(spec["terms"])
    for name, spec in MULTILINGUAL_INDICATORS.items()
}
_ORGANIC_PATTERN: re.Pattern[str] = _compile_word_boundary_pattern(ORGANIC_CUE_TERMS)


def parse_ingredients(text: str) -> tuple[list[str], bool]:
    """Deterministically parse an ingredient list into top-level ingredient strings.

    Rules:
    - Preserves Unicode (NFC) and accents.
    - Tracks parentheses/bracket depth so nested commas inside `(...)` or `[...]`
      do not split a compound ingredient.
    - Splits at depth 0 on `;`, `,` (unless between digits like `91,9%`), ` - `, `•`, `·`.
    - Normalizes internal whitespace and strips trailing periods.
    - Returns `(items, is_valid_parse)`.
    """
    if not isinstance(text, str):
        return [], False
    s = unicodedata.normalize("NFC", text).strip()
    if not s:
        return [], False

    items: list[str] = []
    buf: list[str] = []
    depth = 0
    n = len(s)
    i = 0

    while i < n:
        ch = s[i]
        if ch in "([":
            depth += 1
            buf.append(ch)
            i += 1
        elif ch in ")]":
            depth = max(0, depth - 1)
            buf.append(ch)
            i += 1
        elif depth == 0:
            if ch in ";•·":
                part = " ".join("".join(buf).strip().rstrip(".").split())
                if part:
                    items.append(part)
                buf = []
                i += 1
            elif ch == ",":
                prev_digit = i > 0 and s[i - 1].isdigit()
                next_digit = i + 1 < n and s[i + 1].isdigit()
                if prev_digit and next_digit:
                    buf.append(ch)
                else:
                    part = " ".join("".join(buf).strip().rstrip(".").split())
                    if part:
                        items.append(part)
                    buf = []
                i += 1
            elif s[i : i + 3] == " - ":
                part = " ".join("".join(buf).strip().rstrip(".").split())
                if part:
                    items.append(part)
                buf = []
                i += 3
            else:
                buf.append(ch)
                i += 1
        else:
            buf.append(ch)
            i += 1

    tail = " ".join("".join(buf).strip().rstrip(".").split())
    if tail:
        items.append(tail)

    if not items:
        return [], False
    return items, True


def compute_numerical_features(text: str, parsed_items: list[str]) -> np.ndarray:
    """Compute the 9 ingredient-derived numerical features for one row."""
    s = unicodedata.normalize("NFC", text or "").strip()
    total_cnt = len(parsed_items)
    if total_cnt == 0:
        return np.array(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, float(len(s)), float(len(s.split()))],
            dtype=np.float32,
        )
    uniq_cnt = len({item.lower() for item in parsed_items})
    tok_counts = [len(item.split()) for item in parsed_items]
    char_lens = [len(item) for item in parsed_items]
    return np.array(
        [
            float(total_cnt),
            float(uniq_cnt),
            float(uniq_cnt) / float(total_cnt),
            float(np.mean(tok_counts)),
            float(np.max(tok_counts)),
            float(np.mean(char_lens)),
            float(np.max(char_lens)),
            float(len(s)),
            float(len(s.split())),
        ],
        dtype=np.float32,
    )


def compute_multilingual_indicators(text: str) -> np.ndarray:
    """Return binary (0/1) array of length 25 for multilingual ingredient presence."""
    s = unicodedata.normalize("NFC", text or "").lower()
    return np.array(
        [1.0 if _INDICATOR_PATTERNS[name].search(s) else 0.0 for name in INDICATOR_NAMES],
        dtype=np.float32,
    )


def has_organic_cue(text: str) -> bool:
    """Descriptive-only check for organic/agricultural-production cues in ingredient text."""
    s = unicodedata.normalize("NFC", text or "").lower()
    return bool(_ORGANIC_PATTERN.search(s))


def pool_max(embs: np.ndarray) -> np.ndarray:
    if len(embs) == 0:
        return np.zeros(EMBEDDING_DIM, dtype=np.float32)
    return np.max(embs, axis=0).astype(np.float32)


def pool_mean(embs: np.ndarray) -> np.ndarray:
    if len(embs) == 0:
        return np.zeros(EMBEDDING_DIM, dtype=np.float32)
    return np.mean(embs, axis=0).astype(np.float32)


def pool_max_mean(embs: np.ndarray) -> np.ndarray:
    return np.concatenate([pool_max(embs), pool_mean(embs)], axis=0).astype(np.float32)


def pool_position_weighted(embs: np.ndarray) -> np.ndarray:
    if len(embs) == 0:
        return np.zeros(EMBEDDING_DIM, dtype=np.float32)
    n = len(embs)
    weights = 1.0 / np.arange(1, n + 1, dtype=np.float64)
    weights = weights / weights.sum()
    return (weights[:, None] * embs.astype(np.float64)).sum(axis=0).astype(np.float32)
