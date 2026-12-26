"""Unit tests for M6a ingredient parsing, multilingual features, pooling, and probability checks."""

from __future__ import annotations

import numpy as np

from src.models.m6a_ingredient_features import (
    EMBEDDING_DIM,
    INDICATOR_NAMES,
    NUMERICAL_FEATURE_NAMES,
    compute_multilingual_indicators,
    compute_numerical_features,
    has_organic_cue,
    parse_ingredients,
    pool_max,
    pool_max_mean,
    pool_mean,
    pool_position_weighted,
)


def test_parse_ingredients_preserves_nested_and_decimals() -> None:
    text = "Avocat 91,9%, scrambled egg 9% (whole egg, milk, water), farine de blé*, Jambon - bouillon; sel."
    items, ok = parse_ingredients(text)
    assert ok is True
    assert items == [
        "Avocat 91,9%",
        "scrambled egg 9% (whole egg, milk, water)",
        "farine de blé*",
        "Jambon",
        "bouillon",
        "sel",
    ]


def test_parse_ingredients_empty_and_dash_separator() -> None:
    items_empty, ok_empty = parse_ingredients("   ")
    assert ok_empty is False
    assert items_empty == []

    items_dash, ok_dash = parse_ingredients("Jambon de porc (porc UE) - bouillon (eau - os) - sel")
    assert ok_dash is True
    assert items_dash == ["Jambon de porc (porc UE)", "bouillon (eau - os)", "sel"]


def test_unicode_preservation() -> None:
    text = "farine de blé, œufs, crème, arôme, bœuf, beurre, Süßungsmittel, azúcar"
    items, ok = parse_ingredients(text)
    assert ok is True
    joined = " | ".join(items)
    for tok in ["blé", "œufs", "crème", "arôme", "bœuf", "beurre", "Süßungsmittel", "azúcar"]:
        assert tok in joined


def test_multilingual_keyword_matching_and_boundaries() -> None:
    ind_fr = compute_multilingual_indicators("farine de blé, huile de palme, bœuf, sucre")
    idx = {name: i for i, name in enumerate(INDICATOR_NAMES)}
    assert len(ind_fr) == len(INDICATOR_NAMES) == 25
    assert ind_fr[idx["wheat"]] == 1.0
    assert ind_fr[idx["palm_oil"]] == 1.0
    assert ind_fr[idx["beef"]] == 1.0
    assert ind_fr[idx["sugar"]] == 1.0
    assert ind_fr[idx["fish"]] == 0.0

    # Word boundary: "rice" must not match "licorice"; "oat" must not match "goat"
    ind_bound = compute_multilingual_indicators("licorice extract, goat cheese")
    assert ind_bound[idx["rice"]] == 0.0
    assert ind_bound[idx["oats"]] == 0.0

    assert has_organic_cue("farine de blé* (*issu de l'agriculture biologique)") is True
    assert has_organic_cue("farine de blé, sucre, sel") is False


def test_numerical_features_and_empty_fallback() -> None:
    items, _ = parse_ingredients("eau, sucre, eau")
    feats = compute_numerical_features("eau, sucre, eau", items)
    assert len(feats) == len(NUMERICAL_FEATURE_NAMES) == 9
    assert feats[0] == 3.0  # total_ingredient_count
    assert feats[1] == 2.0  # unique_ingredient_count
    assert np.isclose(feats[2], 2.0 / 3.0)

    feats_empty = compute_numerical_features("", [])
    assert np.all(feats_empty == 0.0)


def test_deduplication_and_pooling_math() -> None:
    e1 = np.ones(EMBEDDING_DIM, dtype=np.float32) * 1.0
    e2 = np.ones(EMBEDDING_DIM, dtype=np.float32) * 4.0
    embs = np.stack([e1, e2], axis=0)

    p_max = pool_max(embs)
    p_mean = pool_mean(embs)
    p_mm = pool_max_mean(embs)
    p_pw = pool_position_weighted(embs)

    assert p_max.shape == (EMBEDDING_DIM,) and np.allclose(p_max, 4.0)
    assert p_mean.shape == (EMBEDDING_DIM,) and np.allclose(p_mean, 2.5)
    assert p_mm.shape == (2 * EMBEDDING_DIM,) and np.allclose(p_mm[:EMBEDDING_DIM], 4.0) and np.allclose(p_mm[EMBEDDING_DIM:], 2.5)
    # Weights: w1=1.0, w2=0.5 -> normalized (2/3, 1/3) -> 1.0*(2/3) + 4.0*(1/3) = 2.0
    assert p_pw.shape == (EMBEDDING_DIM,) and np.allclose(p_pw, 2.0)

    # Empty fallback
    empty = np.zeros((0, EMBEDDING_DIM), dtype=np.float32)
    assert np.all(pool_max(empty) == 0.0)
    assert np.all(pool_mean(empty) == 0.0)
    assert np.all(pool_position_weighted(empty) == 0.0)
    assert pool_max_mean(empty).shape == (2 * EMBEDDING_DIM,) and np.all(pool_max_mean(empty) == 0.0)
