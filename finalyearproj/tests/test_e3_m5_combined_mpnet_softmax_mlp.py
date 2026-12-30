"""Focused unit & integrity tests for E3 M5 — Combined Multilingual MPNet + Softmax MLP."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.models.train_e3_m5_combined_mpnet_softmax_mlp import (
    CACHE_DIR,
    EMBEDDING_DIM,
    MAX_SEQ_LENGTH,
    NAME_UNSEEN_PARQUET_PATH,
    OUT_DIR,
    SPLITS_DIR,
    MPNetSoftmaxMLP,
    average_seed_probabilities,
    build_canonical_unseen_mask,
    build_combined_text,
    evaluate_missing_modality,
    holm_bonferroni,
    m5_predict_probs,
    verify_splits_and_load,
)


def test_combined_text_unicode_and_empty_handling() -> None:
    t = build_combined_text("  Crème   fraîche ", "Lait,   ferments lactiques")
    assert t == "product name: Crème fraîche ingredients: Lait, ferments lactiques"
    assert build_combined_text("", "Eau, sucre") == "ingredients: Eau, sucre"
    assert build_combined_text(None, "Eau, sucre") == "ingredients: Eau, sucre"


def test_mpnet_mlp_dimensions_and_probabilities() -> None:
    assert EMBEDDING_DIM == 768
    assert MAX_SEQ_LENGTH == 128
    model = MPNetSoftmaxMLP(in_dim=768, hidden=(512, 256), dropout=0.4, num_classes=7)
    X = np.random.default_rng(1).normal(size=(10, 768)).astype(np.float32)
    probs = m5_predict_probs(model, X, device="cpu")
    assert probs.shape == (10, 7)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-6)
    assert np.all(probs >= 0.0) and np.all(probs <= 1.0)


def test_ensemble_probability_averaging_and_holm() -> None:
    p1 = np.array([[0.6, 0.4, 0, 0, 0, 0, 0]])
    p2 = np.array([[0.55, 0.45, 0, 0, 0, 0, 0]])
    p3 = np.array([[0.1, 0.9, 0, 0, 0, 0, 0]])
    avg = average_seed_probabilities([p1, p2, p3])
    assert int(np.argmax(avg[0])) == 1
    assert np.allclose(holm_bonferroni([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06], atol=1e-9)


def test_missing_modality_small_subgroup_flag() -> None:
    rows = evaluate_missing_modality(
        ["", "apple", ""], ["water", "apple", "salt"],
        np.array([0, 1, 2]), np.array([0, 1, 1]), np.eye(7)[np.array([0, 1, 1])],
    )
    by_key = {r["subgroup"]: r for r in rows}
    assert by_key["empty_product_name"]["n_samples"] == 2
    assert by_key["empty_product_name"]["descriptive_only"] is True
    assert by_key["empty_ingredients"]["n_samples"] == 0
    assert by_key["empty_ingredients"]["descriptive_only"] is True


def test_splits_canonical_unseen_and_cache_integrity() -> None:
    if not (SPLITS_DIR / "test.parquet").exists() or not NAME_UNSEEN_PARQUET_PATH.exists():
        pytest.skip("Splits not present")
    dfs, rep = verify_splits_and_load()
    assert rep["disjointness_checks"] == {"train_val_overlap": 0, "train_test_overlap": 0, "val_test_overlap": 0}
    unseen_mask, meta = build_canonical_unseen_mask(dfs["test"])
    assert meta["unseen_count"] == 4650
    assert meta["seen_plus_empty_count"] == 2176
    assert int(unseen_mask.sum()) + int((~unseen_mask).sum()) == 6826

    if (CACHE_DIR / "truncation_audit.json").exists():
        ta = json.loads((CACHE_DIR / "truncation_audit.json").read_text())
        assert ta["max_seq_length"] == 128
        assert ta["overall"]["total_examples"] == 45502

    if (OUT_DIR / "frozen_model_selection.json").exists():
        fr = json.loads((OUT_DIR / "frozen_model_selection.json").read_text())
        assert fr["selection_frozen_before_test_evaluation"] is True
