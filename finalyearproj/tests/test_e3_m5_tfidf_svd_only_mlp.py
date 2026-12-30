"""Unit & integrity tests for E3 M5 — TF-IDF/SVD-Only MLP (all 14 required checks)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.evaluation.metrics import CLASSES, labels_to_ordinal
from src.models.train_e3_m5_tfidf_svd_only_mlp import (
    ALLOWED_INPUT_COLUMNS,
    E3M5MLP,
    INPUT_DIM,
    NAME_UNSEEN_PARQUET_PATH,
    OUT_DIR,
    READ_COLUMNS_SAFE,
    SPLITS_DIR,
    SVD_COMPONENTS,
    average_seed_probabilities,
    build_block_c_and_scale,
    build_canonical_unseen_mask,
    evaluate_missing_modality_subgroups,
    extract_allowed_texts,
    holm_bonferroni,
    predict_probs,
    seed_everything,
    verify_splits_and_load,
)


def test_1_seven_class_label_mapping() -> None:
    assert CLASSES == ["a-plus", "a", "b", "c", "d", "e", "f"]
    y = labels_to_ordinal(["a-plus", "a", "b", "c", "d", "e", "f"])
    assert y.tolist() == [0, 1, 2, 3, 4, 5, 6]


def test_2_256_dim_model_input_and_9_10_probability_outputs() -> None:
    assert INPUT_DIM == 256
    assert SVD_COMPONENTS == 256
    model = E3M5MLP(in_dim=256, dropout=0.4, num_classes=7)
    X = np.random.default_rng(0).normal(size=(12, 256)).astype(np.float32)
    probs = predict_probs(model, X, device="cpu")
    assert probs.shape == (12, 7)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-6)
    assert np.all(probs >= 0.0) and np.all(probs <= 1.0)


def test_3_4_5_6_four_block_order_svd_components_train_only_fit_and_scaling() -> None:
    tr_names = [f"pomme bio jus {i % 6}" for i in range(40)]
    tr_ings = [f"eau sucre farine sel lait {i % 8}" for i in range(40)]
    va_names_1 = ["jus orange", "lait entier"] * 5
    va_ings_1 = ["eau sucre", "lait sel"] * 5
    va_names_2 = ["zzz_completely_unseen_name_xyz"] * 10
    va_ings_2 = ["qqq_completely_unseen_ing_abc"] * 10

    x1, rep1 = build_block_c_and_scale(
        {"train": tr_names, "validation": va_names_1, "test": va_names_1},
        {"train": tr_ings, "validation": va_ings_1, "test": va_ings_1},
        n_components=8,
        random_state=42,
        apply_scaler=True,
    )
    x2, rep2 = build_block_c_and_scale(
        {"train": tr_names, "validation": va_names_2, "test": va_names_2},
        {"train": tr_ings, "validation": va_ings_2, "test": va_ings_2},
        n_components=8,
        random_state=42,
        apply_scaler=True,
    )
    assert rep1["concat_order"] == "[name_word | name_char | ingredient_word | ingredient_char]"
    assert list(rep1["block_dimensions"].keys()) == ["name_word", "name_char", "ingredient_word", "ingredient_char"]
    assert x1["train"].shape == (40, 8)
    assert x1["validation"].shape == (10, 8)
    assert x1["test"].shape == (10, 8)
    # Train-only vectorizer, SVD, and StandardScaler: train output must not depend on val/test
    assert np.allclose(x1["train"], x2["train"], atol=1e-6)
    assert abs(float(x1["train"].mean())) < 1e-4
    assert abs(float(x1["train"].std()) - 1.0) < 1e-3


def test_7_and_8_no_split_overlap_and_canonical_seen_unseen() -> None:
    if not (SPLITS_DIR / "test.parquet").exists() or not NAME_UNSEEN_PARQUET_PATH.exists():
        pytest.skip("Approved splits not present")
    dfs, rep = verify_splits_and_load()
    assert rep["disjointness_checks"] == {"train_val_overlap": 0, "train_test_overlap": 0, "val_test_overlap": 0}
    unseen_mask, meta = build_canonical_unseen_mask(dfs["test"])
    assert meta["unseen_count"] == 4650
    assert meta["seen_plus_empty_count"] == 2176
    assert int(unseen_mask.sum()) + int((~unseen_mask).sum()) == 6826


def test_11_reproducible_seed_handling() -> None:
    X = np.random.default_rng(99).normal(size=(8, 256)).astype(np.float32)
    seed_everything(7)
    m1 = E3M5MLP(in_dim=256)
    p1 = predict_probs(m1, X, device="cpu")

    seed_everything(7)
    m2 = E3M5MLP(in_dim=256)
    p2 = predict_probs(m2, X, device="cpu")
    assert np.allclose(p1, p2, atol=1e-7)


def test_12_no_prohibited_features_enter_model() -> None:
    assert ALLOWED_INPUT_COLUMNS == ["product_name_normalized", "ingredients_normalized"]
    bad_df = pd.DataFrame({
        "row_id": [1],
        "product_name_normalized": ["jus"],
        "ingredients_normalized": ["eau"],
        "environmental_score_grade": ["a"],
        "nutriscore_grade": ["a"],
    })
    with pytest.raises(AssertionError):
        extract_allowed_texts({"train": bad_df, "validation": bad_df, "test": bad_df})


def test_13_missing_modality_subgroup_definitions() -> None:
    names = ["", "apple juice", ""]
    ings = ["water", "apple", "sugar"]
    y = np.array([0, 1, 2])
    preds = np.array([0, 1, 1])
    probs = np.eye(7)[preds]
    res = evaluate_missing_modality_subgroups(names, ings, y, preds, probs)
    assert res["empty_product_name"]["n_samples"] == 2
    assert res["empty_product_name"]["descriptive_only"] is True
    assert res["empty_ingredients"]["n_samples"] == 0
    assert res["empty_ingredients"]["descriptive_only"] is True


def test_14_test_evaluation_freeze_and_holm() -> None:
    # Ensemble averages probabilities (not hard votes)
    p1 = np.array([[0.60, 0.40, 0, 0, 0, 0, 0]], dtype=np.float64)
    p2 = np.array([[0.55, 0.45, 0, 0, 0, 0, 0]], dtype=np.float64)
    p3 = np.array([[0.10, 0.90, 0, 0, 0, 0, 0]], dtype=np.float64)
    avg = average_seed_probabilities([p1, p2, p3])
    assert int(np.argmax(avg[0])) == 1
    assert np.allclose(holm_bonferroni([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06], atol=1e-9)

    # If training has run, verify frozen_model_selection.json asserts pre-test freeze
    freeze_path = OUT_DIR / "frozen_model_selection.json"
    if freeze_path.exists():
        f = json.loads(freeze_path.read_text())
        assert f["selection_frozen_before_test_evaluation"] is True
