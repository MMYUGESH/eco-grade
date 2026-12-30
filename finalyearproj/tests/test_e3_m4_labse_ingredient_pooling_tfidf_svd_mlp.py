"""Focused unit tests for E3 M4 — Combined LaBSE + Ingredient Pooling + TF-IDF/SVD MLP."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.models.m6a_ingredient_features import parse_ingredients, pool_position_weighted
from src.models.train_e3_m4_labse_ingredient_pooling_tfidf_svd_mlp import (
    E3M4MLP,
    FINAL_DIM,
    NAME_UNSEEN_PARQUET_PATH,
    SPLITS_DIR,
    assemble_final_features,
    average_seed_probabilities,
    build_block_c_tfidf_svd,
    build_canonical_unseen_mask,
    build_joined_text,
    holm_bonferroni,
    predict_probs,
)


def test_joined_text_construction_and_empty_name_handling() -> None:
    s1 = build_joined_text("  Crème   fraîche ", "Lait,   ferments lactiques")
    assert s1 == "product name: Crème fraîche ingredients: Lait, ferments lactiques"

    # Empty / None / NaN product names omit the misleading prefix
    assert build_joined_text("", "Eau, sucre") == "ingredients: Eau, sucre"
    assert build_joined_text(None, "Eau, sucre") == "ingredients: Eau, sucre"
    assert build_joined_text(float("nan"), "Eau, sucre") == "ingredients: Eau, sucre"


def test_ingredient_position_weighted_pooling_order_and_empty() -> None:
    e1 = np.zeros(768, dtype=np.float32)
    e2 = np.zeros(768, dtype=np.float32)
    e1[0] = 1.0
    e2[1] = 1.0

    # Order [e1, e2]: w1=1.0, w2=0.5 -> normalized (2/3, 1/3)
    pooled_12 = pool_position_weighted(np.vstack([e1, e2]))
    assert pooled_12.shape == (768,)
    assert np.isclose(pooled_12[0], 2.0 / 3.0, atol=1e-6)
    assert np.isclose(pooled_12[1], 1.0 / 3.0, atol=1e-6)

    # Reversing order MUST change the pooled vector (preserving order, not sorting)
    pooled_21 = pool_position_weighted(np.vstack([e2, e1]))
    assert np.isclose(pooled_21[0], 1.0 / 3.0, atol=1e-6)
    assert np.isclose(pooled_21[1], 2.0 / 3.0, atol=1e-6)
    assert not np.allclose(pooled_12, pooled_21)

    # Empty ingredient handling returns finite 768-d zero vector
    empty_pool = pool_position_weighted(np.zeros((0, 768), dtype=np.float32))
    assert empty_pool.shape == (768,)
    assert np.all(empty_pool == 0.0)
    assert np.isfinite(empty_pool).all()

    # Parser preserves original ingredient order
    items, ok = parse_ingredients("Tomates (80%), huile d'olive, sel")
    assert ok is True
    assert items == ["Tomates (80%)", "huile d'olive", "sel"]


def test_feature_concatenation_order_dimensions_and_train_only_scaling() -> None:
    rng = np.random.default_rng(123)
    n_tr, n_va, n_te = 20, 8, 8

    # Unit-norm-like LaBSE blocks
    def _unit(n: int, d: int) -> np.ndarray:
        x = rng.normal(size=(n, d)).astype(np.float32)
        return x / np.linalg.norm(x, axis=1, keepdims=True)

    block_a = {"train": _unit(n_tr, 768), "validation": _unit(n_va, 768), "test": _unit(n_te, 768)}
    block_b = {"train": _unit(n_tr, 768), "validation": _unit(n_va, 768), "test": _unit(n_te, 768)}

    # Case 1: Block C already aligned in scale -> no standardization
    block_c_aligned = {
        "train": _unit(n_tr, 256) * 0.8,
        "validation": _unit(n_va, 256) * 0.8,
        "test": _unit(n_te, 256) * 0.8,
    }
    X_aligned, audit1 = assemble_final_features(block_a, block_b, block_c_aligned)
    assert audit1["svd_standardized"] is False
    assert X_aligned["train"].shape == (n_tr, FINAL_DIM)
    assert X_aligned["validation"].shape == (n_va, FINAL_DIM)
    assert X_aligned["test"].shape == (n_te, FINAL_DIM)
    # Exact concatenation order [A | B | C]
    assert np.allclose(X_aligned["test"][:, :768], block_a["test"])
    assert np.allclose(X_aligned["test"][:, 768:1536], block_b["test"])
    assert np.allclose(X_aligned["test"][:, 1536:], block_c_aligned["test"])

    # Case 2: Block C wildly out-of-scale -> train-only StandardScaler applied
    block_c_huge = {
        "train": rng.normal(loc=50.0, scale=20.0, size=(n_tr, 256)).astype(np.float32),
        "validation": rng.normal(loc=-100.0, scale=1.0, size=(n_va, 256)).astype(np.float32),
        "test": rng.normal(loc=500.0, scale=5.0, size=(n_te, 256)).astype(np.float32),
    }
    X_scaled, audit2 = assemble_final_features(block_a, block_b, block_c_huge)
    assert audit2["svd_standardized"] is True
    # Train Block C mean ~ 0, while Test Block C (loc=500 vs train loc=50) has mean >> 0 (proving train-only fit!)
    assert abs(float(X_scaled["train"][:, 1536:].mean())) < 1e-4
    assert float(X_scaled["test"][:, 1536:].mean()) > 10.0


def test_train_only_svd_fitting() -> None:
    tr_names = [f"pomme bio {i % 5}" for i in range(40)]
    tr_ings = [f"eau sucre farine sel {i % 7}" for i in range(40)]
    va_names_1 = ["jus orange", "lait entier"] * 5
    va_ings_1 = ["eau sucre", "lait sel"] * 5
    va_names_2 = ["zzz_completely_unseen_token_xyz"] * 10
    va_ings_2 = ["qqq_unseen_ingredient_token_abc"] * 10

    c1, _ = build_block_c_tfidf_svd(
        {"train": tr_names, "validation": va_names_1, "test": va_names_1},
        {"train": tr_ings, "validation": va_ings_1, "test": va_ings_1},
        n_components=4,
        random_state=42,
    )
    c2, _ = build_block_c_tfidf_svd(
        {"train": tr_names, "validation": va_names_2, "test": va_names_2},
        {"train": tr_ings, "validation": va_ings_2, "test": va_ings_2},
        n_components=4,
        random_state=42,
    )
    # Train SVD projections must be bit-for-bit identical regardless of val/test content
    assert np.allclose(c1["train"], c2["train"], atol=1e-6)


def test_mlp_prediction_probabilities_and_ensemble_averaging() -> None:
    model = E3M4MLP(in_dim=FINAL_DIM, dropout=0.4, num_classes=7)
    X = np.random.default_rng(7).normal(size=(16, FINAL_DIM)).astype(np.float32)
    probs = predict_probs(model, X, device="cpu")
    assert probs.shape == (16, 7)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-6)
    assert np.all(probs >= 0.0) and np.all(probs <= 1.0)

    # Ensemble averaging averages probabilities, NOT hard votes
    p1 = np.array([[0.60, 0.40, 0, 0, 0, 0, 0]], dtype=np.float64)
    p2 = np.array([[0.55, 0.45, 0, 0, 0, 0, 0]], dtype=np.float64)
    p3 = np.array([[0.10, 0.90, 0, 0, 0, 0, 0]], dtype=np.float64)
    # Hard vote would pick class 0 (2 vs 1); probability average picks class 1 (0.583 vs 0.417)
    avg = average_seed_probabilities([p1, p2, p3])
    assert int(np.argmax(avg[0])) == 1
    assert np.isclose(avg[0, 1], (0.40 + 0.45 + 0.90) / 3.0, atol=1e-6)


def test_canonical_seen_unseen_partition_consistency() -> None:
    if not (SPLITS_DIR / "test.parquet").exists() or not NAME_UNSEEN_PARQUET_PATH.exists():
        pytest.skip("Approved split files not present")
    df_test = pd.read_parquet(SPLITS_DIR / "test.parquet", columns=["row_id"])
    unseen_mask, meta = build_canonical_unseen_mask(df_test)
    assert len(unseen_mask) == 6826
    assert meta["unseen_count"] == 4650
    assert meta["seen_plus_empty_count"] == 2176
    assert int(unseen_mask.sum()) + int((~unseen_mask).sum()) == 6826


def test_holm_bonferroni_adjustment() -> None:
    adj = holm_bonferroni([0.01, 0.04, 0.03, 0.20])
    # Step-down monotonic: rank0 0.01*4=0.04, rank1 0.03*3=0.09, rank2 max(0.09, 0.04*2)=0.09, rank3 max(0.09, 0.20*1)=0.20
    assert np.allclose(adj, [0.04, 0.09, 0.09, 0.20], atol=1e-9)
