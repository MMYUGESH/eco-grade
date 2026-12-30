"""Focused unit tests for E3 M3 (Combined LaBSE Dual CORAL/Softmax MLP)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import torch

from finalyearproj.src.evaluation.metrics import CLASSES, labels_to_ordinal
from finalyearproj.src.models.m2_labse_coral_model import (
    LaBSEDualCoralMLP,
    blend_and_scale_probs,
    coral_probs_to_class_probs,
    tune_blend_and_temperature,
)
from finalyearproj.src.models.train_e3_m3_combined_labse_dual_mlp import (
    APPROVAL_PATH,
    CONCAT_DIM,
    E1_M2_TEST_DIR,
    E2_M3_DIR,
    E3_M1_C1_PRED_PATH,
    E3_M2_DIR,
    build_prob_df,
    holm_adjust,
    load_canonical_seen_unseen_masks,
    verify_and_load_cached_labse,
    verify_splits_and_load_all,
)


def test_split_cache_compatibility_concat_order_and_empty_vectors() -> None:
    dfs, split_info = verify_splits_and_load_all()
    approval = json.loads(APPROVAL_PATH.read_text())

    assert split_info["strategy"] == "A_conservative"
    assert len(dfs["train"]) == 31850
    assert len(dfs["validation"]) == 6826
    assert len(dfs["test"]) == 6826
    for sp in ("train", "validation", "test"):
        assert split_info["hashes"][sp] == approval["split_verification"][sp]["sha256"]

    X_by_split, audit = verify_and_load_cached_labse(dfs)
    assert audit["reused_without_regeneration"] is True
    assert X_by_split["train"].shape == (31850, CONCAT_DIM)
    assert X_by_split["validation"].shape == (6826, CONCAT_DIM)
    assert X_by_split["test"].shape == (6826, CONCAT_DIM)

    # Confirm exact slice ordering [name (0:768) | ingredient (768:1536)]
    assert audit["splits"]["test"]["name_cache"]["empty_count"] == 22
    assert audit["splits"]["test"]["name_cache"]["empty_vectors_max_abs_diff"] == 0.0
    assert audit["splits"]["test"]["ingredient_cache"]["empty_count"] == 0

    masks = load_canonical_seen_unseen_masks(dfs["test"])
    assert int(masks["key_unseen_4650"].sum()) == 4650
    assert int(masks["key_seen_plus_empty_2176"].sum()) == 2176
    assert not np.any(masks["key_unseen_4650"] & masks["key_seen_plus_empty_2176"])

    te_ids = dfs["test"]["row_id"].to_numpy(dtype=np.int64)
    for path in (
        E1_M2_TEST_DIR / "m2_seed0_blend.parquet",
        E2_M3_DIR / "e2_m3_ensemble_test_predictions.parquet",
        E3_M1_C1_PRED_PATH,
        E3_M2_DIR / "e3_m2_test_predictions.parquet",
    ):
        assert np.array_equal(pd.read_parquet(path)["row_id"].to_numpy(dtype=np.int64), te_ids)


def test_coral_softmax_dimensions_blend_temperature_and_validation_tuning() -> None:
    model = LaBSEDualCoralMLP(in_dim=CONCAT_DIM, hidden=(512, 256), dropout=0.2, num_classes=7)
    x = torch.randn(12, CONCAT_DIM)
    out = model(x)
    assert out["coral_logits"].shape == (12, 6)
    assert out["softmax_logits"].shape == (12, 7)

    q = torch.sigmoid(out["coral_logits"]).detach().numpy()
    p_c = coral_probs_to_class_probs(q)
    p_s = torch.softmax(out["softmax_logits"], dim=-1).detach().numpy()
    assert p_c.shape == (12, 7)
    assert p_s.shape == (12, 7)

    p_b = blend_and_scale_probs(p_c, p_s, 0.3, 1.2)
    assert p_b.shape == (12, 7)
    assert np.allclose(p_b.sum(axis=1), 1.0, atol=1e-5)

    rng = np.random.default_rng(7)
    y_val = np.array([i % 7 for i in range(70)], dtype=int)
    p_soft = rng.dirichlet(np.ones(7), size=70)
    # Bias softmax sharply toward true class so validation selector picks Softmax-heavy weight
    p_soft[np.arange(70), y_val] += 4.0
    p_soft /= p_soft.sum(axis=1, keepdims=True)
    p_coral = rng.dirichlet(np.ones(7), size=70)

    best_w, best_t, rows = tune_blend_and_temperature(y_val, p_coral, p_soft)
    assert len(rows) == 11
    assert 0.0 <= best_w <= 0.2
    assert 0.1 <= best_t <= 10.0

    df = build_prob_df(
        np.arange(12, dtype=np.int64),
        np.array([i % 7 for i in range(12)]),
        p_b,
        variant="blend",
        seed_label=0,
        split_name="validation",
    )
    assert list(df["true_grade"])[:7] == list(CLASSES)
    assert list(labels_to_ordinal(CLASSES)) == [0, 1, 2, 3, 4, 5, 6]
    assert np.allclose(holm_adjust([0.005, 0.02, 0.015, 0.04]), [0.02, 0.045, 0.045, 0.045])


def test_freeze_before_test_evaluation_ordering() -> None:
    from pathlib import Path

    src = Path("finalyearproj/src/models/train_e3_m3_combined_labse_dual_mlp.py").read_text()
    freeze_pos = src.index("frozen_model_selection.json")
    eval_pos = src.index("FROZEN TEST EVALUATION")
    assert freeze_pos < eval_pos
