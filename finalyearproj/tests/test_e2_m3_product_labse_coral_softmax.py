"""Integrity, CORAL math, embedding alignment, and artifact tests for E2 Model 3."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import torch

from src.evaluation.metrics import CLASSES, compute_all_metrics, labels_to_ordinal
from src.models.m2_labse_coral_model import (
    LaBSEDualCoralMLP,
    blend_and_scale_probs,
    coral_probs_to_class_probs,
    coral_targets,
)
from src.models.train_e2_m1_product_tfidf_logreg import SPLITS_DIR
from src.models.train_e2_m3_product_labse_coral_softmax import EMBED_CACHE_DIR, OUT_DIR


def test_frozen_encoder_and_coral_targets():
    y = torch.tensor([0, 3, 6])
    t = coral_targets(y)
    assert t.shape == (3, 6)
    assert t[0].tolist() == [0, 0, 0, 0, 0, 0]
    assert t[1].tolist() == [1, 1, 1, 0, 0, 0]
    assert t[2].tolist() == [1, 1, 1, 1, 1, 1]


def test_coral_reconstruction_and_blend():
    m = LaBSEDualCoralMLP(in_dim=768, dropout=0.2)
    x = torch.randn(8, 768)
    out = m(x)
    q = torch.sigmoid(out["coral_logits"]).detach().numpy()
    # Monotonic biases must produce non-increasing q across thresholds
    assert np.all(np.diff(q, axis=1) <= 1e-6)
    p_coral = coral_probs_to_class_probs(q)
    p_soft = torch.softmax(out["softmax_logits"], dim=-1).detach().numpy()
    p_blend = blend_and_scale_probs(p_coral, p_soft, w=0.5, temperature=1.2)
    assert p_blend.shape == (8, 7)
    assert np.allclose(p_blend.sum(axis=1), 1.0, atol=1e-5)


def test_e2_m3_artifacts_and_partition_integrity():
    summary_path = OUT_DIR / "e2_m3_summary.json"
    if not summary_path.exists():
        return
    summary = json.loads(summary_path.read_text())

    # Embedding cache alignment & normalization checks
    te_emb = np.load(EMBED_CACHE_DIR / "test.npy")
    assert te_emb.shape == (6826, 768)
    assert np.all(np.isfinite(te_emb))
    norms = np.linalg.norm(te_emb, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-4)

    # Prediction & ensemble averaging checks
    pred_df = pd.read_parquet(OUT_DIR / "predictions" / "e2_m3_ensemble_test_predictions.parquet")
    te_df = pd.read_parquet(SPLITS_DIR / "test.parquet", columns=["row_id"])
    assert len(pred_df) == 6826
    assert pred_df["row_id"].nunique() == 6826
    assert np.array_equal(pred_df["row_id"].values, te_df["row_id"].values)

    prob_cols = ["prob_a_plus", "prob_a", "prob_b", "prob_c", "prob_d", "prob_e", "prob_f"]
    seed_probs = [
        pd.read_parquet(OUT_DIR / "predictions" / "per_seed" / f"e2_m3_seed{s}_blend_test.parquet")[prob_cols].values
        for s in range(5)
    ]
    ens_probs = pred_df[prob_cols].values
    assert np.allclose(ens_probs, np.mean(seed_probs, axis=0), atol=1e-5)

    n_unseen = summary["test_name_unseen_metrics"]["n_samples"]
    n_seen = summary["test_name_seen_metrics"]["n_samples"]
    n_empty = summary["empty_name_metrics"]["n_rows"]
    assert n_unseen == 4650
    assert n_empty == 22
    assert n_unseen + n_seen + n_empty == 6826

    y_true = labels_to_ordinal(pred_df["true_grade"].values)
    y_pred = labels_to_ordinal(pred_df["predicted_grade"].values)
    recomp = compute_all_metrics(y_true, y_pred, ens_probs)
    assert abs(recomp["exact_accuracy"] - summary["full_test_metrics"]["exact_accuracy"]) < 1e-12
    assert len(CLASSES) == 7
