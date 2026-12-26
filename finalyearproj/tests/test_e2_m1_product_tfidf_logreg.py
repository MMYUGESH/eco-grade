"""Integrity, preprocessing, feature, and artifact tests for E2 Model 1."""

from __future__ import annotations

import json
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.metrics import CLASSES, compute_all_metrics, labels_to_ordinal
from src.models.train_e2_m1_product_tfidf_logreg import (
    ALLOWED_INPUT_COLUMN,
    OUT_DIR,
    READ_COLUMNS,
    SPLITS_DIR,
    build_tfidf_features,
    has_organic_cue,
    normalize_product_name,
    prepare_product_name_texts,
)


def test_allow_list_excludes_prohibited_fields():
    assert ALLOWED_INPUT_COLUMN == "product_name_normalized"
    assert set(READ_COLUMNS) == {"row_id", "product_name_normalized", "environmental_score_grade"}
    assert "product_name_raw" not in READ_COLUMNS
    assert "brands" not in READ_COLUMNS
    assert "ingredients_normalized" not in READ_COLUMNS


def test_unicode_nfc_and_accent_preservation():
    raw_nfd = "Yaourt e\u0301cre\u0301me\u0301   a\u0300   l'huile d'olive"
    norm = normalize_product_name(raw_nfd)
    assert norm == unicodedata.normalize("NFC", norm)
    assert "é" in norm
    assert "à" in norm
    assert "  " not in norm


def test_missing_name_handling_and_all_zero_tfidf():
    tr = ["yaourt nature", "yaourt bio", "chocolat noir", "huile d'olive", ""]
    va = ["yaourt bio", "", "non_existing_token_xyz"]
    te = ["", None]
    te_clean = [normalize_product_name(x) for x in te]
    assert te_clean == ["", ""]

    word_vec, char_vec, X_tr, X_va, X_te, _ = build_tfidf_features(tr, va, te_clean)
    assert X_te[0].nnz == 0
    assert X_te[1].nnz == 0
    # Unseen validation token must NOT enter train vocabulary
    assert "non_existing_token_xyz" not in word_vec.vocabulary_
    assert X_tr.shape[1] == len(word_vec.vocabulary_) + len(char_vec.vocabulary_)


def test_prepare_product_name_texts_keeps_empty_rows():
    df = pd.DataFrame({
        "row_id": [1, 2, 3],
        "product_name_normalized": ["Crème fraîche", None, "   "],
        "environmental_score_grade": ["c", "d", "a"],
    })
    texts, stats = prepare_product_name_texts(df)
    assert texts == ["Crème fraîche", "", ""]
    assert stats["n_rows"] == 3
    assert stats["missing_na_count"] == 1
    assert stats["empty_non_na_count"] == 1
    assert stats["total_empty_count"] == 2


def test_organic_cue_word_boundaries():
    assert has_organic_cue("Yaourt nature bio") is True
    assert has_organic_cue("Chocolat issu de l'agriculture biologique") is True
    assert has_organic_cue("Bière blonde") is False
    assert has_organic_cue("Complément biotine") is False
    assert has_organic_cue("Boisson probiotique") is False


def test_e2_m1_artifacts_and_partition_integrity():
    summary_path = OUT_DIR / "e2_m1_summary.json"
    if not summary_path.exists():
        return  # Skip artifact assertions if run before training
    summary = json.loads(summary_path.read_text())

    # 1. Probability and alignment checks on saved test predictions
    pred_df = pd.read_parquet(OUT_DIR / "predictions" / "e2_m1_test_predictions.parquet")
    te_df = pd.read_parquet(SPLITS_DIR / "test.parquet", columns=["row_id", "environmental_score_grade"])
    assert len(pred_df) == 6826
    assert pred_df["row_id"].nunique() == 6826
    assert np.array_equal(pred_df["row_id"].values, te_df["row_id"].values)

    prob_cols = ["prob_a_plus", "prob_a", "prob_b", "prob_c", "prob_d", "prob_e", "prob_f"]
    probs = pred_df[prob_cols].values
    assert probs.shape == (6826, 7)
    assert np.all(np.isfinite(probs))
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)

    # 2. Subsets sum cleanly to full test size (unseen + seen + empty == 6826)
    n_unseen = summary["test_name_unseen_metrics"]["n_samples"]
    n_seen = summary["test_name_seen_metrics"]["n_samples"]
    n_empty = summary["empty_name_metrics"]["n_rows"]
    assert n_unseen == 4650
    assert n_empty == 22
    assert n_unseen + n_seen + n_empty == 6826

    # 3. Metric recomputation consistency
    y_true = labels_to_ordinal(pred_df["true_grade"].values)
    y_pred = labels_to_ordinal(pred_df["predicted_grade"].values)
    recomputed = compute_all_metrics(y_true, y_pred, probs)
    assert abs(recomputed["exact_accuracy"] - summary["full_test_metrics"]["exact_accuracy"]) < 1e-12
    assert abs(recomputed["qwk"] - summary["full_test_metrics"]["qwk"]) < 1e-12
    assert len(CLASSES) == 7
