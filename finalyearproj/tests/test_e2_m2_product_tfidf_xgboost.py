"""Integrity, feature, probability-averaging, and artifact checks for E2 Model 2."""

from __future__ import annotations

import json
import unicodedata

import numpy as np
import pandas as pd
import xgboost as xgb

from src.evaluation.metrics import CLASSES, compute_all_metrics, labels_to_ordinal
from src.models.train_e2_m1_product_tfidf_logreg import SPLITS_DIR, normalize_product_name, prepare_product_name_texts
from src.models.train_e2_m2_product_tfidf_xgboost import (
    ALLOWED_INPUT_COLUMN,
    OUT_DIR,
    align_xgb_probs,
    build_capped_tfidf_features,
    validate_probs,
)


def test_e2_m2_allowlist_and_unicode():
    assert ALLOWED_INPUT_COLUMN == "product_name_normalized"
    raw = "Crème  brûlée à  la vanille"
    norm = normalize_product_name("Cre\u0300me   bru\u0302le\u0301e a\u0300  la vanille")
    assert norm == unicodedata.normalize("NFC", raw.replace("  ", " "))


def test_capped_tfidf_train_only_and_empty_zeros():
    tr = ["yaourt bio", "yaourt bio", "chocolat noir", "chocolat noir", "huile d'olive", "huile d'olive", ""]
    va = ["yaourt bio", "unseen_val_token_xyz"]
    te = [""]
    wv, cv, X_tr, X_va, X_te, _ = build_capped_tfidf_features(tr, va, te)
    assert "unseen_val_token_xyz" not in wv.vocabulary_
    assert X_te[0].nnz == 0
    assert X_tr.shape[1] == len(wv.vocabulary_) + len(cv.vocabulary_)


def test_xgb_seven_class_probability_and_averaging():
    rng = np.random.default_rng(0)
    X_tr = rng.random((42, 10))
    y_tr = np.repeat(np.arange(7), 6)
    clf = xgb.XGBClassifier(objective="multi:softprob", num_class=7, n_estimators=3, max_depth=2, random_state=0)
    clf.fit(X_tr, y_tr)
    p0 = align_xgb_probs(clf, clf.predict_proba(X_tr[:5]))
    p1 = align_xgb_probs(clf, clf.predict_proba(X_tr[:5]))
    avg = np.mean([p0, p1], axis=0)
    validate_probs(avg, 5)


def test_e2_m2_artifacts_and_partition_integrity():
    summary_path = OUT_DIR / "e2_m2_summary.json"
    if not summary_path.exists():
        return
    summary = json.loads(summary_path.read_text())

    pred_df = pd.read_parquet(OUT_DIR / "predictions" / "e2_m2_ensemble_test_predictions.parquet")
    te_df = pd.read_parquet(SPLITS_DIR / "test.parquet", columns=["row_id"])
    assert len(pred_df) == 6826
    assert pred_df["row_id"].nunique() == 6826
    assert np.array_equal(pred_df["row_id"].values, te_df["row_id"].values)

    prob_cols = ["prob_a_plus", "prob_a", "prob_b", "prob_c", "prob_d", "prob_e", "prob_f"]
    # Verify ensemble probability equals arithmetic mean of 5 seed prediction files
    seed_probs = [
        pd.read_parquet(OUT_DIR / "predictions" / f"seed_{s}_test_predictions.parquet")[prob_cols].values
        for s in range(5)
    ]
    ens_probs = pred_df[prob_cols].values
    assert np.allclose(ens_probs, np.mean(seed_probs, axis=0), atol=1e-6)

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
