"""Phase 2A — E2 / Model 2: Product-Only TF-IDF + Multiclass XGBoost.

Strictly trains and evaluates ONLY E2 Model 2 using `product_name_normalized`
(Unicode NFC preserved) on the approved Strategy A (`A_conservative`) split,
saving all artifacts under:
`finalyearproj/results/phase2a/e2_m2_product_tfidf_xgboost/`.
"""

from __future__ import annotations

import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
import xgboost as xgb
import yaml
from scipy.sparse import csr_matrix, hstack
from scipy.stats import binomtest
from sklearn.feature_extraction.text import TfidfVectorizer

BASE_DIR = Path(__file__).resolve().parents[2]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.evaluation.metrics import (  # noqa: E402
    CLASSES,
    DISPLAY_CLASSES,
    ORDINAL_TO_LABEL,
    TIER_DISPLAY,
    compute_all_metrics,
    compute_bootstrap_cis,
    labels_to_ordinal,
    ordinal_to_tier,
)
from src.models.train_e2_m1_product_tfidf_logreg import (  # noqa: E402
    ALLOWED_INPUT_COLUMN,
    E1_M1_PRED_PATH,
    NAME_UNSEEN_AUDIT_PATH,
    NAME_UNSEEN_PARQUET_PATH,
    ORGANIC_CUE_TERMS,
    SPLITS_DIR,
    TARGET_COLUMN,
    has_organic_cue,
    peak_rss_mb,
    prepare_product_name_texts,
    save_calibration_png,
    save_cm_png,
    sha256_file,
    sparse_nbytes,
    verify_splits_and_load,
)

E2_M1_PRED_PATH = BASE_DIR / "results" / "phase2a" / "e2_m1_product_tfidf_logreg" / "predictions" / "e2_m1_test_predictions.parquet"
OUT_DIR = BASE_DIR / "results" / "phase2a" / "e2_m2_product_tfidf_xgboost"

MODEL_ID = "E2_M2_Product_TFIDF_XGBoost"
SEEDS = [0, 1, 2, 3, 4]
BOOTSTRAP_SEED = 42
BOOTSTRAP_RESAMPLES = 1000
N_ESTIMATORS = 250
EARLY_STOPPING_ROUNDS = 25

WORD_TFIDF_PARAMS: dict[str, Any] = {
    "analyzer": "word",
    "ngram_range": (1, 2),
    "max_features": 15000,
    "min_df": 2,
    "max_df": 1.0,
    "sublinear_tf": True,
    "lowercase": True,
    "strip_accents": None,
    "dtype": np.float64,
}

CHAR_TFIDF_PARAMS: dict[str, Any] = {
    "analyzer": "char_wb",
    "ngram_range": (3, 5),
    "max_features": 15000,
    "min_df": 2,
    "max_df": 1.0,
    "sublinear_tf": True,
    "lowercase": True,
    "strip_accents": None,
    "dtype": np.float64,
}

XGB_PARAMS: dict[str, Any] = {
    "objective": "multi:softprob",
    "num_class": 7,
    "n_estimators": N_ESTIMATORS,
    "max_depth": 6,
    "learning_rate": 0.08,
    "subsample": 0.85,
    "colsample_bytree": 0.75,
    "reg_lambda": 1.0,
    "min_child_weight": 3,
    "eval_metric": "mlogloss",
    "tree_method": "hist",
    "early_stopping_rounds": EARLY_STOPPING_ROUNDS,
    "n_jobs": -1,
}


def build_capped_tfidf_features(
    tr_texts: list[str],
    va_texts: list[str],
    te_texts: list[str],
) -> tuple[TfidfVectorizer, TfidfVectorizer, csr_matrix, csr_matrix, csr_matrix, dict[str, Any]]:
    """Fit separate capped (15k + 15k) Word (1,2) and Char (3,5) TF-IDF vectorizers on train only."""
    t0 = time.perf_counter()
    word_vec = TfidfVectorizer(**WORD_TFIDF_PARAMS)
    char_vec = TfidfVectorizer(**CHAR_TFIDF_PARAMS)

    Xw_tr = word_vec.fit_transform(tr_texts)
    Xw_va = word_vec.transform(va_texts)
    Xw_te = word_vec.transform(te_texts)

    Xc_tr = char_vec.fit_transform(tr_texts)
    Xc_va = char_vec.transform(va_texts)
    Xc_te = char_vec.transform(te_texts)

    X_tr = hstack([Xw_tr, Xc_tr], format="csr")
    X_va = hstack([Xw_va, Xc_va], format="csr")
    X_te = hstack([Xw_te, Xc_te], format="csr")
    dur = time.perf_counter() - t0

    meta = {
        "fit_transform_sec": round(dur, 4),
        "word_tfidf": {**{k: (list(v) if isinstance(v, tuple) else ("float64" if k == "dtype" else v)) for k, v in WORD_TFIDF_PARAMS.items()}, "vocab_size": int(len(word_vec.vocabulary_))},
        "char_tfidf": {**{k: (list(v) if isinstance(v, tuple) else ("float64" if k == "dtype" else v)) for k, v in CHAR_TFIDF_PARAMS.items()}, "vocab_size": int(len(char_vec.vocabulary_))},
        "combined_features": int(X_tr.shape[1]),
        "matrices": {
            "train": {"shape": list(X_tr.shape), "dtype": str(X_tr.dtype), "nnz": int(X_tr.nnz), "nbytes": sparse_nbytes(X_tr), "mb": round(sparse_nbytes(X_tr) / (1024.0 * 1024.0), 3)},
            "validation": {"shape": list(X_va.shape), "dtype": str(X_va.dtype), "nnz": int(X_va.nnz), "nbytes": sparse_nbytes(X_va), "mb": round(sparse_nbytes(X_va) / (1024.0 * 1024.0), 3)},
            "test": {"shape": list(X_te.shape), "dtype": str(X_te.dtype), "nnz": int(X_te.nnz), "nbytes": sparse_nbytes(X_te), "mb": round(sparse_nbytes(X_te) / (1024.0 * 1024.0), 3)},
        },
    }
    return word_vec, char_vec, X_tr, X_va, X_te, meta


def validate_probs(probs: np.ndarray, expected_rows: int) -> None:
    if probs.shape != (expected_rows, 7):
        raise RuntimeError(f"Unexpected prob shape {probs.shape}, expected ({expected_rows}, 7)")
    if not np.all(np.isfinite(probs)):
        raise RuntimeError("Non-finite probability encountered.")
    if np.any(probs < 0.0) or np.any(probs > 1.0):
        raise RuntimeError("Probability out of [0, 1] bounds.")
    if not np.allclose(probs.sum(axis=1), 1.0, atol=1e-5):
        raise RuntimeError("Probability rows do not sum to 1.")


def align_xgb_probs(clf: xgb.XGBClassifier, raw_probs: np.ndarray) -> np.ndarray:
    """Explicitly align XGBClassifier probability columns to ordinal labels [0..6]."""
    cls_order = list(getattr(clf, "classes_", list(range(7))))
    if cls_order == list(range(7)):
        return np.asarray(raw_probs, dtype=np.float64)
    idx_map = [cls_order.index(i) for i in range(7)]
    return np.asarray(raw_probs[:, idx_map], dtype=np.float64)


def paired_compare_with_counts(
    y_true: np.ndarray,
    pred_new: np.ndarray,
    prob_new: np.ndarray,
    pred_ref: np.ndarray,
    prob_ref: np.ndarray,
    *,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    m_new = compute_all_metrics(y_true, pred_new, prob_new)
    m_ref = compute_all_metrics(y_true, pred_ref, prob_ref)

    c_new = pred_new == y_true
    c_ref = pred_ref == y_true
    both_correct = int(np.sum(c_new & c_ref))
    both_incorrect = int(np.sum((~c_new) & (~c_ref)))
    only_new = int(np.sum(c_new & (~c_ref)))
    only_ref = int(np.sum((~c_new) & c_ref))
    n_disc = only_new + only_ref
    chi2_stat = float(((abs(only_new - only_ref) - 1) ** 2) / n_disc) if n_disc > 0 else 0.0
    mcnemar_p = float(binomtest(min(only_new, only_ref), n=n_disc, p=0.5).pvalue) if n_disc > 0 else 1.0

    n = len(y_true)
    rng = np.random.default_rng(seed)
    acc_diff = c_new.astype(np.float64) - c_ref.astype(np.float64)
    adj_diff = (np.abs(y_true - pred_new) <= 1).astype(np.float64) - (np.abs(y_true - pred_ref) <= 1).astype(np.float64)
    tier_diff = (ordinal_to_tier(y_true) == ordinal_to_tier(pred_new)).astype(np.float64) - (ordinal_to_tier(y_true) == ordinal_to_tier(pred_ref)).astype(np.float64)
    mae_diff = np.abs(y_true - pred_new).astype(np.float64) - np.abs(y_true - pred_ref).astype(np.float64)

    boot: dict[str, list[float]] = {k: [] for k in ("exact_accuracy", "adjacent_accuracy_pm1", "three_tier_accuracy", "ordinal_mae")}
    for _ in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        boot["exact_accuracy"].append(float(acc_diff[idx].mean()))
        boot["adjacent_accuracy_pm1"].append(float(adj_diff[idx].mean()))
        boot["three_tier_accuracy"].append(float(tier_diff[idx].mean()))
        boot["ordinal_mae"].append(float(mae_diff[idx].mean()))

    boot_cis = {
        k: {"mean_diff": float(np.mean(v)), "ci_95_low": float(np.percentile(v, 2.5)), "ci_95_high": float(np.percentile(v, 97.5))}
        for k, v in boot.items()
    }

    return {
        "n_rows": int(n),
        "e2_m2_point": {
            "exact_accuracy": m_new["exact_accuracy"],
            "adjacent_accuracy_pm1": m_new["adjacent_accuracy_pm1"],
            "three_tier_accuracy": m_new["three_tier_accuracy"],
            "macro_f1": m_new["macro_f1"],
            "ordinal_mae": m_new["ordinal_mae"],
            "qwk": m_new["qwk"],
            "multiclass_log_loss": m_new["multiclass_log_loss"],
            "multiclass_brier_score": m_new["multiclass_brier_score"],
        },
        "comparator_point": {
            "exact_accuracy": m_ref["exact_accuracy"],
            "adjacent_accuracy_pm1": m_ref["adjacent_accuracy_pm1"],
            "three_tier_accuracy": m_ref["three_tier_accuracy"],
            "macro_f1": m_ref["macro_f1"],
            "ordinal_mae": m_ref["ordinal_mae"],
            "qwk": m_ref["qwk"],
            "multiclass_log_loss": m_ref["multiclass_log_loss"],
            "multiclass_brier_score": m_ref["multiclass_brier_score"],
        },
        "delta_e2m2_minus_comp": {
            "exact_accuracy_pp": round((m_new["exact_accuracy"] - m_ref["exact_accuracy"]) * 100.0, 4),
            "adjacent_accuracy_pp": round((m_new["adjacent_accuracy_pm1"] - m_ref["adjacent_accuracy_pm1"]) * 100.0, 4),
            "three_tier_accuracy_pp": round((m_new["three_tier_accuracy"] - m_ref["three_tier_accuracy"]) * 100.0, 4),
            "macro_f1": round(m_new["macro_f1"] - m_ref["macro_f1"], 6),
            "ordinal_mae": round(m_new["ordinal_mae"] - m_ref["ordinal_mae"], 6),
            "qwk": round(m_new["qwk"] - m_ref["qwk"], 6),
            "multiclass_log_loss": round(m_new["multiclass_log_loss"] - m_ref["multiclass_log_loss"], 6),
            "multiclass_brier_score": round(m_new["multiclass_brier_score"] - m_ref["multiclass_brier_score"], 6),
        },
        "mcnemar": {
            "both_correct": both_correct,
            "both_incorrect": both_incorrect,
            "only_e2_m2_correct": only_new,
            "only_comparator_correct": only_ref,
            "chi2_continuity_corrected": round(chi2_stat, 4),
            "exact_binomial_p_value": mcnemar_p,
        },
        "paired_bootstrap_95_ci": boot_cis,
    }


def _evaluate_and_save_cm(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    *,
    tag: str,
    title_prefix: str,
    with_ci: bool = True,
) -> dict[str, Any]:
    metrics = compute_all_metrics(y_true, y_pred, y_prob)
    if with_ci and len(y_true) >= 30:
        metrics["bootstrap_95_ci"] = compute_bootstrap_cis(
            y_true, y_pred, y_prob, n_resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED
        )
    cm7 = np.asarray(metrics["confusion_matrix_7class_counts"], dtype=int)
    cm3 = np.asarray(metrics["confusion_matrix_3tier_counts"], dtype=int)
    pd.DataFrame(cm7, index=DISPLAY_CLASSES, columns=DISPLAY_CLASSES).to_csv(
        OUT_DIR / "confusion_matrices" / f"{tag}_cm_7class.csv"
    )
    save_cm_png(cm7, DISPLAY_CLASSES, f"{title_prefix} — 7-Class CM", OUT_DIR / "confusion_matrices" / f"{tag}_cm_7class.png", normalize=False)
    save_cm_png(cm7, DISPLAY_CLASSES, f"{title_prefix} — Normalized CM", OUT_DIR / "confusion_matrices" / f"{tag}_cm_7class_norm.png", normalize=True)
    save_cm_png(cm3, TIER_DISPLAY, f"{title_prefix} — 3-Tier CM", OUT_DIR / "confusion_matrices" / f"{tag}_cm_3tier.png", normalize=False)
    return metrics


def extract_feature_importance(
    models: list[xgb.XGBClassifier],
    word_vec: TfidfVectorizer,
    char_vec: TfidfVectorizer,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Extract mean XGBoost gain importance across 5 seeds with strict index mapping."""
    n_word = len(word_vec.vocabulary_)
    word_inv = {int(idx): term for term, idx in word_vec.vocabulary_.items()}
    char_inv = {int(idx): term for term, idx in char_vec.vocabulary_.items()}

    gain_sums: dict[int, float] = {}
    for clf in models:
        scores = clf.get_booster().get_score(importance_type="gain")
        for feat_key, val in scores.items():
            # XGBoost names columns f0, f1, ...
            if feat_key.startswith("f") and feat_key[1:].isdigit():
                fidx = int(feat_key[1:])
                gain_sums[fidx] = gain_sums.get(fidx, 0.0) + float(val) / len(models)

    rows_all: list[dict[str, Any]] = []
    for fidx, mean_gain in sorted(gain_sums.items(), key=lambda kv: kv[1], reverse=True):
        if fidx < n_word:
            ftype = "word"
            ftext = word_inv[fidx]
        else:
            ftype = "char"
            ftext = char_inv[fidx - n_word]
        rows_all.append({
            "feature_index": fidx,
            "feature_type": ftype,
            "feature_text": ftext,
            "mean_gain_importance": round(mean_gain, 6),
        })

    top30_overall = [{**r, "rank": i + 1} for i, r in enumerate(rows_all[:30])]
    top20_word = [{**r, "rank": i + 1} for i, r in enumerate([x for x in rows_all if x["feature_type"] == "word"][:20])]
    top20_char = [{**r, "rank": i + 1} for i, r in enumerate([x for x in rows_all if x["feature_type"] == "char"][:20])]
    return top30_overall, top20_word, top20_char


def compute_val_block_permutation_importance(
    models: list[xgb.XGBClassifier],
    X_va: csr_matrix,
    y_va: np.ndarray,
    n_word: int,
    base_macro_f1: float,
    top_word_indices: list[tuple[str, int]],
) -> dict[str, Any]:
    """Validation-only block & top-feature permutation importance (Macro-F1 drop)."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    n_rows = X_va.shape[0]
    dense_va = None  # Keep sparse; copy CSC columns when permuting!
    X_csc = X_va.tocsc()

    def _eval_perm(col_indices: list[int]) -> float:
        Xp = X_csc.copy()
        perm = rng.permutation(n_rows)
        # Reorder selected columns across rows efficiently via dense slice
        sub = Xp[:, col_indices].toarray()[perm]
        Xp[:, col_indices] = sub
        Xp_csr = Xp.tocsr()
        probs = np.mean([align_xgb_probs(m, m.predict_proba(Xp_csr)) for m in models], axis=0)
        m_val = compute_all_metrics(y_va, probs.argmax(axis=1), probs)
        return round(float(base_macro_f1 - m_val["macro_f1"]), 6)

    del dense_va
    word_drop = _eval_perm(list(range(0, n_word)))
    char_drop = _eval_perm(list(range(n_word, X_va.shape[1])))
    top_feat_drops = []
    for text, fidx in top_word_indices[:10]:
        top_feat_drops.append({"feature_text": text, "feature_index": fidx, "val_macro_f1_drop": _eval_perm([fidx])})

    return {
        "baseline_val_macro_f1": round(base_macro_f1, 6),
        "block_macro_f1_drop": {"word_block": word_drop, "char_block": char_drop},
        "top10_feature_macro_f1_drop": top_feat_drops,
    }


def main() -> None:
    t0_total = time.perf_counter()
    for sub in ("vectorizers", "checkpoints", "configs", "metrics", "confusion_matrices", "predictions", "subgroups", "feature_importance"):
        (OUT_DIR / sub).mkdir(parents=True, exist_ok=True)

    print("1/8 Verifying approved Strategy A splits & product_name_normalized...")
    tr_df, va_df, te_df, split_hashes_before = verify_splits_and_load()
    tr_texts, tr_prep = prepare_product_name_texts(tr_df)
    va_texts, va_prep = prepare_product_name_texts(va_df)
    te_texts, te_prep = prepare_product_name_texts(te_df)

    y_tr = labels_to_ordinal(tr_df[TARGET_COLUMN].values)
    y_va = labels_to_ordinal(va_df[TARGET_COLUMN].values)
    y_te = labels_to_ordinal(te_df[TARGET_COLUMN].values)
    print(f"    Empty counts: train={tr_prep['total_empty_count']}, val={va_prep['total_empty_count']}, test={te_prep['total_empty_count']}")

    print("2/8 Fitting train-only 15k+15k TF-IDF vectorizers (E2 M2 capped spec)...")
    word_vec, char_vec, X_tr, X_va, X_te, tfidf_meta = build_capped_tfidf_features(tr_texts, va_texts, te_texts)
    joblib.dump(word_vec, OUT_DIR / "vectorizers" / "word_tfidf.joblib")
    joblib.dump(char_vec, OUT_DIR / "vectorizers" / "char_tfidf.joblib")
    (OUT_DIR / "vectorizers" / "tfidf_metadata.json").write_text(json.dumps(tfidf_meta, indent=2))
    print(f"    Vocab: word={tfidf_meta['word_tfidf']['vocab_size']:,}, char={tfidf_meta['char_tfidf']['vocab_size']:,}, combined={tfidf_meta['combined_features']:,}")

    te_empty_mask = np.array([t == "" for t in te_texts], dtype=bool)
    empty_nnz = int(X_te[te_empty_mask].nnz)
    if empty_nnz != 0:
        raise RuntimeError(f"Expected 0 non-zero entries for empty test names, found {empty_nnz}")

    print(f"3/8 Training 5 seeds {SEEDS} with validation early_stopping_rounds={EARLY_STOPPING_ROUNDS} (n_estimators={N_ESTIMATORS} max)...")
    models: list[xgb.XGBClassifier] = []
    seed_rows: list[dict[str, Any]] = []
    val_probs_by_seed: list[np.ndarray] = []
    test_probs_by_seed: list[np.ndarray] = []

    te_row_ids = te_df["row_id"].astype(int).values
    va_row_ids = va_df["row_id"].astype(int).values

    for seed in SEEDS:
        params = {**XGB_PARAMS, "random_state": seed}
        clf = xgb.XGBClassifier(**params)
        t_fit0 = time.perf_counter()
        clf.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        fit_sec = time.perf_counter() - t_fit0
        best_iter = int(clf.best_iteration)

        clf.save_model(OUT_DIR / "checkpoints" / f"seed_{seed}_model.json")
        seed_cfg = {**{k: ("hist" if k == "tree_method" else v) for k, v in params.items()}, "seed": seed, "best_iteration": best_iter, "best_n_estimators": best_iter + 1}
        (OUT_DIR / "configs" / f"seed_{seed}_config.json").write_text(json.dumps(seed_cfg, indent=2))

        t_inf0 = time.perf_counter()
        va_prob = align_xgb_probs(clf, clf.predict_proba(X_va))
        te_prob = align_xgb_probs(clf, clf.predict_proba(X_te))
        inf_sec = time.perf_counter() - t_inf0

        validate_probs(va_prob, len(va_df))
        validate_probs(te_prob, len(te_df))

        va_pred = va_prob.argmax(axis=1)
        te_pred = te_prob.argmax(axis=1)
        vm = compute_all_metrics(y_va, va_pred, va_prob)
        tm = compute_all_metrics(y_te, te_pred, te_prob)

        # Save per-seed test predictions cleanly
        seed_pred_df = pd.DataFrame({
            "row_id": te_row_ids,
            "true_grade": [ORDINAL_TO_LABEL[int(x)] for x in y_te],
            "predicted_grade": [ORDINAL_TO_LABEL[int(x)] for x in te_pred],
            "prob_a_plus": te_prob[:, 0], "prob_a": te_prob[:, 1], "prob_b": te_prob[:, 2],
            "prob_c": te_prob[:, 3], "prob_d": te_prob[:, 4], "prob_e": te_prob[:, 5], "prob_f": te_prob[:, 6],
            "seed": seed,
        })
        seed_pred_df.to_parquet(OUT_DIR / "predictions" / f"seed_{seed}_test_predictions.parquet", index=False)

        seed_rows.append({
            "seed": seed,
            "best_iteration": best_iter,
            "best_n_estimators": best_iter + 1,
            "fit_sec": round(fit_sec, 3),
            "inf_sec": round(inf_sec, 4),
            "peak_rss_mb": round(peak_rss_mb(), 2),
            "val_exact_accuracy": vm["exact_accuracy"],
            "val_adjacent_accuracy_pm1": vm["adjacent_accuracy_pm1"],
            "val_three_tier_accuracy": vm["three_tier_accuracy"],
            "val_macro_f1": vm["macro_f1"],
            "val_ordinal_mae": vm["ordinal_mae"],
            "val_qwk": vm["qwk"],
            "val_mlogloss": vm["multiclass_log_loss"],
            "test_exact_accuracy": tm["exact_accuracy"],
            "test_adjacent_accuracy_pm1": tm["adjacent_accuracy_pm1"],
            "test_three_tier_accuracy": tm["three_tier_accuracy"],
            "test_macro_f1": tm["macro_f1"],
            "test_weighted_f1": tm["weighted_f1"],
            "test_ordinal_mae": tm["ordinal_mae"],
            "test_qwk": tm["qwk"],
            "test_off_by_2_or_more_pct": tm["off_by_2_or_more_pct"],
            "test_multiclass_log_loss": tm["multiclass_log_loss"],
            "test_multiclass_brier_score": tm["multiclass_brier_score"],
            "test_ece": tm["ece"],
        })
        models.append(clf)
        val_probs_by_seed.append(va_prob)
        test_probs_by_seed.append(te_prob)
        print(
            f"    seed={seed} | best_iter={best_iter} | val acc={vm['exact_accuracy']*100:.2f}% mf1={vm['macro_f1']:.4f} | "
            f"test acc={tm['exact_accuracy']*100:.2f}% mf1={tm['macro_f1']:.4f} qwk={tm['qwk']:.4f} | fit={fit_sec:.1f}s"
        )

    pd.DataFrame(seed_rows).to_csv(OUT_DIR / "metrics" / "e2_m2_seed_summary.csv", index=False)

    print("4/8 Computing 5-seed probability-averaged ensemble metrics...")
    va_ens_prob = np.mean(val_probs_by_seed, axis=0)
    te_ens_prob = np.mean(test_probs_by_seed, axis=0)
    validate_probs(va_ens_prob, len(va_df))
    validate_probs(te_ens_prob, len(te_df))

    va_ens_pred = va_ens_prob.argmax(axis=1)
    te_ens_pred = te_ens_prob.argmax(axis=1)

    ens_val_metrics = compute_all_metrics(y_va, va_ens_pred, va_ens_prob)
    ens_val_metrics["bootstrap_95_ci"] = compute_bootstrap_cis(y_va, va_ens_pred, va_ens_prob, n_resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED)
    ens_test_metrics = _evaluate_and_save_cm(y_te, te_ens_pred, te_ens_prob, tag="full_test", title_prefix="E2 M2 Ensemble Full Test (n=6,826)")
    save_calibration_png(ens_test_metrics["calibration_spec"]["ece_bins"], ens_test_metrics["ece"], OUT_DIR / "confusion_matrices" / "full_test_calibration.png")

    # Individual seed mean ± std summary
    seed_summary_stats = {}
    for k in ("test_exact_accuracy", "test_adjacent_accuracy_pm1", "test_three_tier_accuracy", "test_macro_f1", "test_weighted_f1", "test_ordinal_mae", "test_qwk", "test_off_by_2_or_more_pct", "test_multiclass_log_loss", "test_multiclass_brier_score", "test_ece"):
        vals = np.array([r[k] for r in seed_rows], dtype=np.float64)
        seed_summary_stats[k] = {"mean": float(vals.mean()), "std": float(vals.std(ddof=1))}

    per_class_rows = [
        {"grade": g, "display": d["display"], "ordinal": d["ordinal"], "precision": d["precision"], "recall": d["recall"], "f1": d["f1"], "support": d["support"], "predicted_count": d["predicted_count"]}
        for g, d in ens_test_metrics["per_class"].items()
    ]
    pd.DataFrame(per_class_rows).to_csv(OUT_DIR / "metrics" / "per_class_metrics.csv", index=False)
    (OUT_DIR / "metrics" / "e2_m2_ensemble_validation_metrics.json").write_text(json.dumps(ens_val_metrics, indent=2))
    (OUT_DIR / "metrics" / "e2_m2_ensemble_full_test_metrics.json").write_text(json.dumps(ens_test_metrics, indent=2))

    # Save ensemble test predictions with exact schema required
    ens_pred_df = pd.DataFrame({
        "row_id": te_row_ids,
        "test_position": np.arange(len(te_df), dtype=int),
        "true_grade": [ORDINAL_TO_LABEL[int(x)] for x in y_te],
        "predicted_grade": [ORDINAL_TO_LABEL[int(x)] for x in te_ens_pred],
        "true_ordinal": y_te,
        "predicted_ordinal": te_ens_pred,
        "prob_a_plus": te_ens_prob[:, 0], "prob_a": te_ens_prob[:, 1], "prob_b": te_ens_prob[:, 2],
        "prob_c": te_ens_prob[:, 3], "prob_d": te_ens_prob[:, 4], "prob_e": te_ens_prob[:, 5], "prob_f": te_ens_prob[:, 6],
        "model_id": MODEL_ID,
        "seeds": ",".join(map(str, SEEDS)),
        "split": "test",
    })
    ens_pred_df.to_parquet(OUT_DIR / "predictions" / "e2_m2_ensemble_test_predictions.parquet", index=False)
    ens_pred_df.to_csv(OUT_DIR / "predictions" / "e2_m2_ensemble_test_predictions.csv", index=False)

    print("5/8 Evaluating product-name overlap (unseen/seen/empty) & organic cues...")
    unseen_audit = json.loads(NAME_UNSEEN_AUDIT_PATH.read_text())
    unseen_df = pd.read_parquet(NAME_UNSEEN_PARQUET_PATH, columns=["row_id"])
    unseen_ids = set(unseen_df["row_id"].astype(int).tolist())
    unseen_mask = np.array([rid in unseen_ids for rid in te_row_ids], dtype=bool)
    empty_mask = te_empty_mask
    seen_mask = (~unseen_mask) & (~empty_mask)

    assert int(unseen_mask.sum()) == int(unseen_audit["retained_rows"]) == 4650
    assert int(empty_mask.sum()) == int(unseen_audit["empty_or_missing_in_test_excluded"]) == 22
    assert int(seen_mask.sum()) == int(unseen_audit["exact_overlap_with_train_before_filtering"]) == 2154

    unseen_metrics = _evaluate_and_save_cm(y_te[unseen_mask], te_ens_pred[unseen_mask], te_ens_prob[unseen_mask], tag="test_name_unseen", title_prefix="E2 M2 test_name_unseen (n=4,650)")
    seen_metrics = _evaluate_and_save_cm(y_te[seen_mask], te_ens_pred[seen_mask], te_ens_prob[seen_mask], tag="test_name_seen", title_prefix="E2 M2 test_name_seen (n=2,154)")
    (OUT_DIR / "subgroups" / "test_name_unseen_metrics.json").write_text(json.dumps(unseen_metrics, indent=2))
    (OUT_DIR / "subgroups" / "test_name_seen_metrics.json").write_text(json.dumps(seen_metrics, indent=2))

    # Empty-name subgroup
    y_emp = y_te[empty_mask]
    p_emp = te_ens_pred[empty_mask]
    prob_emp = te_ens_prob[empty_mask]
    emp_metrics = {
        "n_rows": int(empty_mask.sum()),
        "pct_of_test": round(float(empty_mask.mean() * 100.0), 4),
        "all_zero_tfidf_verified": bool(empty_nnz == 0),
        "note": "Empty names yield all-zero sparse vectors; XGBoost routes all 22 rows through the default/missing split path identically from learned leaf priors.",
        "exact_accuracy": float(np.mean(p_emp == y_emp)),
        "adjacent_accuracy_pm1": float(np.mean(np.abs(y_emp - p_emp) <= 1)),
        "three_tier_accuracy": float(np.mean(ordinal_to_tier(y_emp) == ordinal_to_tier(p_emp))),
        "true_grade_distribution": {DISPLAY_CLASSES[i]: int(np.sum(y_emp == i)) for i in range(7)},
        "predicted_grade_distribution": {DISPLAY_CLASSES[i]: int(np.sum(p_emp == i)) for i in range(7)},
        "mean_predicted_prob_per_class": {DISPLAY_CLASSES[i]: round(float(prob_emp[:, i].mean()), 6) for i in range(7)},
    }
    (OUT_DIR / "subgroups" / "empty_name_metrics.json").write_text(json.dumps(emp_metrics, indent=2))

    # Organic-cue audit
    tr_org = np.array([has_organic_cue(t) for t in tr_texts], dtype=bool)
    va_org = np.array([has_organic_cue(t) for t in va_texts], dtype=bool)
    te_org = np.array([has_organic_cue(t) for t in te_texts], dtype=bool)
    m_org_pos = compute_all_metrics(y_te[te_org], te_ens_pred[te_org], te_ens_prob[te_org])
    m_org_pos["bootstrap_95_ci"] = compute_bootstrap_cis(y_te[te_org], te_ens_pred[te_org], te_ens_prob[te_org], n_resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED)
    m_org_neg = compute_all_metrics(y_te[~te_org], te_ens_pred[~te_org], te_ens_prob[~te_org])
    m_org_neg["bootstrap_95_ci"] = compute_bootstrap_cis(y_te[~te_org], te_ens_pred[~te_org], te_ens_prob[~te_org], n_resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED)

    organic_audit = {
        "terms_checked": ORGANIC_CUE_TERMS,
        "note": "Textual organic cues only; NOT proof of verified organic certification.",
        "prevalence": {
            "train": {"count": int(tr_org.sum()), "total": len(tr_texts), "pct": round(float(tr_org.mean() * 100.0), 2)},
            "validation": {"count": int(va_org.sum()), "total": len(va_texts), "pct": round(float(va_org.mean() * 100.0), 2)},
            "test": {"count": int(te_org.sum()), "total": len(te_texts), "pct": round(float(te_org.mean() * 100.0), 2)},
        },
        "test_organic_cue_present": {"n": int(te_org.sum()), "exact_accuracy": m_org_pos["exact_accuracy"], "adjacent_accuracy_pm1": m_org_pos["adjacent_accuracy_pm1"], "three_tier_accuracy": m_org_pos["three_tier_accuracy"], "macro_f1": m_org_pos["macro_f1"], "ordinal_mae": m_org_pos["ordinal_mae"], "qwk": m_org_pos["qwk"], "bootstrap_95_ci": m_org_pos["bootstrap_95_ci"]},
        "test_organic_cue_absent": {"n": int((~te_org).sum()), "exact_accuracy": m_org_neg["exact_accuracy"], "adjacent_accuracy_pm1": m_org_neg["adjacent_accuracy_pm1"], "three_tier_accuracy": m_org_neg["three_tier_accuracy"], "macro_f1": m_org_neg["macro_f1"], "ordinal_mae": m_org_neg["ordinal_mae"], "qwk": m_org_neg["qwk"], "bootstrap_95_ci": m_org_neg["bootstrap_95_ci"]},
    }
    (OUT_DIR / "subgroups" / "organic_cue_analysis.json").write_text(json.dumps(organic_audit, indent=2))

    print("6/8 Running paired comparisons against E1 M1 and E2 M1 on identical row IDs...")
    prob_cols = ["prob_a_plus", "prob_a", "prob_b", "prob_c", "prob_d", "prob_e", "prob_f"]

    e1_df = pd.read_parquet(E1_M1_PRED_PATH).set_index("row_id").loc[te_row_ids].reset_index()
    assert np.array_equal(e1_df["row_id"].astype(int).values, te_row_ids)
    e1_prob = e1_df[prob_cols].values.astype(np.float64)
    e1_pred = labels_to_ordinal(e1_df["predicted_label"].values)
    assert np.array_equal(labels_to_ordinal(e1_df["true_label"].values), y_te)

    e2m1_df = pd.read_parquet(E2_M1_PRED_PATH).set_index("row_id").loc[te_row_ids].reset_index()
    assert np.array_equal(e2m1_df["row_id"].astype(int).values, te_row_ids)
    e2m1_prob = e2m1_df[prob_cols].values.astype(np.float64)
    e2m1_pred = labels_to_ordinal(e2m1_df["predicted_grade"].values)
    assert np.array_equal(labels_to_ordinal(e2m1_df["true_grade"].values), y_te)

    paired_vs_e1_m1 = {
        "full_test": paired_compare_with_counts(y_te, te_ens_pred, te_ens_prob, e1_pred, e1_prob),
        "test_name_unseen": paired_compare_with_counts(y_te[unseen_mask], te_ens_pred[unseen_mask], te_ens_prob[unseen_mask], e1_pred[unseen_mask], e1_prob[unseen_mask]),
        "test_name_seen": paired_compare_with_counts(y_te[seen_mask], te_ens_pred[seen_mask], te_ens_prob[seen_mask], e1_pred[seen_mask], e1_prob[seen_mask]),
    }
    paired_vs_e2_m1 = {
        "fairness_note": "E2 M1 uses uncapped TF-IDF (55,437 features) with linear Multinomial LogReg; E2 M2 uses capped TF-IDF (30,000 features: 15k word + 15k char) with 5-seed tree-based XGBoost.",
        "full_test": paired_compare_with_counts(y_te, te_ens_pred, te_ens_prob, e2m1_pred, e2m1_prob),
        "test_name_unseen": paired_compare_with_counts(y_te[unseen_mask], te_ens_pred[unseen_mask], te_ens_prob[unseen_mask], e2m1_pred[unseen_mask], e2m1_prob[unseen_mask]),
        "test_name_seen": paired_compare_with_counts(y_te[seen_mask], te_ens_pred[seen_mask], te_ens_prob[seen_mask], e2m1_pred[seen_mask], e2m1_prob[seen_mask]),
    }
    (OUT_DIR / "subgroups" / "paired_vs_e1_m1.json").write_text(json.dumps(paired_vs_e1_m1, indent=2))
    (OUT_DIR / "subgroups" / "paired_vs_e2_m1.json").write_text(json.dumps(paired_vs_e2_m1, indent=2))

    print("7/8 Extracting gain feature importance & validation-only permutation importance...")
    top30_overall, top20_word, top20_char = extract_feature_importance(models, word_vec, char_vec)
    pd.DataFrame(top30_overall).to_csv(OUT_DIR / "feature_importance" / "top30_gain_overall.csv", index=False)
    pd.DataFrame(top20_word).to_csv(OUT_DIR / "feature_importance" / "top20_gain_word.csv", index=False)
    pd.DataFrame(top20_char).to_csv(OUT_DIR / "feature_importance" / "top20_gain_char.csv", index=False)

    val_perm_importance = compute_val_block_permutation_importance(
        models, X_va, y_va, len(word_vec.vocabulary_), ens_val_metrics["macro_f1"],
        [(r["feature_text"], r["feature_index"]) for r in top30_overall[:10]],
    )
    (OUT_DIR / "feature_importance" / "validation_permutation_importance.json").write_text(json.dumps(val_perm_importance, indent=2))

    print("8/8 Verifying post-run split hashes, saving summary JSON & Markdown report...")
    split_hashes_after = {}
    for sp in ("train", "validation", "test"):
        h = sha256_file(SPLITS_DIR / f"{sp}.parquet")
        if h != split_hashes_before[sp]["sha256"]:
            raise RuntimeError(f"Split hash mutated for {sp}!")
        split_hashes_after[sp] = h

    total_sec = round(time.perf_counter() - t0_total, 2)
    rss_mb = round(peak_rss_mb(), 2)

    config_yaml = {
        "model_id": MODEL_ID,
        "input_column": ALLOWED_INPUT_COLUMN,
        "target_column": TARGET_COLUMN,
        "seeds": SEEDS,
        "xgboost_version": xgb.__version__,
        "early_stopping_api": "XGBClassifier constructor (early_stopping_rounds=25, eval_metric='mlogloss') + fit(eval_set=[(X_va, y_va)])",
        "xgb_params": XGB_PARAMS,
        "word_vocab_size": tfidf_meta["word_tfidf"]["vocab_size"],
        "char_vocab_size": tfidf_meta["char_tfidf"]["vocab_size"],
        "combined_features": tfidf_meta["combined_features"],
    }
    (OUT_DIR / "config_e2_m2.yaml").write_text(yaml.safe_dump(config_yaml, sort_keys=False))

    summary = {
        "model_name": "E2 Model 2 — Product-Only TF-IDF + Multiclass XGBoost (5-Seed Ensemble)",
        "experiment_id": "E2 / Model 2",
        "model_id": MODEL_ID,
        "split_strategy": "Strategy A (A_conservative)",
        "input_column": ALLOWED_INPUT_COLUMN,
        "xgboost_version": xgb.__version__,
        "early_stopping_api": config_yaml["early_stopping_api"],
        "xgb_params": XGB_PARAMS,
        "seeds": SEEDS,
        "split_hashes": split_hashes_after,
        "preprocessing_stats": {"train": tr_prep, "validation": va_prep, "test": te_prep},
        "tfidf": tfidf_meta,
        "per_seed_runs": seed_rows,
        "per_seed_summary_stats": seed_summary_stats,
        "ensemble_validation_metrics": ens_val_metrics,
        "full_test_metrics": ens_test_metrics,
        "test_name_unseen_metrics": unseen_metrics,
        "test_name_seen_metrics": seen_metrics,
        "empty_name_metrics": emp_metrics,
        "organic_cue_analysis": organic_audit,
        "paired_vs_e1_m1": paired_vs_e1_m1,
        "paired_vs_e2_m1": paired_vs_e2_m1,
        "top30_gain_overall": top30_overall,
        "top20_gain_word": top20_word,
        "top20_char_gain": top20_char,
        "val_permutation_importance": val_perm_importance,
        "per_class_metrics": per_class_rows,
        "timings_sec": {"total_execution_sec": total_sec, "total_fit_sec": round(sum(r["fit_sec"] for r in seed_rows), 2)},
        "peak_rss_mb": rss_mb,
    }
    (OUT_DIR / "e2_m2_summary.json").write_text(json.dumps(summary, indent=2))

    def _pct(x: float) -> str:
        return f"{x * 100:.2f}%"

    ft, un, sn = ens_test_metrics, unseen_metrics, seen_metrics
    report = f"""# Phase 2A — E2 / Model 2: Product-Only TF-IDF + Multiclass XGBoost

> **Scope & Fairness Notice:** Evaluates existing Open Food Facts 7-class grades from **`{ALLOWED_INPUT_COLUMN}` only**. Uses capped **15,000 word + 15,000 char (`30,000`) TF-IDF** (differing from E2 M1's uncapped 55,437-d TF-IDF). Product names embed brand/category shortcuts and textual organic cues rather than direct ingredient composition.

## 1. Configuration & Approved Split
- **Split:** Strategy A (`31,850` train / `6,826` val / `6,826` test); SHA-256 hashes verified unchanged before and after training.
- **Empty `product_name_normalized` counts:** Train `{tr_prep['total_empty_count']}`, Validation `{va_prep['total_empty_count']}`, Test `{te_prep['total_empty_count']}` (`nnz = 0` verified).
- **TF-IDF:** Word `(1,2)` = `{tfidf_meta['word_tfidf']['vocab_size']:,}` | Char `char_wb (3,5)` = `{tfidf_meta['char_tfidf']['vocab_size']:,}` | Combined = `{tfidf_meta['combined_features']:,}` (`X_train` nnz = `{tfidf_meta['matrices']['train']['nnz']:,}`).
- **XGBoost (`{xgb.__version__}`):** `multi:softprob`, `num_class=7`, `n_estimators={N_ESTIMATORS}` max, `max_depth=6`, `lr=0.08`, `subsample=0.85`, `colsample_bytree=0.75`, `reg_lambda=1.0`, `min_child_weight=3`, `tree_method=hist`, `early_stopping_rounds=25`.

## 2. Five-Seed Individual & Ensemble Test Results

| Seed | Best Iter | Val Acc | Val Macro-F1 | Val mlogloss | Test Acc | Test Adj ±1 | Test 3-Tier | Test Macro-F1 | Test QWK | Test MAE | Fit Sec |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
""" + "\n".join(
        f"| {r['seed']} | {r['best_iteration']} | {_pct(r['val_exact_accuracy'])} | {r['val_macro_f1']:.4f} | {r['val_mlogloss']:.4f} | {_pct(r['test_exact_accuracy'])} | {_pct(r['test_adjacent_accuracy_pm1'])} | {_pct(r['test_three_tier_accuracy'])} | {r['test_macro_f1']:.4f} | {r['test_qwk']:.4f} | {r['test_ordinal_mae']:.4f} | {r['fit_sec']:.1f}s |"
        for r in seed_rows
    ) + f"""

- **Per-Seed Mean ± Std (Test):** Exact Acc `{_pct(seed_summary_stats['test_exact_accuracy']['mean'])} ± {seed_summary_stats['test_exact_accuracy']['std']*100:.2f}%`, Macro-F1 `{seed_summary_stats['test_macro_f1']['mean']:.4f} ± {seed_summary_stats['test_macro_f1']['std']:.4f}`, QWK `{seed_summary_stats['test_qwk']['mean']:.4f} ± {seed_summary_stats['test_qwk']['std']:.4f}`.

### Probability-Averaged 5-Seed Ensemble Generalization
| Slice | Rows (% Test) | Exact Acc [95% CI] | Adj ±1 | 3-Tier | Macro-F1 | MAE ↓ | QWK ↑ | Off-by-≥2 ↓ | Log Loss ↓ | Brier ↓ | ECE ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Full Test** | 6,826 (100%) | {_pct(ft['exact_accuracy'])} [{_pct(ft['bootstrap_95_ci']['exact_accuracy']['ci_95_low'])}, {_pct(ft['bootstrap_95_ci']['exact_accuracy']['ci_95_high'])}] | {_pct(ft['adjacent_accuracy_pm1'])} | {_pct(ft['three_tier_accuracy'])} | {ft['macro_f1']:.4f} | {ft['ordinal_mae']:.4f} | {ft['qwk']:.4f} | {ft['off_by_2_or_more_pct']:.2f}% | {ft['multiclass_log_loss']:.4f} | {ft['multiclass_brier_score']:.4f} | {ft['ece']:.4f} |
| **`test_name_unseen`** | 4,650 (68.12%) | {_pct(un['exact_accuracy'])} [{_pct(un['bootstrap_95_ci']['exact_accuracy']['ci_95_low'])}, {_pct(un['bootstrap_95_ci']['exact_accuracy']['ci_95_high'])}] | {_pct(un['adjacent_accuracy_pm1'])} | {_pct(un['three_tier_accuracy'])} | {un['macro_f1']:.4f} | {un['ordinal_mae']:.4f} | {un['qwk']:.4f} | {un['off_by_2_or_more_pct']:.2f}% | {un['multiclass_log_loss']:.4f} | {un['multiclass_brier_score']:.4f} | {un['ece']:.4f} |
| **`test_name_seen`** | 2,154 (31.56%) | {_pct(sn['exact_accuracy'])} [{_pct(sn['bootstrap_95_ci']['exact_accuracy']['ci_95_low'])}, {_pct(sn['bootstrap_95_ci']['exact_accuracy']['ci_95_high'])}] | {_pct(sn['adjacent_accuracy_pm1'])} | {_pct(sn['three_tier_accuracy'])} | {sn['macro_f1']:.4f} | {sn['ordinal_mae']:.4f} | {sn['qwk']:.4f} | {sn['off_by_2_or_more_pct']:.2f}% | {sn['multiclass_log_loss']:.4f} | {sn['multiclass_brier_score']:.4f} | {sn['ece']:.4f} |

- **Grade E (`679`) Ensemble F1:** `{ens_test_metrics['per_class']['e']['f1']:.4f}` | **Grade F (`224`) Ensemble F1:** `{ens_test_metrics['per_class']['f']['f1']:.4f}`.

## 3. Paired Comparisons (Identical Row IDs)
- **vs. E2 M1 (Product TF-IDF LogReg, Full Test):** Δ Exact Acc `{paired_vs_e2_m1['full_test']['delta_e2m2_minus_comp']['exact_accuracy_pp']:+.2f} pp` (McNemar `p={paired_vs_e2_m1['full_test']['mcnemar']['exact_binomial_p_value']:.3e}`, only E2M2 `{paired_vs_e2_m1['full_test']['mcnemar']['only_e2_m2_correct']}`, only E2M1 `{paired_vs_e2_m1['full_test']['mcnemar']['only_comparator_correct']}`).
- **vs. E2 M1 (`test_name_unseen`, `n=4,650`):** Δ Exact Acc `{paired_vs_e2_m1['test_name_unseen']['delta_e2m2_minus_comp']['exact_accuracy_pp']:+.2f} pp` (McNemar `p={paired_vs_e2_m1['test_name_unseen']['mcnemar']['exact_binomial_p_value']:.3e}`).
- **vs. E1 M1 (Ingredients TF-IDF LogReg, Full Test):** Δ Exact Acc `{paired_vs_e1_m1['full_test']['delta_e2m2_minus_comp']['exact_accuracy_pp']:+.2f} pp` (`test_name_unseen`: `{paired_vs_e1_m1['test_name_unseen']['delta_e2m2_minus_comp']['exact_accuracy_pp']:+.2f} pp`).

## 4. Subgroups & Feature Importance
- **Empty Names (`n={emp_metrics['n_rows']}`):** Exact Acc `{_pct(emp_metrics['exact_accuracy'])}`, Adj ±1 `{_pct(emp_metrics['adjacent_accuracy_pm1'])}`, 3-Tier `{_pct(emp_metrics['three_tier_accuracy'])}`, Predicted dist `{emp_metrics['predicted_grade_distribution']}`.
- **Organic Cues (`n={organic_audit['test_organic_cue_present']['n']}` test):** Exact Acc `{_pct(organic_audit['test_organic_cue_present']['exact_accuracy'])}` vs. absent `{_pct(organic_audit['test_organic_cue_absent']['exact_accuracy'])}`.
- **Validation Block Permutation Importance (Macro-F1 drop):** Word block `-{val_perm_importance['block_macro_f1_drop']['word_block']:.4f}` | Char block `-{val_perm_importance['block_macro_f1_drop']['char_block']:.4f}`.
- **Runtime & Peak Memory:** `{total_sec:.2f}s` total (`{summary['timings_sec']['total_fit_sec']:.2f}s` fit) | `{rss_mb:.2f} MB` peak RSS.
"""
    (OUT_DIR / "E2_M2_REPORT.md").write_text(report)
    print(f"Done! E2 Model 2 complete in {total_sec:.2f}s. Artifacts saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
