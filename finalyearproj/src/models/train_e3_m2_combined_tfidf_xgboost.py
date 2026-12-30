"""Phase 2A — E3 / Model 2: Combined Product Name + Ingredients TF-IDF Multiclass XGBoost.

Strictly implements, trains, and evaluates E3 M2 using the C1 four-block TF-IDF
representation ([name_word | name_char | ingredient_word | ingredient_char]) on the
approved Strategy A (`A_conservative`) split, saving all artifacts under:
`finalyearproj/results/phase2a/e3_m2_combined_tfidf_xgboost/`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import resource
import sys
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
    compute_all_metrics,
    compute_bootstrap_cis,
    labels_to_ordinal,
    ordinal_to_tier,
)
from src.models.train_e2_m1_product_tfidf_logreg import (  # noqa: E402
    ORGANIC_CUE_TERMS,
    has_organic_cue,
    save_cm_png,
    sha256_file,
    sparse_nbytes,
)

SPLITS_DIR = BASE_DIR / "data" / "splits"
APPROVAL_PATH = BASE_DIR / "results" / "audit" / "checkpoint3_2" / "primary_split_approval.json"
NAME_UNSEEN_PARQUET_PATH = SPLITS_DIR / "test_name_unseen.parquet"
E1_XGB_TEST_DIR = BASE_DIR / "results" / "phase2a" / "e1_xgboost_baseline" / "predictions" / "test"
E2_M2_PRED_PATH = BASE_DIR / "results" / "phase2a" / "e2_m2_product_tfidf_xgboost" / "predictions" / "e2_m2_ensemble_test_predictions.parquet"
E3_M1_DIR = BASE_DIR / "results" / "phase2a" / "e3_m1_combined_tfidf_logreg"
E3_M1_C1_PRED_PATH = E3_M1_DIR / "artifacts" / "c1_test_predictions.parquet"
E3_M1_EXACT_SEEN_IDS_PATH = E3_M1_DIR / "name_seen_test_row_ids.json"
E3_M1_EXACT_UNSEEN_IDS_PATH = E3_M1_DIR / "name_unseen_test_row_ids.json"
OUT_DIR = BASE_DIR / "results" / "phase2a" / "e3_m2_combined_tfidf_xgboost"

MODEL_ID = "E3_M2_Combined_TFIDF_XGBoost_C1"
SEEDS = [0, 1, 2, 3, 4]
BOOTSTRAP_SEED = 42
BOOTSTRAP_RESAMPLES = 1000
SMALL_SUBGROUP_THRESHOLD = 50

# Runtime budget (strict 60-minute cap with 10-minute post-training reserve)
TOTAL_BUDGET_SEC = 60 * 60
RESERVE_SEC = 10 * 60
TRAIN_BUDGET_SEC = TOTAL_BUDGET_SEC - RESERVE_SEC
PILOT_ROUNDS = 20

# Modality-specific TF-IDF specs matching E2 M2 (name) & E1 XGBoostBaseline (ingredients)
NAME_WORD_TFIDF_PARAMS: dict[str, Any] = {
    "analyzer": "word",
    "ngram_range": (1, 2),
    "max_features": 15000,
    "min_df": 2,
    "max_df": 1.0,
    "sublinear_tf": True,
    "strip_accents": None,
    "lowercase": True,
    "dtype": np.float64,
}
NAME_CHAR_TFIDF_PARAMS: dict[str, Any] = {
    "analyzer": "char_wb",
    "ngram_range": (3, 5),
    "max_features": 15000,
    "min_df": 2,
    "max_df": 1.0,
    "sublinear_tf": True,
    "strip_accents": None,
    "lowercase": True,
    "dtype": np.float64,
}
ING_WORD_TFIDF_PARAMS: dict[str, Any] = {
    "analyzer": "word",
    "ngram_range": (1, 2),
    "max_features": 15000,
    "min_df": 2,
    "max_df": 1.0,
    "sublinear_tf": True,
    "strip_accents": None,
    "lowercase": True,
    "dtype": np.float64,
}
ING_CHAR_TFIDF_PARAMS: dict[str, Any] = {
    "analyzer": "char_wb",
    "ngram_range": (3, 5),
    "max_features": 15000,
    "min_df": 2,
    "max_df": 1.0,
    "sublinear_tf": True,
    "strip_accents": None,
    "lowercase": True,
    "dtype": np.float64,
}

# Reused validation-selected configuration from E1 XGBoostBaseline (max 200 rounds)
# with independent per-seed early stopping (25 rounds on validation mlogloss).
MAX_BOOST_ROUNDS = 200
EARLY_STOPPING_ROUNDS = 25
ROUND_SATURATION_FRAC = 0.90

XGB_CORE_PARAMS: dict[str, Any] = {
    "objective": "multi:softprob",
    "num_class": 7,
    "max_depth": 6,
    "learning_rate": 0.08,
    "subsample": 0.85,
    "colsample_bytree": 0.75,
    "reg_lambda": 1.0,
    "min_child_weight": 3,
    "eval_metric": "mlogloss",
    "tree_method": "hist",
}


def peak_rss_mb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return float(rss) / (1024.0 * 1024.0)
    return float(rss) / 1024.0


def normalize_text_nfc(val: Any) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return ""
    s = unicodedata.normalize("NFC", str(val))
    return " ".join(s.split())


def verify_approved_splits_and_load() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Verify immutable Strategy A splits and load strictly allow-listed columns."""
    approval = json.loads(APPROVAL_PATH.read_text())
    if approval.get("primary_strategy") != "A_conservative":
        raise RuntimeError(f"Unexpected primary_strategy: {approval.get('primary_strategy')}")

    expected_ver = approval["split_verification"]
    hashes: dict[str, str] = {}
    dfs: dict[str, pd.DataFrame] = {}
    grade_counts: dict[str, dict[str, int]] = {}
    missing_audit: dict[str, dict[str, int]] = {}

    read_cols = ["row_id", "product_name_normalized", "ingredients_normalized", "environmental_score_grade"]
    for split_name, expected_rows in [("train", 31850), ("validation", 6826), ("test", 6826)]:
        path = SPLITS_DIR / f"{split_name}.parquet"
        actual_hash = sha256_file(path)
        exp_hash = expected_ver[split_name]["sha256"]
        if actual_hash != exp_hash:
            raise RuntimeError(f"SHA-256 mismatch on {path}: {actual_hash} != {exp_hash}")
        hashes[split_name] = actual_hash

        df = pd.read_parquet(path, columns=read_cols)
        if len(df) != expected_rows:
            raise RuntimeError(f"{split_name} row count {len(df)} != {expected_rows}")
        if df["row_id"].nunique() != len(df):
            raise RuntimeError(f"Duplicate row_id values in {split_name}")

        _ = labels_to_ordinal(df["environmental_score_grade"].tolist())
        counts = df["environmental_score_grade"].value_counts().to_dict()
        for grade, exp_count in expected_ver[split_name]["grade_counts"].items():
            if int(counts.get(grade, 0)) != int(exp_count):
                raise RuntimeError(f"{split_name} grade {grade} count {counts.get(grade, 0)} != {exp_count}")
        grade_counts[split_name] = {k: int(counts.get(k, 0)) for k in CLASSES}

        df = df.copy()
        name_na = int(df["product_name_normalized"].isna().sum())
        ing_na = int(df["ingredients_normalized"].isna().sum())
        names = [normalize_text_nfc(v) for v in df["product_name_normalized"].tolist()]
        ings = [normalize_text_nfc(v) for v in df["ingredients_normalized"].tolist()]
        df["product_name_normalized"] = names
        df["ingredients_normalized"] = ings
        empty_name = sum(1 for s in names if s == "")
        empty_ing = sum(1 for s in ings if s == "")
        both_empty = sum(1 for n, i in zip(names, ings) if n == "" and i == "")
        missing_audit[split_name] = {
            "total_rows": int(len(df)),
            "product_name_na": name_na,
            "product_name_empty": int(empty_name),
            "ingredients_na": ing_na,
            "ingredients_empty": int(empty_ing),
            "both_empty": int(both_empty),
        }
        dfs[split_name] = df

    tr_ids = set(dfs["train"]["row_id"].tolist())
    va_ids = set(dfs["validation"]["row_id"].tolist())
    te_ids = set(dfs["test"]["row_id"].tolist())
    if (tr_ids & va_ids) or (tr_ids & te_ids) or (va_ids & te_ids):
        raise RuntimeError("Overlapping row_id detected across approved splits.")

    return dfs["train"], dfs["validation"], dfs["test"], {
        "strategy": approval["primary_strategy"],
        "hashes": hashes,
        "grade_counts": grade_counts,
        "missing_modality_audit": missing_audit,
    }


def load_seen_unseen_masks(te_df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Load exact row-ID aligned canonical product_name_key and exact_normalized masks from E3 M1 / approved split."""
    te_ids = te_df["row_id"].to_numpy(dtype=np.int64)
    unseen_df = pd.read_parquet(NAME_UNSEEN_PARQUET_PATH, columns=["row_id"])
    canonical_unseen_ids = set(unseen_df["row_id"].astype(int).tolist())
    if len(canonical_unseen_ids) != 4650:
        raise RuntimeError(f"Expected 4650 canonical unseen row IDs, got {len(canonical_unseen_ids)}")

    # Also verify alignment against E3 M1 canonical key partition and exact normalized row IDs if present
    key_unseen_mask = np.array([int(rid) in canonical_unseen_ids for rid in te_ids], dtype=bool)
    if int(key_unseen_mask.sum()) != 4650:
        raise RuntimeError(f"Aligned canonical unseen count {int(key_unseen_mask.sum())} != 4650")

    masks: dict[str, np.ndarray] = {
        "key_unseen_4650": key_unseen_mask,
        "key_seen_plus_empty_2176": ~key_unseen_mask,
    }

    tr_keys_df = pd.read_parquet(SPLITS_DIR / "train.parquet", columns=["product_name_key"])
    te_keys_df = pd.read_parquet(SPLITS_DIR / "test.parquet", columns=["row_id", "product_name_key"])
    if not np.array_equal(te_keys_df["row_id"].to_numpy(dtype=np.int64), te_ids):
        raise RuntimeError("test.parquet row_id order mismatch.")
    tr_key_set = set(tr_keys_df["product_name_key"].fillna("").astype(str)) - {""}
    te_keys = te_keys_df["product_name_key"].fillna("").astype(str).tolist()
    te_empty_name = np.array([n == "" for n in te_df["product_name_normalized"].tolist()], dtype=bool)
    key_seen_nonempty = np.array([(k != "" and k in tr_key_set) for k in te_keys], dtype=bool) & (~te_empty_name)
    masks["key_seen_nonempty_2154"] = key_seen_nonempty
    masks["empty_name_22"] = te_empty_name

    if E3_M1_EXACT_SEEN_IDS_PATH.exists() and E3_M1_EXACT_UNSEEN_IDS_PATH.exists():
        ex_seen = set(json.loads(E3_M1_EXACT_SEEN_IDS_PATH.read_text()))
        ex_unseen = set(json.loads(E3_M1_EXACT_UNSEEN_IDS_PATH.read_text()))
        if not ex_seen.isdisjoint(ex_unseen) or len(ex_seen | ex_unseen) != len(te_ids):
            raise RuntimeError("Invalid exact normalized E3 M1 seen/unseen row IDs.")
        masks["exact_seen_1638"] = np.array([int(r) in ex_seen for r in te_ids], dtype=bool)
        masks["exact_unseen_5188"] = np.array([int(r) in ex_unseen for r in te_ids], dtype=bool)

    return masks


def build_c1_vectorizers_and_matrices(
    tr_names: list[str],
    va_names: list[str],
    te_names: list[str],
    tr_ings: list[str],
    va_ings: list[str],
    te_ings: list[str],
) -> tuple[dict[str, TfidfVectorizer], dict[str, csr_matrix], dict[str, Any]]:
    """Fit 4 independent modality-capped TF-IDF blocks on train only and return float32 CSR matrices."""
    t0 = time.perf_counter()

    vec_nw = TfidfVectorizer(**NAME_WORD_TFIDF_PARAMS)
    vec_nc = TfidfVectorizer(**NAME_CHAR_TFIDF_PARAMS)
    vec_iw = TfidfVectorizer(**ING_WORD_TFIDF_PARAMS)
    vec_ic = TfidfVectorizer(**ING_CHAR_TFIDF_PARAMS)

    X_nw_tr = vec_nw.fit_transform(tr_names)
    X_nw_va = vec_nw.transform(va_names)
    X_nw_te = vec_nw.transform(te_names)

    X_nc_tr = vec_nc.fit_transform(tr_names)
    X_nc_va = vec_nc.transform(va_names)
    X_nc_te = vec_nc.transform(te_names)

    X_iw_tr = vec_iw.fit_transform(tr_ings)
    X_iw_va = vec_iw.transform(va_ings)
    X_iw_te = vec_iw.transform(te_ings)

    X_ic_tr = vec_ic.fit_transform(tr_ings)
    X_ic_va = vec_ic.transform(va_ings)
    X_ic_te = vec_ic.transform(te_ings)
    t_tfidf = time.perf_counter() - t0

    # Stack strictly as [name_word | name_char | ingredient_word | ingredient_char]
    X_tr_f64 = hstack([X_nw_tr, X_nc_tr, X_iw_tr, X_ic_tr], format="csr")
    X_va_f64 = hstack([X_nw_va, X_nc_va, X_iw_va, X_ic_va], format="csr")
    X_te_f64 = hstack([X_nw_te, X_nc_te, X_iw_te, X_ic_te], format="csr")

    t1 = time.perf_counter()
    X_tr_f32 = X_tr_f64.astype(np.float32)
    X_va_f32 = X_va_f64.astype(np.float32)
    X_te_f32 = X_te_f64.astype(np.float32)
    t_f32 = time.perf_counter() - t1

    nw_dim = int(X_nw_tr.shape[1])
    nc_dim = int(X_nc_tr.shape[1])
    iw_dim = int(X_iw_tr.shape[1])
    ic_dim = int(X_ic_tr.shape[1])
    total_dim = nw_dim + nc_dim + iw_dim + ic_dim

    if X_tr_f32.shape[1] != total_dim or X_va_f32.shape[1] != total_dim or X_te_f32.shape[1] != total_dim:
        raise RuntimeError("C1 feature dimension alignment mismatch across splits.")

    block_offsets = {
        "name_word": [0, nw_dim],
        "name_char": [nw_dim, nw_dim + nc_dim],
        "ingredient_word": [nw_dim + nc_dim, nw_dim + nc_dim + iw_dim],
        "ingredient_char": [nw_dim + nc_dim + iw_dim, total_dim],
    }

    def _sparse_stats(m: csr_matrix) -> dict[str, Any]:
        nb = sparse_nbytes(m)
        total_cells = int(m.shape[0]) * int(m.shape[1])
        return {
            "shape": [int(m.shape[0]), int(m.shape[1])],
            "dtype": str(m.dtype),
            "nnz": int(m.nnz),
            "sparsity": float(1.0 - (m.nnz / total_cells)) if total_cells else 1.0,
            "nbytes": nb,
            "mb": round(nb / (1024.0 * 1024.0), 3),
        }

    meta = {
        "tfidf_fit_transform_sec": round(t_tfidf, 4),
        "float32_cast_sec": round(t_f32, 4),
        "memory_optimization_note": "TF-IDF fitted in float64 per E1/E2 specs and cast to float32 CSR for XGBoost DMatrix memory efficiency without altering vocabulary.",
        "block_order": ["name_word", "name_char", "ingredient_word", "ingredient_char"],
        "vocab_sizes": {
            "name_word": nw_dim,
            "name_char": nc_dim,
            "ingredient_word": iw_dim,
            "ingredient_char": ic_dim,
            "total_features": total_dim,
        },
        "block_offsets": block_offsets,
        "matrices_float64": {
            "train": _sparse_stats(X_tr_f64),
            "validation": _sparse_stats(X_va_f64),
            "test": _sparse_stats(X_te_f64),
        },
        "matrices_float32_xgb": {
            "train": _sparse_stats(X_tr_f32),
            "validation": _sparse_stats(X_va_f32),
            "test": _sparse_stats(X_te_f32),
        },
    }

    vectorizers = {
        "name_word": vec_nw,
        "name_char": vec_nc,
        "ingredient_word": vec_iw,
        "ingredient_char": vec_ic,
    }
    matrices = {"train": X_tr_f32, "validation": X_va_f32, "test": X_te_f32}
    return vectorizers, matrices, meta


def validate_probs(probs: np.ndarray, expected_rows: int) -> None:
    if probs.shape != (expected_rows, 7):
        raise RuntimeError(f"Expected shape ({expected_rows}, 7), got {probs.shape}")
    if not np.all(np.isfinite(probs)):
        raise RuntimeError("Non-finite probability encountered.")
    if np.any(probs < 0.0) or np.any(probs > 1.0):
        raise RuntimeError("Probability out of [0, 1] bounds.")
    if not np.allclose(probs.sum(axis=1), 1.0, atol=1e-4):
        raise RuntimeError("Probability rows do not sum to 1.")


def map_gain_by_block(
    gain_scores: dict[str, float],
    block_offsets: dict[str, list[int]],
    vocab_sizes: dict[str, int],
) -> dict[str, Any]:
    """Map XGBoost f{idx} gain importances cleanly to exact C1 modality blocks."""
    block_names = ["name_word", "name_char", "ingredient_word", "ingredient_char"]
    block_gains = {b: 0.0 for b in block_names}
    block_nonzero = {b: 0 for b in block_names}

    for feat_key, gain_val in gain_scores.items():
        if not feat_key.startswith("f"):
            raise RuntimeError(f"Unexpected feature key format: {feat_key}")
        idx = int(feat_key[1:])
        matched = False
        for b in block_names:
            lo, hi = block_offsets[b]
            if lo <= idx < hi:
                block_gains[b] += float(gain_val)
                if gain_val > 0:
                    block_nonzero[b] += 1
                matched = True
                break
        if not matched:
            raise RuntimeError(f"Feature index {idx} outside all block offsets {block_offsets}")

    total_gain = sum(block_gains.values())
    by_block = {}
    for b in block_names:
        vsize = int(vocab_sizes[b])
        g = block_gains[b]
        by_block[b] = {
            "vocab_size": vsize,
            "total_gain": round(g, 4),
            "pct_of_total_gain": round((100.0 * g / total_gain) if total_gain > 0 else 0.0, 4),
            "nonzero_gain_features": block_nonzero[b],
        }
    return {
        "total_gain": round(total_gain, 4),
        "blocks": by_block,
        "interpretation_note": "XGBoost gain measures training loss reduction on splits and is model-dependent; it does not prove causal environmental impact.",
    }


def holm_adjust(p_values: list[float]) -> list[float]:
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, float(p) * (m - rank))
        running_max = max(running_max, val)
        adjusted[orig_idx] = running_max
    return adjusted


def paired_mcnemar_compare(
    y_true: np.ndarray,
    pred_new: np.ndarray,
    prob_new: np.ndarray,
    pred_ref: np.ndarray,
    prob_ref: np.ndarray,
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
    chi2 = float(((abs(only_new - only_ref) - 1) ** 2) / n_disc) if n_disc > 0 else 0.0
    p_raw = float(binomtest(min(only_new, only_ref), n=n_disc, p=0.5).pvalue) if n_disc > 0 else 1.0
    return {
        "n_rows": int(len(y_true)),
        "new_exact_accuracy": m_new["exact_accuracy"],
        "comp_exact_accuracy": m_ref["exact_accuracy"],
        "delta_exact_accuracy_pp": round((m_new["exact_accuracy"] - m_ref["exact_accuracy"]) * 100.0, 4),
        "delta_macro_f1": round(m_new["macro_f1"] - m_ref["macro_f1"], 6),
        "delta_qwk": round(m_new["qwk"] - m_ref["qwk"], 6),
        "delta_ordinal_mae": round(m_new["ordinal_mae"] - m_ref["ordinal_mae"], 6),
        "mcnemar": {
            "both_correct": both_correct,
            "both_incorrect": both_incorrect,
            "new_correct_comp_wrong": only_new,
            "comp_correct_new_wrong": only_ref,
            "discordant_total": n_disc,
            "chi2_cc": round(chi2, 4),
            "raw_p_value": p_raw,
        },
    }


def _extract_compact_metrics(m: dict[str, Any]) -> dict[str, Any]:
    return {
        "n_samples": m["n_samples"],
        "exact_accuracy": m["exact_accuracy"],
        "adjacent_accuracy_pm1": m["adjacent_accuracy_pm1"],
        "three_tier_accuracy": m["three_tier_accuracy"],
        "macro_precision": m["macro_precision"],
        "macro_recall": m["macro_recall"],
        "macro_f1": m["macro_f1"],
        "weighted_f1": m["weighted_f1"],
        "three_tier_macro_f1": m["three_tier_macro_f1"],
        "ordinal_mae": m["ordinal_mae"],
        "off_by_2_or_more_pct": m["off_by_2_or_more_pct"],
        "qwk": m["qwk"],
        "multiclass_log_loss": m["multiclass_log_loss"],
        "multiclass_brier_score": m["multiclass_brier_score"],
        "ece": m["ece"],
        "per_class": m["per_class"],
        "confusion_matrix_7class_counts": m["confusion_matrix_7class_counts"],
        "confusion_matrix_3tier_counts": m["confusion_matrix_3tier_counts"],
    }


def _prob_df(
    row_ids: np.ndarray,
    y_true: np.ndarray,
    probs: np.ndarray,
    *,
    seed_label: Any,
    split_name: str,
) -> pd.DataFrame:
    preds = probs.argmax(axis=1)
    d: dict[str, Any] = {
        "row_id": row_ids,
        "true_grade": [ORDINAL_TO_LABEL[int(y)] for y in y_true],
        "predicted_grade": [ORDINAL_TO_LABEL[int(p)] for p in preds],
        "true_ordinal": y_true.astype(int),
        "predicted_ordinal": preds.astype(int),
    }
    for i, c in enumerate(CLASSES):
        col = f"prob_{c.replace('-', '_')}"
        d[col] = probs[:, i].astype(np.float64)
    d["max_prob"] = probs.max(axis=1).astype(np.float64)
    d["seed"] = seed_label
    d["split"] = split_name
    d["model_id"] = MODEL_ID
    return pd.DataFrame(d)


def _select_nthread() -> int:
    cores = os.cpu_count() or 4
    return int(max(1, min(cores, 12)))


def _save_e3_m2_calibration_png(ece_bins: list[dict[str, Any]], ece_val: float, title: str, out_path: Path) -> None:
    xs = [b["mean_confidence"] for b in ece_bins if b["count"] > 0]
    ys = [b["accuracy"] for b in ece_bins if b["count"] > 0]
    fig, ax = plt.subplots(figsize=(5.6, 5.0))
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Perfect calibration")
    ax.plot(xs, ys, "o-", color="#059669", linewidth=2, label=f"E3 M2 (ECE={ece_val:.4f})")
    ax.set_xlabel("Mean Predicted Confidence")
    ax.set_ylabel("Empirical Accuracy")
    ax.set_title(title)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="E3 M2 Combined TF-IDF Multiclass XGBoost (C1)")
    parser.add_argument("--eval-only", action="store_true", help="Evaluate already-trained checkpoints from training_progress.json without re-fitting.")
    parser.add_argument("--recorded-pilot-sec", type=float, default=49.83, help="Observed pilot time when finalizing with --eval-only.")
    args = parser.parse_args()

    t_wall0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for sub in ("checkpoints", "metrics", "predictions", "predictions/per_seed", "confusion_matrices", "subgroups", "comparisons"):
        (OUT_DIR / sub).mkdir(parents=True, exist_ok=True)

    nthread = _select_nthread()
    print(f"=== {MODEL_ID} starting | budget={TOTAL_BUDGET_SEC}s (train cutoff={TRAIN_BUDGET_SEC}s) | nthread={nthread} | eval_only={args.eval_only} ===")

    # 1. Verify immutable Strategy A splits
    t_data0 = time.perf_counter()
    tr_df, va_df, te_df, split_info = verify_approved_splits_and_load()
    seen_unseen_masks = load_seen_unseen_masks(te_df)
    y_tr = labels_to_ordinal(tr_df["environmental_score_grade"].tolist())
    y_va = labels_to_ordinal(va_df["environmental_score_grade"].tolist())
    y_te = labels_to_ordinal(te_df["environmental_score_grade"].tolist())
    tr_names = tr_df["product_name_normalized"].tolist()
    va_names = va_df["product_name_normalized"].tolist()
    te_names = te_df["product_name_normalized"].tolist()
    tr_ings = tr_df["ingredients_normalized"].tolist()
    va_ings = va_df["ingredients_normalized"].tolist()
    te_ings = te_df["ingredients_normalized"].tolist()
    t_data = time.perf_counter() - t_data0

    if args.eval_only:
        vec_path = OUT_DIR / "c1_tfidf_vectorizers.joblib"
        prog_path = OUT_DIR / "training_progress.json"
        fdim_path = OUT_DIR / "feature_dimensions.json"
        if not (vec_path.exists() and prog_path.exists() and fdim_path.exists()):
            raise RuntimeError("--eval-only requires saved c1_tfidf_vectorizers.joblib, training_progress.json, and feature_dimensions.json.")
        vectorizers = joblib.load(vec_path)
        feat_meta = json.loads(fdim_path.read_text())
        X_va_f32 = hstack([
            vectorizers["name_word"].transform(va_names),
            vectorizers["name_char"].transform(va_names),
            vectorizers["ingredient_word"].transform(va_ings),
            vectorizers["ingredient_char"].transform(va_ings),
        ], format="csr").astype(np.float32)
        X_te_f32 = hstack([
            vectorizers["name_word"].transform(te_names),
            vectorizers["name_char"].transform(te_names),
            vectorizers["ingredient_word"].transform(te_ings),
            vectorizers["ingredient_char"].transform(te_ings),
        ], format="csr").astype(np.float32)
        mats = {"validation": X_va_f32, "test": X_te_f32}
        t_dm = 0.02

        prog = json.loads(prog_path.read_text())
        completed_seeds = [int(s) for s in prog["completed_seeds"]]
        seed_train_records = list(prog["records"])
        boosters_paths = {s: OUT_DIR / "checkpoints" / f"seed_{s}_model.ubj" for s in completed_seeds}
        prob_cols = [f"prob_{c.replace('-', '_')}" for c in CLASSES]
        val_probs_by_seed = {}
        for s in completed_seeds:
            vdf = pd.read_parquet(OUT_DIR / "predictions" / "per_seed" / f"e3_m2_seed{s}_val.parquet")
            val_probs_by_seed[s] = vdf[prob_cols].to_numpy(dtype=np.float64)
        t_pilot = float(args.recorded_pilot_sec)
        per_round_sec = t_pilot / float(PILOT_ROUNDS)
        projected_seed_sec = per_round_sec * float(MAX_BOOST_ROUNDS) * 1.15
        feasibility_log = {
            "pilot_rounds": PILOT_ROUNDS,
            "pilot_duration_sec": round(t_pilot, 4),
            "per_round_sec": round(per_round_sec, 4),
            "projected_seed0_full_sec_with_15pct_margin": round(projected_seed_sec, 2),
            "train_budget_sec": TRAIN_BUDGET_SEC,
            "pilot_evaluated_test_set": False,
            "feasible_for_seed0": True,
        }
        training_stop_reason = "completed_all_5_seeds" if len(completed_seeds) == 5 else f"partial_{len(completed_seeds)}_of_5"
        k_completed = len(completed_seeds)
        exec_status = "completed" if k_completed == 5 else "runtime_limited"
    else:
        # 2. Fit train-only C1 TF-IDF vectorizers & convert to float32 CSR
        vectorizers, mats, feat_meta = build_c1_vectorizers_and_matrices(
            tr_names, va_names, te_names, tr_ings, va_ings, te_ings,
        )
        joblib.dump(vectorizers, OUT_DIR / "c1_tfidf_vectorizers.joblib")
        (OUT_DIR / "feature_dimensions.json").write_text(json.dumps(feat_meta, indent=2))

        t_dm0 = time.perf_counter()
        dtrain = xgb.DMatrix(mats["train"], label=y_tr, nthread=nthread)
        dval = xgb.DMatrix(mats["validation"], label=y_va, nthread=nthread)
        t_dm = time.perf_counter() - t_dm0
        print(
            f"Features ready: total={feat_meta['vocab_sizes']['total_features']} "
            f"(nw={feat_meta['vocab_sizes']['name_word']}, nc={feat_meta['vocab_sizes']['name_char']}, "
            f"iw={feat_meta['vocab_sizes']['ingredient_word']}, ic={feat_meta['vocab_sizes']['ingredient_char']}) | "
            f"tfidf={feat_meta['tfidf_fit_transform_sec']}s | dmatrix={t_dm:.2f}s"
        )

        # 3. Validation-only 20-round feasibility pilot on Seed 0 (NO test evaluation)
        t_pilot0 = time.perf_counter()
        pilot_params = {**XGB_CORE_PARAMS, "seed": 0, "nthread": nthread}
        pilot_evals: dict[str, Any] = {}
        pilot_booster = xgb.train(
            pilot_params,
            dtrain,
            num_boost_round=PILOT_ROUNDS,
            evals=[(dval, "validation")],
            evals_result=pilot_evals,
            verbose_eval=False,
        )
        t_pilot = time.perf_counter() - t_pilot0
        del pilot_booster

        per_round_sec = t_pilot / float(PILOT_ROUNDS)
        projected_seed_sec = per_round_sec * float(MAX_BOOST_ROUNDS) * 1.15
        elapsed_before_seed0 = time.perf_counter() - t_wall0

        feasibility_log = {
            "pilot_rounds": PILOT_ROUNDS,
            "pilot_duration_sec": round(t_pilot, 4),
            "per_round_sec": round(per_round_sec, 4),
            "projected_seed0_full_sec_with_15pct_margin": round(projected_seed_sec, 2),
            "elapsed_after_pilot_sec": round(elapsed_before_seed0, 2),
            "train_budget_sec": TRAIN_BUDGET_SEC,
            "pilot_evaluated_test_set": False,
            "feasible_for_seed0": bool(elapsed_before_seed0 + projected_seed_sec <= TRAIN_BUDGET_SEC),
        }

        if not feasibility_log["feasible_for_seed0"]:
            report = {
                "execution_status": "feasibility_stopped",
                "reason": (
                    f"Projected seed 0 duration ({projected_seed_sec:.1f}s) plus elapsed ({elapsed_before_seed0:.1f}s) "
                    f"exceeds 50-minute training cutoff ({TRAIN_BUDGET_SEC}s)."
                ),
                "feasibility": feasibility_log,
                "feature_dimensions": feat_meta,
            }
            (OUT_DIR / "runtime_report.json").write_text(json.dumps(report, indent=2))
            raise RuntimeError(report["reason"])

        print(
            f"Pilot ({PILOT_ROUNDS} rounds) took {t_pilot:.2f}s -> {per_round_sec:.3f}s/round "
            f"| projected Seed 0 <= {projected_seed_sec:.1f}s. Starting sequential seed training..."
        )

        # 4. Sequential per-seed training with independent early stopping (NO test eval yet!)
        completed_seeds = []
        seed_train_records = []
        val_probs_by_seed = {}
        boosters_paths = {}
        training_stop_reason = "completed_all_5_seeds"

        est_next_seed_sec = projected_seed_sec
        for seed in SEEDS:
            elapsed_now = time.perf_counter() - t_wall0
            remaining_train = TRAIN_BUDGET_SEC - elapsed_now
            if seed > 0 and est_next_seed_sec > remaining_train:
                training_stop_reason = (
                    f"runtime_guard_before_seed_{seed}: remaining_train_sec={remaining_train:.1f}s < est_seed_sec={est_next_seed_sec:.1f}s"
                )
                print(f"Stopping before seed {seed} to preserve 10-min reserve: {training_stop_reason}")
                break

            t_s0 = time.perf_counter()
            params = {**XGB_CORE_PARAMS, "seed": int(seed), "nthread": nthread}
            evals_res: dict[str, Any] = {}
            booster = xgb.train(
                params,
                dtrain,
                num_boost_round=MAX_BOOST_ROUNDS,
                evals=[(dval, "validation")],
                early_stopping_rounds=EARLY_STOPPING_ROUNDS,
                evals_result=evals_res,
                verbose_eval=False,
            )
            fit_sec = time.perf_counter() - t_s0

            val_mlogloss_curve = evals_res.get("validation", {}).get("mlogloss", [])
            total_rounds_executed = len(val_mlogloss_curve)
            best_iter = int(getattr(booster, "best_iteration", total_rounds_executed - 1))
            best_score = float(getattr(booster, "best_score", val_mlogloss_curve[best_iter]))
            rounds_used = best_iter + 1
            stopped_via = (
                "max_rounds_limit"
                if (total_rounds_executed == MAX_BOOST_ROUNDS and best_iter >= MAX_BOOST_ROUNDS - 1)
                else "early_stopping"
            )
            near_limit_flag = bool(rounds_used >= int(np.ceil(ROUND_SATURATION_FRAC * MAX_BOOST_ROUNDS)))

            ckpt_path = OUT_DIR / "checkpoints" / f"seed_{seed}_model.ubj"
            booster.save_model(ckpt_path)
            boosters_paths[seed] = ckpt_path

            # Save validation probabilities immediately
            t_vi0 = time.perf_counter()
            p_va = np.asarray(booster.predict(dval, iteration_range=(0, rounds_used)), dtype=np.float64)
            val_inf_sec = time.perf_counter() - t_vi0
            validate_probs(p_va, len(y_va))
            val_probs_by_seed[seed] = p_va
            pred_va = p_va.argmax(axis=1)
            m_va = compute_all_metrics(y_va, pred_va, p_va)

            _prob_df(
                va_df["row_id"].to_numpy(dtype=np.int64),
                y_va,
                p_va,
                seed_label=seed,
                split_name="validation",
            ).to_parquet(OUT_DIR / "predictions" / "per_seed" / f"e3_m2_seed{seed}_val.parquet", index=False)

            completed_seeds.append(seed)
            seed_rec = {
                "seed": seed,
                "fit_sec": round(fit_sec, 4),
                "val_inf_sec": round(val_inf_sec, 4),
                "peak_rss_mb": round(max(peak_rss_mb(), max((float(r.get("peak_rss_mb", 0.0)) for r in seed_train_records), default=0.0)), 2),
                "best_iteration_0_indexed": best_iter,
                "best_n_estimators": rounds_used,
                "total_rounds_executed": total_rounds_executed,
                "stopped_via": stopped_via,
                "near_round_limit_saturation_90pct": near_limit_flag,
                "best_val_mlogloss": best_score,
                "val_exact_accuracy": m_va["exact_accuracy"],
                "val_adjacent_accuracy_pm1": m_va["adjacent_accuracy_pm1"],
                "val_three_tier_accuracy": m_va["three_tier_accuracy"],
                "val_macro_f1": m_va["macro_f1"],
                "val_weighted_f1": m_va["weighted_f1"],
                "val_ordinal_mae": m_va["ordinal_mae"],
                "val_qwk": m_va["qwk"],
            }
            seed_train_records.append(seed_rec)

            # Update runtime estimate from completed seeds with 15% safety buffer
            est_next_seed_sec = max(r["fit_sec"] for r in seed_train_records) * 1.15
            (OUT_DIR / "training_progress.json").write_text(
                json.dumps({"completed_seeds": completed_seeds, "records": seed_train_records}, indent=2)
            )
            print(
                f"  Seed {seed} done in {fit_sec:.1f}s | best_iter={best_iter} ({rounds_used}/{MAX_BOOST_ROUNDS}) | "
                f"val_mlogloss={best_score:.4f} | val_acc={m_va['exact_accuracy']*100:.2f}% | val_f1={m_va['macro_f1']:.4f}"
            )
            del booster

        k_completed = len(completed_seeds)
        if k_completed == 0:
            raise RuntimeError("No seeds completed during training.")
        exec_status = "completed" if k_completed == 5 else "runtime_limited"

    # 5. Post-training test evaluation (STRICTLY AFTER stopping decision)
    print(f"Training phase finished ({k_completed}/5 seeds). Starting test evaluation & statistical comparisons...")
    t_eval0 = time.perf_counter()
    dtest = xgb.DMatrix(mats["test"], label=y_te, nthread=nthread)
    te_ids = te_df["row_id"].to_numpy(dtype=np.int64)

    test_probs_by_seed: dict[int, np.ndarray] = {}
    per_seed_full_reports: list[dict[str, Any]] = []
    agg_gain_scores: dict[str, float] = {}

    for rec in seed_train_records:
        seed = int(rec["seed"])
        rounds_used = int(rec["best_n_estimators"])
        booster = xgb.Booster()
        booster.load_model(boosters_paths[seed])

        t_ti0 = time.perf_counter()
        p_te = np.asarray(booster.predict(dtest, iteration_range=(0, rounds_used)), dtype=np.float64)
        test_inf_sec = time.perf_counter() - t_ti0
        validate_probs(p_te, len(y_te))
        test_probs_by_seed[seed] = p_te

        _prob_df(te_ids, y_te, p_te, seed_label=seed, split_name="test").to_parquet(
            OUT_DIR / "predictions" / "per_seed" / f"e3_m2_seed{seed}_test.parquet", index=False,
        )

        pred_te = p_te.argmax(axis=1)
        m_te = compute_all_metrics(y_te, pred_te, p_te)
        seed_gain = booster.get_score(importance_type="gain")
        for fk, gv in seed_gain.items():
            agg_gain_scores[fk] = agg_gain_scores.get(fk, 0.0) + float(gv) / float(k_completed)

        per_seed_full_reports.append({
            **rec,
            "test_inf_sec": round(test_inf_sec, 4),
            "test_metrics": _extract_compact_metrics(m_te),
        })
        del booster

    # Level B: Mean +/- std across completed k seeds
    metric_names_summary = [
        "exact_accuracy",
        "adjacent_accuracy_pm1",
        "three_tier_accuracy",
        "macro_f1",
        "weighted_f1",
        "ordinal_mae",
        "off_by_2_or_more_pct",
        "qwk",
        "multiclass_log_loss",
        "multiclass_brier_score",
        "ece",
    ]
    seed_summary_stats: dict[str, dict[str, float]] = {}
    for mk in metric_names_summary:
        vals = [float(r["test_metrics"][mk]) for r in per_seed_full_reports]
        arr = np.asarray(vals, dtype=np.float64)
        seed_summary_stats[mk] = {
            "mean": float(arr.mean()),
            "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
        }

    # Level C: Probability-averaged ensemble (or single seed if k==1)
    if k_completed >= 2:
        p_va_primary = np.mean([val_probs_by_seed[s] for s in completed_seeds], axis=0)
        p_te_primary = np.mean([test_probs_by_seed[s] for s in completed_seeds], axis=0)
        primary_label = f"{k_completed}-seed probability ensemble ({k_completed} of 5)"
        is_ensemble = True
    else:
        only_s = completed_seeds[0]
        p_va_primary = val_probs_by_seed[only_s]
        p_te_primary = test_probs_by_seed[only_s]
        primary_label = f"Single seed ({only_s}) — 1 of 5 completed (not an ensemble)"
        is_ensemble = False

    validate_probs(p_va_primary, len(y_va))
    validate_probs(p_te_primary, len(y_te))
    pred_va_primary = p_va_primary.argmax(axis=1)
    pred_te_primary = p_te_primary.argmax(axis=1)

    m_va_primary = compute_all_metrics(y_va, pred_va_primary, p_va_primary)
    m_te_primary = compute_all_metrics(y_te, pred_te_primary, p_te_primary)
    boot_full = compute_bootstrap_cis(
        y_te, pred_te_primary, p_te_primary, n_resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED,
    )

    primary_test_df = _prob_df(te_ids, y_te, p_te_primary, seed_label=",".join(map(str, completed_seeds)), split_name="test")
    primary_test_df.to_parquet(OUT_DIR / "predictions" / "e3_m2_test_predictions.parquet", index=False)
    primary_test_df.to_csv(OUT_DIR / "predictions" / "e3_m2_test_predictions.csv", index=False)

    primary_val_df = _prob_df(va_df["row_id"].to_numpy(dtype=np.int64), y_va, p_va_primary, seed_label=",".join(map(str, completed_seeds)), split_name="validation")
    primary_val_df.to_parquet(OUT_DIR / "predictions" / "e3_m2_validation_predictions.parquet", index=False)

    # Confusion matrices & calibration plots
    save_cm_png(np.asarray(m_te_primary["confusion_matrix_7class_counts"]), DISPLAY_CLASSES, f"E3 M2 ({primary_label}) — 7-Class CM", OUT_DIR / "confusion_matrices" / "full_test_cm_7class.png", normalize=False)
    save_cm_png(np.asarray(m_te_primary["confusion_matrix_7class_counts"]), DISPLAY_CLASSES, f"E3 M2 ({primary_label}) — 7-Class CM (%)", OUT_DIR / "confusion_matrices" / "full_test_cm_7class_norm.png", normalize=True)
    _save_e3_m2_calibration_png(
        m_te_primary["calibration_spec"]["ece_bins"],
        m_te_primary["ece"],
        f"E3 M2 ({primary_label}) — 10-Bin Test Calibration",
        OUT_DIR / "confusion_matrices" / "full_test_calibration.png",
    )

    # 6. Canonical seen/unseen + missing-modality + organic-cue subgroup analysis
    def _eval_subgroup(mask: np.ndarray, *, do_boot: bool) -> dict[str, Any]:
        n_sub = int(mask.sum())
        if n_sub == 0:
            return {"n_samples": 0, "descriptive_underpowered_lt50": True, "note": "0 rows in subgroup."}
        ys = y_te[mask]
        yp = pred_te_primary[mask]
        pr = p_te_primary[mask]
        m = compute_all_metrics(ys, yp, pr)
        correct_cnt = int(np.sum(ys == yp))
        out = {
            "n_samples": n_sub,
            "correct_count": correct_cnt,
            "descriptive_underpowered_lt50": bool(n_sub < SMALL_SUBGROUP_THRESHOLD),
            **_extract_compact_metrics(m),
        }
        if do_boot and n_sub >= SMALL_SUBGROUP_THRESHOLD:
            out["bootstrap_95_ci"] = compute_bootstrap_cis(ys, yp, pr, n_resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED)
        return out

    key_unseen_mask = seen_unseen_masks["key_unseen_4650"]
    key_seen_plus_empty_mask = seen_unseen_masks["key_seen_plus_empty_2176"]
    key_seen_nonempty_mask = seen_unseen_masks["key_seen_nonempty_2154"]
    empty_name_mask = seen_unseen_masks["empty_name_22"]
    te_empty_ing_mask = np.array([i == "" for i in te_ings], dtype=bool)
    te_both_empty_mask = empty_name_mask & te_empty_ing_mask

    seen_eval = _eval_subgroup(key_seen_plus_empty_mask, do_boot=True)
    unseen_eval = _eval_subgroup(key_unseen_mask, do_boot=True)
    weighted_sum_acc = (seen_eval["correct_count"] + unseen_eval["correct_count"]) / float(len(y_te))

    subgroup_analysis: dict[str, Any] = {
        "canonical_key_complement": {
            "definition": "Canonical product_name_key partition matching E3 M1 (4,650 unseen vs 2,176 seen+empty).",
            "name_seen_plus_empty": seen_eval,
            "name_unseen_4650": unseen_eval,
            "weighted_accuracy_verification": {
                "seen_plus_empty_correct": seen_eval["correct_count"],
                "unseen_4650_correct": unseen_eval["correct_count"],
                "total_correct": int(np.sum(y_te == pred_te_primary)),
                "total_rows": int(len(y_te)),
                "weighted_accuracy": weighted_sum_acc,
                "saved_full_test_accuracy": m_te_primary["exact_accuracy"],
                "exact_match": abs(weighted_sum_acc - m_te_primary["exact_accuracy"]) < 1e-12,
            },
        },
        "canonical_key_three_way": {
            "name_seen_nonempty_2154": _eval_subgroup(key_seen_nonempty_mask, do_boot=True),
            "name_unseen_4650": unseen_eval,
            "empty_name_22": _eval_subgroup(empty_name_mask, do_boot=False),
        },
        "missing_modality": {
            "empty_name": _eval_subgroup(empty_name_mask, do_boot=False),
            "empty_ingredients": _eval_subgroup(te_empty_ing_mask, do_boot=False),
            "both_empty": _eval_subgroup(te_both_empty_mask, do_boot=False),
        },
    }
    if "exact_seen_1638" in seen_unseen_masks and "exact_unseen_5188" in seen_unseen_masks:
        subgroup_analysis["secondary_exact_normalized_complement"] = {
            "note": "Secondary definition only (case-sensitive product_name_normalized 1,638 seen / 5,188 unseen); not directly comparable to canonical 4,650 unseen.",
            "name_seen_1638": _eval_subgroup(seen_unseen_masks["exact_seen_1638"], do_boot=True),
            "name_unseen_5188": _eval_subgroup(seen_unseen_masks["exact_unseen_5188"], do_boot=True),
        }

    # Organic cue subgroup (exact E2 M1 / E3 M1 regex over product_name_normalized + ingredients_normalized)
    org_tr_name = np.array([has_organic_cue(t) for t in tr_names], dtype=bool)
    org_va_name = np.array([has_organic_cue(t) for t in va_names], dtype=bool)
    org_te_name = np.array([has_organic_cue(t) for t in te_names], dtype=bool)
    org_te_ing = np.array([has_organic_cue(t) for t in te_ings], dtype=bool)
    org_te_either = org_te_name | org_te_ing

    organic_audit = {
        "description": "Lexical organic/biological cues matched via exact E3 M1 regex (not certification proof).",
        "cue_terms": ORGANIC_CUE_TERMS,
        "prevalence": {
            "train_product_name": {"count": int(org_tr_name.sum()), "pct": round(100.0 * org_tr_name.mean(), 4)},
            "validation_product_name": {"count": int(org_va_name.sum()), "pct": round(100.0 * org_va_name.mean(), 4)},
            "test_product_name": {"count": int(org_te_name.sum()), "pct": round(100.0 * org_te_name.mean(), 4)},
            "test_ingredients": {"count": int(org_te_ing.sum()), "pct": round(100.0 * org_te_ing.mean(), 4)},
            "test_either_modality": {"count": int(org_te_either.sum()), "pct": round(100.0 * org_te_either.mean(), 4)},
        },
        "by_product_name_cue": {
            "present": _eval_subgroup(org_te_name, do_boot=True),
            "absent": _eval_subgroup(~org_te_name, do_boot=True),
        },
        "by_either_modality_cue": {
            "present": _eval_subgroup(org_te_either, do_boot=True),
            "absent": _eval_subgroup(~org_te_either, do_boot=True),
        },
    }

    # 7. Gain feature importance mapped by exact block offsets
    gain_importance = map_gain_by_block(
        agg_gain_scores, feat_meta["block_offsets"], feat_meta["vocab_sizes"],
    )

    # 8. Paired McNemar + Holm comparisons against E1 XGBoost, E2 M2, E3 M1 C1
    prob_cols = [f"prob_{c.replace('-', '_')}" for c in CLASSES]

    def _load_prob_aligned(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        aligned = df.set_index("row_id").loc[te_ids].reset_index()
        pr = aligned[prob_cols].to_numpy(dtype=np.float64)
        return pr.argmax(axis=1), pr

    comp_sources: list[tuple[str, str, str, tuple[np.ndarray, np.ndarray] | None]] = []

    # E1 XGBoost 5-seed ensemble from saved seed_0..4 parquets
    e1_seed_files = [E1_XGB_TEST_DIR / f"seed_{s}.parquet" for s in range(5)]
    if all(p.exists() for p in e1_seed_files):
        e1_probs_list = []
        for p in e1_seed_files:
            _, pr = _load_prob_aligned(pd.read_parquet(p))
            e1_probs_list.append(pr)
        e1_ens_prob = np.mean(e1_probs_list, axis=0)
        comp_sources.append((
            "vs_E1_XGBoost_5SeedEnsemble",
            "differing_config_e1_froze_200_rounds_ingredients_only",
            "E1 XGBoost (5-seed ensemble averaged from saved seed_0..4 parquets)",
            (e1_ens_prob.argmax(axis=1), e1_ens_prob),
        ))
    else:
        comp_sources.append(("vs_E1_XGBoost_5SeedEnsemble", "unavailable", "Missing E1 XGBoost seed parquets", None))

    if E2_M2_PRED_PATH.exists():
        comp_sources.append((
            "vs_E2_M2_XGBoost",
            "differing_config_e2_used_250_rounds_name_only",
            "E2 M2 Product-Only XGBoost (5-seed ensemble, max 250 rounds)",
            _load_prob_aligned(pd.read_parquet(E2_M2_PRED_PATH)),
        ))
    else:
        comp_sources.append(("vs_E2_M2_XGBoost", "unavailable", f"Missing {E2_M2_PRED_PATH}", None))

    if E3_M1_C1_PRED_PATH.exists():
        comp_sources.append((
            "vs_E3_M1_C1_LogReg",
            "exploratory_cross_family_linear_vs_tree",
            "E3 M1 C1 TF-IDF Logistic Regression (exploratory cross-family)",
            _load_prob_aligned(pd.read_parquet(E3_M1_C1_PRED_PATH)),
        ))
    else:
        comp_sources.append(("vs_E3_M1_C1_LogReg", "unavailable", f"Missing {E3_M1_C1_PRED_PATH}", None))

    full_paired: dict[str, Any] = {}
    unseen_paired: dict[str, Any] = {}
    unavailable_comps: list[dict[str, str]] = []
    full_p_list: list[tuple[str, float]] = []
    unseen_p_list: list[tuple[str, float]] = []

    for key, comp_cls, desc, loaded in comp_sources:
        if loaded is None:
            unavailable_comps.append({"key": key, "reason": desc})
            continue
        rp, rpr = loaded
        rf = paired_mcnemar_compare(y_te, pred_te_primary, p_te_primary, rp, rpr)
        rf["comparison_class"] = comp_cls
        rf["description"] = desc
        full_paired[key] = rf
        full_p_list.append((key, rf["mcnemar"]["raw_p_value"]))

        ru = paired_mcnemar_compare(
            y_te[key_unseen_mask],
            pred_te_primary[key_unseen_mask],
            p_te_primary[key_unseen_mask],
            rp[key_unseen_mask],
            rpr[key_unseen_mask],
        )
        ru["comparison_class"] = comp_cls
        ru["description"] = desc
        unseen_paired[key] = ru
        unseen_p_list.append((key, ru["mcnemar"]["raw_p_value"]))

    for (key, _), adj_p in zip(full_p_list, holm_adjust([p for _, p in full_p_list])):
        full_paired[key]["mcnemar"]["holm_adjusted_p_value"] = adj_p
    for (key, _), adj_p in zip(unseen_p_list, holm_adjust([p for _, p in unseen_p_list])):
        unseen_paired[key]["mcnemar"]["holm_adjusted_p_value"] = adj_p

    # Also compute descriptive validation-only modality permutation importance ONLY if ample time (>= 15 min) remains
    t_eval_done = time.perf_counter()
    recorded_train_elapsed = (
        t_data
        + float(feat_meta["tfidf_fit_transform_sec"])
        + float(feat_meta["float32_cast_sec"])
        + t_dm
        + t_pilot
        + sum(r["fit_sec"] for r in seed_train_records)
    )
    current_elapsed = (recorded_train_elapsed + (t_eval_done - t_eval0)) if args.eval_only else (t_eval_done - t_wall0)
    remaining_total = TOTAL_BUDGET_SEC - current_elapsed
    val_perm_importance: dict[str, Any] = {"executed": False}
    if remaining_total >= 15 * 60:
        t_perm0 = time.perf_counter()
        rng_perm = np.random.default_rng(42)
        nw_end = feat_meta["block_offsets"]["name_char"][1]
        total_cols = feat_meta["vocab_sizes"]["total_features"]
        base_val_f1 = m_va_primary["macro_f1"]
        base_val_acc = m_va_primary["exact_accuracy"]

        # Load boosters once for validation permutation across completed seeds
        loaded_boosters = []
        for rec in seed_train_records:
            b = xgb.Booster()
            b.load_model(boosters_paths[int(rec["seed"])])
            loaded_boosters.append((b, int(rec["best_n_estimators"])))

        block_drops = {}
        X_va_orig = mats["validation"]
        for bname, (c_lo, c_hi) in [("name_block", (0, nw_end)), ("ingredient_block", (nw_end, total_cols))]:
            perm_idx = rng_perm.permutation(X_va_orig.shape[0])
            left = X_va_orig[:, :c_lo] if c_lo > 0 else None
            mid = X_va_orig[perm_idx, c_lo:c_hi]
            right = X_va_orig[:, c_hi:] if c_hi < total_cols else None
            parts = [p for p in (left, mid, right) if p is not None]
            X_perm = hstack(parts, format="csr").astype(np.float32)
            dval_perm = xgb.DMatrix(X_perm, label=y_va, nthread=nthread)
            p_perm = np.mean(
                [b.predict(dval_perm, iteration_range=(0, r)) for b, r in loaded_boosters],
                axis=0,
            )
            mp = compute_all_metrics(y_va, p_perm.argmax(axis=1), p_perm)
            block_drops[bname] = {
                "val_exact_accuracy": mp["exact_accuracy"],
                "val_exact_accuracy_drop": round(base_val_acc - mp["exact_accuracy"], 6),
                "val_macro_f1": mp["macro_f1"],
                "val_macro_f1_drop": round(base_val_f1 - mp["macro_f1"], 6),
            }
        for b, _ in loaded_boosters:
            del b
        val_perm_importance = {
            "executed": True,
            "duration_sec": round(time.perf_counter() - t_perm0, 3),
            "base_val_exact_accuracy": base_val_acc,
            "base_val_macro_f1": base_val_f1,
            "blocks": block_drops,
            "note": "Computed strictly on validation split using fixed seed=42; never used for tuning or feature selection.",
        }
    else:
        val_perm_importance = {
            "executed": False,
            "reason": f"Skipped to preserve time reserve (remaining={remaining_total:.1f}s < 900s).",
        }

    t_eval_sec = time.perf_counter() - t_eval0
    total_elapsed_sec = (
        t_data
        + float(feat_meta["tfidf_fit_transform_sec"])
        + float(feat_meta["float32_cast_sec"])
        + t_dm
        + t_pilot
        + sum(r["fit_sec"] for r in seed_train_records)
        + t_eval_sec
    ) if args.eval_only else (time.perf_counter() - t_wall0)

    paired_comparisons = {
        "full_test": {"n_comparisons_in_holm_family": len(full_p_list), "comparisons": full_paired},
        "canonical_unseen_4650": {"n_comparisons_in_holm_family": len(unseen_p_list), "comparisons": unseen_paired},
        "unavailable_comparisons": unavailable_comps,
    }

    runtime_report = {
        "execution_status": exec_status,
        "training_stop_reason": training_stop_reason,
        "completed_seeds": completed_seeds,
        "k_completed_of_5": k_completed,
        "total_elapsed_sec": round(total_elapsed_sec, 3),
        "stage_timings_sec": {
            "data_load_and_verify": round(t_data, 3),
            "tfidf_fit_transform": feat_meta["tfidf_fit_transform_sec"],
            "float32_cast": feat_meta["float32_cast_sec"],
            "dmatrix_build": round(t_dm, 3),
            "pilot_20_rounds": round(t_pilot, 3),
            "seed_training_sum": round(sum(r["fit_sec"] for r in seed_train_records), 3),
            "evaluation_and_saving": round(t_eval_sec, 3),
        },
        "peak_rss_mb": round(max(peak_rss_mb(), max((float(r.get("peak_rss_mb", 0.0)) for r in seed_train_records), default=0.0)), 2),
        "nthread": nthread,
        "feasibility": feasibility_log,
    }

    config_record = {
        "model_id": MODEL_ID,
        "experiment_id": "E3 / Model 2",
        "split_strategy": split_info["strategy"],
        "split_hashes": split_info["hashes"],
        "c1_representation_only": True,
        "c2_evaluated": False,
        "input_columns": ["product_name_normalized", "ingredients_normalized"],
        "target_column": "environmental_score_grade",
        "classes": CLASSES,
        "vocabulary_caps": {
            "name_word": 15000,
            "name_char": 15000,
            "ingredient_word": 15000,
            "ingredient_char": 15000,
            "source_rule": "E2 M2 caps for product_name blocks; E1 XGBoostBaseline caps for ingredients blocks.",
        },
        "xgb_config_selected_from": "E1 XGBoostBaseline (max_n_estimators=200), modified per E3 M2 spec to run independent per-seed early stopping (25 rounds) across all seeds instead of freezing seed 0 iterations.",
        "e2_m2_difference_note": "E2 M2 used max_n_estimators=250 with early_stopping_rounds=25 on 30,000 name features; E1 XGBoostBaseline used max_n_estimators=200 with frozen rounds for seeds 1..4 on 30,000 ingredient features.",
        "xgb_params": {
            **XGB_CORE_PARAMS,
            "max_n_estimators": MAX_BOOST_ROUNDS,
            "early_stopping_rounds": EARLY_STOPPING_ROUNDS,
            "nthread": nthread,
        },
        "seeds_requested": SEEDS,
        "seeds_completed": completed_seeds,
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "xgboost": xgb.__version__,
            "scikit_learn": sklearn.__version__,
            "scipy": scipy.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }

    summary = {
        "model_name": "E3 Model 2 — Combined Product Name + Ingredients TF-IDF Multiclass XGBoost (C1)",
        "experiment_id": "E3 / Model 2",
        "execution_status": exec_status,
        "evaluation_label": primary_label,
        "is_ensemble": is_ensemble,
        "k_completed_of_5": k_completed,
        "completed_seeds": completed_seeds,
        "split_strategy": split_info["strategy"],
        "split_verification": split_info,
        "config": config_record,
        "feature_dimensions": feat_meta,
        "runtime_report": runtime_report,
        "per_seed_runs": per_seed_full_reports,
        "seed_summary_stats": {
            "k_completed_of_5": k_completed,
            "summary_label": f"{k_completed}-of-5 seed mean ± std",
            "metrics": seed_summary_stats,
        },
        "validation_primary_metrics": _extract_compact_metrics(m_va_primary),
        "full_test_metrics": {
            **_extract_compact_metrics(m_te_primary),
            "correct_count": int(np.sum(y_te == pred_te_primary)),
            "bootstrap_95_ci": boot_full,
        },
        "subgroup_analysis": subgroup_analysis,
        "organic_cue_audit": organic_audit,
        "feature_importance": gain_importance,
        "validation_permutation_importance": val_perm_importance,
        "paired_comparisons": paired_comparisons,
    }

    # Save structured artifacts
    (OUT_DIR / "config_e3_m2.yaml").write_text(yaml.safe_dump(config_record, sort_keys=False))
    (OUT_DIR / "runtime_report.json").write_text(json.dumps(runtime_report, indent=2))
    (OUT_DIR / "metrics" / "per_seed_metrics.json").write_text(json.dumps(per_seed_full_reports, indent=2))
    (OUT_DIR / "metrics" / "seed_summary.json").write_text(json.dumps(summary["seed_summary_stats"], indent=2))
    (OUT_DIR / "metrics" / "full_test_metrics.json").write_text(json.dumps(summary["full_test_metrics"], indent=2))
    (OUT_DIR / "metrics" / "validation_metrics.json").write_text(json.dumps(summary["validation_primary_metrics"], indent=2))
    (OUT_DIR / "subgroups" / "seen_unseen_and_missing_modality.json").write_text(json.dumps(subgroup_analysis, indent=2))
    (OUT_DIR / "subgroups" / "organic_cue_audit.json").write_text(json.dumps(organic_audit, indent=2))
    (OUT_DIR / "comparisons" / "paired_comparisons.json").write_text(json.dumps(paired_comparisons, indent=2))
    (OUT_DIR / "feature_importance_by_block.json").write_text(json.dumps(gain_importance, indent=2))
    (OUT_DIR / "e3_m2_summary.json").write_text(json.dumps(summary, indent=2))

    # Write concise human-readable markdown report
    ft = summary["full_test_metrics"]
    cu = subgroup_analysis["canonical_key_complement"]["name_unseen_4650"]
    cs = subgroup_analysis["canonical_key_complement"]["name_seen_plus_empty"]
    md_lines = [
        f"# E3 M2 — Combined Name + Ingredients TF-IDF Multiclass XGBoost ({primary_label})",
        "",
        f"- **Status:** `{exec_status}` (`{k_completed}/5` seeds completed; `{training_stop_reason}`)",
        f"- **Runtime:** `{total_elapsed_sec:.1f}s` total (`nthread={nthread}`, peak RSS `{peak_rss_mb():.1f} MB`)",
        f"- **C1 Features:** `{feat_meta['vocab_sizes']['total_features']:,}` (`name_word={feat_meta['vocab_sizes']['name_word']:,}`, `name_char={feat_meta['vocab_sizes']['name_char']:,}`, `ingredient_word={feat_meta['vocab_sizes']['ingredient_word']:,}`, `ingredient_char={feat_meta['vocab_sizes']['ingredient_char']:,}`)",
        f"- **Full Test ({ft['n_samples']:,}):** Exact Acc `{ft['exact_accuracy']*100:.2f}%` (95% CI `[{boot_full['exact_accuracy']['ci_95_low']*100:.2f}%, {boot_full['exact_accuracy']['ci_95_high']*100:.2f}%]`), Adj ±1 `{ft['adjacent_accuracy_pm1']*100:.2f}%`, 3-Tier `{ft['three_tier_accuracy']*100:.2f}%`, Macro-F1 `{ft['macro_f1']:.4f}`, QWK `{ft['qwk']:.4f}`, MAE `{ft['ordinal_mae']:.4f}`",
        f"- **Canonical Seen+Empty ({cs['n_samples']:,}) / Unseen ({cu['n_samples']:,}):** `{cs['exact_accuracy']*100:.2f}%` (`{cs['correct_count']}`) vs `{cu['exact_accuracy']*100:.2f}%` (`{cu['correct_count']}`)",
    ]
    (OUT_DIR / "experiment_report.md").write_text("\n".join(md_lines) + "\n")
    print(f"=== {MODEL_ID} completed in {total_elapsed_sec:.1f}s | Full Test Exact Acc = {ft['exact_accuracy']*100:.2f}% ===")


if __name__ == "__main__":
    main()
