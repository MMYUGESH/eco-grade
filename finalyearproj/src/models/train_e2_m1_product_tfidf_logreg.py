"""Phase 2A — E2 / Model 1: Product-Only TF-IDF + Multinomial Logistic Regression.

Strictly trains and evaluates ONLY E2 Model 1 using `product_name_normalized`
(Unicode NFC preserved) on the approved Strategy A (`A_conservative`) split,
saving all artifacts under:
`finalyearproj/results/phase2a/e2_m1_product_tfidf_logreg/`.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import resource
import sys
import time
import unicodedata
import warnings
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
import yaml
from scipy.sparse import csr_matrix, hstack
from scipy.stats import binomtest
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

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

SPLITS_DIR = BASE_DIR / "data" / "splits"
APPROVAL_PATH = BASE_DIR / "results" / "audit" / "checkpoint3_2" / "primary_split_approval.json"
NAME_UNSEEN_AUDIT_PATH = BASE_DIR / "results" / "audit" / "name_unseen_test.json"
NAME_UNSEEN_PARQUET_PATH = SPLITS_DIR / "test_name_unseen.parquet"
E1_M1_PRED_PATH = BASE_DIR / "results" / "phase2a" / "e1_m1_ingredients" / "predictions" / "m1_test_predictions.parquet"
E1_M1_METRICS_PATH = BASE_DIR / "results" / "phase2a" / "e1_m1_ingredients" / "metrics" / "m1_test_metrics.json"
OUT_DIR = BASE_DIR / "results" / "phase2a" / "e2_m1_product_tfidf_logreg"

ALLOWED_INPUT_COLUMN = "product_name_normalized"
TARGET_COLUMN = "environmental_score_grade"
READ_COLUMNS = ["row_id", ALLOWED_INPUT_COLUMN, TARGET_COLUMN]

C_GRID: list[float] = [0.01, 0.1, 1.0, 10.0]
SOLVER = "saga"
SOLVER_SEED = 0
INITIAL_MAX_ITER = 1000
RERUN_MAX_ITER = 3000
BOOTSTRAP_SEED = 42
BOOTSTRAP_RESAMPLES = 1000
MODEL_ID = "E2_M1_Product_TFIDF_LogReg"

# Unicode-aware organic/biological cue expressions (strictly textual cues, not certification proof).
ORGANIC_CUE_TERMS: list[str] = [
    "agriculture biologique",
    "issu de l'agriculture biologique",
    "issue de l'agriculture biologique",
    "biologiques",
    "biologique",
    "bio",
    "organic",
    "biologisch",
    "biologische",
    "biologischer",
    "biologisches",
    "ökologisch",
    "ökologische",
    "öko",
    "ecológico",
    "ecológica",
    "ecologico",
    "ecologica",
    "orgánico",
    "orgánica",
    "organico",
    "organica",
]


def _compile_organic_pattern() -> re.Pattern[str]:
    sorted_terms = sorted(ORGANIC_CUE_TERMS, key=len, reverse=True)
    escaped = [re.escape(t) for t in sorted_terms]
    # Unicode word boundaries so 'bio' matches 'bio' / 'bio.' / 'yaourt bio', not 'biotin' or 'antibiotic'.
    return re.compile(r"(?<!\w)(?:" + "|".join(escaped) + r")(?!\w)", flags=re.IGNORECASE | re.UNICODE)


ORGANIC_PATTERN = _compile_organic_pattern()


def has_organic_cue(text: str) -> bool:
    return bool(ORGANIC_PATTERN.search(text or ""))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_row_ids(row_ids: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(row_ids, dtype=np.int64).tobytes()).hexdigest()


def sparse_nbytes(mat: csr_matrix) -> int:
    return int(mat.data.nbytes + mat.indices.nbytes + mat.indptr.nbytes)


def peak_rss_mb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return float(rss) / (1024.0 * 1024.0 if sys.platform == "darwin" else 1024.0)


def normalize_product_name(val: Any) -> str:
    """Normalize missing/whitespace-only product names while strictly preserving Unicode NFC and accents."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return ""
    s = unicodedata.normalize("NFC", str(val))
    s = " ".join(s.split())
    return s


def prepare_product_name_texts(df: pd.DataFrame) -> tuple[list[str], dict[str, Any]]:
    """Extract only `product_name_normalized`, verify Unicode NFC, and audit missing/empty counts."""
    assert list(df.columns) == READ_COLUMNS or set(df.columns).issubset(set(READ_COLUMNS)), (
        f"Unexpected columns loaded: {list(df.columns)}"
    )
    raw_series = df[ALLOWED_INPUT_COLUMN]
    missing_na = int(raw_series.isna().sum())
    non_na_empty_before = 0
    texts: list[str] = []
    non_nfc_after = 0
    with_non_ascii = 0

    for val in raw_series.tolist():
        is_na = val is None or (isinstance(val, float) and np.isnan(val))
        norm = normalize_product_name(val)
        if not is_na and norm == "":
            non_na_empty_before += 1
        if norm != unicodedata.normalize("NFC", norm):
            non_nfc_after += 1
        if any(ord(ch) > 127 for ch in norm):
            with_non_ascii += 1
        texts.append(norm)

    total_empty = sum(1 for t in texts if t == "")
    stats = {
        "n_rows": len(texts),
        "missing_na_count": missing_na,
        "empty_non_na_count": non_na_empty_before,
        "total_empty_count": total_empty,
        "empty_pct": round(total_empty / len(texts) * 100.0, 4),
        "non_nfc_after_count": non_nfc_after,
        "rows_with_non_ascii_accents": with_non_ascii,
    }
    return texts, stats


def build_tfidf_features(
    tr_texts: list[str],
    va_texts: list[str],
    te_texts: list[str],
) -> tuple[TfidfVectorizer, TfidfVectorizer, csr_matrix, csr_matrix, csr_matrix, dict[str, Any]]:
    """Fit train-only Word (1,2) and Char (3,5) TF-IDF vectorizers and sparse-hstack matrices."""
    t0 = time.perf_counter()
    word_vec = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        min_df=2,
        max_df=1.0,
        sublinear_tf=True,
        lowercase=True,
        strip_accents=None,
        dtype=np.float64,
    )
    char_vec = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=2,
        max_df=1.0,
        sublinear_tf=True,
        lowercase=True,
        strip_accents=None,
        dtype=np.float64,
    )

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
        "word_tfidf": {
            "analyzer": "word",
            "ngram_range": [1, 2],
            "min_df": 2,
            "max_df": 1.0,
            "sublinear_tf": True,
            "lowercase": True,
            "strip_accents": None,
            "dtype": "float64",
            "max_features": None,
            "vocab_size": int(len(word_vec.vocabulary_)),
        },
        "char_tfidf": {
            "analyzer": "char_wb",
            "ngram_range": [3, 5],
            "min_df": 2,
            "max_df": 1.0,
            "sublinear_tf": True,
            "lowercase": True,
            "strip_accents": None,
            "dtype": "float64",
            "max_features": None,
            "vocab_size": int(len(char_vec.vocabulary_)),
        },
        "combined_features": int(X_tr.shape[1]),
        "matrices": {
            "train": {"shape": list(X_tr.shape), "dtype": str(X_tr.dtype), "nnz": int(X_tr.nnz), "nbytes": sparse_nbytes(X_tr), "mb": round(sparse_nbytes(X_tr) / (1024.0 * 1024.0), 3)},
            "validation": {"shape": list(X_va.shape), "dtype": str(X_va.dtype), "nnz": int(X_va.nnz), "nbytes": sparse_nbytes(X_va), "mb": round(sparse_nbytes(X_va) / (1024.0 * 1024.0), 3)},
            "test": {"shape": list(X_te.shape), "dtype": str(X_te.dtype), "nnz": int(X_te.nnz), "nbytes": sparse_nbytes(X_te), "mb": round(sparse_nbytes(X_te) / (1024.0 * 1024.0), 3)},
        },
    }
    return word_vec, char_vec, X_tr, X_va, X_te, meta


def _fit_once(X_tr: csr_matrix, y_tr: np.ndarray, *, c_val: float, max_iter: int) -> tuple[LogisticRegression, dict[str, Any]]:
    clf = LogisticRegression(
        C=c_val,
        solver=SOLVER,
        penalty="l2",
        class_weight=None,
        max_iter=max_iter,
        random_state=SOLVER_SEED,
    )
    t0 = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        clf.fit(X_tr, y_tr)
    dur = time.perf_counter() - t0
    conv_msgs = [str(w.message) for w in caught if issubclass(w.category, ConvergenceWarning)]
    n_iter_list = [int(x) for x in np.atleast_1d(clf.n_iter_).tolist()]
    max_n_iter = int(max(n_iter_list)) if n_iter_list else 0
    converged = (len(conv_msgs) == 0) and (max_n_iter < max_iter)
    return clf, {
        "max_iter": max_iter,
        "n_iter_": n_iter_list,
        "max_n_iter": max_n_iter,
        "converged": bool(converged),
        "convergence_warnings": conv_msgs,
        "training_time_sec": round(dur, 4),
        "peak_rss_mb": round(peak_rss_mb(), 2),
    }


def fit_with_convergence_retry(X_tr: csr_matrix, y_tr: np.ndarray, *, c_val: float) -> tuple[LogisticRegression, dict[str, Any]]:
    """Train with max_iter=1000; if unconverged, rerun once with max_iter=3000."""
    clf1, info1 = _fit_once(X_tr, y_tr, c_val=c_val, max_iter=INITIAL_MAX_ITER)
    diag: dict[str, Any] = {
        "C": c_val,
        "initial_run": info1,
        "rerun_performed": False,
        "rerun": None,
        "final_max_iter": INITIAL_MAX_ITER,
        "final_n_iter": info1["max_n_iter"],
        "final_converged": info1["converged"],
        "total_training_time_sec": info1["training_time_sec"],
    }
    if info1["converged"]:
        return clf1, diag

    clf2, info2 = _fit_once(X_tr, y_tr, c_val=c_val, max_iter=RERUN_MAX_ITER)
    diag.update({
        "rerun_performed": True,
        "rerun": info2,
        "final_max_iter": RERUN_MAX_ITER,
        "final_n_iter": info2["max_n_iter"],
        "final_converged": info2["converged"],
        "total_training_time_sec": round(info1["training_time_sec"] + info2["training_time_sec"], 4),
    })
    return clf2, diag


def verify_splits_and_load() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    approval = json.loads(APPROVAL_PATH.read_text())
    if approval.get("primary_strategy") != "A_conservative":
        raise RuntimeError(f"Unexpected primary strategy: {approval.get('primary_strategy')}")

    expected = approval["split_verification"]
    dfs: dict[str, pd.DataFrame] = {}
    split_hashes: dict[str, Any] = {}

    for sp, exp_rows in [("train", 31850), ("validation", 6826), ("test", 6826)]:
        path = SPLITS_DIR / f"{sp}.parquet"
        actual_hash = sha256_file(path)
        exp_hash = expected[sp]["sha256"]
        if actual_hash != exp_hash:
            raise RuntimeError(f"Split hash mismatch for {sp}: {actual_hash} != {exp_hash}")
        # Read ONLY allowed input + target + row_id so prohibited features never enter model memory.
        df = pd.read_parquet(path, columns=READ_COLUMNS)
        if len(df) != exp_rows:
            raise RuntimeError(f"Split row count mismatch for {sp}: {len(df)} != {exp_rows}")
        if df["row_id"].nunique() != len(df):
            raise RuntimeError(f"Duplicate row_ids in {sp}")
        vc = df[TARGET_COLUMN].value_counts().to_dict()
        if vc != expected[sp]["grade_counts"]:
            raise RuntimeError(f"Grade count mismatch in {sp}: {vc} != {expected[sp]['grade_counts']}")
        dfs[sp] = df
        split_hashes[sp] = {
            "path": str(path),
            "sha256": actual_hash,
            "rows": int(len(df)),
            "row_ids_sha256": sha256_row_ids(df["row_id"].astype(int).values),
            "grade_counts": {k: int(v) for k, v in vc.items()},
        }

    return dfs["train"], dfs["validation"], dfs["test"], split_hashes


def save_cm_png(cm: np.ndarray, labels: list[str], title: str, out_path: Path, *, normalize: bool = False) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 5.8) if len(labels) == 7 else (5.2, 4.4))
    data = cm.astype(np.float64)
    if normalize:
        rs = data.sum(axis=1, keepdims=True)
        data = np.divide(data, np.where(rs == 0, 1.0, rs))
    im = ax.imshow(data, cmap="Blues", aspect="auto")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    thresh = data.max() / 2.0 if data.size else 0.5
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            txt = f"{data[i, j] * 100:.1f}%" if normalize else f"{int(cm[i, j]):,}"
            ax.text(j, i, txt, ha="center", va="center", color="white" if data[i, j] > thresh else "black", fontsize=8 if len(labels) == 7 else 9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def save_calibration_png(ece_bins: list[dict[str, Any]], ece_val: float, out_path: Path) -> None:
    xs = [b["mean_confidence"] for b in ece_bins if b["count"] > 0]
    ys = [b["accuracy"] for b in ece_bins if b["count"] > 0]
    fig, ax = plt.subplots(figsize=(5.6, 5.0))
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Perfect calibration")
    ax.plot(xs, ys, "o-", color="#0891b2", linewidth=2, label=f"E2 M1 (ECE={ece_val:.4f})")
    ax.set_xlabel("Mean Predicted Confidence")
    ax.set_ylabel("Empirical Accuracy")
    ax.set_title("E2 M1 Reliability Diagram (10-Bin Test Calibration)")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def paired_compare(
    y_true: np.ndarray,
    pred_new: np.ndarray,
    prob_new: np.ndarray,
    pred_ref: np.ndarray,
    prob_ref: np.ndarray,
    *,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Paired bootstrap + McNemar test on identical row_ids."""
    m_new = compute_all_metrics(y_true, pred_new, prob_new)
    m_ref = compute_all_metrics(y_true, pred_ref, prob_ref)

    c_new = (pred_new == y_true)
    c_ref = (pred_ref == y_true)
    b = int(np.sum((~c_ref) & c_new))  # ref wrong, new right
    c_cnt = int(np.sum(c_ref & (~c_new)))  # ref right, new wrong
    mcnemar_p = float(binomtest(min(b, c_cnt), n=b + c_cnt, p=0.5).pvalue) if (b + c_cnt) > 0 else 1.0

    n = len(y_true)
    rng = np.random.default_rng(seed)
    acc_new_arr = c_new.astype(np.float64)
    acc_ref_arr = c_ref.astype(np.float64)
    adj_new_arr = (np.abs(y_true - pred_new) <= 1).astype(np.float64)
    adj_ref_arr = (np.abs(y_true - pred_ref) <= 1).astype(np.float64)
    tier_new_arr = (ordinal_to_tier(y_true) == ordinal_to_tier(pred_new)).astype(np.float64)
    tier_ref_arr = (ordinal_to_tier(y_true) == ordinal_to_tier(pred_ref)).astype(np.float64)
    mae_new_arr = np.abs(y_true - pred_new).astype(np.float64)
    mae_ref_arr = np.abs(y_true - pred_ref).astype(np.float64)

    diffs: dict[str, list[float]] = {k: [] for k in ("exact_accuracy", "adjacent_accuracy_pm1", "three_tier_accuracy", "ordinal_mae")}
    for _ in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        diffs["exact_accuracy"].append(float(acc_new_arr[idx].mean() - acc_ref_arr[idx].mean()))
        diffs["adjacent_accuracy_pm1"].append(float(adj_new_arr[idx].mean() - adj_ref_arr[idx].mean()))
        diffs["three_tier_accuracy"].append(float(tier_new_arr[idx].mean() - tier_ref_arr[idx].mean()))
        diffs["ordinal_mae"].append(float(mae_new_arr[idx].mean() - mae_ref_arr[idx].mean()))

    boot_diffs = {
        k: {
            "mean_diff": float(np.mean(v)),
            "ci_95_low": float(np.percentile(v, 2.5)),
            "ci_95_high": float(np.percentile(v, 97.5)),
        }
        for k, v in diffs.items()
    }
    return {
        "n_rows": int(n),
        "e2_m1_point": {
            "exact_accuracy": m_new["exact_accuracy"],
            "adjacent_accuracy_pm1": m_new["adjacent_accuracy_pm1"],
            "three_tier_accuracy": m_new["three_tier_accuracy"],
            "macro_f1": m_new["macro_f1"],
            "ordinal_mae": m_new["ordinal_mae"],
            "qwk": m_new["qwk"],
            "multiclass_log_loss": m_new["multiclass_log_loss"],
        },
        "e1_m1_point": {
            "exact_accuracy": m_ref["exact_accuracy"],
            "adjacent_accuracy_pm1": m_ref["adjacent_accuracy_pm1"],
            "three_tier_accuracy": m_ref["three_tier_accuracy"],
            "macro_f1": m_ref["macro_f1"],
            "ordinal_mae": m_ref["ordinal_mae"],
            "qwk": m_ref["qwk"],
            "multiclass_log_loss": m_ref["multiclass_log_loss"],
        },
        "delta_e2_minus_e1": {
            "exact_accuracy_pp": round((m_new["exact_accuracy"] - m_ref["exact_accuracy"]) * 100.0, 4),
            "adjacent_accuracy_pp": round((m_new["adjacent_accuracy_pm1"] - m_ref["adjacent_accuracy_pm1"]) * 100.0, 4),
            "three_tier_accuracy_pp": round((m_new["three_tier_accuracy"] - m_ref["three_tier_accuracy"]) * 100.0, 4),
            "macro_f1": round(m_new["macro_f1"] - m_ref["macro_f1"], 6),
            "ordinal_mae": round(m_new["ordinal_mae"] - m_ref["ordinal_mae"], 6),
            "qwk": round(m_new["qwk"] - m_ref["qwk"], 6),
            "multiclass_log_loss": round(m_new["multiclass_log_loss"] - m_ref["multiclass_log_loss"], 6),
        },
        "mcnemar": {
            "e1_wrong_e2_correct": b,
            "e1_correct_e2_wrong": c_cnt,
            "exact_binomial_p_value": mcnemar_p,
        },
        "paired_bootstrap_diff_e2_minus_e1": boot_diffs,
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
    save_cm_png(cm7, DISPLAY_CLASSES, f"{title_prefix} — 7-Class Confusion Matrix", OUT_DIR / "confusion_matrices" / f"{tag}_cm_7class.png", normalize=False)
    save_cm_png(cm7, DISPLAY_CLASSES, f"{title_prefix} — Normalized 7-Class CM", OUT_DIR / "confusion_matrices" / f"{tag}_cm_7class_norm.png", normalize=True)
    save_cm_png(cm3, TIER_DISPLAY, f"{title_prefix} — 3-Tier CM", OUT_DIR / "confusion_matrices" / f"{tag}_cm_3tier.png", normalize=False)
    return metrics


def main() -> None:
    t_start = time.perf_counter()
    for sub in ("vectorizers", "model", "hyperparameter_search", "metrics", "confusion_matrices", "predictions", "subgroups"):
        (OUT_DIR / sub).mkdir(parents=True, exist_ok=True)

    print("1/8 Verifying approved Strategy A splits and allow-listed input column...")
    tr_df, va_df, te_df, split_hashes_before = verify_splits_and_load()
    tr_texts, tr_prep = prepare_product_name_texts(tr_df)
    va_texts, va_prep = prepare_product_name_texts(va_df)
    te_texts, te_prep = prepare_product_name_texts(te_df)

    y_tr = labels_to_ordinal(tr_df[TARGET_COLUMN].values)
    y_va = labels_to_ordinal(va_df[TARGET_COLUMN].values)
    y_te = labels_to_ordinal(te_df[TARGET_COLUMN].values)

    print(
        f"    Empty/missing `product_name_normalized`: train={tr_prep['total_empty_count']}, "
        f"val={va_prep['total_empty_count']}, test={te_prep['total_empty_count']}"
    )

    print("2/8 Fitting train-only Word (1,2) + Char (3,5) TF-IDF vectorizers...")
    word_vec, char_vec, X_tr, X_va, X_te, tfidf_meta = build_tfidf_features(tr_texts, va_texts, te_texts)
    joblib.dump(word_vec, OUT_DIR / "vectorizers" / "word_tfidf.joblib")
    joblib.dump(char_vec, OUT_DIR / "vectorizers" / "char_tfidf.joblib")
    (OUT_DIR / "vectorizers" / "tfidf_metadata.json").write_text(json.dumps(tfidf_meta, indent=2))
    print(
        f"    Word vocab={tfidf_meta['word_tfidf']['vocab_size']:,}, "
        f"Char vocab={tfidf_meta['char_tfidf']['vocab_size']:,}, "
        f"Combined={tfidf_meta['combined_features']:,}"
    )

    # Verify all-zero vector invariant for empty product names on test split.
    te_empty_mask = np.array([t == "" for t in te_texts], dtype=bool)
    empty_nnz = int(X_te[te_empty_mask].nnz)
    if empty_nnz != 0:
        raise RuntimeError(f"Expected 0 non-zero entries for empty test names, found {empty_nnz}")

    print("3/8 Tuning C in [0.01, 0.1, 1.0, 10.0] using validation Macro-F1 (convergence-checked)...")
    cand_rows: list[dict[str, Any]] = []
    conv_diags: list[dict[str, Any]] = []
    for c_val in C_GRID:
        clf, diag = fit_with_convergence_retry(X_tr, y_tr, c_val=c_val)
        va_prob = clf.predict_proba(X_va)
        va_pred = va_prob.argmax(axis=1)
        m = compute_all_metrics(y_va, va_pred, va_prob)
        cand_rows.append({
            "C": c_val,
            "val_exact_accuracy": m["exact_accuracy"],
            "val_adjacent_accuracy": m["adjacent_accuracy_pm1"],
            "val_three_tier_accuracy": m["three_tier_accuracy"],
            "val_macro_precision": m["macro_precision"],
            "val_macro_recall": m["macro_recall"],
            "val_macro_f1": m["macro_f1"],
            "val_weighted_f1": m["weighted_f1"],
            "val_mae": m["ordinal_mae"],
            "val_qwk": m["qwk"],
            "val_log_loss": m["multiclass_log_loss"],
            "val_brier_score": m["multiclass_brier_score"],
            "val_ece": m["ece"],
            "initial_max_iter": diag["initial_run"]["max_iter"],
            "initial_n_iter": diag["initial_run"]["max_n_iter"],
            "initial_converged": diag["initial_run"]["converged"],
            "rerun_performed": diag["rerun_performed"],
            "final_max_iter": diag["final_max_iter"],
            "final_n_iter": diag["final_n_iter"],
            "converged": diag["final_converged"],
            "training_time_sec": diag["total_training_time_sec"],
            "peak_rss_mb": peak_rss_mb(),
        })
        conv_diags.append(diag)
        print(
            f"    C={c_val:5g} | val macro_f1={m['macro_f1']:.4f} acc={m['exact_accuracy']*100:.2f}% "
            f"adj={m['adjacent_accuracy_pm1']*100:.2f}% conv={diag['final_converged']} "
            f"(iter={diag['final_n_iter']}/{diag['final_max_iter']}, t={diag['total_training_time_sec']}s)"
        )

    cand_df = pd.DataFrame(cand_rows)
    cand_df.to_csv(OUT_DIR / "hyperparameter_search" / "e2_m1_validation_results.csv", index=False)
    (OUT_DIR / "hyperparameter_search" / "convergence_diagnostics.json").write_text(json.dumps(conv_diags, indent=2))

    converged_df = cand_df[cand_df["converged"] == True]  # noqa: E712
    if converged_df.empty:
        raise RuntimeError("No candidate C configuration converged within max_iter=3000.")
    # Select highest validation Macro-F1 among converged candidates; tie-break by smaller C.
    best_row = converged_df.sort_values(by=["val_macro_f1", "C"], ascending=[False, True]).iloc[0]
    best_c = float(best_row["C"])
    best_max_iter = int(best_row["final_max_iter"])

    # Controlled validation-only ablation of Word-only vs Char-only at selected C (Task 7.4 evidence).
    print(f"4/8 Selected converged C={best_c} (max_iter={best_max_iter}); running final fit & Task 7.4 val ablation...")
    Xw_tr = word_vec.transform(tr_texts)
    Xw_va = word_vec.transform(va_texts)
    Xc_tr = char_vec.transform(tr_texts)
    Xc_va = char_vec.transform(va_texts)
    clf_w, diag_w = _fit_once(Xw_tr, y_tr, c_val=best_c, max_iter=best_max_iter)
    clf_c, diag_c = _fit_once(Xc_tr, y_tr, c_val=best_c, max_iter=best_max_iter)
    m_val_word = compute_all_metrics(y_va, clf_w.predict_proba(Xw_va).argmax(axis=1), clf_w.predict_proba(Xw_va))
    m_val_char = compute_all_metrics(y_va, clf_c.predict_proba(Xc_va).argmax(axis=1), clf_c.predict_proba(Xc_va))
    val_feature_ablation = {
        "selected_C": best_c,
        "word_only": {"vocab": tfidf_meta["word_tfidf"]["vocab_size"], "val_exact_acc": m_val_word["exact_accuracy"], "val_macro_f1": m_val_word["macro_f1"], "val_qwk": m_val_word["qwk"], "converged": diag_w["converged"]},
        "char_only": {"vocab": tfidf_meta["char_tfidf"]["vocab_size"], "val_exact_acc": m_val_char["exact_accuracy"], "val_macro_f1": m_val_char["macro_f1"], "val_qwk": m_val_char["qwk"], "converged": diag_c["converged"]},
        "combined": {"vocab": tfidf_meta["combined_features"], "val_exact_acc": float(best_row["val_exact_accuracy"]), "val_macro_f1": float(best_row["val_macro_f1"]), "val_qwk": float(best_row["val_qwk"]), "converged": True},
    }

    # Final frozen model fit
    final_clf, final_diag = fit_with_convergence_retry(X_tr, y_tr, c_val=best_c)
    if not final_diag["final_converged"]:
        raise RuntimeError(f"Final selected model (C={best_c}) failed to converge!")
    joblib.dump(final_clf, OUT_DIR / "model" / "e2_m1_logreg.joblib")
    selected_cfg = {
        "model_id": MODEL_ID,
        "input_column": ALLOWED_INPUT_COLUMN,
        "target_column": TARGET_COLUMN,
        "C": best_c,
        "solver": SOLVER,
        "class_weight": None,
        "random_state": SOLVER_SEED,
        "final_max_iter": final_diag["final_max_iter"],
        "final_n_iter": final_diag["final_n_iter"],
        "converged": final_diag["final_converged"],
        "word_vocab_size": tfidf_meta["word_tfidf"]["vocab_size"],
        "char_vocab_size": tfidf_meta["char_tfidf"]["vocab_size"],
        "combined_features": tfidf_meta["combined_features"],
    }
    (OUT_DIR / "model" / "selected_config.json").write_text(json.dumps(selected_cfg, indent=2))
    (OUT_DIR / "config_e2_m1.yaml").write_text(yaml.safe_dump(selected_cfg, sort_keys=False))

    print("5/8 Evaluating validation + full test predictions (single frozen pass)...")
    t_inf0 = time.perf_counter()
    va_prob = final_clf.predict_proba(X_va)
    va_pred = va_prob.argmax(axis=1)
    te_prob = final_clf.predict_proba(X_te)
    te_pred = te_prob.argmax(axis=1)
    inf_sec = time.perf_counter() - t_inf0

    # Strict probability checks
    if te_prob.shape != (len(te_df), 7):
        raise RuntimeError(f"Unexpected test prob shape: {te_prob.shape}")
    if not np.all(np.isfinite(te_prob)):
        raise RuntimeError("Non-finite probability detected.")
    if np.any(te_prob < 0.0) or np.any(te_prob > 1.0):
        raise RuntimeError("Probability out of [0, 1] bounds.")
    if not np.allclose(te_prob.sum(axis=1), 1.0, atol=1e-6):
        raise RuntimeError("Probability rows do not sum to 1.")

    val_metrics = compute_all_metrics(y_va, va_pred, va_prob)
    val_metrics["bootstrap_95_ci"] = compute_bootstrap_cis(y_va, va_pred, va_prob, n_resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED)
    test_metrics = _evaluate_and_save_cm(y_te, te_pred, te_prob, tag="full_test", title_prefix="E2 M1 Full Test (n=6,826)")
    save_calibration_png(test_metrics["calibration_spec"]["ece_bins"], test_metrics["ece"], OUT_DIR / "confusion_matrices" / "full_test_calibration.png")

    (OUT_DIR / "metrics" / "e2_m1_validation_metrics.json").write_text(json.dumps(val_metrics, indent=2))
    (OUT_DIR / "metrics" / "e2_m1_full_test_metrics.json").write_text(json.dumps(test_metrics, indent=2))

    # Per-class report CSV
    per_class_rows = [
        {
            "grade": g,
            "display": d["display"],
            "ordinal": d["ordinal"],
            "precision": d["precision"],
            "recall": d["recall"],
            "f1": d["f1"],
            "support": d["support"],
            "predicted_count": d["predicted_count"],
        }
        for g, d in test_metrics["per_class"].items()
    ]
    pd.DataFrame(per_class_rows).to_csv(OUT_DIR / "metrics" / "per_class_metrics.csv", index=False)

    # Save full test predictions with stable row IDs & privacy-safe SHA-256 text hash + text
    te_row_ids = te_df["row_id"].astype(int).values
    test_pred_df = pd.DataFrame({
        "row_id": te_row_ids,
        "test_position": np.arange(len(te_df), dtype=int),
        "product_name_normalized": te_texts,
        "product_name_sha256": [hashlib.sha256(t.encode("utf-8")).hexdigest() for t in te_texts],
        "true_grade": [ORDINAL_TO_LABEL[int(x)] for x in y_te],
        "predicted_grade": [ORDINAL_TO_LABEL[int(x)] for x in te_pred],
        "true_ordinal": y_te,
        "predicted_ordinal": te_pred,
        "prob_a_plus": te_prob[:, 0],
        "prob_a": te_prob[:, 1],
        "prob_b": te_prob[:, 2],
        "prob_c": te_prob[:, 3],
        "prob_d": te_prob[:, 4],
        "prob_e": te_prob[:, 5],
        "prob_f": te_prob[:, 6],
        "model_id": MODEL_ID,
        "selected_C": best_c,
        "random_state": SOLVER_SEED,
        "split": "test",
    })
    test_pred_df.to_parquet(OUT_DIR / "predictions" / "e2_m1_test_predictions.parquet", index=False)
    test_pred_df.to_csv(OUT_DIR / "predictions" / "e2_m1_test_predictions.csv", index=False)

    val_pred_df = pd.DataFrame({
        "row_id": va_df["row_id"].astype(int).values,
        "true_grade": [ORDINAL_TO_LABEL[int(x)] for x in y_va],
        "predicted_grade": [ORDINAL_TO_LABEL[int(x)] for x in va_pred],
        "prob_a_plus": va_prob[:, 0],
        "prob_a": va_prob[:, 1],
        "prob_b": va_prob[:, 2],
        "prob_c": va_prob[:, 3],
        "prob_d": va_prob[:, 4],
        "prob_e": va_prob[:, 5],
        "prob_f": va_prob[:, 6],
    })
    val_pred_df.to_parquet(OUT_DIR / "predictions" / "e2_m1_validation_predictions.parquet", index=False)

    print("6/8 Running critical overlap analysis (test_name_unseen, test_name_seen, empty_name)...")
    unseen_audit = json.loads(NAME_UNSEEN_AUDIT_PATH.read_text())
    unseen_df = pd.read_parquet(NAME_UNSEEN_PARQUET_PATH, columns=["row_id"])
    unseen_ids = set(unseen_df["row_id"].astype(int).tolist())

    unseen_mask = np.array([rid in unseen_ids for rid in te_row_ids], dtype=bool)
    empty_mask = te_empty_mask
    seen_mask = (~unseen_mask) & (~empty_mask)

    if int(unseen_mask.sum()) != int(unseen_audit["retained_rows"]):
        raise RuntimeError(f"Unseen count mismatch: {unseen_mask.sum()} != {unseen_audit['retained_rows']}")
    if int(empty_mask.sum()) != int(unseen_audit["empty_or_missing_in_test_excluded"]):
        raise RuntimeError(f"Empty count mismatch: {empty_mask.sum()} != {unseen_audit['empty_or_missing_in_test_excluded']}")
    if int(seen_mask.sum()) != int(unseen_audit["exact_overlap_with_train_before_filtering"]):
        raise RuntimeError(f"Seen count mismatch: {seen_mask.sum()} != {unseen_audit['exact_overlap_with_train_before_filtering']}")
    if int(unseen_mask.sum() + seen_mask.sum() + empty_mask.sum()) != len(te_df):
        raise RuntimeError("Disjoint subgroup partition does not sum to full test size.")

    unseen_metrics = _evaluate_and_save_cm(
        y_te[unseen_mask], te_pred[unseen_mask], te_prob[unseen_mask],
        tag="test_name_unseen", title_prefix=f"E2 M1 test_name_unseen (n={int(unseen_mask.sum()):,})",
    )
    seen_metrics = _evaluate_and_save_cm(
        y_te[seen_mask], te_pred[seen_mask], te_prob[seen_mask],
        tag="test_name_seen", title_prefix=f"E2 M1 test_name_seen (n={int(seen_mask.sum()):,})",
    )
    (OUT_DIR / "subgroups" / "test_name_unseen_metrics.json").write_text(json.dumps(unseen_metrics, indent=2))
    (OUT_DIR / "subgroups" / "test_name_seen_metrics.json").write_text(json.dumps(seen_metrics, indent=2))

    # Empty-name subgroup (all-zero TF-IDF -> intercept-only baseline)
    y_te_emp = y_te[empty_mask]
    pred_emp = te_pred[empty_mask]
    prob_emp = te_prob[empty_mask]
    emp_true_dist = {DISPLAY_CLASSES[i]: int(np.sum(y_te_emp == i)) for i in range(7)}
    emp_pred_dist = {DISPLAY_CLASSES[i]: int(np.sum(pred_emp == i)) for i in range(7)}
    emp_mean_probs = {DISPLAY_CLASSES[i]: round(float(prob_emp[:, i].mean()), 6) for i in range(7)}
    emp_metrics = {
        "n_rows": int(empty_mask.sum()),
        "pct_of_test": round(float(empty_mask.mean() * 100.0), 4),
        "all_zero_tfidf_verified": bool(empty_nnz == 0),
        "note": "All-zero TF-IDF vectors predicted solely from learned Logistic Regression intercept.",
        "exact_accuracy": float(np.mean(pred_emp == y_te_emp)),
        "adjacent_accuracy_pm1": float(np.mean(np.abs(y_te_emp - pred_emp) <= 1)),
        "three_tier_accuracy": float(np.mean(ordinal_to_tier(y_te_emp) == ordinal_to_tier(pred_emp))),
        "true_grade_distribution": emp_true_dist,
        "predicted_grade_distribution": emp_pred_dist,
        "mean_predicted_prob_per_class": emp_mean_probs,
    }
    (OUT_DIR / "subgroups" / "empty_name_metrics.json").write_text(json.dumps(emp_metrics, indent=2))

    print("7/8 Running E1 M1 paired comparisons & organic-cue audit...")
    e1_df = pd.read_parquet(E1_M1_PRED_PATH)
    if not np.array_equal(e1_df["row_id"].astype(int).values, te_row_ids):
        e1_df = e1_df.set_index("row_id").loc[te_row_ids].reset_index()
    if not np.array_equal(e1_df["row_id"].astype(int).values, te_row_ids):
        raise RuntimeError("Failed to align E1 M1 test predictions by row_id.")

    e1_prob_cols = ["prob_a_plus", "prob_a", "prob_b", "prob_c", "prob_d", "prob_e", "prob_f"]
    e1_prob = e1_df[e1_prob_cols].values.astype(np.float64)
    e1_pred = labels_to_ordinal(e1_df["predicted_label"].values)
    e1_true = labels_to_ordinal(e1_df["true_label"].values)
    if not np.array_equal(e1_true, y_te):
        raise RuntimeError("E1 M1 ground-truth labels disagree with approved test split.")

    e1_comparison = {
        "full_test": paired_compare(y_te, te_pred, te_prob, e1_pred, e1_prob),
        "test_name_unseen": paired_compare(y_te[unseen_mask], te_pred[unseen_mask], te_prob[unseen_mask], e1_pred[unseen_mask], e1_prob[unseen_mask]),
        "test_name_seen": paired_compare(y_te[seen_mask], te_pred[seen_mask], te_prob[seen_mask], e1_pred[seen_mask], e1_prob[seen_mask]),
    }
    (OUT_DIR / "subgroups" / "e1_m1_paired_comparison.json").write_text(json.dumps(e1_comparison, indent=2))

    # Organic-cue audit across splits & test subgroup performance
    tr_org = np.array([has_organic_cue(t) for t in tr_texts], dtype=bool)
    va_org = np.array([has_organic_cue(t) for t in va_texts], dtype=bool)
    te_org = np.array([has_organic_cue(t) for t in te_texts], dtype=bool)
    m_org_pos = compute_all_metrics(y_te[te_org], te_pred[te_org], te_prob[te_org])
    m_org_pos["bootstrap_95_ci"] = compute_bootstrap_cis(y_te[te_org], te_pred[te_org], te_prob[te_org], n_resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED)
    m_org_neg = compute_all_metrics(y_te[~te_org], te_pred[~te_org], te_prob[~te_org])
    m_org_neg["bootstrap_95_ci"] = compute_bootstrap_cis(y_te[~te_org], te_pred[~te_org], te_prob[~te_org], n_resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED)

    organic_audit = {
        "terms_checked": ORGANIC_CUE_TERMS,
        "note": "Textual organic/biological cues only; does NOT prove verified organic certification.",
        "prevalence": {
            "train": {"count": int(tr_org.sum()), "total": len(tr_texts), "pct": round(float(tr_org.mean() * 100.0), 2)},
            "validation": {"count": int(va_org.sum()), "total": len(va_texts), "pct": round(float(va_org.mean() * 100.0), 2)},
            "test": {"count": int(te_org.sum()), "total": len(te_texts), "pct": round(float(te_org.mean() * 100.0), 2)},
        },
        "test_organic_cue_present": {
            "n": int(te_org.sum()),
            "true_grade_distribution": {DISPLAY_CLASSES[i]: int(np.sum(y_te[te_org] == i)) for i in range(7)},
            "exact_accuracy": m_org_pos["exact_accuracy"],
            "adjacent_accuracy_pm1": m_org_pos["adjacent_accuracy_pm1"],
            "three_tier_accuracy": m_org_pos["three_tier_accuracy"],
            "macro_f1": m_org_pos["macro_f1"],
            "ordinal_mae": m_org_pos["ordinal_mae"],
            "qwk": m_org_pos["qwk"],
            "bootstrap_95_ci": m_org_pos["bootstrap_95_ci"],
        },
        "test_organic_cue_absent": {
            "n": int((~te_org).sum()),
            "true_grade_distribution": {DISPLAY_CLASSES[i]: int(np.sum(y_te[~te_org] == i)) for i in range(7)},
            "exact_accuracy": m_org_neg["exact_accuracy"],
            "adjacent_accuracy_pm1": m_org_neg["adjacent_accuracy_pm1"],
            "three_tier_accuracy": m_org_neg["three_tier_accuracy"],
            "macro_f1": m_org_neg["macro_f1"],
            "ordinal_mae": m_org_neg["ordinal_mae"],
            "qwk": m_org_neg["qwk"],
            "bootstrap_95_ci": m_org_neg["bootstrap_95_ci"],
        },
    }
    (OUT_DIR / "subgroups" / "organic_cue_analysis.json").write_text(json.dumps(organic_audit, indent=2))

    print("8/8 Verifying post-run split hashes, saving summary JSON & Markdown report...")
    split_hashes_after = {}
    for sp in ("train", "validation", "test"):
        h = sha256_file(SPLITS_DIR / f"{sp}.parquet")
        if h != split_hashes_before[sp]["sha256"]:
            raise RuntimeError(f"Post-run split hash changed for {sp}!")
        split_hashes_after[sp] = h

    total_sec = round(time.perf_counter() - t_start, 2)
    rss_mb = round(peak_rss_mb(), 2)

    training_log = {
        "model_id": MODEL_ID,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {"python": sys.version.split()[0], "platform": platform.platform(), "numpy": np.__version__, "scipy": scipy.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__},
        "split_verification_before": split_hashes_before,
        "split_verification_after": split_hashes_after,
        "input_preprocessing": {"train": tr_prep, "validation": va_prep, "test": te_prep},
        "tfidf": tfidf_meta,
        "selected_config": selected_cfg,
        "inference_time_sec": round(inf_sec, 4),
        "total_runtime_sec": total_sec,
        "peak_rss_mb": rss_mb,
    }
    (OUT_DIR / "training_log.json").write_text(json.dumps(training_log, indent=2))

    summary = {
        "model_name": "E2 Model 1 — Product-Only TF-IDF + Multinomial Logistic Regression",
        "experiment_id": "E2 / Model 1",
        "model_id": MODEL_ID,
        "split_strategy": "Strategy A (A_conservative)",
        "input_column": ALLOWED_INPUT_COLUMN,
        "selected_config": selected_cfg,
        "split_hashes": split_hashes_after,
        "preprocessing_stats": {"train": tr_prep, "validation": va_prep, "test": te_prep},
        "tfidf": tfidf_meta,
        "hyperparameter_search": cand_rows,
        "convergence_diagnostics": conv_diags,
        "val_word_vs_char_ablation": val_feature_ablation,
        "validation_metrics": val_metrics,
        "full_test_metrics": test_metrics,
        "test_name_unseen_metrics": unseen_metrics,
        "test_name_seen_metrics": seen_metrics,
        "empty_name_metrics": emp_metrics,
        "e1_m1_paired_comparison": e1_comparison,
        "organic_cue_analysis": organic_audit,
        "per_class_metrics": per_class_rows,
        "timings_sec": {"inference_sec": round(inf_sec, 4), "total_execution_sec": total_sec},
        "peak_rss_mb": rss_mb,
    }
    (OUT_DIR / "e2_m1_summary.json").write_text(json.dumps(summary, indent=2))

    # Write Markdown Report
    def _pct(x: float) -> str:
        return f"{x * 100:.2f}%"

    ft = test_metrics
    un = unseen_metrics
    sn = seen_metrics
    report = f"""# Phase 2A — E2 / Model 1: Product-Only TF-IDF + Multinomial Logistic Regression

> **Scope & Limitation Notice:** This model predicts existing Open Food Facts 7-class `environmental_score_grade` labels using **`{ALLOWED_INPUT_COLUMN}` only** (Unicode NFC preserved). It does **not** measure actual ingredient composition or lifecycle impact, and product names can embed brand cues, category keywords, and textual organic cues.

---

## 1. Approved Dataset & Preprocessing Verification
- **Split Strategy:** `Strategy A (A_conservative)` (`31,850` train / `6,826` val / `6,826` test = `45,502` total).
- **SHA-256 Verified (Before & After):**
  - Train: `{split_hashes_after['train']}`
  - Validation: `{split_hashes_after['validation']}`
  - Test: `{split_hashes_after['test']}`
- **Empty / Missing `{ALLOWED_INPUT_COLUMN}` Counts (rows retained, all-zero TF-IDF vector verified):**
  - Train: `{tr_prep['total_empty_count']}` (`{tr_prep['empty_pct']}%`) — NA: `{tr_prep['missing_na_count']}` | Accented non-ASCII rows: `{tr_prep['rows_with_non_ascii_accents']:,}` | Non-NFC: `{tr_prep['non_nfc_after_count']}`
  - Validation: `{va_prep['total_empty_count']}` (`{va_prep['empty_pct']}%`) — NA: `{va_prep['missing_na_count']}` | Accented non-ASCII rows: `{va_prep['rows_with_non_ascii_accents']:,}`
  - Test: `{te_prep['total_empty_count']}` (`{te_prep['empty_pct']}%`) — NA: `{te_prep['missing_na_count']}` | Accented non-ASCII rows: `{te_prep['rows_with_non_ascii_accents']:,}`

## 2. TF-IDF Configuration & Hyperparameter Tuning (Validation Only)
- **Word TF-IDF (`word`, `(1,2)`, `min_df=2`, `sublinear_tf=True`, `strip_accents=None`, `float64`):** vocab = `{tfidf_meta['word_tfidf']['vocab_size']:,}`
- **Char TF-IDF (`char_wb`, `(3,5)`, `min_df=2`, `sublinear_tf=True`, `strip_accents=None`, `float64`):** vocab = `{tfidf_meta['char_tfidf']['vocab_size']:,}`
- **Combined Sparse Matrix:** `{tfidf_meta['combined_features']:,}` features (`X_train` `{tfidf_meta['matrices']['train']['shape']}`, `{tfidf_meta['matrices']['train']['mb']}` MB sparse).

| C | Val Exact Acc | Val Adj (±1) | Val 3-Tier | Val Macro-F1 | Val MAE | Val QWK | Iter / Max | Converged | Time |
|---:|---:|---:|---:|---:|---:|---:|---:|:---:|---:|
""" + "\n".join(
        f"| {r['C']:g} | {_pct(r['val_exact_accuracy'])} | {_pct(r['val_adjacent_accuracy'])} | {_pct(r['val_three_tier_accuracy'])} | {r['val_macro_f1']:.4f} | {r['val_mae']:.4f} | {r['val_qwk']:.4f} | {r['final_n_iter']}/{r['final_max_iter']} | {'Yes' if r['converged'] else 'No'} | {r['training_time_sec']:.2f}s |"
        for r in cand_rows
    ) + f"""

- **Selected Configuration:** `C = {best_c:g}`, `solver = saga`, `random_state = {SOLVER_SEED}`, `class_weight = None`, `max_iter = {best_max_iter}` (converged in `{final_diag['final_n_iter']}` iterations).
- **Validation-Only Feature Ablation (`C = {best_c:g}`):**
  - Word-only (`{val_feature_ablation['word_only']['vocab']:,}` feats): Exact Acc `{_pct(val_feature_ablation['word_only']['val_exact_acc'])}`, Macro-F1 `{val_feature_ablation['word_only']['val_macro_f1']:.4f}`, QWK `{val_feature_ablation['word_only']['val_qwk']:.4f}`
  - Char-only (`{val_feature_ablation['char_tfidf']['vocab'] if 'char_tfidf' in val_feature_ablation else val_feature_ablation['char_only']['vocab']:,}` feats): Exact Acc `{_pct(val_feature_ablation['char_only']['val_exact_acc'])}`, Macro-F1 `{val_feature_ablation['char_only']['val_macro_f1']:.4f}`, QWK `{val_feature_ablation['char_only']['val_qwk']:.4f}`
  - Combined Word+Char (`{tfidf_meta['combined_features']:,}` feats): Exact Acc `{_pct(val_feature_ablation['combined']['val_exact_acc'])}`, Macro-F1 `{val_feature_ablation['combined']['val_macro_f1']:.4f}`, QWK `{val_feature_ablation['combined']['val_qwk']:.4f}`

## 3. Test Generalization: Full Test vs. `test_name_unseen` vs. `test_name_seen`

| Subset | Rows (% Test) | Exact Acc [95% CI] | Adj ±1 | 3-Tier | Macro-F1 | Ordinal MAE ↓ | QWK ↑ | Off-by-≥2 ↓ | Log Loss ↓ | Brier ↓ | ECE (10-bin) ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Full Test** | 6,826 (100%) | {_pct(ft['exact_accuracy'])} [{_pct(ft['bootstrap_95_ci']['exact_accuracy']['ci_95_low'])}, {_pct(ft['bootstrap_95_ci']['exact_accuracy']['ci_95_high'])}] | {_pct(ft['adjacent_accuracy_pm1'])} | {_pct(ft['three_tier_accuracy'])} | {ft['macro_f1']:.4f} | {ft['ordinal_mae']:.4f} | {ft['qwk']:.4f} | {ft['off_by_2_or_more_pct']:.2f}% | {ft['multiclass_log_loss']:.4f} | {ft['multiclass_brier_score']:.4f} | {ft['ece']:.4f} |
| **`test_name_unseen`** | {un['n_samples']:,} ({un['n_samples']/6826*100:.2f}%) | {_pct(un['exact_accuracy'])} [{_pct(un['bootstrap_95_ci']['exact_accuracy']['ci_95_low'])}, {_pct(un['bootstrap_95_ci']['exact_accuracy']['ci_95_high'])}] | {_pct(un['adjacent_accuracy_pm1'])} | {_pct(un['three_tier_accuracy'])} | {un['macro_f1']:.4f} | {un['ordinal_mae']:.4f} | {un['qwk']:.4f} | {un['off_by_2_or_more_pct']:.2f}% | {un['multiclass_log_loss']:.4f} | {un['multiclass_brier_score']:.4f} | {un['ece']:.4f} |
| **`test_name_seen`** | {sn['n_samples']:,} ({sn['n_samples']/6826*100:.2f}%) | {_pct(sn['exact_accuracy'])} [{_pct(sn['bootstrap_95_ci']['exact_accuracy']['ci_95_low'])}, {_pct(sn['bootstrap_95_ci']['exact_accuracy']['ci_95_high'])}] | {_pct(sn['adjacent_accuracy_pm1'])} | {_pct(sn['three_tier_accuracy'])} | {sn['macro_f1']:.4f} | {sn['ordinal_mae']:.4f} | {sn['qwk']:.4f} | {sn['off_by_2_or_more_pct']:.2f}% | {sn['multiclass_log_loss']:.4f} | {sn['multiclass_brier_score']:.4f} | {sn['ece']:.4f} |

### Per-Class Performance (Full Test, n=6,826)
| Grade | Support | Predicted | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
""" + "\n".join(
        f"| {r['display']} | {r['support']:,} | {r['predicted_count']:,} | {r['precision']:.4f} | {r['recall']:.4f} | {r['f1']:.4f} |"
        for r in per_class_rows
    ) + f"""

## 4. Paired Comparison Against E1 M1 (Ingredients-Only TF-IDF + LogReg) on Identical Row IDs

| Slice (n) | E2 M1 Acc | E1 M1 Acc | Δ Acc (pp) | Δ Adj ±1 (pp) | Δ 3-Tier (pp) | Δ Macro-F1 | Δ MAE | Δ QWK | McNemar p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Full Test (`6,826`)** | {_pct(e1_comparison['full_test']['e2_m1_point']['exact_accuracy'])} | {_pct(e1_comparison['full_test']['e1_m1_point']['exact_accuracy'])} | {e1_comparison['full_test']['delta_e2_minus_e1']['exact_accuracy_pp']:+.2f} | {e1_comparison['full_test']['delta_e2_minus_e1']['adjacent_accuracy_pp']:+.2f} | {e1_comparison['full_test']['delta_e2_minus_e1']['three_tier_accuracy_pp']:+.2f} | {e1_comparison['full_test']['delta_e2_minus_e1']['macro_f1']:+.4f} | {e1_comparison['full_test']['delta_e2_minus_e1']['ordinal_mae']:+.4f} | {e1_comparison['full_test']['delta_e2_minus_e1']['qwk']:+.4f} | {e1_comparison['full_test']['mcnemar']['exact_binomial_p_value']:.3e} |
| **`test_name_unseen` (`4,650`)** | {_pct(e1_comparison['test_name_unseen']['e2_m1_point']['exact_accuracy'])} | {_pct(e1_comparison['test_name_unseen']['e1_m1_point']['exact_accuracy'])} | {e1_comparison['test_name_unseen']['delta_e2_minus_e1']['exact_accuracy_pp']:+.2f} | {e1_comparison['test_name_unseen']['delta_e2_minus_e1']['adjacent_accuracy_pp']:+.2f} | {e1_comparison['test_name_unseen']['delta_e2_minus_e1']['three_tier_accuracy_pp']:+.2f} | {e1_comparison['test_name_unseen']['delta_e2_minus_e1']['macro_f1']:+.4f} | {e1_comparison['test_name_unseen']['delta_e2_minus_e1']['ordinal_mae']:+.4f} | {e1_comparison['test_name_unseen']['delta_e2_minus_e1']['qwk']:+.4f} | {e1_comparison['test_name_unseen']['mcnemar']['exact_binomial_p_value']:.3e} |
| **`test_name_seen` (`2,154`)** | {_pct(e1_comparison['test_name_seen']['e2_m1_point']['exact_accuracy'])} | {_pct(e1_comparison['test_name_seen']['e1_m1_point']['exact_accuracy'])} | {e1_comparison['test_name_seen']['delta_e2_minus_e1']['exact_accuracy_pp']:+.2f} | {e1_comparison['test_name_seen']['delta_e2_minus_e1']['adjacent_accuracy_pp']:+.2f} | {e1_comparison['test_name_seen']['delta_e2_minus_e1']['three_tier_accuracy_pp']:+.2f} | {e1_comparison['test_name_seen']['delta_e2_minus_e1']['macro_f1']:+.4f} | {e1_comparison['test_name_seen']['delta_e2_minus_e1']['ordinal_mae']:+.4f} | {e1_comparison['test_name_seen']['delta_e2_minus_e1']['qwk']:+.4f} | {e1_comparison['test_name_seen']['mcnemar']['exact_binomial_p_value']:.3e} |

## 5. Empty-Name Subgroup (`n = {emp_metrics['n_rows']}`, `{emp_metrics['pct_of_test']}%` of Test)
> **All 22 empty-name test rows have verified all-zero TF-IDF vectors (`nnz = 0`) and are predicted solely from the Logistic Regression intercept.**

- Exact Accuracy: `{_pct(emp_metrics['exact_accuracy'])}` | Adjacent ±1: `{_pct(emp_metrics['adjacent_accuracy_pm1'])}` | Three-Tier: `{_pct(emp_metrics['three_tier_accuracy'])}`
- True distribution: `{emp_metrics['true_grade_distribution']}`
- Predicted distribution: `{emp_metrics['predicted_grade_distribution']}`

## 6. Organic-Cue Subgroup & Limitation Audit
- **Organic-Cue Prevalence (`{ALLOWED_INPUT_COLUMN}`):**
  - Train: `{organic_audit['prevalence']['train']['count']:,}` / `31,850` (`{organic_audit['prevalence']['train']['pct']}%`)
  - Validation: `{organic_audit['prevalence']['validation']['count']:,}` / `6,826` (`{organic_audit['prevalence']['validation']['pct']}%`)
  - Test: `{organic_audit['prevalence']['test']['count']:,}` / `6,826` (`{organic_audit['prevalence']['test']['pct']}%`)
- **Test Organic-Cue Performance:**
  - Organic-cue present (`n={organic_audit['test_organic_cue_present']['n']}`): Exact Acc `{_pct(organic_audit['test_organic_cue_present']['exact_accuracy'])}`, Adj ±1 `{_pct(organic_audit['test_organic_cue_present']['adjacent_accuracy_pm1'])}`, QWK `{organic_audit['test_organic_cue_present']['qwk']:.4f}`
  - Organic-cue absent (`n={organic_audit['test_organic_cue_absent']['n']}`): Exact Acc `{_pct(organic_audit['test_organic_cue_absent']['exact_accuracy'])}`, Adj ±1 `{_pct(organic_audit['test_organic_cue_absent']['adjacent_accuracy_pm1'])}`, QWK `{organic_audit['test_organic_cue_absent']['qwk']:.4f}`
- **Runtime & Peak Memory:** `{total_sec:.2f}s` total execution | `{inf_sec:.4f}s` val+test inference | `{rss_mb:.2f} MB` peak RSS.
"""
    (OUT_DIR / "E2_M1_REPORT.md").write_text(report)
    print(f"Done! E2 Model 1 complete in {total_sec:.2f}s. Artifacts saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
