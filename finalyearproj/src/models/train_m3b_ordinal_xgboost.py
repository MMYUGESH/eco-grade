"""Phase 2A — E1 / Model M3b: Ingredients-Only TF-IDF + Ordinal XGBoost.

Trains six independent binary XGBoost classifiers for cumulative ordinal thresholds
q_k = P(y > k | x) for k = 0..5, applies non-increasing isotonic projection (PAVA)
to enforce q_0 >= q_1 >= ... >= q_5, and reconstructs 7-class Eco-Grade probabilities.

Strictly trains and evaluates ONLY M3b using `ingredients_normalized` on the approved
Strategy A (`A_conservative`) split, saving all artifacts under:
`finalyearproj/results/phase2a/e1_m3b_ordinal_xgboost/`.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import resource
import sys
import time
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
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    log_loss,
    precision_recall_fscore_support,
    roc_auc_score,
)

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
)

SPLITS_DIR = BASE_DIR / "data" / "splits"
APPROVAL_PATH = BASE_DIR / "results" / "audit" / "checkpoint3_2" / "primary_split_approval.json"
M1_DIR = BASE_DIR / "results" / "phase2a" / "e1_m1_ingredients"
M2_DIR = BASE_DIR / "results" / "phase2a" / "e1_m2_labse_coral"
XGB_BASE_DIR = BASE_DIR / "results" / "phase2a" / "e1_xgboost_baseline"
OUT_DIR = BASE_DIR / "results" / "phase2a" / "e1_m3b_ordinal_xgboost"

MODEL_ID = "M3b_OrdinalXGBoost"
SEEDS = [0, 1, 2, 3, 4]
N_THRESHOLDS = 6
THRESHOLD_NAMES = [
    "y > 0 (A..F vs A+)",
    "y > 1 (B..F vs <=A)",
    "y > 2 (C..F vs <=B)",
    "y > 3 (D..F vs <=C)",
    "y > 4 (E..F vs <=D)",
    "y > 5 (F vs <=E)",
]
BOOTSTRAP_SEED = 42
BOOTSTRAP_RESAMPLES = 1000
MAX_ESTIMATED_TOTAL_SEC = 2 * 3600

XGB_BINARY_PARAMS: dict[str, Any] = {
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "n_estimators": 200,
    "max_depth": 6,
    "learning_rate": 0.08,
    "subsample": 0.85,
    "colsample_bytree": 0.75,
    "reg_lambda": 1.0,
    "min_child_weight": 3,
    "tree_method": "hist",
    "n_jobs": -1,
}
EARLY_STOPPING_ROUNDS = 25


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sparse_nbytes(mat: csr_matrix) -> int:
    return int(mat.data.nbytes + mat.indices.nbytes + mat.indptr.nbytes)


def _peak_rss_mb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return float(rss) / (1024.0 * 1024.0)
    return float(rss) / 1024.0


def _verify_splits_and_load() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    approval = json.loads(APPROVAL_PATH.read_text())
    if approval.get("primary_strategy") != "A_conservative":
        raise RuntimeError(f"Unexpected primary_strategy: {approval.get('primary_strategy')}")

    expected_ver = approval["split_verification"]
    hashes: dict[str, str] = {}
    dfs: dict[str, pd.DataFrame] = {}
    empty_stats: dict[str, dict[str, Any]] = {}
    grade_checks: dict[str, dict[str, int]] = {}

    for split_name, expected_rows in [("train", 31_850), ("validation", 6_826), ("test", 6_826)]:
        p = SPLITS_DIR / f"{split_name}.parquet"
        actual_hash = _sha256_file(p)
        exp_hash = expected_ver[split_name]["sha256"]
        if actual_hash != exp_hash:
            raise RuntimeError(
                f"SHA-256 mismatch on {p}: got {actual_hash}, expected {exp_hash}. Stopping."
            )
        hashes[split_name] = actual_hash
        df = pd.read_parquet(p, columns=["row_id", "ingredients_normalized", "environmental_score_grade"])
        if len(df) != expected_rows:
            raise RuntimeError(f"{split_name} row count {len(df)} != {expected_rows}")
        if df["row_id"].nunique() != len(df):
            raise RuntimeError(f"{split_name} has duplicate row_ids")

        _ = labels_to_ordinal(df["environmental_score_grade"].tolist())
        counts = df["environmental_score_grade"].value_counts().to_dict()
        exp_counts = expected_ver[split_name]["grade_counts"]
        for g, c in exp_counts.items():
            if int(counts.get(g, 0)) != int(c):
                raise RuntimeError(f"{split_name} grade {g} count {counts.get(g, 0)} != {c}")
        grade_checks[split_name] = {k: int(counts.get(k, 0)) for k in CLASSES}

        na_count = int(df["ingredients_normalized"].isna().sum())
        texts = df["ingredients_normalized"].fillna("").astype(str)
        empty_count = int((texts.str.strip() == "").sum())
        df = df.copy()
        df["ingredients_normalized"] = texts
        empty_stats[split_name] = {
            "total": int(len(df)),
            "missing_na_count": na_count,
            "empty_or_whitespace_count": empty_count,
            "empty_pct": round(100.0 * empty_count / len(df), 4),
        }
        dfs[split_name] = df

    tr_ids = set(dfs["train"]["row_id"])
    va_ids = set(dfs["validation"]["row_id"])
    te_ids = set(dfs["test"]["row_id"])
    if (tr_ids & va_ids) or (tr_ids & te_ids) or (va_ids & te_ids):
        raise RuntimeError("Overlapping row_ids detected across splits!")

    info = {
        "strategy": approval["primary_strategy"],
        "hashes": hashes,
        "empty_ingredients": empty_stats,
        "grade_counts": grade_checks,
    }
    return dfs["train"], dfs["validation"], dfs["test"], info


def _load_and_verify_baseline_vectorizers(
    expected_hashes: dict[str, str],
    tr_text: list[str],
    va_text: list[str],
    te_text: list[str],
) -> tuple[Any, Any, csr_matrix, csr_matrix, csr_matrix, dict[str, Any]]:
    base_cfg_path = XGB_BASE_DIR / "config_xgboost_baseline.yaml"
    word_path = XGB_BASE_DIR / "vectorizers" / "word_tfidf.joblib"
    char_path = XGB_BASE_DIR / "vectorizers" / "char_tfidf.joblib"

    base_cfg = yaml.safe_load(base_cfg_path.read_text())
    if base_cfg.get("split_hashes") != expected_hashes:
        raise RuntimeError("Baseline vectorizer provenance split_hashes mismatch!")

    word_vec = joblib.load(word_path)
    char_vec = joblib.load(char_path)

    # Verify parameters against expected baseline config
    assert word_vec.analyzer == "word" and tuple(word_vec.ngram_range) == (1, 2)
    assert word_vec.max_features == 15000 and word_vec.min_df == 2 and word_vec.max_df == 1.0
    assert word_vec.sublinear_tf is True and word_vec.strip_accents is None and word_vec.lowercase is True
    assert np.dtype(word_vec.dtype) == np.dtype(np.float64)

    assert char_vec.analyzer == "char_wb" and tuple(char_vec.ngram_range) == (3, 5)
    assert char_vec.max_features == 15000 and char_vec.min_df == 2 and char_vec.max_df == 1.0
    assert char_vec.sublinear_tf is True and char_vec.strip_accents is None and char_vec.lowercase is True
    assert np.dtype(char_vec.dtype) == np.dtype(np.float64)

    t0 = time.perf_counter()
    Xw_tr = word_vec.transform(tr_text)
    Xw_va = word_vec.transform(va_text)
    Xw_te = word_vec.transform(te_text)
    t_word = time.perf_counter() - t0

    t1 = time.perf_counter()
    Xc_tr = char_vec.transform(tr_text)
    Xc_va = char_vec.transform(va_text)
    Xc_te = char_vec.transform(te_text)
    t_char = time.perf_counter() - t1

    X_tr = hstack([Xw_tr, Xc_tr], format="csr")
    X_va = hstack([Xw_va, Xc_va], format="csr")
    X_te = hstack([Xw_te, Xc_te], format="csr")

    def _sparsity(m: csr_matrix) -> float:
        total = m.shape[0] * m.shape[1]
        return float(1.0 - (m.nnz / total)) if total else 0.0

    stats = {
        "source": "Reused verified fitted vectorizers from e1_xgboost_baseline/vectorizers/",
        "word_vectorizer_sha256": _sha256_file(word_path),
        "char_vectorizer_sha256": _sha256_file(char_path),
        "word_vocab_size": int(len(word_vec.vocabulary_)),
        "char_vocab_size": int(len(char_vec.vocabulary_)),
        "total_combined_features": int(X_tr.shape[1]),
        "shapes": {
            "train": list(X_tr.shape),
            "validation": list(X_va.shape),
            "test": list(X_te.shape),
        },
        "sparse_nnz": {
            "train": int(X_tr.nnz),
            "validation": int(X_va.nnz),
            "test": int(X_te.nnz),
        },
        "sparsity": {
            "train": _sparsity(X_tr),
            "validation": _sparsity(X_va),
            "test": _sparsity(X_te),
        },
        "sparse_storage_bytes": {
            "train": _sparse_nbytes(X_tr),
            "validation": _sparse_nbytes(X_va),
            "test": _sparse_nbytes(X_te),
        },
        "timings_sec": {
            "word_transform_all": round(t_word, 3),
            "char_transform_all": round(t_char, 3),
            "total_vectorization_sec": round(t_word + t_char, 3),
        },
    }
    return word_vec, char_vec, X_tr, X_va, X_te, stats


def _pava_nonincreasing(q_row: np.ndarray) -> np.ndarray:
    """Pool Adjacent Violators Algorithm (PAVA) for non-increasing projection onto [0, 1]."""
    blocks: list[list[float]] = [[float(v), 1.0] for v in q_row]
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][0] < blocks[i + 1][0]:
            w_sum = blocks[i][1] + blocks[i + 1][1]
            v_avg = (blocks[i][0] * blocks[i][1] + blocks[i + 1][0] * blocks[i + 1][1]) / w_sum
            blocks[i] = [v_avg, w_sum]
            blocks.pop(i + 1)
            if i > 0:
                i -= 1
        else:
            i += 1
    out = np.empty(len(q_row), dtype=np.float64)
    idx = 0
    for val, cnt in blocks:
        c = int(cnt)
        clamped = min(1.0, max(0.0, val))
        out[idx : idx + c] = clamped
        idx += c
    return out


def _apply_monotonicity_and_reconstruct(q_raw: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Diagnose monotonicity violations, apply non-increasing isotonic projection, and reconstruct 7-class probs."""
    diffs = np.diff(q_raw, axis=1)  # positive diff => q_{k+1} > q_k (violation)
    row_has_violation = np.any(diffs > 1e-12, axis=1)
    pair_violations = (diffs > 1e-12).sum(axis=0)
    max_violation = float(np.max(np.maximum(0.0, diffs))) if q_raw.size else 0.0

    q_corr = np.empty_like(q_raw, dtype=np.float64)
    for r in range(q_raw.shape[0]):
        if row_has_violation[r]:
            q_corr[r] = _pava_nonincreasing(q_raw[r])
        else:
            q_corr[r] = np.clip(q_raw[r], 0.0, 1.0)

    # Verify non-increasing after projection
    corr_diffs = np.diff(q_corr, axis=1)
    if np.any(corr_diffs > 1e-12):
        raise RuntimeError("Monotonicity violation remained after isotonic projection!")

    # Reconstruct 7-class probabilities
    p = np.empty((q_corr.shape[0], 7), dtype=np.float64)
    p[:, 0] = 1.0 - q_corr[:, 0]
    for j in range(1, 6):
        p[:, j] = q_corr[:, j - 1] - q_corr[:, j]
    p[:, 6] = q_corr[:, 5]

    p = np.clip(p, 0.0, None)
    row_sums = p.sum(axis=1, keepdims=True)
    p = np.divide(p, np.where(row_sums == 0.0, 1.0, row_sums))

    if np.isnan(p).any() or np.isinf(p).any() or (p < 0.0).any():
        raise RuntimeError("Invalid reconstructed 7-class probabilities (NaN/Inf/negative)")
    max_sum_dev = float(np.max(np.abs(p.sum(axis=1) - 1.0)))
    if max_sum_dev > 1e-6:
        raise RuntimeError(f"Reconstructed probability row sums deviate by {max_sum_dev}")

    diag = {
        "n_rows": int(q_raw.shape[0]),
        "rows_with_violation": int(row_has_violation.sum()),
        "rows_with_violation_pct": round(100.0 * float(row_has_violation.mean()), 4),
        "adjacent_pair_violations": [int(x) for x in pair_violations],
        "max_violation_magnitude": max_violation,
        "max_reconstructed_sum_deviation": max_sum_dev,
    }
    return q_corr, p, diag


def _compute_binary_threshold_metrics(z_true: np.ndarray, q_prob: np.ndarray) -> dict[str, Any]:
    z_pred = (q_prob >= 0.5).astype(int)
    acc = float(accuracy_score(z_true, z_pred))
    p, r, f1, _ = precision_recall_fscore_support(z_true, z_pred, average="binary", zero_division=0)
    auc = float(roc_auc_score(z_true, q_prob)) if len(np.unique(z_true)) == 2 else None
    ll = float(log_loss(z_true, np.clip(q_prob, 1e-15, 1.0 - 1e-15), labels=[0, 1]))
    cm = confusion_matrix(z_true, z_pred, labels=[0, 1]).tolist()
    return {
        "positive_support": int((z_true == 1).sum()),
        "negative_support": int((z_true == 0).sum()),
        "positive_rate": float(z_true.mean()),
        "accuracy": acc,
        "precision": float(p),
        "recall": float(r),
        "f1": float(f1),
        "roc_auc": auc,
        "binary_log_loss": ll,
        "confusion_matrix": cm,
    }


def _build_pred_df(
    df: pd.DataFrame,
    q_raw: np.ndarray,
    q_corr: np.ndarray,
    y_prob: np.ndarray,
    seed: int,
) -> pd.DataFrame:
    y_pred = np.argmax(y_prob, axis=1)
    data: dict[str, Any] = {
        "row_id": df["row_id"].values,
        "true_grade": df["environmental_score_grade"].values,
        "predicted_grade": [ORDINAL_TO_LABEL[int(i)] for i in y_pred],
        "predicted_ordinal_class": y_pred.astype(int),
    }
    for k in range(N_THRESHOLDS):
        data[f"raw_q_{k}"] = q_raw[:, k]
    for k in range(N_THRESHOLDS):
        data[f"corr_q_{k}"] = q_corr[:, k]
    for idx, cname in enumerate(["a_plus", "a", "b", "c", "d", "e", "f"]):
        data[f"prob_{cname}"] = y_prob[:, idx]
    data["seed"] = int(seed)
    data["model_id"] = MODEL_ID
    return pd.DataFrame(data)


def _save_cm_png(
    cm: np.ndarray,
    labels: list[str],
    title: str,
    out_path: Path,
    *,
    normalize: bool = False,
) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 5.8) if len(labels) == 7 else (5.2, 4.4))
    data = cm.astype(np.float64)
    if normalize:
        row_sums = data.sum(axis=1, keepdims=True)
        data = np.divide(data, np.where(row_sums == 0, 1.0, row_sums))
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
            txt = f"{data[i, j]*100:.1f}%" if normalize else f"{int(cm[i, j]):,}"
            ax.text(
                j, i, txt,
                ha="center", va="center",
                color="white" if data[i, j] > thresh else "black",
                fontsize=8 if len(labels) == 7 else 9,
            )
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _save_per_class_plot(metrics_dict: dict[str, Any], out_path: Path) -> None:
    per_cls = metrics_dict["per_class"]
    labels = [per_cls[c]["display"] for c in CLASSES]
    prec = [per_cls[c]["precision"] for c in CLASSES]
    rec = [per_cls[c]["recall"] for c in CLASSES]
    f1 = [per_cls[c]["f1"] for c in CLASSES]
    x = np.arange(len(labels))
    w = 0.25
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    ax.bar(x - w, prec, width=w, label="Precision")
    ax.bar(x, rec, width=w, label="Recall")
    ax.bar(x + w, f1, width=w, label="F1")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("Score")
    ax.set_title("M3b Ordinal XGBoost (Seed 0 Test) — Per-Class Precision, Recall, F1")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _save_calibration_plot(metrics_dict: dict[str, Any], out_path: Path) -> None:
    bins = metrics_dict["calibration_spec"]["ece_bins"]
    confs = [b["mean_confidence"] for b in bins if b["count"] > 0]
    accs = [b["accuracy"] for b in bins if b["count"] > 0]
    counts = [b["count"] for b in bins if b["count"] > 0]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.8, 6.4), gridspec_kw={"height_ratios": [3, 1]}, sharex=True)
    ax1.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
    ax1.plot(confs, accs, "o-", label=f"M3b Ordinal XGBoost (ECE={metrics_dict['ece']:.4f})")
    ax1.set_ylabel("Observed Accuracy")
    ax1.set_ylim(0.0, 1.0)
    ax1.set_xlim(0.0, 1.0)
    ax1.set_title("M3b Ordinal XGBoost (Seed 0 Test) — Reliability Diagram (10 Bins)")
    ax1.legend()
    ax1.grid(alpha=0.3)
    centers = [(b["lower"] + b["upper"]) / 2.0 for b in bins if b["count"] > 0]
    ax2.bar(centers, counts, width=0.08, alpha=0.75)
    ax2.set_xlabel("Mean Predicted Confidence")
    ax2.set_ylabel("Count")
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _save_threshold_plot(thresh_metrics: list[dict[str, Any]], out_path: Path) -> None:
    labels = [f"T{k}" for k in range(N_THRESHOLDS)]
    accs = [m["accuracy"] for m in thresh_metrics]
    f1s = [m["f1"] for m in thresh_metrics]
    aucs = [m["roc_auc"] or 0.0 for m in thresh_metrics]
    x = np.arange(len(labels))
    w = 0.25
    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    ax.bar(x - w, accs, width=w, label="Binary Accuracy")
    ax.bar(x, f1s, width=w, label="Binary F1")
    ax.bar(x + w, aucs, width=w, label="ROC-AUC")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("Score")
    ax.set_title("M3b Seed-0 Test — Per-Threshold Binary Classifier Performance")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _save_violation_plot(diag: dict[str, Any], out_path: Path) -> None:
    pairs = ["q0<q1", "q1<q2", "q2<q3", "q3<q4", "q4<q5"]
    counts = diag["adjacent_pair_violations"]
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    ax.bar(pairs, counts, color="#f59e0b")
    ax.set_ylabel("Violation Count (rows)")
    ax.set_title(
        f"M3b Seed-0 Test Raw Monotonicity Violations ({diag['rows_with_violation']:,} / {diag['n_rows']:,} rows = {diag['rows_with_violation_pct']:.2f}%)"
    )
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _extract_top30_gain_by_threshold(
    models: list[xgb.XGBClassifier],
    word_vec: Any,
    char_vec: Any,
) -> pd.DataFrame:
    word_inv = {int(idx): tok for tok, idx in word_vec.vocabulary_.items()}
    char_inv = {int(idx): tok for tok, idx in char_vec.vocabulary_.items()}
    word_offset = len(word_vec.vocabulary_)

    all_rows: list[dict[str, Any]] = []
    for k, model in enumerate(models):
        gain_scores = model.get_booster().get_score(importance_type="gain")
        rows: list[dict[str, Any]] = []
        for feat_key, gain in gain_scores.items():
            if not feat_key.startswith("f"):
                continue
            idx = int(feat_key[1:])
            if idx < word_offset:
                ftype = "word"
                ftext = word_inv.get(idx, f"<unknown_word_{idx}>")
            else:
                ftype = "char"
                ftext = char_inv.get(idx - word_offset, f"<unknown_char_{idx}>")
            rows.append({
                "threshold": k,
                "threshold_name": THRESHOLD_NAMES[k],
                "feature_index": idx,
                "feature_text": ftext,
                "feature_type": ftype,
                "gain_importance": float(gain),
            })
        top_df = pd.DataFrame(rows).sort_values("gain_importance", ascending=False).head(30).reset_index(drop=True)
        top_df.insert(0, "rank", np.arange(1, len(top_df) + 1))
        all_rows.extend(top_df.to_dict(orient="records"))
    return pd.DataFrame(all_rows)


def main() -> None:
    t_total_start = time.perf_counter()

    for sub in [
        "checkpoints/seed_0_selection",
        "confusion_matrices",
        "metrics",
        "plots",
        "predictions/validation",
        "predictions/test",
    ]:
        (OUT_DIR / sub).mkdir(parents=True, exist_ok=True)

    print("1/7 Verifying approved splits and loading data...")
    df_tr, df_va, df_te, split_info = _verify_splits_and_load()
    y_tr = labels_to_ordinal(df_tr["environmental_score_grade"].tolist())
    y_va = labels_to_ordinal(df_va["environmental_score_grade"].tolist())
    y_te = labels_to_ordinal(df_te["environmental_score_grade"].tolist())

    print("2/7 Loading and verifying baseline TF-IDF vectorizers (15k word + 15k char_wb)...")
    word_vec, char_vec, X_tr, X_va, X_te, vec_stats = _load_and_verify_baseline_vectorizers(
        split_info["hashes"],
        df_tr["ingredients_normalized"].tolist(),
        df_va["ingredients_normalized"].tolist(),
        df_te["ingredients_normalized"].tolist(),
    )
    (OUT_DIR / "feature_metadata.json").write_text(json.dumps(vec_stats, indent=2))
    print(
        f"    Word vocab: {vec_stats['word_vocab_size']:,}, Char vocab: {vec_stats['char_vocab_size']:,}, "
        f"Combined: {vec_stats['total_combined_features']:,} transformed in {vec_stats['timings_sec']['total_vectorization_sec']}s"
    )

    # Record binary class distributions for all 6 thresholds across all 3 splits
    threshold_distributions: list[dict[str, Any]] = []
    for k in range(N_THRESHOLDS):
        z_tr_k = (y_tr > k).astype(int)
        z_va_k = (y_va > k).astype(int)
        z_te_k = (y_te > k).astype(int)
        threshold_distributions.append({
            "threshold": k,
            "name": THRESHOLD_NAMES[k],
            "train_pos": int((z_tr_k == 1).sum()),
            "train_neg": int((z_tr_k == 0).sum()),
            "train_pos_pct": round(100.0 * float(z_tr_k.mean()), 2),
            "val_pos": int((z_va_k == 1).sum()),
            "val_neg": int((z_va_k == 0).sum()),
            "val_pos_pct": round(100.0 * float(z_va_k.mean()), 2),
            "test_pos": int((z_te_k == 1).sum()),
            "test_neg": int((z_te_k == 0).sum()),
            "test_pos_pct": round(100.0 * float(z_te_k.mean()), 2),
        })

    print("3/7 Running Seed-0 early-stopping selection across 6 binary thresholds...")
    t_s0_start = time.perf_counter()
    s0_selection_rows: list[dict[str, Any]] = []
    s0_va_q_raw = np.empty((len(df_va), N_THRESHOLDS), dtype=np.float64)
    best_n_estimators_by_t: list[int] = []

    for k in range(N_THRESHOLDS):
        z_tr_k = (y_tr > k).astype(int)
        z_va_k = (y_va > k).astype(int)
        t_k = time.perf_counter()
        clf = xgb.XGBClassifier(
            **XGB_BINARY_PARAMS,
            early_stopping_rounds=EARLY_STOPPING_ROUNDS,
            random_state=0,
        )
        clf.fit(X_tr, z_tr_k, eval_set=[(X_va, z_va_k)], verbose=False)
        fit_sec_k = time.perf_counter() - t_k

        clf.save_model(str(OUT_DIR / "checkpoints" / "seed_0_selection" / f"threshold_{k}.json"))
        best_iter = int(clf.best_iteration)
        best_n_est = best_iter + 1
        best_n_estimators_by_t.append(best_n_est)
        q_va_k = clf.predict_proba(X_va)[:, 1]
        s0_va_q_raw[:, k] = q_va_k

        bm = _compute_binary_threshold_metrics(z_va_k, q_va_k)
        s0_selection_rows.append({
            "threshold": k,
            "name": THRESHOLD_NAMES[k],
            "best_iteration_0_indexed": best_iter,
            "best_n_estimators_frozen": best_n_est,
            "best_val_logloss": float(clf.best_score),
            "fit_sec": round(fit_sec_k, 3),
            **bm,
        })
        print(
            f"    Threshold {k} ({THRESHOLD_NAMES[k]}): best_iter={best_iter} (n_est={best_n_est}) | "
            f"val_logloss={clf.best_score:.4f} | val_f1={bm['f1']:.4f} | auc={bm['roc_auc']:.4f} ({fit_sec_k:.1f}s)"
        )

    seed0_sel_total_sec = time.perf_counter() - t_s0_start
    s0_va_q_corr, s0_va_prob, s0_va_mono = _apply_monotonicity_and_reconstruct(s0_va_q_raw)
    s0_va_pred = np.argmax(s0_va_prob, axis=1)
    s0_va_metrics = compute_all_metrics(y_va, s0_va_pred, s0_va_prob)
    print(
        f"    Seed-0 selection total: {seed0_sel_total_sec:.1f}s | Val Exact Acc={s0_va_metrics['exact_accuracy']:.4f} | "
        f"Macro-F1={s0_va_metrics['macro_f1']:.4f} | QWK={s0_va_metrics['qwk']:.4f} | "
        f"Violations={s0_va_mono['rows_with_violation_pct']:.2f}%"
    )

    estimated_total_sec = vec_stats["timings_sec"]["total_vectorization_sec"] + seed0_sel_total_sec * (len(SEEDS) + 1)
    if estimated_total_sec > MAX_ESTIMATED_TOTAL_SEC:
        raise RuntimeError(
            f"Estimated total runtime {estimated_total_sec:.1f}s exceeds 2-hour limit ({MAX_ESTIMATED_TOTAL_SEC}s). "
            f"Seed-0 took {seed0_sel_total_sec:.1f}s; peak RSS {_peak_rss_mb():.1f} MB. Stopping for approval."
        )

    selected_config = {
        "experiment_id": "E1_M3b_OrdinalXGBoost",
        "model_id": MODEL_ID,
        "split_strategy": split_info["strategy"],
        "split_hashes": split_info["hashes"],
        "input_feature": "ingredients_normalized",
        "target_column": "environmental_score_grade",
        "classes": CLASSES,
        "xgboost_version": xgb.__version__,
        "early_stopping_api": "XGBClassifier(..., early_stopping_rounds=25, eval_metric='logloss').fit(X_tr, z_tr_k, eval_set=[(X_va, z_va_k)])",
        "binary_base_hyperparameters": XGB_BINARY_PARAMS,
        "early_stopping_rounds_seed0": EARLY_STOPPING_ROUNDS,
        "threshold_best_n_estimators": best_n_estimators_by_t,
        "five_seed_protocol": (
            "Seeds 0..4 each train 6 independent binary XGBoost classifiers using threshold-specific "
            "best_n_estimators selected from Seed-0 validation early stopping, without re-running early stopping."
        ),
        "seeds": SEEDS,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
    }
    (OUT_DIR / "config_m3b.yaml").write_text(yaml.safe_dump(selected_config, sort_keys=False))

    print(f"4/7 Running 5-seed final evaluation (seeds {SEEDS}, fixed n_estimators={best_n_estimators_by_t})...")
    seed_rows: list[dict[str, Any]] = []
    per_seed_val_metrics: dict[str, Any] = {}
    per_seed_test_metrics: dict[str, Any] = {}
    seed0_final_models: list[xgb.XGBClassifier] = []
    seed0_te_prob: np.ndarray | None = None
    seed0_te_pred: np.ndarray | None = None
    seed0_te_mono: dict[str, Any] | None = None
    seed0_te_thresh_metrics: list[dict[str, Any]] = []
    t_five_start = time.perf_counter()

    for seed in SEEDS:
        t_seed = time.perf_counter()
        va_q_raw = np.empty((len(df_va), N_THRESHOLDS), dtype=np.float64)
        te_q_raw = np.empty((len(df_te), N_THRESHOLDS), dtype=np.float64)
        ckpt_dir = OUT_DIR / "checkpoints" / f"seed_{seed}"
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        seed_models: list[xgb.XGBClassifier] = []
        fit_sec_total = 0.0
        va_inf_sec = 0.0
        te_inf_sec = 0.0
        te_thresh_m: list[dict[str, Any]] = []

        for k in range(N_THRESHOLDS):
            z_tr_k = (y_tr > k).astype(int)
            z_te_k = (y_te > k).astype(int)
            params_k = {**XGB_BINARY_PARAMS, "n_estimators": best_n_estimators_by_t[k]}
            t_fk = time.perf_counter()
            clf = xgb.XGBClassifier(**params_k, random_state=seed)
            clf.fit(X_tr, z_tr_k, verbose=False)
            fit_sec_total += time.perf_counter() - t_fk
            clf.save_model(str(ckpt_dir / f"threshold_{k}.json"))

            t_iv = time.perf_counter()
            va_q_raw[:, k] = clf.predict_proba(X_va)[:, 1]
            va_inf_sec += time.perf_counter() - t_iv

            t_it = time.perf_counter()
            te_q_k = clf.predict_proba(X_te)[:, 1]
            te_inf_sec += time.perf_counter() - t_it
            te_q_raw[:, k] = te_q_k

            te_thresh_m.append({"threshold": k, "name": THRESHOLD_NAMES[k], **_compute_binary_threshold_metrics(z_te_k, te_q_k)})
            if seed == 0:
                seed_models.append(clf)

        va_q_corr, va_prob, va_mono = _apply_monotonicity_and_reconstruct(va_q_raw)
        te_q_corr, te_prob, te_mono = _apply_monotonicity_and_reconstruct(te_q_raw)

        va_pred = np.argmax(va_prob, axis=1)
        te_pred = np.argmax(te_prob, axis=1)
        va_m = compute_all_metrics(y_va, va_pred, va_prob)
        te_m = compute_all_metrics(y_te, te_pred, te_prob)

        per_seed_val_metrics[f"seed_{seed}"] = va_m
        per_seed_test_metrics[f"seed_{seed}"] = te_m

        va_df = _build_pred_df(df_va, va_q_raw, va_q_corr, va_prob, seed)
        te_df = _build_pred_df(df_te, te_q_raw, te_q_corr, te_prob, seed)
        va_df.to_parquet(OUT_DIR / "predictions" / "validation" / f"seed_{seed}.parquet", index=False)
        te_df.to_parquet(OUT_DIR / "predictions" / "test" / f"seed_{seed}.parquet", index=False)

        if seed == 0:
            seed0_final_models = seed_models
            seed0_te_prob = te_prob
            seed0_te_pred = te_pred
            seed0_te_mono = te_mono
            seed0_te_thresh_metrics = te_thresh_m
            va_df.to_parquet(OUT_DIR / "predictions" / "m3b_validation_predictions.parquet", index=False)
            te_df.to_parquet(OUT_DIR / "predictions" / "m3b_test_predictions.parquet", index=False)

        seed_rows.append({
            "seed": seed,
            "fit_sec": round(fit_sec_total, 3),
            "val_inf_sec": round(va_inf_sec, 3),
            "test_inf_sec": round(te_inf_sec, 3),
            "val_violation_pct": va_mono["rows_with_violation_pct"],
            "test_violation_pct": te_mono["rows_with_violation_pct"],
            "val_exact_accuracy": va_m["exact_accuracy"],
            "val_macro_f1": va_m["macro_f1"],
            "val_ordinal_mae": va_m["ordinal_mae"],
            "val_log_loss": va_m["multiclass_log_loss"],
            "test_exact_accuracy": te_m["exact_accuracy"],
            "test_adjacent_accuracy_pm1": te_m["adjacent_accuracy_pm1"],
            "test_three_tier_accuracy": te_m["three_tier_accuracy"],
            "test_macro_precision": te_m["macro_precision"],
            "test_macro_recall": te_m["macro_recall"],
            "test_macro_f1": te_m["macro_f1"],
            "test_weighted_precision": te_m["weighted_precision"],
            "test_weighted_recall": te_m["weighted_recall"],
            "test_weighted_f1": te_m["weighted_f1"],
            "test_three_tier_macro_f1": te_m["three_tier_macro_f1"],
            "test_ordinal_mae": te_m["ordinal_mae"],
            "test_off_by_2_or_more_pct": te_m["off_by_2_or_more_pct"],
            "test_qwk": te_m["qwk"],
            "test_multiclass_log_loss": te_m["multiclass_log_loss"],
            "test_multiclass_brier_score": te_m["multiclass_brier_score"],
            "test_ece": te_m["ece"],
        })
        print(
            f"    Seed {seed} ({time.perf_counter() - t_seed:.1f}s): test_acc={te_m['exact_accuracy']:.4f} | "
            f"adj={te_m['adjacent_accuracy_pm1']:.4f} | macro_f1={te_m['macro_f1']:.4f} | "
            f"qwk={te_m['qwk']:.4f} | viol={te_mono['rows_with_violation_pct']:.2f}%"
        )

    five_seed_train_sec = time.perf_counter() - t_five_start

    summary_keys = [
        "exact_accuracy",
        "adjacent_accuracy_pm1",
        "three_tier_accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_precision",
        "weighted_recall",
        "weighted_f1",
        "three_tier_macro_f1",
        "ordinal_mae",
        "off_by_2_or_more_pct",
        "qwk",
        "multiclass_log_loss",
        "multiclass_brier_score",
        "ece",
    ]
    five_seed_summary: dict[str, dict[str, float]] = {}
    for k in summary_keys:
        vals = np.array([per_seed_test_metrics[f"seed_{s}"][k] for s in SEEDS], dtype=np.float64)
        five_seed_summary[k] = {
            "mean": float(vals.mean()),
            "std": float(vals.std(ddof=1)),
        }

    pd.DataFrame(seed_rows).to_csv(OUT_DIR / "metrics" / "m3b_seed_summary.csv", index=False)
    pd.DataFrame(s0_selection_rows).to_csv(OUT_DIR / "metrics" / "m3b_seed0_threshold_val_metrics.csv", index=False)
    pd.DataFrame(seed0_te_thresh_metrics).to_csv(OUT_DIR / "metrics" / "m3b_seed0_threshold_test_metrics.csv", index=False)

    print("5/7 Computing Seed-0 bootstrap 95% CIs, confusion matrices, plots, and per-threshold gain features...")
    assert seed0_te_prob is not None and seed0_te_pred is not None and seed0_te_mono is not None
    bootstrap_cis = compute_bootstrap_cis(
        y_te, seed0_te_pred, seed0_te_prob, n_resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED
    )
    (OUT_DIR / "metrics" / "bootstrap_cis.json").write_text(json.dumps(bootstrap_cis, indent=2))

    s0_test_metrics = per_seed_test_metrics["seed_0"]
    (OUT_DIR / "metrics" / "m3b_validation_metrics.json").write_text(
        json.dumps(
            {
                "seed_0_early_stop": s0_va_metrics,
                "seed_0_threshold_val": s0_selection_rows,
                "seed_0_monotonicity": s0_va_mono,
                "per_seed_fixed_rounds": per_seed_val_metrics,
            },
            indent=2,
        )
    )
    (OUT_DIR / "metrics" / "m3b_test_metrics.json").write_text(
        json.dumps(
            {
                "five_seed_summary": five_seed_summary,
                "seed_0_full": s0_test_metrics,
                "seed_0_threshold_test": seed0_te_thresh_metrics,
                "seed_0_monotonicity": seed0_te_mono,
                "bootstrap_95_cis_seed_0": bootstrap_cis,
                "per_seed": per_seed_test_metrics,
            },
            indent=2,
        )
    )

    pc_rows = [{"grade": c, **s0_test_metrics["per_class"][c]} for c in CLASSES]
    pd.DataFrame(pc_rows).to_csv(OUT_DIR / "per_class_metrics.csv", index=False)

    cm7 = np.array(s0_test_metrics["confusion_matrix_7class_counts"], dtype=int)
    cm7_norm = np.array(s0_test_metrics["confusion_matrix_7class_normalized"], dtype=np.float64)
    cm3 = np.array(s0_test_metrics["confusion_matrix_3tier_counts"], dtype=int)
    pd.DataFrame(cm7, index=DISPLAY_CLASSES, columns=DISPLAY_CLASSES).to_csv(
        OUT_DIR / "confusion_matrices" / "m3b_test_7class_counts.csv"
    )
    pd.DataFrame(cm7_norm, index=DISPLAY_CLASSES, columns=DISPLAY_CLASSES).to_csv(
        OUT_DIR / "confusion_matrices" / "m3b_test_7class_normalized.csv"
    )
    pd.DataFrame(cm3, index=TIER_DISPLAY, columns=TIER_DISPLAY).to_csv(
        OUT_DIR / "confusion_matrices" / "m3b_test_3tier.csv"
    )

    _save_cm_png(cm7, DISPLAY_CLASSES, "M3b Ordinal XGBoost (Seed 0 Test) — 7-Class Counts", OUT_DIR / "confusion_matrices" / "m3b_test_7class.png", normalize=False)
    _save_cm_png(cm7, DISPLAY_CLASSES, "M3b Ordinal XGBoost (Seed 0 Test) — 7-Class Normalized", OUT_DIR / "confusion_matrices" / "m3b_test_7class_normalized.png", normalize=True)
    _save_cm_png(cm3, TIER_DISPLAY, "M3b Ordinal XGBoost (Seed 0 Test) — 3-Tier Counts", OUT_DIR / "confusion_matrices" / "m3b_test_3tier.png", normalize=False)
    _save_per_class_plot(s0_test_metrics, OUT_DIR / "plots" / "per_class_performance.png")
    _save_calibration_plot(s0_test_metrics, OUT_DIR / "plots" / "calibration_plot.png")
    _save_threshold_plot(seed0_te_thresh_metrics, OUT_DIR / "plots" / "threshold_performance.png")
    _save_violation_plot(seed0_te_mono, OUT_DIR / "plots" / "monotonicity_violations.png")

    top30_df = _extract_top30_gain_by_threshold(seed0_final_models, word_vec, char_vec)
    top30_df.to_csv(OUT_DIR / "top30_gain_features_by_threshold.csv", index=False)

    total_exec_sec = time.perf_counter() - t_total_start
    peak_rss = _peak_rss_mb()

    training_log = {
        "environment": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "xgboost": xgb.__version__,
            "scikit_learn": sklearn.__version__,
            "scipy": scipy.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "split_verification": split_info,
        "vectorization": vec_stats,
        "threshold_distributions": threshold_distributions,
        "seed0_selection": {
            "best_n_estimators_by_threshold": best_n_estimators_by_t,
            "seed0_selection_total_sec": round(seed0_sel_total_sec, 3),
            "per_threshold": s0_selection_rows,
            "val_monotonicity": s0_va_mono,
        },
        "five_seed_runs": seed_rows,
        "five_seed_summary": five_seed_summary,
        "selective_prediction": {
            "available_in_prior_models": False,
            "note": "Neither M1 nor XGBoostBaseline has a completed selective prediction analysis; per protocol, none was included.",
        },
        "timings_sec": {
            "vectorization_sec": vec_stats["timings_sec"]["total_vectorization_sec"],
            "seed0_selection_sec": round(seed0_sel_total_sec, 3),
            "five_seed_total_sec": round(five_seed_train_sec, 3),
            "total_execution_sec": round(total_exec_sec, 3),
        },
        "peak_rss_mb": round(peak_rss, 2),
    }
    (OUT_DIR / "training_log.json").write_text(json.dumps(training_log, indent=2))

    print("6/7 Writing comparison report and final Markdown report...")
    m1_test = json.loads((M1_DIR / "metrics" / "m1_test_metrics.json").read_text())
    m1_log = json.loads((M1_DIR / "training_log.json").read_text())
    m2_test = json.loads((M2_DIR / "metrics" / "m2_test_metrics.json").read_text())
    xgb_test = json.loads((XGB_BASE_DIR / "metrics" / "xgb_test_metrics.json").read_text())
    xgb_log = json.loads((XGB_BASE_DIR / "training_log.json").read_text())

    m1_train_sec = m1_log["final_model_fit"]["training_time_sec"]
    m2_blend_5s = m2_test["blend"]["five_seed_summary"]
    xgb_5s = xgb_test["five_seed_summary"]
    xgb_mean_fit = float(np.mean([r["fit_sec"] for r in xgb_log["five_seed_runs"]]))
    xgb_mean_inf = float(np.mean([r["test_inf_sec"] for r in xgb_log["five_seed_runs"]]))
    m3b_mean_fit = float(np.mean([r["fit_sec"] for r in seed_rows]))
    m3b_mean_inf = float(np.mean([r["test_inf_sec"] for r in seed_rows]))

    def _fmt_ms(summary: dict[str, dict[str, float]], key: str, pct: bool = False) -> str:
        m = summary[key]["mean"]
        s = summary[key]["std"]
        return f"{m*100:.2f}% ± {s*100:.2f}%" if pct else f"{m:.4f} ± {s:.4f}"

    comp_lines = [
        "# Phase 2A — E1 Comparison: M1 vs M2 (Blend) vs XGBoostBaseline vs M3b (Ordinal XGBoost)",
        "",
        "## Test-Set Comparison Table (6,826 rows)",
        "",
        "| Metric | M1 (Seed 0) | M2 Blend (5-Seed) | XGBoostBaseline (5-Seed) | M3b Ordinal XGBoost (5-Seed) | M3b (Seed 0 + 95% Bootstrap CI) |",
        "|---|---:|---:|---:|---:|---:|",
        f"| Exact Accuracy | {m1_test['exact_accuracy']*100:.2f}% | {_fmt_ms(m2_blend_5s, 'exact_accuracy', True)} | {_fmt_ms(xgb_5s, 'exact_accuracy', True)} | {_fmt_ms(five_seed_summary, 'exact_accuracy', True)} | {s0_test_metrics['exact_accuracy']*100:.2f}% [{bootstrap_cis['exact_accuracy']['ci_95_low']*100:.2f}%, {bootstrap_cis['exact_accuracy']['ci_95_high']*100:.2f}%] |",
        f"| Adjacent Accuracy (±1) | {m1_test['adjacent_accuracy_pm1']*100:.2f}% | {_fmt_ms(m2_blend_5s, 'adjacent_accuracy_pm1', True)} | {_fmt_ms(xgb_5s, 'adjacent_accuracy_pm1', True)} | {_fmt_ms(five_seed_summary, 'adjacent_accuracy_pm1', True)} | {s0_test_metrics['adjacent_accuracy_pm1']*100:.2f}% [{bootstrap_cis['adjacent_accuracy_pm1']['ci_95_low']*100:.2f}%, {bootstrap_cis['adjacent_accuracy_pm1']['ci_95_high']*100:.2f}%] |",
        f"| Three-Tier Accuracy | {m1_test['three_tier_accuracy']*100:.2f}% | {_fmt_ms(m2_blend_5s, 'three_tier_accuracy', True)} | {_fmt_ms(xgb_5s, 'three_tier_accuracy', True)} | {_fmt_ms(five_seed_summary, 'three_tier_accuracy', True)} | {s0_test_metrics['three_tier_accuracy']*100:.2f}% [{bootstrap_cis['three_tier_accuracy']['ci_95_low']*100:.2f}%, {bootstrap_cis['three_tier_accuracy']['ci_95_high']*100:.2f}%] |",
        f"| Macro-F1 | {m1_test['macro_f1']:.4f} | {_fmt_ms(m2_blend_5s, 'macro_f1')} | {_fmt_ms(xgb_5s, 'macro_f1')} | {_fmt_ms(five_seed_summary, 'macro_f1')} | {s0_test_metrics['macro_f1']:.4f} [{bootstrap_cis['macro_f1']['ci_95_low']:.4f}, {bootstrap_cis['macro_f1']['ci_95_high']:.4f}] |",
        f"| Weighted-F1 | {m1_test['weighted_f1']:.4f} | {_fmt_ms(m2_blend_5s, 'weighted_f1')} | {_fmt_ms(xgb_5s, 'weighted_f1')} | {_fmt_ms(five_seed_summary, 'weighted_f1')} | {s0_test_metrics['weighted_f1']:.4f} |",
        f"| Ordinal MAE | {m1_test['ordinal_mae']:.4f} | {_fmt_ms(m2_blend_5s, 'ordinal_mae')} | {_fmt_ms(xgb_5s, 'ordinal_mae')} | {_fmt_ms(five_seed_summary, 'ordinal_mae')} | {s0_test_metrics['ordinal_mae']:.4f} [{bootstrap_cis['ordinal_mae']['ci_95_low']:.4f}, {bootstrap_cis['ordinal_mae']['ci_95_high']:.4f}] |",
        f"| QWK | {m1_test['qwk']:.4f} | {_fmt_ms(m2_blend_5s, 'qwk')} | {_fmt_ms(xgb_5s, 'qwk')} | {_fmt_ms(five_seed_summary, 'qwk')} | {s0_test_metrics['qwk']:.4f} |",
        f"| Off-by-≥2 Rate | {m1_test['off_by_2_or_more_pct']:.2f}% | {m2_blend_5s['off_by_2_or_more_pct']['mean']:.2f}% ± {m2_blend_5s['off_by_2_or_more_pct']['std']:.2f}% | {xgb_5s['off_by_2_or_more_pct']['mean']:.2f}% ± {xgb_5s['off_by_2_or_more_pct']['std']:.2f}% | {five_seed_summary['off_by_2_or_more_pct']['mean']:.2f}% ± {five_seed_summary['off_by_2_or_more_pct']['std']:.2f}% | {s0_test_metrics['off_by_2_or_more_pct']:.2f}% |",
        f"| Log Loss | {m1_test['multiclass_log_loss']:.4f} | {_fmt_ms(m2_blend_5s, 'multiclass_log_loss')} | {_fmt_ms(xgb_5s, 'multiclass_log_loss')} | {_fmt_ms(five_seed_summary, 'multiclass_log_loss')} | {s0_test_metrics['multiclass_log_loss']:.4f} [{bootstrap_cis['multiclass_log_loss']['ci_95_low']:.4f}, {bootstrap_cis['multiclass_log_loss']['ci_95_high']:.4f}] |",
        f"| Brier Score | {m1_test['multiclass_brier_score']:.4f} | {_fmt_ms(m2_blend_5s, 'multiclass_brier_score')} | {_fmt_ms(xgb_5s, 'multiclass_brier_score')} | {_fmt_ms(five_seed_summary, 'multiclass_brier_score')} | {s0_test_metrics['multiclass_brier_score']:.4f} [{bootstrap_cis['multiclass_brier_score']['ci_95_low']:.4f}, {bootstrap_cis['multiclass_brier_score']['ci_95_high']:.4f}] |",
        f"| ECE (10-bin) | {m1_test['ece']:.4f} | {_fmt_ms(m2_blend_5s, 'ece')} | {_fmt_ms(xgb_5s, 'ece')} | {_fmt_ms(five_seed_summary, 'ece')} | {s0_test_metrics['ece']:.4f} [{bootstrap_cis['ece']['ci_95_low']:.4f}, {bootstrap_cis['ece']['ci_95_high']:.4f}] |",
        f"| Train Duration (per seed) | {m1_train_sec:.2f}s | N/A | {xgb_mean_fit:.2f}s | {m3b_mean_fit:.2f}s (6 binary models) | {seed_rows[0]['fit_sec']:.2f}s |",
        f"| Test Inference Duration | N/A | N/A | {xgb_mean_inf:.3f}s | {m3b_mean_inf:.3f}s | {seed_rows[0]['test_inf_sec']:.3f}s |",
        "",
    ]
    (OUT_DIR / "comparison_m1_m2_xgb_m3b.md").write_text("\n".join(comp_lines))

    e_cls = s0_test_metrics["per_class"]["e"]
    f_cls = s0_test_metrics["per_class"]["f"]
    report_lines = [
        "# Phase 2A — E1 / Model M3b (Ordinal XGBoost) Report",
        "",
        "> **Scope & Interpretation Notice:** This model predicts existing Open Food Facts Eco-Grade labels (`environmental_score_grade`) from `ingredients_normalized` only. It does **not** independently calculate lifecycle environmental impact.",
        "",
        "## 1. Objective & Ordinal Threshold Formulation",
        "- Evaluates whether decomposing the 7-class Eco-Grade problem into 6 cumulative binary thresholds (`q_k = P(y > k | x)` for `k = 0..5`) improves ordinal alignment, adjacent accuracy, and grade-distance errors over multiclass `XGBoostBaseline`.",
        "",
        "## 2. TF-IDF Feature Extraction",
        f"- Reused and verified the fitted `XGBoostBaseline` vectorizers (`15,000` word `(1,2)` + `15,000` char_wb `(3,5)` = `30,000` sparse features, `min_df=2`, `sublinear_tf=True`, `lowercase=True`, `strip_accents=None`, `float64`).",
        f"- Transformation time across Train/Val/Test: `{vec_stats['timings_sec']['total_vectorization_sec']}s`.",
        "",
        "## 3. Binary Class Distributions & Seed-0 Best Iterations",
        "",
        "| Threshold | Meaning | Train Pos (%) | Val Pos (%) | Test Pos (%) | Best Iter (0-idx) | Frozen `n_estimators` | Val LogLoss |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for d, s in zip(threshold_distributions, s0_selection_rows):
        report_lines.append(
            f"| T{d['threshold']} | {d['name']} | {d['train_pos']:,} ({d['train_pos_pct']}%) | {d['val_pos']:,} ({d['val_pos_pct']}%) | {d['test_pos']:,} ({d['test_pos_pct']}%) | {s['best_iteration_0_indexed']} | {s['best_n_estimators_frozen']} | {s['best_val_logloss']:.4f} |"
        )

    report_lines.extend([
        "",
        "## 4. Monotonicity Correction & Probability Reconstruction",
        f"- **Seed-0 Test raw monotonicity violations:** `{seed0_te_mono['rows_with_violation']:,} / {seed0_te_mono['n_rows']:,}` rows (`{seed0_te_mono['rows_with_violation_pct']:.2f}%`), max violation `{seed0_te_mono['max_violation_magnitude']:.4f}`.",
        "- Applied row-wise non-increasing Pool Adjacent Violators Algorithm (PAVA) onto `[0, 1]`, followed by `p_0 = 1 - q_0`, `p_j = q_{j-1} - q_j` (`j=1..5`), `p_6 = q_5`.",
        "",
        "## 5. Five-Seed Test Results (Seeds 0–4, Fixed Per-Threshold Boosting Rounds)",
        f"- **Exact Accuracy:** {five_seed_summary['exact_accuracy']['mean']*100:.2f}% ± {five_seed_summary['exact_accuracy']['std']*100:.2f}%",
        f"- **Adjacent Accuracy (±1):** {five_seed_summary['adjacent_accuracy_pm1']['mean']*100:.2f}% ± {five_seed_summary['adjacent_accuracy_pm1']['std']*100:.2f}%",
        f"- **Three-Tier Accuracy:** {five_seed_summary['three_tier_accuracy']['mean']*100:.2f}% ± {five_seed_summary['three_tier_accuracy']['std']*100:.2f}%",
        f"- **Macro-F1:** {five_seed_summary['macro_f1']['mean']:.4f} ± {five_seed_summary['macro_f1']['std']:.4f}",
        f"- **Ordinal MAE:** {five_seed_summary['ordinal_mae']['mean']:.4f} ± {five_seed_summary['ordinal_mae']['std']:.4f}",
        f"- **QWK:** {five_seed_summary['qwk']['mean']:.4f} ± {five_seed_summary['qwk']['std']:.4f}",
        f"- **Log Loss:** {five_seed_summary['multiclass_log_loss']['mean']:.4f} ± {five_seed_summary['multiclass_log_loss']['std']:.4f}",
        f"- **Brier Score:** {five_seed_summary['multiclass_brier_score']['mean']:.4f} ± {five_seed_summary['multiclass_brier_score']['std']:.4f}",
        f"- **ECE (10-bin):** {five_seed_summary['ece']['mean']:.4f} ± {five_seed_summary['ece']['std']:.4f}",
        "",
        "## 6. Seed-0 Per-Class Test Performance (Grades E and F)",
        f"- **Grade E (`support={e_cls['support']}`):** Precision `{e_cls['precision']:.4f}`, Recall `{e_cls['recall']:.4f}`, F1 `{e_cls['f1']:.4f}`.",
        f"- **Grade F (`support={f_cls['support']}`):** Precision `{f_cls['precision']:.4f}`, Recall `{f_cls['recall']:.4f}`, F1 `{f_cls['f1']:.4f}`.",
        "",
        "## 7. Runtime & Memory",
        f"- **Seed-0 selection (6 thresholds):** `{seed0_sel_total_sec:.2f}s`.",
        f"- **5-seed total fit (30 binary models):** `{five_seed_train_sec:.2f}s` (mean `{m3b_mean_fit:.2f}s` per seed).",
        f"- **Total execution:** `{total_exec_sec:.2f}s` | **Peak RSS:** `{peak_rss:.2f} MB`.",
        "- Selective prediction: Neither M1 nor XGBoostBaseline has a completed selective prediction analysis, so none is included.",
        "",
        "## 8. Comparison Summary",
        "See `comparison_m1_m2_xgb_m3b.md` for the full comparison table against M1, M2, and XGBoostBaseline.",
        "",
    ])
    (OUT_DIR / "phase2a_e1_m3b_report.md").write_text("\n".join(report_lines))
    print(f"7/7 Done! Total execution: {total_exec_sec:.2f}s | Peak RSS: {peak_rss:.2f} MB")


if __name__ == "__main__":
    main()
