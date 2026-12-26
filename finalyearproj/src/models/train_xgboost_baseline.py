"""Phase 2A — E1 / XGBoostBaseline: Ingredients-Only Multiclass XGBoost.

Replaces the abandoned M3a 16-config hyperparameter search with a single predefined
multiclass XGBoost baseline configuration on 15,000 word + 15,000 char TF-IDF features.

Strictly trains and evaluates ONLY XGBoostBaseline using `ingredients_normalized` on
the approved Strategy A (`A_conservative`) split, saving all artifacts under:
`finalyearproj/results/phase2a/e1_xgboost_baseline/`.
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
)

SPLITS_DIR = BASE_DIR / "data" / "splits"
APPROVAL_PATH = BASE_DIR / "results" / "audit" / "checkpoint3_2" / "primary_split_approval.json"
M1_DIR = BASE_DIR / "results" / "phase2a" / "e1_m1_ingredients"
M2_DIR = BASE_DIR / "results" / "phase2a" / "e1_m2_labse_coral"
OUT_DIR = BASE_DIR / "results" / "phase2a" / "e1_xgboost_baseline"

MODEL_ID = "XGBoostBaseline"
SEEDS = [0, 1, 2, 3, 4]
BOOTSTRAP_SEED = 42
BOOTSTRAP_RESAMPLES = 1000
MAX_ESTIMATED_TOTAL_SEC = 2 * 3600  # 2-hour runtime guard

WORD_TFIDF_PARAMS: dict[str, Any] = {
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

CHAR_TFIDF_PARAMS: dict[str, Any] = {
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

XGB_BASE_PARAMS: dict[str, Any] = {
    "objective": "multi:softprob",
    "num_class": 7,
    "n_estimators": 200,
    "max_depth": 6,
    "learning_rate": 0.08,
    "subsample": 0.85,
    "colsample_bytree": 0.75,
    "reg_lambda": 1.0,
    "min_child_weight": 3,
    "eval_metric": "mlogloss",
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
    # macOS ru_maxrss is in bytes; Linux is in KiB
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

        # Validate labels against fixed 7-class mapping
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

    # Confirm disjoint row_ids across splits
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


def _build_vectorizers_and_matrices(
    tr_text: list[str],
    va_text: list[str],
    te_text: list[str],
) -> tuple[TfidfVectorizer, TfidfVectorizer, csr_matrix, csr_matrix, csr_matrix, dict[str, Any]]:
    t0 = time.perf_counter()
    word_vec = TfidfVectorizer(**WORD_TFIDF_PARAMS)
    Xw_tr = word_vec.fit_transform(tr_text)
    t_word_fit = time.perf_counter() - t0

    t1 = time.perf_counter()
    Xw_va = word_vec.transform(va_text)
    Xw_te = word_vec.transform(te_text)
    t_word_trans = time.perf_counter() - t1

    t2 = time.perf_counter()
    char_vec = TfidfVectorizer(**CHAR_TFIDF_PARAMS)
    Xc_tr = char_vec.fit_transform(tr_text)
    t_char_fit = time.perf_counter() - t2

    t3 = time.perf_counter()
    Xc_va = char_vec.transform(va_text)
    Xc_te = char_vec.transform(te_text)
    t_char_trans = time.perf_counter() - t3

    X_tr = hstack([Xw_tr, Xc_tr], format="csr")
    X_va = hstack([Xw_va, Xc_va], format="csr")
    X_te = hstack([Xw_te, Xc_te], format="csr")

    def _sparsity(m: csr_matrix) -> float:
        total = m.shape[0] * m.shape[1]
        return float(1.0 - (m.nnz / total)) if total else 0.0

    stats = {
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
            "word_fit_train": round(t_word_fit, 3),
            "word_transform_val_test": round(t_word_trans, 3),
            "char_fit_train": round(t_char_fit, 3),
            "char_transform_val_test": round(t_char_trans, 3),
            "total_vectorization_sec": round(t_word_fit + t_word_trans + t_char_fit + t_char_trans, 3),
        },
    }
    return word_vec, char_vec, X_tr, X_va, X_te, stats


def _verify_probabilities(prob: np.ndarray, split_name: str, expected_rows: int) -> dict[str, Any]:
    if prob.shape != (expected_rows, 7):
        raise RuntimeError(f"{split_name} prob shape {prob.shape} != ({expected_rows}, 7)")
    if np.isnan(prob).any() or np.isinf(prob).any():
        raise RuntimeError(f"{split_name} probabilities contain NaN or Inf")
    if (prob < 0.0).any():
        raise RuntimeError(f"{split_name} probabilities contain negative values")
    row_sums = prob.sum(axis=1)
    max_dev = float(np.max(np.abs(row_sums - 1.0)))
    if max_dev > 1e-4:
        raise RuntimeError(f"{split_name} probability row sums deviate by {max_dev}")
    return {
        "rows": int(expected_rows),
        "max_row_sum_deviation": max_dev,
        "min_prob": float(prob.min()),
        "max_prob": float(prob.max()),
    }


def _build_pred_df(
    df: pd.DataFrame,
    y_prob: np.ndarray,
    seed: int,
) -> pd.DataFrame:
    y_pred = np.argmax(y_prob, axis=1)
    out = pd.DataFrame({
        "row_id": df["row_id"].values,
        "true_grade": df["environmental_score_grade"].values,
        "predicted_grade": [ORDINAL_TO_LABEL[int(i)] for i in y_pred],
        "predicted_ordinal_class": y_pred.astype(int),
        "prob_a_plus": y_prob[:, 0],
        "prob_a": y_prob[:, 1],
        "prob_b": y_prob[:, 2],
        "prob_c": y_prob[:, 3],
        "prob_d": y_prob[:, 4],
        "prob_e": y_prob[:, 5],
        "prob_f": y_prob[:, 6],
        "seed": int(seed),
        "model_id": MODEL_ID,
    })
    return out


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
    ax.set_title("XGBoostBaseline (Seed 0 Test) — Per-Class Precision, Recall, F1")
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
    ax1.plot(confs, accs, "o-", label=f"XGBoostBaseline (ECE={metrics_dict['ece']:.4f})")
    ax1.set_ylabel("Observed Accuracy")
    ax1.set_ylim(0.0, 1.0)
    ax1.set_xlim(0.0, 1.0)
    ax1.set_title("XGBoostBaseline (Seed 0 Test) — Reliability Diagram (10 Bins)")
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


def _extract_top30_gain_features(
    model: xgb.XGBClassifier,
    word_vec: TfidfVectorizer,
    char_vec: TfidfVectorizer,
) -> pd.DataFrame:
    word_inv = {int(idx): tok for tok, idx in word_vec.vocabulary_.items()}
    char_inv = {int(idx): tok for tok, idx in char_vec.vocabulary_.items()}
    word_offset = len(word_vec.vocabulary_)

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
            "feature_index": idx,
            "feature_text": ftext,
            "feature_type": ftype,
            "gain_importance": float(gain),
        })
    df = pd.DataFrame(rows).sort_values("gain_importance", ascending=False).head(30).reset_index(drop=True)
    df.insert(0, "rank", np.arange(1, len(df) + 1))
    return df


def main() -> None:
    t_total_start = time.perf_counter()

    for sub in [
        "checkpoints",
        "confusion_matrices",
        "metrics",
        "plots",
        "predictions/validation",
        "predictions/test",
        "vectorizers",
    ]:
        (OUT_DIR / sub).mkdir(parents=True, exist_ok=True)

    print("1/7 Verifying approved splits and loading data...")
    df_tr, df_va, df_te, split_info = _verify_splits_and_load()
    y_tr = labels_to_ordinal(df_tr["environmental_score_grade"].tolist())
    y_va = labels_to_ordinal(df_va["environmental_score_grade"].tolist())
    y_te = labels_to_ordinal(df_te["environmental_score_grade"].tolist())

    print("2/7 Extracting TF-IDF features (15k word + 15k char_wb)...")
    word_vec, char_vec, X_tr, X_va, X_te, vec_stats = _build_vectorizers_and_matrices(
        df_tr["ingredients_normalized"].tolist(),
        df_va["ingredients_normalized"].tolist(),
        df_te["ingredients_normalized"].tolist(),
    )
    joblib.dump(word_vec, OUT_DIR / "vectorizers" / "word_tfidf.joblib")
    joblib.dump(char_vec, OUT_DIR / "vectorizers" / "char_tfidf.joblib")
    (OUT_DIR / "vectorizers" / "feature_metadata.json").write_text(
        json.dumps(
            {
                "word_tfidf_params": {**WORD_TFIDF_PARAMS, "dtype": "float64"},
                "char_tfidf_params": {**CHAR_TFIDF_PARAMS, "dtype": "float64"},
                "stats": vec_stats,
            },
            indent=2,
        )
    )
    print(
        f"    Word vocab: {vec_stats['word_vocab_size']:,}, Char vocab: {vec_stats['char_vocab_size']:,}, "
        f"Combined: {vec_stats['total_combined_features']:,} in {vec_stats['timings_sec']['total_vectorization_sec']}s"
    )

    print("3/7 Running Seed-0 early-stopping selection run...")
    t_s0 = time.perf_counter()
    s0_model = xgb.XGBClassifier(
        **XGB_BASE_PARAMS,
        early_stopping_rounds=EARLY_STOPPING_ROUNDS,
        random_state=0,
    )
    s0_model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    seed0_train_sec = time.perf_counter() - t_s0

    best_iteration = int(s0_model.best_iteration)
    best_n_estimators = best_iteration + 1
    best_val_mlogloss = float(s0_model.best_score)

    s0_va_prob = s0_model.predict_proba(X_va)
    _verify_probabilities(s0_va_prob, "seed0_val", len(df_va))
    s0_va_pred = np.argmax(s0_va_prob, axis=1)
    s0_va_metrics = compute_all_metrics(y_va, s0_va_pred, s0_va_prob)

    print(
        f"    Seed-0 done in {seed0_train_sec:.2f}s | best_iteration={best_iteration} "
        f"(n_estimators={best_n_estimators}) | val_mlogloss={best_val_mlogloss:.4f} | "
        f"val_acc={s0_va_metrics['exact_accuracy']:.4f} | val_macro_f1={s0_va_metrics['macro_f1']:.4f}"
    )

    estimated_total_sec = vec_stats["timings_sec"]["total_vectorization_sec"] + seed0_train_sec * (len(SEEDS) + 1)
    if estimated_total_sec > MAX_ESTIMATED_TOTAL_SEC:
        raise RuntimeError(
            f"Estimated total runtime {estimated_total_sec:.1f}s exceeds 2-hour limit ({MAX_ESTIMATED_TOTAL_SEC}s). "
            f"Seed-0 took {seed0_train_sec:.2f}s; peak RSS { _peak_rss_mb():.1f} MB. Stopping for approval."
        )

    selected_config = {
        "experiment_id": "E1_XGBoostBaseline",
        "model_id": MODEL_ID,
        "split_strategy": split_info["strategy"],
        "split_hashes": split_info["hashes"],
        "input_feature": "ingredients_normalized",
        "target_column": "environmental_score_grade",
        "classes": CLASSES,
        "xgboost_version": xgb.__version__,
        "early_stopping_api": "XGBClassifier(..., early_stopping_rounds=25, eval_metric='mlogloss').fit(X_tr, y_tr, eval_set=[(X_va, y_va)])",
        "seed0_selection": {
            "seed": 0,
            "max_n_estimators": XGB_BASE_PARAMS["n_estimators"],
            "early_stopping_rounds": EARLY_STOPPING_ROUNDS,
            "best_iteration_0_indexed": best_iteration,
            "best_n_estimators_frozen": best_n_estimators,
            "best_val_mlogloss": best_val_mlogloss,
            "seed0_selection_train_sec": round(seed0_train_sec, 3),
        },
        "frozen_hyperparameters": {
            **XGB_BASE_PARAMS,
            "n_estimators": best_n_estimators,
            "early_stopping_rounds": None,
        },
        "five_seed_protocol": (
            f"Seeds 0..4 trained with identical fixed hyperparameters and n_estimators={best_n_estimators} "
            "selected from Seed-0 validation early stopping, without re-running early stopping."
        ),
        "seeds": SEEDS,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
    }
    (OUT_DIR / "config_xgboost_baseline.yaml").write_text(yaml.safe_dump(selected_config, sort_keys=False))

    print(f"4/7 Running 5-seed final evaluation (seeds {SEEDS}, fixed n_estimators={best_n_estimators})...")
    seed_rows: list[dict[str, Any]] = []
    per_seed_val_metrics: dict[str, Any] = {}
    per_seed_test_metrics: dict[str, Any] = {}
    seed0_final_model: xgb.XGBClassifier | None = None
    seed0_te_prob: np.ndarray | None = None
    seed0_te_pred: np.ndarray | None = None
    t_five_start = time.perf_counter()

    for seed in SEEDS:
        t_fit = time.perf_counter()
        final_params = {**XGB_BASE_PARAMS, "n_estimators": best_n_estimators}
        model = xgb.XGBClassifier(**final_params, random_state=seed)
        model.fit(X_tr, y_tr, verbose=False)
        fit_sec = time.perf_counter() - t_fit

        ckpt_dir = OUT_DIR / "checkpoints" / f"seed_{seed}"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        model.save_model(str(ckpt_dir / "model.json"))

        t_inf_va = time.perf_counter()
        va_prob = model.predict_proba(X_va)
        va_inf_sec = time.perf_counter() - t_inf_va

        t_inf_te = time.perf_counter()
        te_prob = model.predict_proba(X_te)
        te_inf_sec = time.perf_counter() - t_inf_te

        va_prob_chk = _verify_probabilities(va_prob, f"seed_{seed}_val", len(df_va))
        te_prob_chk = _verify_probabilities(te_prob, f"seed_{seed}_test", len(df_te))

        va_pred = np.argmax(va_prob, axis=1)
        te_pred = np.argmax(te_prob, axis=1)
        va_m = compute_all_metrics(y_va, va_pred, va_prob)
        te_m = compute_all_metrics(y_te, te_pred, te_prob)

        per_seed_val_metrics[f"seed_{seed}"] = va_m
        per_seed_test_metrics[f"seed_{seed}"] = te_m

        va_df = _build_pred_df(df_va, va_prob, seed)
        te_df = _build_pred_df(df_te, te_prob, seed)
        va_df.to_parquet(OUT_DIR / "predictions" / "validation" / f"seed_{seed}.parquet", index=False)
        te_df.to_parquet(OUT_DIR / "predictions" / "test" / f"seed_{seed}.parquet", index=False)

        if seed == 0:
            seed0_final_model = model
            seed0_te_prob = te_prob
            seed0_te_pred = te_pred
            va_df.to_parquet(OUT_DIR / "predictions" / "xgb_validation_predictions.parquet", index=False)
            te_df.to_parquet(OUT_DIR / "predictions" / "xgb_test_predictions.parquet", index=False)

        seed_rows.append({
            "seed": seed,
            "n_estimators": best_n_estimators,
            "fit_sec": round(fit_sec, 3),
            "val_inf_sec": round(va_inf_sec, 3),
            "test_inf_sec": round(te_inf_sec, 3),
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
            "val_prob_check": va_prob_chk,
            "test_prob_check": te_prob_chk,
        })
        print(
            f"    Seed {seed}: fit={fit_sec:.2f}s | test_acc={te_m['exact_accuracy']:.4f} | "
            f"test_macro_f1={te_m['macro_f1']:.4f} | test_qwk={te_m['qwk']:.4f} | "
            f"test_logloss={te_m['multiclass_log_loss']:.4f}"
        )

    five_seed_train_sec = time.perf_counter() - t_five_start

    # Compute 5-seed mean and sample std (ddof=1)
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

    seed_df = pd.DataFrame(seed_rows).drop(columns=["val_prob_check", "test_prob_check"])
    seed_df.to_csv(OUT_DIR / "metrics" / "xgb_seed_summary.csv", index=False)

    print("5/7 Computing Seed-0 bootstrap 95% CIs, confusion matrices, plots, and top-30 gain features...")
    assert seed0_final_model is not None and seed0_te_prob is not None and seed0_te_pred is not None
    bootstrap_cis = compute_bootstrap_cis(
        y_te, seed0_te_pred, seed0_te_prob, n_resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED
    )
    (OUT_DIR / "metrics" / "bootstrap_cis.json").write_text(json.dumps(bootstrap_cis, indent=2))

    s0_test_metrics = per_seed_test_metrics["seed_0"]
    (OUT_DIR / "metrics" / "xgb_validation_metrics.json").write_text(
        json.dumps({"seed_0_early_stop": s0_va_metrics, "per_seed_fixed_rounds": per_seed_val_metrics}, indent=2)
    )
    (OUT_DIR / "metrics" / "xgb_test_metrics.json").write_text(
        json.dumps(
            {
                "five_seed_summary": five_seed_summary,
                "seed_0_full": s0_test_metrics,
                "bootstrap_95_cis_seed_0": bootstrap_cis,
                "per_seed": per_seed_test_metrics,
            },
            indent=2,
        )
    )

    # Per-class CSV (Seed 0 test)
    pc_rows = []
    for c in CLASSES:
        d = s0_test_metrics["per_class"][c]
        pc_rows.append({"grade": c, **d})
    pd.DataFrame(pc_rows).to_csv(OUT_DIR / "per_class_metrics.csv", index=False)

    # Confusion matrices (Seed 0 test)
    cm7 = np.array(s0_test_metrics["confusion_matrix_7class_counts"], dtype=int)
    cm7_norm = np.array(s0_test_metrics["confusion_matrix_7class_normalized"], dtype=np.float64)
    cm3 = np.array(s0_test_metrics["confusion_matrix_3tier_counts"], dtype=int)
    pd.DataFrame(cm7, index=DISPLAY_CLASSES, columns=DISPLAY_CLASSES).to_csv(
        OUT_DIR / "confusion_matrices" / "xgb_test_7class_counts.csv"
    )
    pd.DataFrame(cm7_norm, index=DISPLAY_CLASSES, columns=DISPLAY_CLASSES).to_csv(
        OUT_DIR / "confusion_matrices" / "xgb_test_7class_normalized.csv"
    )
    pd.DataFrame(cm3, index=TIER_DISPLAY, columns=TIER_DISPLAY).to_csv(
        OUT_DIR / "confusion_matrices" / "xgb_test_3tier.csv"
    )

    _save_cm_png(cm7, DISPLAY_CLASSES, "XGBoostBaseline (Seed 0 Test) — 7-Class Counts", OUT_DIR / "confusion_matrices" / "xgb_test_7class.png", normalize=False)
    _save_cm_png(cm7, DISPLAY_CLASSES, "XGBoostBaseline (Seed 0 Test) — 7-Class Normalized", OUT_DIR / "confusion_matrices" / "xgb_test_7class_normalized.png", normalize=True)
    _save_cm_png(cm3, TIER_DISPLAY, "XGBoostBaseline (Seed 0 Test) — 3-Tier Counts", OUT_DIR / "confusion_matrices" / "xgb_test_3tier.png", normalize=False)
    _save_per_class_plot(s0_test_metrics, OUT_DIR / "plots" / "per_class_performance.png")
    _save_calibration_plot(s0_test_metrics, OUT_DIR / "plots" / "calibration_plot.png")

    top30_df = _extract_top30_gain_features(seed0_final_model, word_vec, char_vec)
    top30_df.to_csv(OUT_DIR / "top30_gain_features.csv", index=False)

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
        "seed0_selection": selected_config["seed0_selection"],
        "five_seed_runs": seed_rows,
        "five_seed_summary": five_seed_summary,
        "selective_prediction": {
            "available_in_m1": False,
            "note": "M1 has no completed selective prediction analysis; per protocol, none was invented.",
        },
        "timings_sec": {
            "vectorization_sec": vec_stats["timings_sec"]["total_vectorization_sec"],
            "seed0_selection_sec": round(seed0_train_sec, 3),
            "five_seed_total_sec": round(five_seed_train_sec, 3),
            "total_execution_sec": round(total_exec_sec, 3),
        },
        "peak_rss_mb": round(peak_rss, 2),
    }
    (OUT_DIR / "training_log.json").write_text(json.dumps(training_log, indent=2))

    print("6/7 Writing M1/M2 comparison report and final Markdown report...")
    m1_test = json.loads((M1_DIR / "metrics" / "m1_test_metrics.json").read_text())
    m1_log = json.loads((M1_DIR / "training_log.json").read_text())
    m2_test = json.loads((M2_DIR / "metrics" / "m2_test_metrics.json").read_text())
    m2_log = json.loads((M2_DIR / "training_log.json").read_text())

    m1_train_sec = m1_log["final_model_fit"]["training_time_sec"]
    m2_coral_5s = m2_test["coral"]["five_seed_summary"]
    m2_soft_5s = m2_test["softmax"]["five_seed_summary"]
    m2_blend_5s = m2_test["blend"]["five_seed_summary"]
    m2_seed_times = [r.get("train_sec", 0.0) for r in m2_log.get("five_seed_runs", []) if "train_sec" in r]
    m2_mean_train_sec = float(np.mean(m2_seed_times)) if m2_seed_times else None

    def _fmt_ms(summary: dict[str, dict[str, float]], key: str, pct: bool = False) -> str:
        m = summary[key]["mean"]
        s = summary[key]["std"]
        if pct:
            return f"{m*100:.2f}% ± {s*100:.2f}%"
        return f"{m:.4f} ± {s:.4f}"

    def _fmt_single(val: float, pct: bool = False) -> str:
        return f"{val*100:.2f}%" if pct else f"{val:.4f}"

    comp_lines = [
        "# Phase 2A — E1 Comparison: M1 vs M2 vs XGBoostBaseline",
        "",
        "## Methodological Disclosure",
        "- **M1 (TF-IDF + Logistic Regression):** Single-seed (`solver_seed=0`) over the full `min_df=2` vocabulary (50,762 word + 86,200 char = 136,962 features).",
        "- **M2 (LaBSE + MLP / CORAL / Blend):** Five-seed (`0..4`) mean ± std over frozen 768-d LaBSE embeddings.",
        f"- **XGBoostBaseline:** Five-seed (`0..4`) mean ± std over capped 15,000 word + 15,000 char (`{vec_stats['total_combined_features']:,}` total) TF-IDF features, with Seed-0 early stopping (`best_iteration={best_iteration}`, `n_estimators={best_n_estimators}`) frozen for all 5 seeds.",
        "",
        "## Test-Set Comparison Table (6,826 rows)",
        "",
        "| Metric | M1 (Single Seed 0) | M2 Softmax (5-Seed Mean±Std) | M2 CORAL (5-Seed Mean±Std) | M2 Blend (5-Seed Mean±Std) | XGBoostBaseline (5-Seed Mean±Std) | XGBoostBaseline (Seed 0 + 95% Bootstrap CI) |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| Exact Accuracy | {_fmt_single(m1_test['exact_accuracy'], True)} | {_fmt_ms(m2_soft_5s, 'exact_accuracy', True)} | {_fmt_ms(m2_coral_5s, 'exact_accuracy', True)} | {_fmt_ms(m2_blend_5s, 'exact_accuracy', True)} | {_fmt_ms(five_seed_summary, 'exact_accuracy', True)} | {s0_test_metrics['exact_accuracy']*100:.2f}% [{bootstrap_cis['exact_accuracy']['ci_95_low']*100:.2f}%, {bootstrap_cis['exact_accuracy']['ci_95_high']*100:.2f}%] |",
        f"| Adjacent Accuracy (±1) | {_fmt_single(m1_test['adjacent_accuracy_pm1'], True)} | {_fmt_ms(m2_soft_5s, 'adjacent_accuracy_pm1', True)} | {_fmt_ms(m2_coral_5s, 'adjacent_accuracy_pm1', True)} | {_fmt_ms(m2_blend_5s, 'adjacent_accuracy_pm1', True)} | {_fmt_ms(five_seed_summary, 'adjacent_accuracy_pm1', True)} | {s0_test_metrics['adjacent_accuracy_pm1']*100:.2f}% [{bootstrap_cis['adjacent_accuracy_pm1']['ci_95_low']*100:.2f}%, {bootstrap_cis['adjacent_accuracy_pm1']['ci_95_high']*100:.2f}%] |",
        f"| Three-Tier Accuracy | {_fmt_single(m1_test['three_tier_accuracy'], True)} | {_fmt_ms(m2_soft_5s, 'three_tier_accuracy', True)} | {_fmt_ms(m2_coral_5s, 'three_tier_accuracy', True)} | {_fmt_ms(m2_blend_5s, 'three_tier_accuracy', True)} | {_fmt_ms(five_seed_summary, 'three_tier_accuracy', True)} | {s0_test_metrics['three_tier_accuracy']*100:.2f}% [{bootstrap_cis['three_tier_accuracy']['ci_95_low']*100:.2f}%, {bootstrap_cis['three_tier_accuracy']['ci_95_high']*100:.2f}%] |",
        f"| Macro-F1 | {_fmt_single(m1_test['macro_f1'])} | {_fmt_ms(m2_soft_5s, 'macro_f1')} | {_fmt_ms(m2_coral_5s, 'macro_f1')} | {_fmt_ms(m2_blend_5s, 'macro_f1')} | {_fmt_ms(five_seed_summary, 'macro_f1')} | {s0_test_metrics['macro_f1']:.4f} [{bootstrap_cis['macro_f1']['ci_95_low']:.4f}, {bootstrap_cis['macro_f1']['ci_95_high']:.4f}] |",
        f"| Weighted-F1 | {_fmt_single(m1_test['weighted_f1'])} | {_fmt_ms(m2_soft_5s, 'weighted_f1')} | {_fmt_ms(m2_coral_5s, 'weighted_f1')} | {_fmt_ms(m2_blend_5s, 'weighted_f1')} | {_fmt_ms(five_seed_summary, 'weighted_f1')} | {s0_test_metrics['weighted_f1']:.4f} |",
        f"| Ordinal MAE | {_fmt_single(m1_test['ordinal_mae'])} | {_fmt_ms(m2_soft_5s, 'ordinal_mae')} | {_fmt_ms(m2_coral_5s, 'ordinal_mae')} | {_fmt_ms(m2_blend_5s, 'ordinal_mae')} | {_fmt_ms(five_seed_summary, 'ordinal_mae')} | {s0_test_metrics['ordinal_mae']:.4f} [{bootstrap_cis['ordinal_mae']['ci_95_low']:.4f}, {bootstrap_cis['ordinal_mae']['ci_95_high']:.4f}] |",
        f"| QWK | {_fmt_single(m1_test['qwk'])} | {_fmt_ms(m2_soft_5s, 'qwk')} | {_fmt_ms(m2_coral_5s, 'qwk')} | {_fmt_ms(m2_blend_5s, 'qwk')} | {_fmt_ms(five_seed_summary, 'qwk')} | {s0_test_metrics['qwk']:.4f} |",
        f"| Off-by-≥2 Rate | {m1_test['off_by_2_or_more_pct']:.2f}% | {m2_soft_5s['off_by_2_or_more_pct']['mean']:.2f}% ± {m2_soft_5s['off_by_2_or_more_pct']['std']:.2f}% | {m2_coral_5s['off_by_2_or_more_pct']['mean']:.2f}% ± {m2_coral_5s['off_by_2_or_more_pct']['std']:.2f}% | {m2_blend_5s['off_by_2_or_more_pct']['mean']:.2f}% ± {m2_blend_5s['off_by_2_or_more_pct']['std']:.2f}% | {five_seed_summary['off_by_2_or_more_pct']['mean']:.2f}% ± {five_seed_summary['off_by_2_or_more_pct']['std']:.2f}% | {s0_test_metrics['off_by_2_or_more_pct']:.2f}% |",
        f"| Log Loss | {_fmt_single(m1_test['multiclass_log_loss'])} | {_fmt_ms(m2_soft_5s, 'multiclass_log_loss')} | {_fmt_ms(m2_coral_5s, 'multiclass_log_loss')} | {_fmt_ms(m2_blend_5s, 'multiclass_log_loss')} | {_fmt_ms(five_seed_summary, 'multiclass_log_loss')} | {s0_test_metrics['multiclass_log_loss']:.4f} [{bootstrap_cis['multiclass_log_loss']['ci_95_low']:.4f}, {bootstrap_cis['multiclass_log_loss']['ci_95_high']:.4f}] |",
        f"| Brier Score | {_fmt_single(m1_test['multiclass_brier_score'])} | {_fmt_ms(m2_soft_5s, 'multiclass_brier_score')} | {_fmt_ms(m2_coral_5s, 'multiclass_brier_score')} | {_fmt_ms(m2_blend_5s, 'multiclass_brier_score')} | {_fmt_ms(five_seed_summary, 'multiclass_brier_score')} | {s0_test_metrics['multiclass_brier_score']:.4f} [{bootstrap_cis['multiclass_brier_score']['ci_95_low']:.4f}, {bootstrap_cis['multiclass_brier_score']['ci_95_high']:.4f}] |",
        f"| ECE (10-bin) | {_fmt_single(m1_test['ece'])} | {_fmt_ms(m2_soft_5s, 'ece')} | {_fmt_ms(m2_coral_5s, 'ece')} | {_fmt_ms(m2_blend_5s, 'ece')} | {_fmt_ms(five_seed_summary, 'ece')} | {s0_test_metrics['ece']:.4f} [{bootstrap_cis['ece']['ci_95_low']:.4f}, {bootstrap_cis['ece']['ci_95_high']:.4f}] |",
        f"| Train Duration (per final run) | {m1_train_sec:.2f}s | {f'{m2_mean_train_sec:.2f}s' if m2_mean_train_sec is not None else 'N/A'} | {f'{m2_mean_train_sec:.2f}s' if m2_mean_train_sec is not None else 'N/A'} | {f'{m2_mean_train_sec:.2f}s' if m2_mean_train_sec is not None else 'N/A'} | {np.mean([r['fit_sec'] for r in seed_rows]):.2f}s (5-seed total {five_seed_train_sec:.2f}s) | {seed_rows[0]['fit_sec']:.2f}s |",
        f"| Test Inference Duration | N/A | N/A | N/A | N/A | {np.mean([r['test_inf_sec'] for r in seed_rows]):.3f}s | {seed_rows[0]['test_inf_sec']:.3f}s |",
        "",
    ]
    (OUT_DIR / "comparison_m1_m2.md").write_text("\n".join(comp_lines))

    # Minority class summary (E and F)
    e_cls = s0_test_metrics["per_class"]["e"]
    f_cls = s0_test_metrics["per_class"]["f"]

    report_lines = [
        "# Phase 2A — E1 / XGBoostBaseline Report",
        "",
        "> **Scope & Interpretation Notice:** This model predicts existing Open Food Facts Eco-Grade labels (`environmental_score_grade`) from normalized ingredient text (`ingredients_normalized`) only. It does **not** independently calculate lifecycle environmental impact.",
        "",
        "## 1. Why the Original M3a Grid Search Was Abandoned",
        "- The previous M3a experiment (`train_m3a_ingredients_tfidf_xgboost.py`, `task-339`) attempted a 16-configuration hyperparameter search over 30,000 sparse TF-IDF features with up to 1,000 boosting rounds per configuration, making execution excessively slow.",
        "- It was replaced by `XGBoostBaseline`: a single predefined multiclass configuration (`n_estimators=200`, `early_stopping_rounds=25`) with Seed-0 validation early stopping followed by 5-seed fixed-round evaluation.",
        "",
        "## 2. Incomplete M3a Artifacts Removed",
        "- Removed script: `finalyearproj/src/models/train_m3a_ingredients_tfidf_xgboost.py`",
        "- Removed incomplete directory: `finalyearproj/results/phase2a/e1_m3a_xgboost/` (which contained only `vectorizers/word_tfidf.joblib`, `vectorizers/char_tfidf.joblib`, `vectorizers/feature_metadata.json`, and empty `checkpoints/`, `confusion_matrices/`, `hyperparameter_search/`, `metrics/`, `plots/`, `predictions/` subdirectories).",
        "- Preserved all approved splits (`finalyearproj/data/splits/`), audit records, M1 results, M2 results, and M2 LaBSE cache (`finalyearproj/data/cache/embeddings/LaBSE/`).",
        "",
        "## 3. XGBoostBaseline Configuration",
        f"- **XGBoost version:** `{xgb.__version__}`",
        f"- **Early-stopping API:** `{selected_config['early_stopping_api']}`",
        "- **Hyperparameters:** `objective=multi:softprob`, `num_class=7`, `n_estimators=200` (max), `max_depth=6`, `learning_rate=0.08`, `subsample=0.85`, `colsample_bytree=0.75`, `reg_lambda=1.0`, `min_child_weight=3`, `eval_metric=mlogloss`, `tree_method=hist`, `n_jobs=-1`, `early_stopping_rounds=25` (Seed 0 selection only).",
        "- **Class balancing:** None (natural training distribution).",
        "",
        "## 4. TF-IDF Feature Extraction & Vocabulary Sizes",
        f"- **Word TF-IDF (`word`, `(1,2)`, `min_df=2`, `max_features=15000`):** {vec_stats['word_vocab_size']:,} features.",
        f"- **Char TF-IDF (`char_wb`, `(3,5)`, `min_df=2`, `max_features=15000`):** {vec_stats['char_vocab_size']:,} features.",
        f"- **Combined sparse matrix:** {vec_stats['total_combined_features']:,} features; train shape `{vec_stats['shapes']['train']}` ({vec_stats['sparse_nnz']['train']:,} nnz, sparsity {vec_stats['sparsity']['train']*100:.4f}%).",
        f"- **Vectorization time:** {vec_stats['timings_sec']['total_vectorization_sec']}s.",
        "",
        "## 5. Seed-0 Validation Results & Best Iteration",
        f"- **Best iteration (0-indexed):** `{best_iteration}` → **Frozen `n_estimators`:** `{best_n_estimators}`.",
        f"- **Validation mlogloss (early stopping):** `{best_val_mlogloss:.4f}`.",
        f"- **Seed-0 validation exact accuracy:** `{s0_va_metrics['exact_accuracy']*100:.2f}%`, **macro-F1:** `{s0_va_metrics['macro_f1']:.4f}`, **QWK:** `{s0_va_metrics['qwk']:.4f}`.",
        "",
        "## 6. Training Time & Memory Usage",
        f"- **Seed-0 early-stopping run:** `{seed0_train_sec:.2f}s`.",
        f"- **5-seed fixed-round training total:** `{five_seed_train_sec:.2f}s` (mean `{np.mean([r['fit_sec'] for r in seed_rows]):.2f}s` per seed).",
        f"- **Total script execution:** `{total_exec_sec:.2f}s`.",
        f"- **Peak RSS memory:** `{peak_rss:.2f} MB`.",
        "",
        "## 7. Five-Seed Results & Variability (Test Set, Seeds 0–4)",
        f"- Seeds `0, 1, 2, 3, 4` were trained without early stopping using fixed `n_estimators={best_n_estimators}` from Seed-0 selection.",
        f"- **Exact Accuracy:** {five_seed_summary['exact_accuracy']['mean']*100:.2f}% ± {five_seed_summary['exact_accuracy']['std']*100:.2f}%",
        f"- **Adjacent Accuracy (±1):** {five_seed_summary['adjacent_accuracy_pm1']['mean']*100:.2f}% ± {five_seed_summary['adjacent_accuracy_pm1']['std']*100:.2f}%",
        f"- **Three-Tier Accuracy:** {five_seed_summary['three_tier_accuracy']['mean']*100:.2f}% ± {five_seed_summary['three_tier_accuracy']['std']*100:.2f}%",
        f"- **Macro-F1:** {five_seed_summary['macro_f1']['mean']:.4f} ± {five_seed_summary['macro_f1']['std']:.4f}",
        f"- **Ordinal MAE:** {five_seed_summary['ordinal_mae']['mean']:.4f} ± {five_seed_summary['ordinal_mae']['std']:.4f}",
        f"- **QWK:** {five_seed_summary['qwk']['mean']:.4f} ± {five_seed_summary['qwk']['std']:.4f}",
        f"- **Multiclass Log Loss:** {five_seed_summary['multiclass_log_loss']['mean']:.4f} ± {five_seed_summary['multiclass_log_loss']['std']:.4f}",
        f"- **Brier Score:** {five_seed_summary['multiclass_brier_score']['mean']:.4f} ± {five_seed_summary['multiclass_brier_score']['std']:.4f}",
        f"- **ECE (10-bin):** {five_seed_summary['ece']['mean']:.4f} ± {five_seed_summary['ece']['std']:.4f}",
        "",
        "## 8. Complete Seed-0 Test Metrics & 95% Bootstrap CIs (1,000 resamples, seed=42)",
        f"- **Exact Accuracy:** {s0_test_metrics['exact_accuracy']*100:.2f}% (95% CI: [{bootstrap_cis['exact_accuracy']['ci_95_low']*100:.2f}%, {bootstrap_cis['exact_accuracy']['ci_95_high']*100:.2f}%])",
        f"- **Adjacent Accuracy (±1):** {s0_test_metrics['adjacent_accuracy_pm1']*100:.2f}% (95% CI: [{bootstrap_cis['adjacent_accuracy_pm1']['ci_95_low']*100:.2f}%, {bootstrap_cis['adjacent_accuracy_pm1']['ci_95_high']*100:.2f}%])",
        f"- **Three-Tier Accuracy:** {s0_test_metrics['three_tier_accuracy']*100:.2f}% (95% CI: [{bootstrap_cis['three_tier_accuracy']['ci_95_low']*100:.2f}%, {bootstrap_cis['three_tier_accuracy']['ci_95_high']*100:.2f}%])",
        f"- **Macro-F1:** {s0_test_metrics['macro_f1']:.4f} (95% CI: [{bootstrap_cis['macro_f1']['ci_95_low']:.4f}, {bootstrap_cis['macro_f1']['ci_95_high']:.4f}])",
        f"- **Weighted-F1:** {s0_test_metrics['weighted_f1']:.4f}",
        f"- **Ordinal MAE:** {s0_test_metrics['ordinal_mae']:.4f} (95% CI: [{bootstrap_cis['ordinal_mae']['ci_95_low']:.4f}, {bootstrap_cis['ordinal_mae']['ci_95_high']:.4f}])",
        f"- **QWK:** {s0_test_metrics['qwk']:.4f}",
        f"- **Off-by-≥2 Rate:** {s0_test_metrics['off_by_2_or_more_pct']:.2f}%",
        "",
        "## 9. Per-Class Performance (Seed 0 Test), Especially Grades E and F",
        "",
        "| Grade | Support | Predicted | Precision | Recall | F1 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for c in CLASSES:
        d = s0_test_metrics["per_class"][c]
        report_lines.append(
            f"| {d['display']} | {d['support']:,} | {d['predicted_count']:,} | {d['precision']:.4f} | {d['recall']:.4f} | {d['f1']:.4f} |"
        )
    report_lines.extend([
        "",
        f"- **Grade E (support {e_cls['support']}):** Precision `{e_cls['precision']:.4f}`, Recall `{e_cls['recall']:.4f}`, F1 `{e_cls['f1']:.4f}`.",
        f"- **Grade F (support {f_cls['support']}):** Precision `{f_cls['precision']:.4f}`, Recall `{f_cls['recall']:.4f}`, F1 `{f_cls['f1']:.4f}`.",
        "",
        "## 10. Confusion Matrix & Probability Calibration",
        "- Confusion matrices (7-class counts, 7-class normalized, 3-tier counts) and calibration plot are saved under `confusion_matrices/` and `plots/`.",
        f"- Seed-0 Test Log Loss: `{s0_test_metrics['multiclass_log_loss']:.4f}`, Brier: `{s0_test_metrics['multiclass_brier_score']:.4f}`, ECE: `{s0_test_metrics['ece']:.4f}`.",
        "- Selective prediction: M1 has no completed selective prediction analysis, so it is not available for this comparison.",
        "",
        "## 11. Top 30 Gain-Importance Features (Descriptive Only)",
        "- Extracted from Seed-0 final model (`importance_type='gain'`). These reflect predictive splits on TF-IDF tokens for Open Food Facts Eco-Grade labels, **not** causal environmental impact.",
        "",
        "| Rank | Type | Feature | Gain |",
        "|---:|---|---|---:|",
    ])
    for _, r in top30_df.iterrows():
        ftxt = str(r["feature_text"]).replace("|", "\\|")
        report_lines.append(f"| {int(r['rank'])} | {r['feature_type']} | `{ftxt}` | {r['gain_importance']:.4f} |")

    report_lines.extend([
        "",
        "## 12. Comparison with M1 and M2",
        "See `comparison_m1_m2.md` for the full metric-by-metric table.",
        "",
        "## 13. Limitations & Retention Recommendation",
        "- Capped 15k+15k TF-IDF vocabulary (vs. M1's 136,962 features) trades rare-token coverage for tractable tree training.",
        "- Axis-aligned tree splits on high-dimensional sparse TF-IDF features are typically less sample-efficient than linear/multinomial models (M1) on bag-of-ngrams text, while being much faster than M3a's abandoned 16-config grid search.",
        "- Retain `XGBoostBaseline` as the clean, reproducible tree-based E1 benchmark alongside M1 (linear TF-IDF) and M2 (LaBSE dense).",
        "",
    ])
    (OUT_DIR / "phase2a_e1_xgboost_baseline_report.md").write_text("\n".join(report_lines))
    print(f"7/7 Done! Total execution: {total_exec_sec:.2f}s | Peak RSS: {peak_rss:.2f} MB")


if __name__ == "__main__":
    main()
