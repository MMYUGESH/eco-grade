"""Phase 2A — E1 / Model 1 (M1): Ingredients-Only TF-IDF + Multinomial Logistic Regression.

Strictly trains and evaluates ONLY M1 using `ingredients_normalized` on the approved
Strategy A (`A_conservative`) split, saving all artifacts under:
`finalyearproj/results/phase2a/e1_m1_ingredients/`.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
import time
import warnings
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import sklearn
import yaml
from scipy.sparse import csr_matrix, hstack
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
)

SPLITS_DIR = BASE_DIR / "data" / "splits"
APPROVAL_PATH = BASE_DIR / "results" / "audit" / "checkpoint3_2" / "primary_split_approval.json"
OUT_DIR = BASE_DIR / "results" / "phase2a" / "e1_m1_ingredients"

HYPERPARAM_GRID: list[tuple[float, str | None]] = [
    (0.1, None),
    (0.1, "balanced"),
    (1.0, None),
    (1.0, "balanced"),
    (10.0, None),
    (10.0, "balanced"),
]

SOLVER_SEED = 0
SANITY_SEED = 42
BOOTSTRAP_SEED = 42
BOOTSTRAP_RESAMPLES = 1000
MAX_ITER = 1000


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sparse_nbytes(mat: csr_matrix) -> int:
    return int(mat.data.nbytes + mat.indices.nbytes + mat.indptr.nbytes)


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


def _verify_splits_and_load() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, str]]:
    approval = json.loads(APPROVAL_PATH.read_text())
    expected_ver = approval["split_verification"]
    hashes: dict[str, str] = {}
    dfs: dict[str, pd.DataFrame] = {}

    for split_name, expected_rows in [("train", 31_850), ("validation", 6_826), ("test", 6_826)]:
        p = SPLITS_DIR / f"{split_name}.parquet"
        actual_hash = _sha256_file(p)
        exp_hash = expected_ver[split_name]["sha256"]
        if actual_hash != exp_hash:
            raise RuntimeError(
                f"SHA-256 mismatch on {p}: got {actual_hash}, expected {exp_hash}. Stopping immediately."
            )
        hashes[split_name] = actual_hash
        df = pd.read_parquet(p, columns=["row_id", "ingredients_normalized", "environmental_score_grade"])
        if len(df) != expected_rows:
            raise RuntimeError(f"{split_name} row count {len(df)} != {expected_rows}")
        dfs[split_name] = df

    return dfs["train"], dfs["validation"], dfs["test"], hashes


def _build_vectorizers_and_matrices(
    tr_text: list[str],
    va_text: list[str],
    te_text: list[str],
) -> tuple[TfidfVectorizer, TfidfVectorizer, csr_matrix, csr_matrix, csr_matrix, dict[str, Any]]:
    t0 = time.perf_counter()
    word_vec = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        lowercase=True,
        strip_accents=None,
        min_df=2,
        sublinear_tf=True,
    )
    Xw_tr = word_vec.fit_transform(tr_text)
    t_word_fit = time.perf_counter() - t0

    t1 = time.perf_counter()
    Xw_va = word_vec.transform(va_text)
    Xw_te = word_vec.transform(te_text)
    t_word_trans = time.perf_counter() - t1

    t2 = time.perf_counter()
    char_vec = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        lowercase=True,
        strip_accents=None,
        min_df=2,
        sublinear_tf=True,
    )
    Xc_tr = char_vec.fit_transform(tr_text)
    t_char_fit = time.perf_counter() - t2

    t3 = time.perf_counter()
    Xc_va = char_vec.transform(va_text)
    Xc_te = char_vec.transform(te_text)
    t_char_trans = time.perf_counter() - t3

    X_tr = hstack([Xw_tr, Xc_tr], format="csr")
    X_va = hstack([Xw_va, Xc_va], format="csr")
    X_te = hstack([Xw_te, Xc_te], format="csr")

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


def _fit_logreg_capture(
    X_tr: csr_matrix,
    y_tr: np.ndarray,
    *,
    c_val: float,
    class_weight: str | None,
) -> tuple[LogisticRegression, dict[str, Any]]:
    t0 = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        clf = LogisticRegression(
            C=c_val,
            class_weight=class_weight,
            solver="saga",
            max_iter=MAX_ITER,
            random_state=SOLVER_SEED,
        )
        clf.fit(X_tr, y_tr)
    elapsed = time.perf_counter() - t0

    conv_warnings = [str(w.message) for w in caught if issubclass(w.category, ConvergenceWarning)]
    other_warnings = [f"{w.category.__name__}: {w.message}" for w in caught if not issubclass(w.category, ConvergenceWarning)]
    n_iter_list = [int(x) for x in np.atleast_1d(clf.n_iter_).tolist()]
    max_n_iter = max(n_iter_list) if n_iter_list else 0
    converged = (len(conv_warnings) == 0) and (max_n_iter < MAX_ITER)

    return clf, {
        "n_iter_": n_iter_list,
        "max_n_iter": max_n_iter,
        "converged_within_max_iter": converged,
        "convergence_warnings": conv_warnings,
        "other_warnings": other_warnings,
        "training_time_sec": round(elapsed, 3),
    }


def _verify_prediction_parquet(
    df_pred: pd.DataFrame,
    expected_row_ids: np.ndarray,
) -> dict[str, Any]:
    prob_cols = [f"prob_{c.replace('-', '_')}" for c in CLASSES]
    probs = df_pred[prob_cols].values
    row_sums = probs.sum(axis=1)
    assert len(df_pred) == len(expected_row_ids), "Row count mismatch in predictions"
    assert df_pred["row_id"].isna().sum() == 0, "Missing row_id"
    assert df_pred["row_id"].duplicated().sum() == 0, "Duplicate row_id"
    assert set(df_pred["row_id"].astype(int).tolist()) == set(int(x) for x in expected_row_ids)
    assert bool(np.all(np.isfinite(probs))), "Non-finite probabilities"
    assert bool(np.all((probs >= 0.0) & (probs <= 1.0))), "Probabilities outside [0, 1]"
    assert bool(np.allclose(row_sums, 1.0, atol=1e-5)), "Probabilities do not sum to ~1.0"
    return {
        "rows": int(len(df_pred)),
        "unique_row_ids": int(df_pred["row_id"].nunique()),
        "all_finite": True,
        "min_prob": float(probs.min()),
        "max_prob": float(probs.max()),
        "max_abs_sum_err": float(np.max(np.abs(row_sums - 1.0))),
    }


def _build_pred_df(
    row_ids: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
) -> pd.DataFrame:
    data: dict[str, Any] = {
        "row_id": row_ids.astype(np.int64),
        "true_label": [ORDINAL_TO_LABEL[int(i)] for i in y_true],
        "predicted_label": [ORDINAL_TO_LABEL[int(i)] for i in y_pred],
    }
    for idx, cls_lbl in enumerate(CLASSES):
        data[f"prob_{cls_lbl.replace('-', '_')}"] = y_prob[:, idx].astype(np.float64)
    return pd.DataFrame(data)


def main() -> None:
    for sub in ("hyperparameter_search", "metrics", "predictions", "confusion_matrices"):
        (OUT_DIR / sub).mkdir(parents=True, exist_ok=True)

    print("1/6 Verifying approved Strategy A split hashes and loading ingredients_normalized...")
    tr_df, va_df, te_df, split_hashes = _verify_splits_and_load()

    def _prep_texts(df: pd.DataFrame) -> tuple[list[str], int, float]:
        raw = df["ingredients_normalized"].fillna("").astype(str).tolist()
        empty_cnt = sum(1 for t in raw if t.strip() == "")
        return raw, empty_cnt, round(empty_cnt / len(raw) * 100.0, 4)

    tr_text, tr_empty, tr_empty_pct = _prep_texts(tr_df)
    va_text, va_empty, va_empty_pct = _prep_texts(va_df)
    te_text, te_empty, te_empty_pct = _prep_texts(te_df)

    y_tr = labels_to_ordinal(tr_df["environmental_score_grade"].values)
    y_va = labels_to_ordinal(va_df["environmental_score_grade"].values)
    y_te = labels_to_ordinal(te_df["environmental_score_grade"].values)

    print("2/6 Fitting Word (1,2) + Char (3,5) TF-IDF vectorizers on train split only...")
    word_vec, char_vec, X_tr, X_va, X_te, vec_stats = _build_vectorizers_and_matrices(tr_text, va_text, te_text)
    print(f"    Vocab: word={vec_stats['word_vocab_size']:,}, char={vec_stats['char_vocab_size']:,}, total={vec_stats['total_combined_features']:,}")

    print("3/6 Running shuffled-label diagnostic sanity check...")
    rng_san = np.random.default_rng(SANITY_SEED)
    y_tr_shuffled = rng_san.permutation(y_tr)
    san_clf, san_fit_info = _fit_logreg_capture(X_tr, y_tr_shuffled, c_val=1.0, class_weight=None)
    san_va_pred = san_clf.predict(X_va)
    san_va_acc = float(np.mean(san_va_pred == y_va))
    maj_counts = np.bincount(y_tr, minlength=len(CLASSES))
    maj_class_idx = int(np.argmax(maj_counts))
    maj_rate_tr = float(maj_counts[maj_class_idx] / len(y_tr))
    maj_rate_va = float(np.mean(y_va == maj_class_idx))
    san_diff = abs(san_va_acc - maj_rate_tr)
    sanity_result = {
        "shuffle_seed": SANITY_SEED,
        "diagnostic_config": {"C": 1.0, "class_weight": None, "solver": "saga", "max_iter": MAX_ITER, "random_state": SOLVER_SEED},
        "train_majority_class": CLASSES[maj_class_idx],
        "train_majority_class_rate": maj_rate_tr,
        "val_majority_class_rate": maj_rate_va,
        "shuffled_model_val_exact_accuracy": san_va_acc,
        "abs_diff_vs_train_majority": san_diff,
        "tolerance_pp": 0.03,
        "passed": san_diff <= 0.03,
        "fit_info": san_fit_info,
    }
    print(f"    Sanity check val acc={san_va_acc*100:.2f}% vs train majority={maj_rate_tr*100:.2f}% (passed={sanity_result['passed']})")

    print("4/6 Running 6-candidate hyperparameter search on validation split...")
    cand_rows: list[dict[str, Any]] = []
    for c_val, cw in HYPERPARAM_GRID:
        clf, fit_info = _fit_logreg_capture(X_tr, y_tr, c_val=c_val, class_weight=cw)
        va_prob = clf.predict_proba(X_va)
        va_pred = va_prob.argmax(axis=1)
        m = compute_all_metrics(y_va, va_pred, va_prob)
        cand_rows.append({
            "C": c_val,
            "class_weight": "None" if cw is None else cw,
            "val_exact_accuracy": m["exact_accuracy"],
            "val_adjacent_accuracy": m["adjacent_accuracy_pm1"],
            "val_three_tier_accuracy": m["three_tier_accuracy"],
            "val_macro_precision": m["macro_precision"],
            "val_macro_recall": m["macro_recall"],
            "val_macro_f1": m["macro_f1"],
            "val_weighted_precision": m["weighted_precision"],
            "val_weighted_recall": m["weighted_recall"],
            "val_weighted_f1": m["weighted_f1"],
            "val_mae": m["ordinal_mae"],
            "val_qwk": m["qwk"],
            "val_log_loss": m["multiclass_log_loss"],
            "val_brier_score": m["multiclass_brier_score"],
            "val_ece": m["ece"],
            "n_iter_": fit_info["max_n_iter"],
            "converged": fit_info["converged_within_max_iter"],
            "has_convergence_warning": len(fit_info["convergence_warnings"]) > 0,
            "convergence_warnings": " | ".join(fit_info["convergence_warnings"]),
            "training_time_sec": fit_info["training_time_sec"],
        })
        print(
            f"    C={c_val:4g} cw={str(cw):8s} | val macro_f1={m['macro_f1']:.4f} "
            f"acc={m['exact_accuracy']*100:.2f}% mae={m['ordinal_mae']:.4f} "
            f"n_iter={fit_info['max_n_iter']} conv={fit_info['converged_within_max_iter']}"
        )

    cand_df = pd.DataFrame(cand_rows)
    cand_df.to_csv(OUT_DIR / "hyperparameter_search" / "m1_validation_results.csv", index=False)

    # Selection order: 1. highest val macro_f1, 2. lowest val MAE, 3. lowest val log_loss, 4. smaller C
    ranked = cand_df.sort_values(
        by=["val_macro_f1", "val_mae", "val_log_loss", "C"],
        ascending=[False, True, True, True],
    ).reset_index(drop=True)
    best_row = ranked.iloc[0]
    best_c = float(best_row["C"])
    best_cw = None if best_row["class_weight"] == "None" else str(best_row["class_weight"])

    if not bool(best_row["converged"]):
        raise RuntimeError(
            f"Selected M1 configuration (C={best_c}, class_weight={best_cw}) did NOT converge within {MAX_ITER} iterations. "
            "Stopping without presenting an unreliable final model."
        )

    print(f"5/6 Training final frozen M1 (C={best_c}, class_weight={best_cw}) and evaluating validation + test once...")
    final_word_vec, final_char_vec, Xf_tr, Xf_va, Xf_te, final_vec_stats = _build_vectorizers_and_matrices(
        tr_text, va_text, te_text
    )
    final_clf, final_fit_info = _fit_logreg_capture(Xf_tr, y_tr, c_val=best_c, class_weight=best_cw)
    assert final_fit_info["converged_within_max_iter"], "Final frozen M1 failed to converge!"

    va_prob = final_clf.predict_proba(Xf_va)
    va_pred = va_prob.argmax(axis=1)
    te_prob = final_clf.predict_proba(Xf_te)
    te_pred = te_prob.argmax(axis=1)

    val_metrics = compute_all_metrics(y_va, va_pred, va_prob)
    val_cis = compute_bootstrap_cis(y_va, va_pred, va_prob, n_resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED)
    val_metrics["bootstrap_95_ci"] = val_cis

    test_metrics = compute_all_metrics(y_te, te_pred, te_prob)
    test_cis = compute_bootstrap_cis(y_te, te_pred, te_prob, n_resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED)
    test_metrics["bootstrap_95_ci"] = test_cis

    (OUT_DIR / "metrics" / "m1_validation_metrics.json").write_text(json.dumps(val_metrics, indent=2))
    (OUT_DIR / "metrics" / "m1_test_metrics.json").write_text(json.dumps(test_metrics, indent=2))

    # Save and verify predictions
    val_pred_df = _build_pred_df(tr_df["row_id"].values[:0] if False else va_df["row_id"].values, y_va, va_pred, va_prob)
    test_pred_df = _build_pred_df(te_df["row_id"].values, y_te, te_pred, te_prob)
    val_pred_check = _verify_prediction_parquet(val_pred_df, va_df["row_id"].values)
    test_pred_check = _verify_prediction_parquet(test_pred_df, te_df["row_id"].values)
    val_pred_df.to_parquet(OUT_DIR / "predictions" / "m1_validation_predictions.parquet", index=False)
    test_pred_df.to_parquet(OUT_DIR / "predictions" / "m1_test_predictions.parquet", index=False)

    # Save confusion matrices (CSVs + PNGs)
    cm7_counts = np.array(test_metrics["confusion_matrix_7class_counts"], dtype=int)
    cm7_norm = np.array(test_metrics["confusion_matrix_7class_normalized"], dtype=np.float64)
    cm3_counts = np.array(test_metrics["confusion_matrix_3tier_counts"], dtype=int)

    pd.DataFrame(cm7_counts, index=DISPLAY_CLASSES, columns=DISPLAY_CLASSES).to_csv(
        OUT_DIR / "confusion_matrices" / "m1_test_7class_counts.csv"
    )
    pd.DataFrame(cm7_norm, index=DISPLAY_CLASSES, columns=DISPLAY_CLASSES).to_csv(
        OUT_DIR / "confusion_matrices" / "m1_test_7class_normalized.csv"
    )
    pd.DataFrame(cm3_counts, index=TIER_DISPLAY, columns=TIER_DISPLAY).to_csv(
        OUT_DIR / "confusion_matrices" / "m1_test_3tier.csv"
    )
    _save_cm_png(cm7_counts, DISPLAY_CLASSES, "M1 (Ingredients TF-IDF + LogReg) — Test 7-Class Counts", OUT_DIR / "confusion_matrices" / "m1_test_7class.png", normalize=False)
    _save_cm_png(cm3_counts, TIER_DISPLAY, "M1 (Ingredients TF-IDF + LogReg) — Test 3-Tier Counts", OUT_DIR / "confusion_matrices" / "m1_test_3tier.png", normalize=False)

    # Save per_class_metrics.csv
    pc_rows = []
    for lbl in CLASSES:
        v_pc = val_metrics["per_class"][lbl]
        t_pc = test_metrics["per_class"][lbl]
        pc_rows.append({
            "grade": lbl,
            "display": t_pc["display"],
            "ordinal": t_pc["ordinal"],
            "val_precision": v_pc["precision"],
            "val_recall": v_pc["recall"],
            "val_f1": v_pc["f1"],
            "val_support": v_pc["support"],
            "test_precision": t_pc["precision"],
            "test_recall": t_pc["recall"],
            "test_f1": t_pc["f1"],
            "test_support": t_pc["support"],
            "test_predicted_count": t_pc["predicted_count"],
        })
    pd.DataFrame(pc_rows).to_csv(OUT_DIR / "per_class_metrics.csv", index=False)

    # Save config_m1.yaml
    config_m1 = {
        "experiment_id": "E1_M1",
        "model_name": "Ingredients-Only TF-IDF + Multinomial Logistic Regression",
        "split_strategy": "A_conservative",
        "split_hashes": split_hashes,
        "input_feature": "ingredients_normalized",
        "target_column": "environmental_score_grade",
        "classes": CLASSES,
        "word_tfidf": {
            "analyzer": "word", "ngram_range": [1, 2], "lowercase": True,
            "strip_accents": None, "min_df": 2, "sublinear_tf": True,
        },
        "char_tfidf": {
            "analyzer": "char_wb", "ngram_range": [3, 5], "lowercase": True,
            "strip_accents": None, "min_df": 2, "sublinear_tf": True,
        },
        "selected_hyperparameters": {
            "C": best_c, "class_weight": best_cw, "solver": "saga",
            "max_iter": MAX_ITER, "random_state": SOLVER_SEED,
        },
        "seeds": {"solver_seed": SOLVER_SEED, "sanity_seed": SANITY_SEED, "bootstrap_seed": BOOTSTRAP_SEED},
    }
    (OUT_DIR / "config_m1.yaml").write_text(yaml.safe_dump(config_m1, sort_keys=False))

    # Save training_log.json
    training_log = {
        "environment": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "split_hashes_verified": split_hashes,
        "empty_ingredients": {
            "train": {"count": tr_empty, "pct": tr_empty_pct, "total": len(tr_df)},
            "validation": {"count": va_empty, "pct": va_empty_pct, "total": len(va_df)},
            "test": {"count": te_empty, "pct": te_empty_pct, "total": len(te_df)},
        },
        "vectorization": final_vec_stats,
        "shuffled_label_sanity_check": sanity_result,
        "hyperparameter_selection": {
            "criterion_order": ["highest val_macro_f1", "lowest val_mae", "lowest val_log_loss", "smallest C"],
            "selected": {"C": best_c, "class_weight": best_cw},
        },
        "final_model_fit": final_fit_info,
        "prediction_verification": {"validation": val_pred_check, "test": test_pred_check},
    }
    (OUT_DIR / "training_log.json").write_text(json.dumps(training_log, indent=2))

    # Build final Markdown report
    print("6/6 Writing phase2a_e1_m1_report.md...")
    _write_report(OUT_DIR / "phase2a_e1_m1_report.md", training_log, cand_df, val_metrics, test_metrics)
    print(f"M1 complete. Test exact acc={test_metrics['exact_accuracy']*100:.2f}%, macro-F1={test_metrics['macro_f1']:.4f}, QWK={test_metrics['qwk']:.4f}")


def _fmt_ci(ci_dict: dict[str, dict[str, float]], key: str, pct: bool = False) -> str:
    d = ci_dict[key]
    if pct:
        return f"[{d['ci_95_low']*100:.2f}%, {d['ci_95_high']*100:.2f}%]"
    return f"[{d['ci_95_low']:.4f}, {d['ci_95_high']:.4f}]"


def _write_report(
    out_path: Path,
    log: dict[str, Any],
    cand_df: pd.DataFrame,
    val_m: dict[str, Any],
    test_m: dict[str, Any],
) -> None:
    vec = log["vectorization"]
    emp = log["empty_ingredients"]
    san = log["shuffled_label_sanity_check"]
    sel = log["hyperparameter_selection"]["selected"]
    fit = log["final_model_fit"]

    lines = [
        "# Phase 2A — E1 / Model 1 (M1): Ingredients-Only TF-IDF + Multinomial Logistic Regression",
        "",
        "## 1. Dataset & Split-Hash Verification",
        "- Approved split: **Strategy A (`A_conservative`)** — Train: **31,850**, Validation: **6,826**, Test: **6,826**.",
        f"- Verified SHA-256 hashes against `primary_split_approval.json`: `train={log['split_hashes_verified']['train'][:16]}...`, `validation={log['split_hashes_verified']['validation'][:16]}...`, `test={log['split_hashes_verified']['test'][:16]}...` (**PASS**).",
        "- `test_ingredient_unseen` is identical to the full primary test set (**6,826 rows**) under Strategy A (`0` ingredient overlap with train).",
        "",
        "## 2. Empty Ingredient Counts & Percentages",
        f"- Train: **{emp['train']['count']} / {emp['train']['total']:,}** ({emp['train']['pct']:.4f}%)",
        f"- Validation: **{emp['validation']['count']} / {emp['validation']['total']:,}** ({emp['validation']['pct']:.4f}%)",
        f"- Test: **{emp['test']['count']} / {emp['test']['total']:,}** ({emp['test']['pct']:.4f}%)",
        "- All rows retained (`fillna(\"\")`).",
        "",
        "## 3. Feature & TF-IDF Preprocessing Details",
        "- Single permitted feature: `ingredients_normalized` (Unicode NFC preserved, no ASCII stripping, no translation).",
        "- Word TF-IDF: `analyzer='word'`, `ngram_range=(1, 2)`, `lowercase=True`, `strip_accents=None`, `min_df=2`, `sublinear_tf=True`.",
        "- Char TF-IDF: `analyzer='char_wb'`, `ngram_range=(3, 5)`, `lowercase=True`, `strip_accents=None`, `min_df=2`, `sublinear_tf=True`.",
        f"- Vocabulary sizes: Word = **{vec['word_vocab_size']:,}**, Char = **{vec['char_vocab_size']:,}**, Combined = **{vec['total_combined_features']:,}**.",
        f"- Sparse shapes: Train={vec['shapes']['train']}, Val={vec['shapes']['validation']}, Test={vec['shapes']['test']}.",
        f"- Vectorization time: **{vec['timings_sec']['total_vectorization_sec']:.2f}s** (word fit {vec['timings_sec']['word_fit_train']:.2f}s, char fit {vec['timings_sec']['char_fit_train']:.2f}s).",
        "",
        "## 4. Hyperparameter Search Results (Validation Set)",
        "",
        "| C | class_weight | Val Exact Acc | Val Adj Acc | Val 3-Tier Acc | Val Macro-F1 | Val MAE | Val QWK | Val LogLoss | Val Brier | Val ECE | n_iter_ | Converged? | Time (s) |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|---:|",
    ]
    for r in cand_df.to_dict(orient="records"):
        lines.append(
            f"| {r['C']:g} | `{r['class_weight']}` | {r['val_exact_accuracy']*100:.2f}% | {r['val_adjacent_accuracy']*100:.2f}% | "
            f"{r['val_three_tier_accuracy']*100:.2f}% | {r['val_macro_f1']:.4f} | {r['val_mae']:.4f} | {r['val_qwk']:.4f} | "
            f"{r['val_log_loss']:.4f} | {r['val_brier_score']:.4f} | {r['val_ece']:.4f} | {int(r['n_iter_'])} | `{r['converged']}` | {r['training_time_sec']:.2f} |"
        )

    lines.extend([
        "",
        f"- **Selected Configuration:** `C={sel['C']}`, `class_weight={sel['class_weight']}` (selected by highest validation Macro-F1).",
        f"- **Final Model Convergence:** `n_iter_={fit['n_iter_']}`, `converged={fit['converged_within_max_iter']}`, warnings={len(fit['convergence_warnings'])}, training time=**{fit['training_time_sec']:.2f}s**.",
        "",
        "## 5. Shuffled-Label Diagnostic Sanity Check",
        f"- Training majority class: `{san['train_majority_class']}` (rate = **{san['train_majority_class_rate']*100:.2f}%**).",
        f"- Shuffled-label model validation accuracy: **{san['shuffled_model_val_exact_accuracy']*100:.2f}%** (abs diff = **{san['abs_diff_vs_train_majority']*100:.2f} pp**, tolerance = ±3.00 pp).",
        f"- **Sanity Check Status:** **`{'PASS' if san['passed'] else 'FAIL'}`**.",
        "",
        "## 6. Validation & Final Test Metrics (with 95% Bootstrap CIs, 1,000 resamples)",
        "",
        "| Metric | Validation | Val 95% CI | Test (Single Eval) | Test 95% CI |",
        "|---|---:|---|---:|---|",
    ])
    for label, key, is_pct in [
        ("Exact Accuracy", "exact_accuracy", True),
        ("Adjacent Accuracy (±1)", "adjacent_accuracy_pm1", True),
        ("Three-Tier Accuracy", "three_tier_accuracy", True),
        ("Macro-F1", "macro_f1", False),
        ("Ordinal MAE", "ordinal_mae", False),
        ("Multiclass Log Loss", "multiclass_log_loss", False),
        ("Multiclass Brier Score", "multiclass_brier_score", False),
        ("ECE (10 bins)", "ece", False),
    ]:
        v_s = f"{val_m[key]*100:.2f}%" if is_pct else f"{val_m[key]:.4f}"
        t_s = f"{test_m[key]*100:.2f}%" if is_pct else f"{test_m[key]:.4f}"
        lines.append(
            f"| {label} | {v_s} | {_fmt_ci(val_m['bootstrap_95_ci'], key, is_pct)} | {t_s} | {_fmt_ci(test_m['bootstrap_95_ci'], key, is_pct)} |"
        )
    lines.extend([
        f"| Macro Precision / Recall | {val_m['macro_precision']:.4f} / {val_m['macro_recall']:.4f} | — | {test_m['macro_precision']:.4f} / {test_m['macro_recall']:.4f} | — |",
        f"| Weighted P / R / F1 | {val_m['weighted_precision']:.4f} / {val_m['weighted_recall']:.4f} / {val_m['weighted_f1']:.4f} | — | {test_m['weighted_precision']:.4f} / {test_m['weighted_recall']:.4f} / {test_m['weighted_f1']:.4f} | — |",
        f"| 3-Tier Macro P / R / F1 | {val_m['three_tier_macro_precision']:.4f} / {val_m['three_tier_macro_recall']:.4f} / {val_m['three_tier_macro_f1']:.4f} | — | {test_m['three_tier_macro_precision']:.4f} / {test_m['three_tier_macro_recall']:.4f} / {test_m['three_tier_macro_f1']:.4f} | — |",
        f"| Off-by-≥2 Rate | {val_m['off_by_2_or_more_pct']:.2f}% | — | {test_m['off_by_2_or_more_pct']:.2f}% | — |",
        f"| Quadratic Weighted Kappa (QWK) | {val_m['qwk']:.4f} | — | {test_m['qwk']:.4f} | — |",
        f"| Never-Predicted Grades | `{val_m['never_predicted_grades']}` | — | `{test_m['never_predicted_grades']}` | — |",
        "",
        "## 7. Per-Grade Test Performance (with Attention to A+ and F)",
        "",
        "| Grade | Display | Support | Predicted | Precision | Recall | F1 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for lbl in CLASSES:
        pc = test_m["per_class"][lbl]
        lines.append(
            f"| `{lbl}` | {pc['display']} | {pc['support']:,} | {pc['predicted_count']:,} | "
            f"{pc['precision']:.4f} | {pc['recall']:.4f} | {pc['f1']:.4f} |"
        )

    lines.extend([
        "",
        "## 8. Test 7-Class & 3-Tier Confusion Matrices (True = Rows, Predicted = Columns)",
        "Saved to `confusion_matrices/m1_test_7class_counts.csv`, `m1_test_7class_normalized.csv`, `m1_test_7class.png`, `m1_test_3tier.csv`, and `m1_test_3tier.png`.",
        "",
        "## 9. Limitations & Deviations",
        "- **84 identical-description groups with conflicting grades:** Identical normalized `(name, ingredients, packaging)` with different Eco-Grades (e.g., origin/organic differences not in ingredients) impose a natural ceiling on ingredients-only accuracy.",
        "- **69 unresolved provenance ties:** Remain pending human review (do not affect `ingredients_normalized` since all 69 share identical `ingredients_text` and target grade).",
        "- **Multilingual ingredient text:** ~85% French, ~9% English, ~6% other European languages; TF-IDF handles subwords and accents natively without translation.",
        "- **Ingredient-disjoint test evaluation:** Strategy A guarantees 0 exact ingredient overlap between train and test (`test_ingredient_unseen` = full test set).",
        "- **Deviations:** None.",
        "",
        "**STOPPED after M1** — awaiting explicit approval before starting any next model.",
        "",
    ])
    out_path.write_text("\n".join(lines))


if __name__ == "__main__":
    main()
