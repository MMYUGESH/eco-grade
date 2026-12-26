"""Seven-class ordinal, classification, confusion matrix, calibration, and bootstrap CI evaluation harness."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    mean_absolute_error,
    precision_recall_fscore_support,
)

CLASSES: list[str] = ["a-plus", "a", "b", "c", "d", "e", "f"]
DISPLAY_CLASSES: list[str] = ["A+", "A", "B", "C", "D", "E", "F"]
LABEL_TO_ORDINAL: dict[str, int] = {lbl: idx for idx, lbl in enumerate(CLASSES)}
ORDINAL_TO_LABEL: dict[int, str] = {idx: lbl for idx, lbl in enumerate(CLASSES)}

TIERS: list[str] = ["good", "mid", "bad"]
TIER_DISPLAY: list[str] = ["Good (A+/A/B)", "Mid (C/D)", "Bad (E/F)"]
# Good = A+, A, B (0, 1, 2); Mid = C, D (3, 4); Bad = E, F (5, 6)
GRADE_TO_TIER: dict[int, int] = {0: 0, 1: 0, 2: 0, 3: 1, 4: 1, 5: 2, 6: 2}


def ordinal_to_tier(y_ord: np.ndarray) -> np.ndarray:
    """Map 7-class ordinal labels (0..6) to 3-tier indices (0=good, 1=mid, 2=bad)."""
    arr = np.asarray(y_ord, dtype=int)
    out = np.empty_like(arr)
    for k, v in GRADE_TO_TIER.items():
        out[arr == k] = v
    return out


def labels_to_ordinal(labels: list[str] | np.ndarray) -> np.ndarray:
    """Map string grade labels ('a-plus'..'f') to ordinal integers (0..6)."""
    return np.array([LABEL_TO_ORDINAL[str(x).strip().lower()] for x in labels], dtype=int)


def compute_multiclass_log_loss(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    prob_clip: float = 1e-15,
) -> float:
    """Multiclass log loss over all 7 classes with documented probability clipping [prob_clip, 1 - prob_clip]."""
    y_true = np.asarray(y_true, dtype=int)
    p = np.asarray(y_prob, dtype=np.float64)
    p = np.clip(p, prob_clip, 1.0 - prob_clip)
    p = p / p.sum(axis=1, keepdims=True)
    n = len(y_true)
    return float(-np.mean(np.log(p[np.arange(n), y_true])))


def compute_multiclass_brier_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Multiclass Brier score: mean over samples of sum_k (p_ik - y_ik)^2 (range [0, 2])."""
    y_true = np.asarray(y_true, dtype=int)
    p = np.asarray(y_prob, dtype=np.float64)
    n_classes = p.shape[1]
    one_hot = np.eye(n_classes, dtype=np.float64)[y_true]
    return float(np.mean(np.sum((p - one_hot) ** 2, axis=1)))


def compute_ece(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    *,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Expected Calibration Error over `n_bins` equal-width confidence bins in [0, 1].

    Bin b covers [b/n_bins, (b+1)/n_bins), with the final bin closed at 1.0.
    Empty bins contribute 0.0 to the weighted average.
    """
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    p = np.asarray(y_prob, dtype=np.float64)
    conf = p.max(axis=1)
    correct = (y_pred == y_true).astype(np.float64)
    n = len(y_true)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins_detail: list[dict[str, Any]] = []
    for b in range(n_bins):
        lo, hi = float(edges[b]), float(edges[b + 1])
        if b == n_bins - 1:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf >= lo) & (conf < hi)
        cnt = int(mask.sum())
        if cnt == 0:
            bins_detail.append({
                "bin": b, "lower": lo, "upper": hi, "count": 0,
                "mean_confidence": None, "accuracy": None, "abs_gap": 0.0,
            })
            continue
        mean_c = float(conf[mask].mean())
        acc_b = float(correct[mask].mean())
        gap = abs(acc_b - mean_c)
        ece += (cnt / n) * gap
        bins_detail.append({
            "bin": b, "lower": lo, "upper": hi, "count": cnt,
            "mean_confidence": mean_c, "accuracy": acc_b, "abs_gap": gap,
        })

    return {"ece": float(ece), "n_bins": n_bins, "bins": bins_detail}


def compute_all_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    *,
    prob_clip: float = 1e-15,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compute complete 7-class, 3-tier, ordinal, confusion-matrix, and calibration metrics."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    n_classes = len(CLASSES)

    # A. Accuracy metrics
    exact_acc = float(accuracy_score(y_true, y_pred))
    adj_acc = float(np.mean(np.abs(y_true - y_pred) <= 1))

    t_true = ordinal_to_tier(y_true)
    t_pred = ordinal_to_tier(y_pred)
    tier_acc = float(accuracy_score(t_true, t_pred))

    # B. Classification metrics (zero_division=0)
    p_cls, r_cls, f1_cls, sup_cls = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(n_classes)), average=None, zero_division=0
    )
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(n_classes)), average="macro", zero_division=0
    )
    w_p, w_r, w_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(n_classes)), average="weighted", zero_division=0
    )
    t_macro_p, t_macro_r, t_macro_f1, _ = precision_recall_fscore_support(
        t_true, t_pred, labels=[0, 1, 2], average="macro", zero_division=0
    )

    pred_counts = np.bincount(y_pred, minlength=n_classes)
    never_predicted = [CLASSES[i] for i in range(n_classes) if pred_counts[i] == 0]

    per_class = {}
    for i, lbl in enumerate(CLASSES):
        per_class[lbl] = {
            "display": DISPLAY_CLASSES[i],
            "ordinal": i,
            "precision": float(p_cls[i]),
            "recall": float(r_cls[i]),
            "f1": float(f1_cls[i]),
            "support": int(sup_cls[i]),
            "predicted_count": int(pred_counts[i]),
        }

    # C. Ordinal metrics
    mae = float(mean_absolute_error(y_true, y_pred))
    off_ge2_rate = float(np.mean(np.abs(y_true - y_pred) >= 2))
    qwk = float(cohen_kappa_score(y_true, y_pred, labels=list(range(n_classes)), weights="quadratic"))

    # D. Confusion matrices (true=rows, pred=cols)
    cm_7 = confusion_matrix(y_true, y_pred, labels=list(range(n_classes)))
    row_sums = cm_7.sum(axis=1, keepdims=True)
    cm_7_norm = np.divide(cm_7.astype(np.float64), np.where(row_sums == 0, 1, row_sums))
    cm_3 = confusion_matrix(t_true, t_pred, labels=[0, 1, 2])

    # E. Calibration metrics
    log_loss_val = compute_multiclass_log_loss(y_true, y_prob, prob_clip=prob_clip)
    brier_val = compute_multiclass_brier_score(y_true, y_prob)
    ece_res = compute_ece(y_true, y_pred, y_prob, n_bins=n_bins)

    return {
        "n_samples": int(len(y_true)),
        "exact_accuracy": exact_acc,
        "adjacent_accuracy_pm1": adj_acc,
        "three_tier_accuracy": tier_acc,
        "macro_precision": float(macro_p),
        "macro_recall": float(macro_r),
        "macro_f1": float(macro_f1),
        "weighted_precision": float(w_p),
        "weighted_recall": float(w_r),
        "weighted_f1": float(w_f1),
        "three_tier_macro_precision": float(t_macro_p),
        "three_tier_macro_recall": float(t_macro_r),
        "three_tier_macro_f1": float(t_macro_f1),
        "never_predicted_grades": never_predicted,
        "per_class": per_class,
        "ordinal_mae": mae,
        "off_by_2_or_more_rate": off_ge2_rate,
        "off_by_2_or_more_pct": off_ge2_rate * 100.0,
        "qwk": qwk,
        "multiclass_log_loss": log_loss_val,
        "multiclass_brier_score": brier_val,
        "ece": ece_res["ece"],
        "calibration_spec": {
            "log_loss_prob_clip": prob_clip,
            "brier_convention": "mean_over_samples_of_sum_over_classes_squared_error",
            "ece_n_bins": n_bins,
            "ece_bins": ece_res["bins"],
        },
        "confusion_matrix_7class_counts": cm_7.tolist(),
        "confusion_matrix_7class_normalized": cm_7_norm.tolist(),
        "confusion_matrix_3tier_counts": cm_3.tolist(),
    }


def compute_bootstrap_cis(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    *,
    n_resamples: int = 1000,
    seed: int = 42,
    prob_clip: float = 1e-15,
    n_bins: int = 10,
) -> dict[str, dict[str, float]]:
    """Compute 95% percentile bootstrap CIs across `n_resamples` with fixed seed."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    n = len(y_true)
    rng = np.random.default_rng(seed)

    # Precompute sample-level arrays for fast vectorized metrics
    exact_arr = (y_pred == y_true).astype(np.float64)
    adj_arr = (np.abs(y_true - y_pred) <= 1).astype(np.float64)
    t_true = ordinal_to_tier(y_true)
    t_pred = ordinal_to_tier(y_pred)
    tier_arr = (t_true == t_pred).astype(np.float64)
    mae_arr = np.abs(y_true - y_pred).astype(np.float64)

    p_clip = np.clip(y_prob, prob_clip, 1.0 - prob_clip)
    p_clip = p_clip / p_clip.sum(axis=1, keepdims=True)
    nll_arr = -np.log(p_clip[np.arange(n), y_true])
    one_hot = np.eye(len(CLASSES), dtype=np.float64)[y_true]
    brier_arr = np.sum((y_prob - one_hot) ** 2, axis=1)
    conf_arr = y_prob.max(axis=1)
    bin_idx_arr = np.minimum((conf_arr * n_bins).astype(int), n_bins - 1)

    keys = [
        "exact_accuracy",
        "adjacent_accuracy_pm1",
        "three_tier_accuracy",
        "macro_f1",
        "ordinal_mae",
        "multiclass_log_loss",
        "multiclass_brier_score",
        "ece",
    ]
    samples: dict[str, list[float]] = {k: [] for k in keys}
    labels_range = list(range(len(CLASSES)))

    for _ in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        samples["exact_accuracy"].append(float(exact_arr[idx].mean()))
        samples["adjacent_accuracy_pm1"].append(float(adj_arr[idx].mean()))
        samples["three_tier_accuracy"].append(float(tier_arr[idx].mean()))
        samples["ordinal_mae"].append(float(mae_arr[idx].mean()))
        samples["multiclass_log_loss"].append(float(nll_arr[idx].mean()))
        samples["multiclass_brier_score"].append(float(brier_arr[idx].mean()))

        _, _, mf1, _ = precision_recall_fscore_support(
            y_true[idx], y_pred[idx], labels=labels_range, average="macro", zero_division=0
        )
        samples["macro_f1"].append(float(mf1))

        b_bin = bin_idx_arr[idx]
        b_conf = conf_arr[idx]
        b_corr = exact_arr[idx]
        ece_val = 0.0
        for b in range(n_bins):
            m = b_bin == b
            cnt = int(m.sum())
            if cnt > 0:
                ece_val += (cnt / n) * abs(float(b_corr[m].mean()) - float(b_conf[m].mean()))
        samples["ece"].append(float(ece_val))

    out: dict[str, dict[str, float]] = {}
    for k, vals in samples.items():
        arr = np.asarray(vals, dtype=np.float64)
        out[k] = {
            "mean": float(arr.mean()),
            "std": float(arr.std(ddof=1)),
            "ci_95_low": float(np.percentile(arr, 2.5)),
            "ci_95_high": float(np.percentile(arr, 97.5)),
        }
    return out


def compute_ordinal_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Backward-compatible helper for Phase 1 imports."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    _, _, mf1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(len(CLASSES))), average="macro", zero_division=0
    )
    _, _, wf1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(len(CLASSES))), average="weighted", zero_division=0
    )
    return {
        "exact_accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(mf1),
        "weighted_f1": float(wf1),
        "adjacent_accuracy_pm1": float(np.mean(np.abs(y_true - y_pred) <= 1)),
        "severe_error_ge2": float(np.mean(np.abs(y_true - y_pred) >= 2)),
        "ordinal_mae": float(mean_absolute_error(y_true, y_pred)),
        "qwk": float(cohen_kappa_score(y_true, y_pred, labels=list(range(len(CLASSES))), weights="quadratic")),
    }
