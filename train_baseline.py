#!/usr/bin/env python3
"""
Eco-Score Prediction — TF-IDF + Logistic Regression Baseline
=============================================================

Trains a TF-IDF + Logistic Regression baseline model on the
balanced ingredient text dataset for 5-class Eco-Score prediction.

Inputs
------
  data/train_ingredients.csv
  data/val_ingredients.csv
  data/test_ingredients.csv

Outputs
-------
  results/baseline_results.json          — all metrics
  plots/confusion_matrix_baseline.png    — confusion matrix heatmap
  models/baseline_model.pkl              — serialised pipeline

Author : Yugesh
Created: 2026-08-03
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

# ──────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────
DATA_DIR: str = "data"
PLOTS_DIR: str = "plots"
RESULTS_DIR: str = "results"
MODELS_DIR: str = "models"

LABEL_COL: str = "environmental_score_grade"
GRADES: list[str] = ["a", "b", "c", "d", "e"]
GRADE_LABELS: list[str] = ["A", "B", "C", "D", "E"]

# TF-IDF hyper-parameters
TFIDF_MAX_FEATURES: int = 50_000
TFIDF_NGRAM_RANGE: tuple[int, int] = (1, 2)
TFIDF_SUBLINEAR_TF: bool = True

# Logistic Regression hyper-parameters
LR_MAX_ITER: int = 1_000
LR_SOLVER: str = "lbfgs"
LR_CLASS_WEIGHT: str = "balanced"

# ──────────────────────────────────────────────────────────────
# Logging
# ──────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(levelname)-8s │ %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────
def load_splits() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load the ingredient-text train / val / test CSVs."""
    train = pd.read_csv(Path(DATA_DIR) / "train_ingredients.csv")
    val   = pd.read_csv(Path(DATA_DIR) / "val_ingredients.csv")
    test  = pd.read_csv(Path(DATA_DIR) / "test_ingredients.csv")
    log.info(
        "Loaded splits — Train: %s, Val: %s, Test: %s",
        f"{len(train):,}", f"{len(val):,}", f"{len(test):,}",
    )
    return train, val, test


def evaluate(y_true, y_pred, split_name: str) -> dict:
    """Compute comprehensive metrics for a split."""
    metrics: dict = {
        "split": split_name,
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "macro_f1": round(
            f1_score(y_true, y_pred, average="macro", labels=GRADES), 4,
        ),
        "weighted_f1": round(
            f1_score(y_true, y_pred, average="weighted", labels=GRADES), 4,
        ),
        "macro_precision": round(
            precision_score(y_true, y_pred, average="macro", labels=GRADES), 4,
        ),
        "macro_recall": round(
            recall_score(y_true, y_pred, average="macro", labels=GRADES), 4,
        ),
        "weighted_precision": round(
            precision_score(y_true, y_pred, average="weighted", labels=GRADES), 4,
        ),
        "weighted_recall": round(
            recall_score(y_true, y_pred, average="weighted", labels=GRADES), 4,
        ),
    }

    report = classification_report(
        y_true, y_pred, labels=GRADES,
        target_names=GRADE_LABELS, output_dict=True,
    )
    metrics["per_class"] = {
        grade: {
            "precision": round(report[gl]["precision"], 4),
            "recall":    round(report[gl]["recall"], 4),
            "f1":        round(report[gl]["f1-score"], 4),
            "support":   int(report[gl]["support"]),
        }
        for grade, gl in zip(GRADES, GRADE_LABELS)
    }
    return metrics


def plot_confusion_matrix(
    y_true, y_pred, title: str, path: Path,
) -> None:
    """Render a confusion-matrix heatmap and save to *path*."""
    cm = confusion_matrix(y_true, y_pred, labels=GRADES)
    cm_pct = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100

    annots = np.empty_like(cm, dtype=object)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            annots[i, j] = f"{cm[i, j]}\n({cm_pct[i, j]:.1f}%)"

    fig, ax = plt.subplots(figsize=(8, 7))
    sns.heatmap(
        cm, annot=annots, fmt="", cmap="Blues",
        xticklabels=GRADE_LABELS, yticklabels=GRADE_LABELS,
        linewidths=0.5, linecolor="white", ax=ax,
        cbar_kws={"label": "Count"},
    )
    ax.set_xlabel("Predicted Grade", fontsize=13, fontweight="bold")
    ax.set_ylabel("True Grade", fontsize=13, fontweight="bold")
    ax.set_title(title, fontsize=14, fontweight="bold", pad=15)
    plt.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ──────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────
def main() -> None:
    for d in (PLOTS_DIR, RESULTS_DIR, MODELS_DIR):
        Path(d).mkdir(exist_ok=True)

    log.info("=" * 62)
    log.info("TF-IDF + Logistic Regression Baseline — START")
    log.info("=" * 62)

    # ── Load data ─────────────────────────────────────────────
    train, val, test = load_splits()

    X_train = train["ingredients_text"].fillna("")
    y_train = train[LABEL_COL]
    X_val   = val["ingredients_text"].fillna("")
    y_val   = val[LABEL_COL]
    X_test  = test["ingredients_text"].fillna("")
    y_test  = test[LABEL_COL]

    # ── TF-IDF Vectorisation ─────────────────────────────────
    log.info("Fitting TF-IDF vectorizer ...")
    log.info("  max_features = %s", f"{TFIDF_MAX_FEATURES:,}")
    log.info("  ngram_range  = %s", TFIDF_NGRAM_RANGE)
    log.info("  sublinear_tf = %s", TFIDF_SUBLINEAR_TF)

    t0 = time.perf_counter()
    vectorizer = TfidfVectorizer(
        max_features=TFIDF_MAX_FEATURES,
        ngram_range=TFIDF_NGRAM_RANGE,
        sublinear_tf=TFIDF_SUBLINEAR_TF,
        strip_accents="unicode",
        lowercase=True,
        token_pattern=r"(?u)\b\w+\b",
    )
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_val_tfidf   = vectorizer.transform(X_val)
    X_test_tfidf  = vectorizer.transform(X_test)

    log.info("  Vocabulary size : %s", f"{len(vectorizer.vocabulary_):,}")
    log.info("  Matrix shape    : %s", X_train_tfidf.shape)
    log.info("  Vectorisation   : %.1f s", time.perf_counter() - t0)

    # ── Train Logistic Regression ─────────────────────────────
    log.info("")
    log.info("Training Logistic Regression ...")
    log.info("  solver       = %s", LR_SOLVER)
    log.info("  max_iter     = %s", f"{LR_MAX_ITER:,}")
    log.info("  class_weight = %s", LR_CLASS_WEIGHT)

    t0 = time.perf_counter()
    model = LogisticRegression(
        multi_class="multinomial",
        solver=LR_SOLVER,
        max_iter=LR_MAX_ITER,
        class_weight=LR_CLASS_WEIGHT,
        random_state=42,
        n_jobs=-1,
        verbose=1,
    )
    model.fit(X_train_tfidf, y_train)
    train_time = time.perf_counter() - t0
    log.info("  Training time: %.1f seconds", train_time)

    # ── Evaluate ──────────────────────────────────────────────
    log.info("")
    log.info("─" * 50)
    log.info("EVALUATION RESULTS")
    log.info("─" * 50)

    # Validation
    y_val_pred  = model.predict(X_val_tfidf)
    val_metrics = evaluate(y_val, y_val_pred, "validation")

    log.info("")
    log.info("VALIDATION SET:")
    log.info("  Accuracy        : %.2f%%", val_metrics["accuracy"] * 100)
    log.info("  Macro F1        : %.2f%%", val_metrics["macro_f1"] * 100)
    log.info("  Weighted F1     : %.2f%%", val_metrics["weighted_f1"] * 100)
    log.info("  Macro Precision : %.2f%%", val_metrics["macro_precision"] * 100)
    log.info("  Macro Recall    : %.2f%%", val_metrics["macro_recall"] * 100)

    # Test
    y_test_pred  = model.predict(X_test_tfidf)
    test_metrics = evaluate(y_test, y_test_pred, "test")

    log.info("")
    log.info("TEST SET:")
    log.info("  Accuracy        : %.2f%%", test_metrics["accuracy"] * 100)
    log.info("  Macro F1        : %.2f%%", test_metrics["macro_f1"] * 100)
    log.info("  Weighted F1     : %.2f%%", test_metrics["weighted_f1"] * 100)
    log.info("  Macro Precision : %.2f%%", test_metrics["macro_precision"] * 100)
    log.info("  Macro Recall    : %.2f%%", test_metrics["macro_recall"] * 100)

    log.info("")
    log.info("CLASSIFICATION REPORT (Test Set):")
    log.info(
        "\n%s",
        classification_report(
            y_test, y_test_pred, labels=GRADES, target_names=GRADE_LABELS,
        ),
    )

    # ── Confusion matrix ──────────────────────────────────────
    cm_path = Path(PLOTS_DIR) / "confusion_matrix_baseline.png"
    plot_confusion_matrix(
        y_test, y_test_pred,
        "Confusion Matrix — TF-IDF + Logistic Regression (Test Set)",
        cm_path,
    )
    log.info("Saved confusion matrix → %s", cm_path)

    # ── Save results JSON ─────────────────────────────────────
    results = {
        "model": "TF-IDF + Logistic Regression",
        "model_type": "baseline",
        "training_time_seconds": round(train_time, 2),
        "tfidf_params": {
            "max_features": TFIDF_MAX_FEATURES,
            "ngram_range": list(TFIDF_NGRAM_RANGE),
            "sublinear_tf": TFIDF_SUBLINEAR_TF,
            "vocabulary_size": len(vectorizer.vocabulary_),
        },
        "lr_params": {
            "solver": LR_SOLVER,
            "max_iter": LR_MAX_ITER,
            "class_weight": LR_CLASS_WEIGHT,
        },
        "validation_metrics": val_metrics,
        "test_metrics": test_metrics,
    }
    results_path = Path(RESULTS_DIR) / "baseline_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    log.info("Saved results → %s", results_path)

    # ── Save model ────────────────────────────────────────────
    model_path = Path(MODELS_DIR) / "baseline_model.pkl"
    joblib.dump({"vectorizer": vectorizer, "model": model}, model_path)
    log.info("Saved model   → %s", model_path)

    log.info("")
    log.info("=" * 62)
    log.info("Baseline training complete!")
    log.info("=" * 62)


if __name__ == "__main__":
    main()
