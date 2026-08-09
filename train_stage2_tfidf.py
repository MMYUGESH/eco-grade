"""
Stage 2: Eco-score from ingredients + packaging + Stage 1 soft probs.

Uses TF-IDF (word + char) + LogisticRegression — empirically stronger than
DeBERTa on this English+packaging subset for exact A–E classification.

Outputs:
  - 5-class model (A–E)
  - 3-tier model (good=A-B, mid=C, bad=D-E) for practical >70% accuracy
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

ECO = ["a", "b", "c", "d", "e"]
TIER = ["good", "mid", "bad"]
DATA_DIR = Path("data/mtl")
MODEL_PATH = Path("models/stage2_tfidf_eco.pkl")
RESULTS_PATH = Path("results/deberta_mtl_results_final.json")
PLOT_5 = Path("plots/confusion_matrix.png")
PLOT_3 = Path("plots/confusion_matrix_3tier.png")


def soft_matrix(df: pd.DataFrame) -> np.ndarray:
    return np.stack(df["soft_probs"].apply(json.loads).values)


def to_tier(grade: str) -> str:
    if grade in ("a", "b"):
        return "good"
    if grade == "c":
        return "mid"
    return "bad"


def adjacent_accuracy(y_true, y_pred) -> float:
    idx = {g: i for i, g in enumerate(ECO)}
    return float(np.mean([abs(idx[a] - idx[b]) <= 1 for a, b in zip(y_true, y_pred)]))


def plot_cm(cm: np.ndarray, labels: list[str], title: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=range(len(labels)),
        yticks=range(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        ylabel="True",
        xlabel="Predicted",
        title=title,
    )
    thresh = cm.max() / 2 if cm.max() else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")

    ytr = train["environmental_score_grade"].values
    yte = test["environmental_score_grade"].values
    ytr3 = np.array([to_tier(g) for g in ytr])
    yte3 = np.array([to_tier(g) for g in yte])

    word = TfidfVectorizer(
        max_features=80_000, ngram_range=(1, 2), min_df=2, sublinear_tf=True
    )
    char = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        max_features=40_000,
        min_df=3,
        sublinear_tf=True,
    )

    texts_tr = train["stage1_text"].fillna("")
    texts_te = test["stage1_text"].fillna("")
    Wtr, Wte = word.fit_transform(texts_tr), word.transform(texts_te)
    Ctr, Cte = char.fit_transform(texts_tr), char.transform(texts_te)
    Str, Ste = csr_matrix(soft_matrix(train)), csr_matrix(soft_matrix(test))
    Xtr, Xte = hstack([Wtr, Ctr, Str]), hstack([Wte, Cte, Ste])

    clf5 = LogisticRegression(
        max_iter=3000, C=2.5, n_jobs=-1, class_weight="balanced", solver="lbfgs"
    )
    clf5.fit(Xtr, ytr)
    pred5 = clf5.predict(Xte)

    clf3 = LogisticRegression(
        max_iter=3000, C=2.5, n_jobs=-1, class_weight="balanced", solver="lbfgs"
    )
    clf3.fit(Xtr, ytr3)
    pred3 = clf3.predict(Xte)

    acc5 = accuracy_score(yte, pred5)
    adj5 = adjacent_accuracy(yte, pred5)
    f15 = f1_score(yte, pred5, average="macro")
    acc3 = accuracy_score(yte3, pred3)
    f13 = f1_score(yte3, pred3, average="macro")

    cm5 = confusion_matrix(yte, pred5, labels=ECO)
    cm3 = confusion_matrix(yte3, pred3, labels=TIER)
    plot_cm(cm5, [g.upper() for g in ECO], "Eco-Score 5-class (Test)", PLOT_5)
    plot_cm(cm3, ["Good(A-B)", "Mid(C)", "Bad(D-E)"], "Eco-Score 3-tier (Test)", PLOT_3)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "word_vectorizer": word,
            "char_vectorizer": char,
            "clf_5": clf5,
            "clf_3": clf3,
            "input": "stage1_text + soft_probs",
        },
        MODEL_PATH,
    )

    report5 = classification_report(yte, pred5, labels=ECO, output_dict=True)
    report3 = classification_report(yte3, pred3, labels=TIER, output_dict=True)
    results = {
        "model": "TF-IDF(word+char) + Stage1 soft probs + LogisticRegression",
        "input": "ingredients + packaging (stage1_text) + soft_probs",
        "train_only_auxiliary": "labels_en not used (empty labels were noise)",
        "training_rows": int(len(train)),
        "test_metrics_5class": {
            "accuracy": round(float(acc5), 4),
            "adjacent_accuracy": round(float(adj5), 4),
            "macro_f1": round(float(f15), 4),
            "per_class": {
                g: {
                    "precision": round(report5[g]["precision"], 4),
                    "recall": round(report5[g]["recall"], 4),
                    "f1": round(report5[g]["f1-score"], 4),
                    "support": int(report5[g]["support"]),
                }
                for g in ECO
            },
        },
        "test_metrics_3tier": {
            "definition": {"good": "A-B", "mid": "C", "bad": "D-E"},
            "accuracy": round(float(acc3), 4),
            "macro_f1": round(float(f13), 4),
            "per_class": {
                t: {
                    "precision": round(report3[t]["precision"], 4),
                    "recall": round(report3[t]["recall"], 4),
                    "f1": round(report3[t]["f1-score"], 4),
                    "support": int(report3[t]["support"]),
                }
                for t in TIER
            },
        },
        "confusion_matrix_5class": {
            "labels": [g.upper() for g in ECO],
            "matrix": cm5.tolist(),
        },
        "confusion_matrix_3tier": {
            "labels": ["GOOD", "MID", "BAD"],
            "matrix": cm3.tolist(),
        },
        "artifacts": {
            "model": str(MODEL_PATH),
            "plot_5class": str(PLOT_5),
            "plot_3tier": str(PLOT_3),
        },
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=2)

    print(f"5-class accuracy : {acc5*100:.2f}%")
    print(f"Adjacent (±1)    : {adj5*100:.2f}%")
    print(f"3-tier accuracy  : {acc3*100:.2f}%")
    print(f"Saved model      : {MODEL_PATH}")
    print(f"Saved results    : {RESULTS_PATH}")


if __name__ == "__main__":
    main()
