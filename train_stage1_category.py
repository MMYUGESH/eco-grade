import json
import os
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics import accuracy_score
from sklearn.neural_network import MLPClassifier

ENCODER_NAME = "all-mpnet-base-v2"
MLP_HIDDEN = (1024, 512, 256)
RESULTS_PATH = Path("results/stage1_results.json")
MODEL_PATH = Path("models/stage1_category_mlp.pkl")
ENCODER_META_PATH = Path("models/stage1_encoder.json")
CLUSTER_CONFIG_PATH = Path("data/ingredient_cluster_config.json")
INPUT_FIELD = "stage1_text"


def load_num_clusters() -> int:
    if CLUSTER_CONFIG_PATH.exists():
        with open(CLUSTER_CONFIG_PATH) as f:
            return int(json.load(f)["n_clusters"])
    return 30


def top_k_accuracy(probs: np.ndarray, y_true: np.ndarray, k: int) -> float:
    top_k = np.argsort(-probs, axis=1)[:, :k]
    hits = [y_true[i] in top_k[i] for i in range(len(y_true))]
    return float(np.mean(hits))


def analyze_patterns(df: pd.DataFrame, probs: np.ndarray, split_name: str) -> dict:
    y_true = df["cluster_id"].values
    y_pred = probs.argmax(axis=1)

    cluster_stats = []
    for cluster_id, group_idx in df.groupby("cluster_id").groups.items():
        idx = list(group_idx)
        labels = y_true[idx]
        preds = y_pred[idx]
        acc = float((labels == preds).mean())
        cluster_stats.append(
            {
                "cluster_id": int(cluster_id),
                "count": len(idx),
                "accuracy": round(acc, 4),
                "example_categories": (
                    df.loc[idx, "main_category_en"].value_counts().head(3).index.tolist()
                ),
                "example_packaging": (
                    df.loc[idx, "clean_packaging"].value_counts().head(2).index.tolist()
                ),
            }
        )

    cluster_stats.sort(key=lambda x: x["count"], reverse=True)
    return {
        "split": split_name,
        "top1_accuracy": round(accuracy_score(y_true, y_pred), 4),
        "top3_accuracy": round(top_k_accuracy(probs, y_true, 3), 4),
        "top5_accuracy": round(top_k_accuracy(probs, y_true, 5), 4),
        "mean_max_probability": round(float(probs.max(axis=1).mean()), 4),
        "mean_entropy": round(
            float((-(probs * np.log(probs + 1e-12)).sum(axis=1)).mean()), 4
        ),
        "largest_clusters": cluster_stats[:8],
        "best_clusters": sorted(cluster_stats, key=lambda x: x["accuracy"], reverse=True)[:5],
        "worst_clusters": sorted(cluster_stats, key=lambda x: x["accuracy"])[:5],
    }


def evaluate_split(
    clf: MLPClassifier, encoder: SentenceTransformer, df: pd.DataFrame, split_name: str
) -> tuple[dict, np.ndarray]:
    texts = df[INPUT_FIELD].fillna("").tolist()
    X = encoder.encode(texts, batch_size=64, show_progress_bar=True)
    probs = clf.predict_proba(X)
    return analyze_patterns(df, probs, split_name), probs


def main() -> None:
    print("Stage 1: ingredients + packaging -> cluster soft probabilities")
    train_df = pd.read_csv("data/mtl/train.csv")
    val_df = pd.read_csv("data/mtl/val.csv")
    test_df = pd.read_csv("data/mtl/test.csv")

    print(f"Train: {len(train_df):,} | Val: {len(val_df):,} | Test: {len(test_df):,}")

    encoder = SentenceTransformer(ENCODER_NAME)

    print("Encoding training texts...")
    t0 = time.perf_counter()
    X_train = encoder.encode(
        train_df[INPUT_FIELD].fillna("").tolist(), batch_size=64, show_progress_bar=True
    )
    y_train = train_df["cluster_id"].values

    print("Training MLP classifier...")
    clf = MLPClassifier(
        hidden_layer_sizes=MLP_HIDDEN,
        max_iter=400,
        random_state=42,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=15,
        verbose=True,
    )
    clf.fit(X_train, y_train)
    train_time = time.perf_counter() - t0

    val_metrics, val_probs = evaluate_split(clf, encoder, val_df, "validation")
    test_metrics, test_probs = evaluate_split(clf, encoder, test_df, "test")

    print("\n=== Stage 1 Results (ingredients + packaging) ===")
    print(
        f"Validation Top-1: {val_metrics['top1_accuracy'] * 100:.2f}% | "
        f"Top-3: {val_metrics['top3_accuracy'] * 100:.2f}% | "
        f"Top-5: {val_metrics['top5_accuracy'] * 100:.2f}%"
    )
    print(
        f"Test       Top-1: {test_metrics['top1_accuracy'] * 100:.2f}% | "
        f"Top-3: {test_metrics['top3_accuracy'] * 100:.2f}% | "
        f"Top-5: {test_metrics['top5_accuracy'] * 100:.2f}%"
    )

    os.makedirs("models", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    joblib.dump({"classifier": clf, "encoder_name": ENCODER_NAME}, MODEL_PATH)
    with open(ENCODER_META_PATH, "w") as f:
        json.dump(
            {
                "encoder": ENCODER_NAME,
                "mlp_hidden": MLP_HIDDEN,
                "num_clusters": int(clf.n_outputs_),
                "input_field": INPUT_FIELD,
            },
            f,
            indent=2,
        )

    print("\nInjecting soft probabilities...")
    _, train_probs = evaluate_split(clf, encoder, train_df, "train")
    for frame, probs in (
        (train_df, train_probs),
        (val_df, val_probs),
        (test_df, test_probs),
    ):
        frame["soft_probs"] = [json.dumps(p.tolist()) for p in probs]

    train_df.to_csv("data/mtl/train.csv", index=False)
    val_df.to_csv("data/mtl/val.csv", index=False)
    test_df.to_csv("data/mtl/test.csv", index=False)

    results = {
        "model": "Stage 1 Category Predictor (ingredients + packaging)",
        "encoder": ENCODER_NAME,
        "input": "stage1_text = ingredients + packaging",
        "classifier": f"MLP {MLP_HIDDEN}",
        "target": f"{load_num_clusters()} ingredient+packaging clusters",
        "training_rows": len(train_df),
        "training_time_seconds": round(train_time, 2),
        "validation_metrics": val_metrics,
        "test_metrics": test_metrics,
    }
    with open(RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=2)

    print(f"Saved model -> {MODEL_PATH}")
    print(f"Saved results -> {RESULTS_PATH}")


if __name__ == "__main__":
    main()
