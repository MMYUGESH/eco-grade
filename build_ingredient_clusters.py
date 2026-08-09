"""
Build ingredient+packaging clusters for Stage 1.

Clusters are derived from stage1_text embeddings (ingredients + packaging),
matching the Stage 2 inference input. K-means is fit on train only.
"""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans

DATA_DIR = Path("data/mtl")
CONFIG_PATH = Path("data/ingredient_cluster_config.json")
KMEANS_PATH = Path("models/ingredient_kmeans.pkl")
PROFILE_PATH = Path("data/ingredient_cluster_profiles.json")
ENCODER_NAME = "all-mpnet-base-v2"
DEFAULT_K = 30


def load_splits() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    val_df = pd.read_csv(DATA_DIR / "val.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    for frame in (train_df, val_df, test_df):
        frame["stage1_text"] = frame["stage1_text"].fillna("")
        if "soft_probs" in frame.columns:
            frame.drop(columns=["soft_probs"], inplace=True)
        if "cluster_id" in frame.columns:
            frame.drop(columns=["cluster_id"], inplace=True)
    return train_df, val_df, test_df


def encode(encoder: SentenceTransformer, texts: list[str]) -> np.ndarray:
    return encoder.encode(texts, batch_size=64, show_progress_bar=True)


def build_profiles(df: pd.DataFrame, labels: np.ndarray, n_clusters: int) -> list[dict]:
    profiles = []
    for cluster_id in range(n_clusters):
        mask = labels == cluster_id
        subset = df.loc[mask]
        if len(subset) == 0:
            profiles.append(
                {
                    "cluster_id": cluster_id,
                    "count": 0,
                    "top_categories": [],
                    "eco_grade_distribution": {},
                    "sample_packaging": [],
                    "sample_ingredients": [],
                }
            )
            continue

        eco_dist = (
            subset["environmental_score_grade"]
            .value_counts(normalize=True)
            .round(3)
            .to_dict()
        )
        profiles.append(
            {
                "cluster_id": cluster_id,
                "count": int(len(subset)),
                "top_categories": subset["main_category_en"].value_counts().head(5).index.tolist(),
                "eco_grade_distribution": eco_dist,
                "sample_packaging": subset["clean_packaging"].head(3).tolist(),
                "sample_ingredients": subset["clean_ingredients"].head(3).tolist(),
            }
        )
    return profiles


def assign_clusters(
    kmeans: KMeans, encoder: SentenceTransformer, df: pd.DataFrame
) -> np.ndarray:
    embeddings = encode(encoder, df["stage1_text"].tolist())
    return kmeans.predict(embeddings)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-clusters", type=int, default=DEFAULT_K)
    args = parser.parse_args()
    n_clusters = args.n_clusters

    print(f"Building {n_clusters} clusters from ingredients+packaging using {ENCODER_NAME}...")
    train_df, val_df, test_df = load_splits()
    print(
        f"Loaded splits -> train {len(train_df):,} | val {len(val_df):,} | test {len(test_df):,}"
    )

    encoder = SentenceTransformer(ENCODER_NAME)
    print("Encoding training texts (fit clusters on train only)...")
    train_embeddings = encode(encoder, train_df["stage1_text"].tolist())

    print(f"Running K-means with K={n_clusters}...")
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    train_labels = kmeans.fit_predict(train_embeddings)

    print("Assigning clusters to val and test...")
    val_labels = assign_clusters(kmeans, encoder, val_df)
    test_labels = assign_clusters(kmeans, encoder, test_df)

    train_df["cluster_id"] = train_labels.astype(int)
    val_df["cluster_id"] = val_labels.astype(int)
    test_df["cluster_id"] = test_labels.astype(int)

    profiles = build_profiles(train_df, train_labels, n_clusters)

    KMEANS_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"kmeans": kmeans, "encoder": ENCODER_NAME, "n_clusters": n_clusters},
        KMEANS_PATH,
    )

    config = {
        "method": "ingredient_packaging_embedding_kmeans",
        "encoder": ENCODER_NAME,
        "n_clusters": n_clusters,
        "fit_split": "train_only",
        "input": "stage1_text (ingredients + packaging)",
        "note": (
            "Clusters group products by combined ingredient and packaging semantics. "
            "Labels are not used in Stage 1."
        ),
    }
    with open(CONFIG_PATH, "w") as f:
        json.dump(config, f, indent=2)
    with open(PROFILE_PATH, "w") as f:
        json.dump(profiles, f, indent=2)

    train_df.to_csv(DATA_DIR / "train.csv", index=False)
    val_df.to_csv(DATA_DIR / "val.csv", index=False)
    test_df.to_csv(DATA_DIR / "test.csv", index=False)

    print(f"Saved K-means model -> {KMEANS_PATH}")
    print(f"Saved cluster config -> {CONFIG_PATH}")
    print("Updated train/val/test CSVs with cluster_id.")


if __name__ == "__main__":
    main()
