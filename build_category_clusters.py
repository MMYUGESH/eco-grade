"""
Legacy category-name clustering (deprecated).

The project uses ingredient-only inputs at inference time, so clusters are now
built by build_ingredient_clusters.py from clean_ingredients embeddings.

This script remains for reference but should not be used in the main pipeline.
"""

import json
import os
import warnings

import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans

RAW_DATA_PATH = "en.openfoodfacts.org.products.csv"
MAPPING_OUT_PATH = "data/category_mapping.json"


def build_clusters() -> None:
    warnings.warn(
        "Category-name clustering is deprecated. Use build_ingredient_clusters.py instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    print("Loading data to extract categories...")
    cols = ["countries", "main_category_en", "ingredients_text", "environmental_score_grade"]

    categories = set()
    for chunk in pd.read_csv(
        RAW_DATA_PATH,
        sep="\t",
        low_memory=False,
        usecols=lambda c: c in cols,
        chunksize=50000,
    ):
        chunk["countries"] = chunk["countries"].astype(str).str.lower()
        chunk = chunk[chunk["countries"].str.contains("france", na=False)]
        chunk = chunk.dropna(
            subset=["ingredients_text", "environmental_score_grade", "main_category_en"]
        )
        chunk["environmental_score_grade"] = (
            chunk["environmental_score_grade"].astype(str).str.lower()
        )
        chunk = chunk[chunk["environmental_score_grade"].isin(["a", "b", "c", "d", "e"])]
        categories.update(chunk["main_category_en"].unique().tolist())

    categories = list(categories)
    print(f"Found {len(categories)} unique categories in the target dataset.")
    if len(categories) == 0:
        print("No categories found. Exiting.")
        return

    model = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = model.encode(categories, show_progress_bar=True)

    n_clusters = min(50, len(categories))
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init="auto")
    kmeans.fit(embeddings)

    category_mapping = {
        category: int(kmeans.labels_[i]) for i, category in enumerate(categories)
    }

    os.makedirs(os.path.dirname(MAPPING_OUT_PATH), exist_ok=True)
    with open(MAPPING_OUT_PATH, "w") as f:
        json.dump(category_mapping, f, indent=2)

    print(f"Saved legacy mapping to {MAPPING_OUT_PATH}")


if __name__ == "__main__":
    build_clusters()
