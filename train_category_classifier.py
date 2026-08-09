#!/usr/bin/env python3
"""
Eco-Score Pipeline — Category Classifier Training
==================================================

Trains a TF-IDF + Logistic Regression model to predict the normalized
product category from the raw ingredients text. 

Saves the model to disk for use in Strategy 1 inference.
"""

from __future__ import annotations

import logging
import pickle
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score

# ──────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────
DATA_DIR: str = "data"
MODELS_DIR: str = "models"
MODEL_PATH: str = "models/category_classifier"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(levelname)-8s │ %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


def main() -> None:
    data_path = Path(DATA_DIR) / "multilingual"
    model_dir = Path(MODEL_PATH)
    model_dir.mkdir(parents=True, exist_ok=True)

    log.info("Loading dataset for category classification...")
    train_df = pd.read_csv(data_path / "train_part1.csv").dropna(subset=["clean_ingredients", "clean_category"])
    val_df = pd.read_csv(data_path / "val.csv").dropna(subset=["clean_ingredients", "clean_category"])

    log.info("Training samples: %d, Validation samples: %d", len(train_df), len(val_df))

    # TF-IDF Vectorization
    log.info("Vectorizing ingredients text...")
    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    X_train = vectorizer.fit_transform(train_df["clean_ingredients"])
    X_val = vectorizer.transform(val_df["clean_ingredients"])

    y_train = train_df["clean_category"]
    y_val = val_df["clean_category"]

    # Train Classifier
    log.info("Training Logistic Regression classifier...")
    clf = LogisticRegression(max_iter=1000, C=1.0, multi_class='multinomial')
    clf.fit(X_train, y_train)

    # Evaluate
    y_pred = clf.predict(X_val)
    acc = accuracy_score(y_val, y_pred)
    log.info("Category Classifier Accuracy: %.2f%%", acc * 100)
    
    log.info("\n" + classification_report(y_val, y_pred))

    # Save models
    log.info("Saving category classifier to %s...", model_dir)
    with open(model_dir / "vectorizer.pkl", "wb") as f:
        pickle.dump(vectorizer, f)
    with open(model_dir / "classifier.pkl", "wb") as f:
        pickle.dump(clf, f)

    log.info("Category classifier training complete!")


if __name__ == "__main__":
    main()
