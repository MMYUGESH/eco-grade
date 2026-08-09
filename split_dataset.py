#!/usr/bin/env python3
"""
Eco-Score Prediction — Balanced Dataset Splitting (English-Only, Strategy 1)
==========================================================================

Filters the dataset strictly for English-only products.
Creates:
- `data/train_part1.csv` (20,000 rows)
- `data/train_part2.csv` (20,000 rows)
- `data/val.csv` (2,500 rows)
- `data/test.csv` (2,500 rows)

Also saves category defaults for Strategy 1 lookup.
"""

from __future__ import annotations

import csv
import json
import logging
import re
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

# ──────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────
METADATA_CSV: str = "eco_score_metadata.csv"
OUTPUT_DIR: str = "data"
SAMPLES_PER_CLASS: int = 9_000   # (4k + 4k train) + 500 val + 500 test = 9k per class
RANDOM_SEED: int = 42

LABEL_COL: str = "environmental_score_grade"
GRADES: list[str] = ["a", "b", "c", "d", "e"]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(levelname)-8s │ %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


def map_category(cat_str: str) -> str:
    """Normalize noisy categories into 9 clean taxonomy classes."""
    if not isinstance(cat_str, str):
        return 'other'
    cat = cat_str.lower()
    if any(k in cat for k in ['plant-based', 'végétaux', 'pflanzlich', 'vegetal', 'céréales', 'cereals', 'fruits', 'légumes', 'vegetables']):
        return 'plant-based'
    if any(k in cat for k in ['dairy', 'lait', 'milch', 'cheese', 'yogurt', 'beurre', 'butter', 'fromage']):
        return 'dairy'
    if any(k in cat for k in ['snack', 'biscuit', 'cake', 'candy', 'bonbon', 'chocolate', 'chocolat', 'confiserie', 'gâteau']):
        return 'snacks'
    if any(k in cat for k in ['meat', 'viande', 'chicken', 'poulet', 'beef', 'bœuf', 'fleisch', 'porc', 'pork', 'charcuterie']):
        return 'meat'
    if any(k in cat for k in ['beverage', 'boisson', 'getränk', 'soda', 'juice', 'jus', 'coffee', 'café', 'tea', 'thé']):
        return 'beverage'
    if any(k in cat for k in ['fish', 'seafood', 'mer', 'poisson', 'tuna', 'saumon', 'salmon', 'crevette']):
        return 'seafood'
    if any(k in cat for k in ['prepared meal', 'plat préparé', 'fertiggericht', 'pizza', 'sandwich']):
        return 'prepared-meals'
    if any(k in cat for k in ['sauce', 'condiment', 'épice', 'spice', 'sel', 'salt', 'oil', 'huile']):
        return 'condiments'
    return 'other'


def build_clean_ingredients(row: pd.Series) -> str:
    """Extract and clean canonical ingredients."""
    tags = str(row.get("ingredients_tags", "")).strip()
    text = str(row.get("ingredients_text", "")).strip()
    
    ingredients = tags if (tags and tags != "nan") else text
    if not ingredients or ingredients == "nan":
        return "Unknown"
    
    # Strip language tags and hyphens
    ingredients = re.sub(r'\b[a-z]{2,3}:', '', ingredients)
    ingredients = ingredients.replace("-", " ")
    
    # Deduplicate while preserving order
    parts = [p.strip() for p in ingredients.split(',') if p.strip()]
    seen = set()
    deduped = []
    for p in parts:
        if p not in seen:
            seen.add(p)
            deduped.append(p)
            
    return ", ".join(deduped)


def is_english(tags: str) -> bool:
    """Detect if ingredients tags are strictly English."""
    if not isinstance(tags, str):
        return False
    tag_list = tags.split(',')
    non_eng = ('fr:', 'de:', 'es:', 'it:', 'pt:', 'ru:', 'nl:', 'pl:', 'sv:', 'fi:', 'da:', 'no:')
    return not any(t.strip().startswith(non_eng) for t in tag_list)


def load_and_balance(df: pd.DataFrame, mask: pd.Series) -> pd.DataFrame:
    filtered = df[mask].copy()
    balanced_parts = []
    
    for grade in GRADES:
        grade_df = filtered[filtered[LABEL_COL] == grade]
        n_available = len(grade_df)
        n_sample = min(SAMPLES_PER_CLASS, n_available)
        sampled = grade_df.sample(n=n_sample, random_state=RANDOM_SEED)
        balanced_parts.append(sampled)

    balanced = pd.concat(balanced_parts, ignore_index=True)
    return balanced.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)


def main() -> None:
    out = Path(OUTPUT_DIR)
    out.mkdir(exist_ok=True)
    
    log.info("Loading %s ...", METADATA_CSV)
    df = pd.read_csv(METADATA_CSV, quoting=csv.QUOTE_ALL)
    
    # Core preprocessing
    df = df.dropna(subset=[LABEL_COL])
    df['clean_ingredients'] = df.apply(build_clean_ingredients, axis=1)
    df['clean_category'] = df['categories'].apply(map_category)
    
    # Build & save metadata lookup table
    log.info("Calculating category metadata defaults...")
    defaults = {}
    for cat in df['clean_category'].unique():
        cat_df = df[df['clean_category'] == cat]
        mode_pack = cat_df['packaging'].mode()
        mode_country = cat_df['countries'].mode()
        defaults[cat] = {
            'packaging': mode_pack.iloc[0] if not mode_pack.empty else 'unknown',
            'countries': mode_country.iloc[0] if not mode_country.empty else 'unknown'
        }
        
    with open(out / "category_defaults.json", "w") as f:
        json.dump(defaults, f, indent=2)
    log.info("Saved category metadata defaults → %s/category_defaults.json", OUTPUT_DIR)

    # ── English Only Track Generation ──────────────────────────────────────
    mask = df['ingredients_tags'].apply(is_english)
    log.info("Generating English-Only split...")
    track_df = load_and_balance(df, mask)
    
    # Split
    train_df, eval_df = train_test_split(
        track_df, test_size=5000, stratify=track_df[LABEL_COL], random_state=RANDOM_SEED
    )
    val_df, test_df = train_test_split(
        eval_df, test_size=2500, stratify=eval_df[LABEL_COL], random_state=RANDOM_SEED
    )
    train_p1, train_p2 = train_test_split(
        train_df, test_size=20000, stratify=train_df[LABEL_COL], random_state=RANDOM_SEED
    )
    
    cols = ["clean_ingredients", "clean_category", "packaging", "countries", LABEL_COL]
    train_p1[cols].to_csv(out / "train_part1.csv", index=False)
    train_p2[cols].to_csv(out / "train_part2.csv", index=False)
    val_df[cols].to_csv(out / "val.csv", index=False)
    test_df[cols].to_csv(out / "test.csv", index=False)
    
    log.info("Saved English-Only splits directly to %s/", OUTPUT_DIR)

if __name__ == "__main__":
    main()
