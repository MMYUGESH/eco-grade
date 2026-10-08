"""
Build data/mtl_v3 from data/mtl_v2 splits (unchanged row set) plus ingredient_count feature.

Does NOT modify data/mtl/*.csv or data/mtl_v2/*.csv.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

from prepare_mtl_dataset_v2 import NUTRI_COLS_V2

SRC_DIR = Path("data/mtl_v2")
OUT_DIR = Path("data/mtl_v3")
Z_STATS_V3 = Path("data/z_stats_v3.json")


def count_ingredients(text: str) -> int:
    """Count distinct ingredients from ingredient list text."""
    if not isinstance(text, str) or not text.strip():
        return 0
    # Remove parenthetical content (sub-ingredients)
    text = re.sub(r"\([^)]*\)", "", text)
    # Remove percentages
    text = re.sub(r"\d+\.?\d*\s*%", "", text)
    # Split on commas and semicolons
    parts = re.split(r"[,;]", text.lower())
    # Filter meaningful tokens
    count = 0
    for p in parts:
        p = re.sub(r"\s+", " ", p).strip()
        if len(p) >= 2 and not p.isdigit():
            count += 1
    return count


def add_ingredient_count(df: pd.DataFrame) -> pd.DataFrame:
    """Add ingredient_count column to dataframe."""
    out = df.copy()
    # Use clean_ingredients if available, else ingredients_text
    text_col = "clean_ingredients" if "clean_ingredients" in df.columns else "ingredients_text"
    out["ingredient_count"] = df[text_col].fillna("").apply(count_ingredients)
    return out


def zscore_ingredient_count(
    train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame, existing_stats: dict
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Z-score normalize ingredient_count using train statistics."""
    mean = float(train["ingredient_count"].mean())
    std = float(train["ingredient_count"].std() or 1.0)
    
    z_stats = existing_stats.copy()
    z_stats["ingredient_count"] = {"mean": mean, "std": std}
    
    for frame in (train, val, test):
        frame["ingredient_count_zscore"] = (frame["ingredient_count"] - mean) / std
    
    return train, val, test, z_stats


def main() -> None:
    if not SRC_DIR.exists():
        raise FileNotFoundError(f"Missing {SRC_DIR}. Run prepare_mtl_dataset_v2.py first.")

    # Load existing z_stats from v2
    z_stats_v2_path = Path("data/z_stats_v2.json")
    if not z_stats_v2_path.exists():
        raise FileNotFoundError(f"Missing {z_stats_v2_path}. Run prepare_mtl_dataset_v2.py first.")
    
    with open(z_stats_v2_path) as f:
        existing_stats = json.load(f)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # Load and augment splits
    splits: dict[str, pd.DataFrame] = {}
    for split in ("train", "val", "test"):
        path = SRC_DIR / f"{split}.csv"
        if not path.exists():
            raise FileNotFoundError(path)
        df = pd.read_csv(path)
        splits[split] = add_ingredient_count(df)
        print(f"{split}: {len(splits[split]):,} rows, ingredient_count range: "
              f"{splits[split]['ingredient_count'].min()}-{splits[split]['ingredient_count'].max()}")

    # Z-score normalize
    train, val, test, z_stats = zscore_ingredient_count(
        splits["train"], splits["val"], splits["test"], existing_stats
    )

    # Verify v2 columns unchanged
    for split_name, frame in [("train", train), ("val", val), ("test", test)]:
        src = pd.read_csv(SRC_DIR / f"{split_name}.csv")
        for col in NUTRI_COLS_V2:
            if col in src.columns and not frame[col].equals(src[col]):
                raise RuntimeError(f"{col} changed in {split_name} — aborting to protect v2 data integrity")

    # Save augmented data
    for split_name, frame in [("train", train), ("val", val), ("test", test)]:
        frame.to_csv(OUT_DIR / f"{split_name}.csv", index=False)
        print(f"Wrote {OUT_DIR / f'{split_name}.csv'}")

    # Save z_stats
    with open(Z_STATS_V3, "w") as f:
        json.dump(z_stats, f, indent=2)
    print(f"Wrote {Z_STATS_V3}")

    # Save preprocessing stats
    stats = {
        "source_splits": str(SRC_DIR),
        "output_splits": str(OUT_DIR),
        "added_features": ["ingredient_count", "ingredient_count_zscore"],
        "ingredient_count_stats": {
            "train_mean": round(train["ingredient_count"].mean(), 2),
            "train_std": round(train["ingredient_count"].std(), 2),
            "train_median": int(train["ingredient_count"].median()),
            "train_min": int(train["ingredient_count"].min()),
            "train_max": int(train["ingredient_count"].max()),
        },
        "train_rows": len(train),
        "val_rows": len(val),
        "test_rows": len(test),
        "note": "Same products as data/mtl_v2; added ingredient_count feature.",
    }
    with open(OUT_DIR / "preprocessing_stats_v3.json", "w") as f:
        json.dump(stats, f, indent=2)
    
    print(f"\nIngredient count stats (train):")
    print(f"  Mean: {stats['ingredient_count_stats']['train_mean']:.2f}")
    print(f"  Std:  {stats['ingredient_count_stats']['train_std']:.2f}")
    print(f"  Range: {stats['ingredient_count_stats']['train_min']} - {stats['ingredient_count_stats']['train_max']}")
    print("\nDone — v3 dataset ready at data/mtl_v3/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create data/mtl_v3 from data/mtl_v2 + ingredient count")
    args = parser.parse_args()
    main()
