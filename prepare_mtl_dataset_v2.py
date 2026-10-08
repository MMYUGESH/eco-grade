"""
Build data/mtl_v2 from existing data/mtl splits (unchanged row set) plus 3 extra
nutrition columns joined from Open Food Facts.

Does NOT modify data/mtl/*.csv or data/z_stats.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from prepare_mtl_dataset import NUTRI_COLS as BASE_NUTRI_COLS, RANDOM_SEED

EXTRA_NUTRI_COLS = [
    "sugars_100g",
    "fiber_100g",
    "fruits-vegetables-legumes_100g",
]
NUTRI_COLS_V2 = [*BASE_NUTRI_COLS, *EXTRA_NUTRI_COLS]

SRC_DIR = Path("data/mtl")
OUT_DIR = Path("data/mtl_v2")
Z_STATS_V2 = Path("data/z_stats_v2.json")
OFF_PATH = Path("en.openfoodfacts.org.products.csv")

JOIN_COLS = ["ingredients_text", "packaging_en", "environmental_score_grade"]


def _join_key(df: pd.DataFrame) -> pd.Series:
    return (
        df["ingredients_text"].astype(str)
        + "|||"
        + df["packaging_en"].astype(str)
        + "|||"
        + df["environmental_score_grade"].astype(str).str.lower()
    )


def build_off_lookup(off_path: Path) -> dict[str, dict[str, float]]:
    """Scan OFF dump once; map join key -> raw extra nutrition values."""
    grade_aliases = ["ecoscore_grade", "environmental_score_grade", "ecoscore_score_grade"]
    usecols = ["ingredients_text", "packaging_en", *grade_aliases, *EXTRA_NUTRI_COLS]

    print(f"Scanning {off_path} for extra nutrition columns...")
    lookup: dict[str, dict[str, float]] = {}

    reader = pd.read_csv(
        off_path,
        sep="\t",
        usecols=lambda c: c in usecols,
        chunksize=50_000,
        low_memory=False,
        dtype=str,
        on_bad_lines="skip",
    )
    for i, chunk in enumerate(reader, start=1):
        grade_col = next((c for c in grade_aliases if c in chunk.columns), None)
        if grade_col is None:
            raise KeyError(f"No eco grade column found in chunk. Columns: {list(chunk.columns)[:20]}")
        if grade_col != "environmental_score_grade":
            chunk = chunk.rename(columns={grade_col: "environmental_score_grade"})

        chunk["environmental_score_grade"] = (
            chunk["environmental_score_grade"].astype(str).str.strip().str.lower()
        )
        chunk["packaging_en"] = chunk["packaging_en"].fillna("").astype(str).str.strip()
        chunk["ingredients_text"] = chunk["ingredients_text"].fillna("").astype(str).str.strip()
        chunk = chunk.dropna(subset=["ingredients_text", "environmental_score_grade"])
        chunk = chunk[chunk["environmental_score_grade"].isin({"a", "b", "c", "d", "e"})]

        for col in EXTRA_NUTRI_COLS:
            if col in chunk.columns:
                chunk[col] = pd.to_numeric(chunk[col], errors="coerce")
            else:
                chunk[col] = float("nan")

        keys = (
            chunk["ingredients_text"]
            + "|||"
            + chunk["packaging_en"]
            + "|||"
            + chunk["environmental_score_grade"]
        )
        for idx, key in enumerate(keys):
            if key in lookup:
                continue
            row = chunk.iloc[idx]
            lookup[key] = {
                col: float(row[col]) if pd.notna(row[col]) else float("nan")
                for col in EXTRA_NUTRI_COLS
            }
        if i % 20 == 0:
            print(f"  chunk {i}: lookup size {len(lookup):,}")

    print(f"Lookup built: {len(lookup):,} unique products")
    return lookup


def augment_split(df: pd.DataFrame, lookup: dict[str, dict[str, float]]) -> pd.DataFrame:
    out = df.copy()
    keys = _join_key(out)
    for col in EXTRA_NUTRI_COLS:
        out[col] = keys.map(lambda k, c=col: lookup.get(k, {}).get(c, float("nan")))

    # Match v1 behaviour: missing -> 0 before z-scoring
    for col in EXTRA_NUTRI_COLS:
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0.0)
    return out


def apply_zscore_new_cols(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Keep existing 4 nutrition cols as-is (already z-scored in mtl). Z-score only new cols."""
    z_stats: dict[str, dict[str, float]] = {}

    if Z_STATS_V2.exists():
        with open(Z_STATS_V2) as f:
            z_stats = json.load(f)
    else:
        with open("data/z_stats.json") as f:
            z_stats = json.load(f)

    for col in EXTRA_NUTRI_COLS:
        mean = float(train[col].mean())
        std = float(train[col].std() or 1.0)
        z_stats[col] = {"mean": mean, "std": std}
        for frame in (train, val, test):
            frame[col] = (frame[col] - mean) / std

    return train, val, test, z_stats


def main(from_scratch: bool = False) -> None:
    if from_scratch:
        raise SystemExit(
            "Full rebuild from OFF is not implemented in v2 helper.\n"
            "Use prepare_mtl_dataset.py for a full rebuild, then run this script\n"
            "in augment mode (default) to create mtl_v2 from existing mtl splits."
        )

    if not SRC_DIR.exists():
        raise FileNotFoundError(f"Missing {SRC_DIR}. Run prepare_mtl_dataset.py first.")

    if not OFF_PATH.exists():
        raise FileNotFoundError(f"Missing {OFF_PATH} for nutrition column join.")

    lookup = build_off_lookup(OFF_PATH)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    splits: dict[str, pd.DataFrame] = {}
    for split in ("train", "val", "test"):
        path = SRC_DIR / f"{split}.csv"
        if not path.exists():
            raise FileNotFoundError(path)
        splits[split] = augment_split(pd.read_csv(path), lookup)
        print(f"{split}: {len(splits[split]):,} rows")

    train, val, test, z_stats = apply_zscore_new_cols(splits["train"], splits["val"], splits["test"])

    # Verify base nutrition columns unchanged vs source
    for split_name, frame in [("train", train), ("val", val), ("test", test)]:
        src = pd.read_csv(SRC_DIR / f"{split_name}.csv")
        for col in BASE_NUTRI_COLS:
            if not frame[col].equals(src[col]):
                raise RuntimeError(f"{col} changed in {split_name} — aborting to protect v1 data integrity")

    for split_name, frame in [("train", train), ("val", val), ("test", test)]:
        frame.to_csv(OUT_DIR / f"{split_name}.csv", index=False)
        print(f"Wrote {OUT_DIR / f'{split_name}.csv'}")

    with open(Z_STATS_V2, "w") as f:
        json.dump(z_stats, f, indent=2)
    print(f"Wrote {Z_STATS_V2}")

    stats = {
        "source_splits": str(SRC_DIR),
        "output_splits": str(OUT_DIR),
        "random_seed_preserved_from_v1": RANDOM_SEED,
        "nutrition_cols_v2": NUTRI_COLS_V2,
        "extra_cols_added": EXTRA_NUTRI_COLS,
        "train_rows": len(train),
        "val_rows": len(val),
        "test_rows": len(test),
        "note": "Same products as data/mtl; only 3 extra z-scored nutrition features added.",
    }
    with open(OUT_DIR / "preprocessing_stats_v2.json", "w") as f:
        json.dump(stats, f, indent=2)
    print("Done — v2 dataset ready at data/mtl_v2/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create data/mtl_v2 from data/mtl + extra nutrition cols")
    parser.add_argument(
        "--from-scratch",
        action="store_true",
        help="Not supported — keeps v1 pipeline untouched; use default augment mode.",
    )
    args = parser.parse_args()
    main(from_scratch=args.from_scratch)
