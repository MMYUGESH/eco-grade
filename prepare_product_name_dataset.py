"""
Build a parallel MTL copy where Stage 1 text is product name + packaging.

Does NOT modify data/mtl/{train,val,test}.csv.
Writes data/product_name_mtl/{train,val,test}.csv
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from prepare_mtl_dataset import build_stage1_text_product, clean_text

SRC_DIR = Path("data/mtl")
OUT_DIR = Path("data/product_name_mtl")
PRODUCT_PATH = Path("eco_score_product_dataset.csv")


def _name_lookup() -> tuple[pd.Series, pd.Series]:
    prod = pd.read_csv(PRODUCT_PATH, usecols=["product_name", "ingredients_text"])
    prod["name"] = prod["product_name"].fillna("").astype(str).str.strip()
    prod = prod[prod["name"].str.len() >= 2]
    prod["ing_k"] = prod["ingredients_text"].fillna("").str.lower().str.strip()
    prod["clean"] = prod["ingredients_text"].fillna("").map(clean_text)
    prod = prod.sort_values("name", key=lambda s: s.str.len(), ascending=False)

    by_ing = prod.drop_duplicates("ing_k").set_index("ing_k")["name"]
    clean_counts = prod["clean"].value_counts()
    unique_clean = set(clean_counts[clean_counts == 1].index)
    by_clean = (
        prod[prod["clean"].isin(unique_clean)]
        .drop_duplicates("clean")
        .set_index("clean")["name"]
    )
    return by_ing, by_clean


def attach_product_names(df: pd.DataFrame, by_ing: pd.Series, by_clean: pd.Series) -> pd.DataFrame:
    out = df.copy()
    keys = out["ingredients_text"].fillna("").str.lower().str.strip()
    names = keys.map(by_ing)
    missing = names.fillna("").str.len() < 2
    names = names.where(~missing, out["clean_ingredients"].map(by_clean))
    out["product_name"] = names.fillna("").astype(str)
    out["clean_product_name"] = out["product_name"].map(clean_text)
    out["stage1_text"] = [
        build_stage1_text_product(n, p)
        for n, p in zip(out["clean_product_name"], out["clean_packaging"].fillna(""))
    ]
    if "soft_probs" in out.columns:
        out = out.drop(columns=["soft_probs"])
    keep = out["clean_product_name"].str.len() >= 2
    return out.loc[keep].reset_index(drop=True)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    by_ing, by_clean = _name_lookup()
    stats = {}
    for split in ("train", "val", "test"):
        src = pd.read_csv(SRC_DIR / f"{split}.csv")
        out = attach_product_names(src, by_ing, by_clean)
        out.to_csv(OUT_DIR / f"{split}.csv", index=False)
        stats[split] = {
            "source_rows": int(len(src)),
            "with_product_name": int(len(out)),
            "coverage": round(len(out) / max(len(src), 1), 4),
        }
        print(
            f"{split}: {len(out):,} / {len(src):,} rows with product names "
            f"({stats[split]['coverage']*100:.1f}%)"
        )
    (OUT_DIR / "join_stats.json").write_text(json.dumps(stats, indent=2))
    print(f"Wrote {OUT_DIR} (original data/mtl files unchanged)")


if __name__ == "__main__":
    main()
