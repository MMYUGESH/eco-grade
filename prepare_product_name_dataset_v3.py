"""
Build product-name Stage 1 text on top of v3 MTL splits.

Reads:  data/mtl_v3/{train,val,test}.csv
Writes: data/product_name_mtl_v3/{train,val,test}.csv
        data/product_name_mtl_v3/join_stats.json

Does NOT modify data/mtl_v3 files.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from prepare_mtl_dataset import build_stage1_text_product, clean_text
from prepare_product_name_dataset import _name_lookup

SRC_DIR = Path("data/mtl_v3")
OUT_DIR = Path("data/product_name_mtl_v3")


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
            f"({stats[split]['coverage'] * 100:.1f}%)"
        )
    (OUT_DIR / "join_stats.json").write_text(json.dumps(stats, indent=2))
    print(f"Wrote {OUT_DIR} (v3 splits unchanged)")


if __name__ == "__main__":
    main()
