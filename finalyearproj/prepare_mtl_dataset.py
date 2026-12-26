import json
import re
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
ROOT_DIR = BASE_DIR.parent
RAW_CSV = ROOT_DIR / "en.openfoodfacts.org.products.csv"

NON_ENGLISH_TAG_PREFIXES = (
    "fr:", "de:", "es:", "it:", "pt:", "ru:", "nl:", "pl:", "sv:", "fi:", "da:", "no:"
)
VALID_ECO_GRADES = {"a-plus", "a", "b", "c", "d", "e", "f"}
VALID_NUTRI_GRADES = {"a", "b", "c", "d", "e"}
NUTRI_COLS = ["energy-kcal_100g", "proteins_100g", "fat_100g", "carbohydrates_100g"]
TEST_SIZE = 5_000
VAL_SIZE = 5_000
RANDOM_SEED = 42


def is_english_tags(tags: str) -> bool:
    if not isinstance(tags, str) or not tags.strip() or tags == "nan":
        return False
    return not any(t.strip().startswith(NON_ENGLISH_TAG_PREFIXES) for t in tags.split(","))


def is_english_text(text: str) -> bool:
    if not isinstance(text, str):
        return False
    ascii_chars = len(re.findall(r"[a-zA-Z]", text))
    total_alpha = len(re.findall(r"[a-zA-ZÀ-ÿ]", text))
    if total_alpha == 0:
        return False
    return (ascii_chars / total_alpha) > 0.85


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"\d+(?:\.\d+)?\s*%", "", text)
    text = re.sub(r"\[.*?\]", "", text)
    text = re.sub(r"\(.*?\)", "", text)
    text = re.sub(r"[^a-z\s,]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def build_stage1_text(clean_ingredients: str, clean_packaging: str) -> str:
    return f"ingredients: {clean_ingredients} | packaging: {clean_packaging}"


def build_stage1_text_product(clean_product_name: str, clean_packaging: str) -> str:
    return f"product: {clean_product_name} | packaging: {clean_packaging}"


def main() -> None:
    cols = [
        "countries",
        "main_category_en",
        "categories_en",
        "ingredients_text",
        "ingredients_tags",
        "environmental_score_grade",
        "nutriscore_grade",
        "packaging_en",
        "labels_en",
        *NUTRI_COLS,
    ]

    print(f"Scanning {RAW_CSV} with 7 eco grades (a-plus..f) + strict English + packaging required...")
    valid_chunks = []
    stats = {
        "rows_after_france_filter": 0,
        "rows_after_metadata_filter": 0,
        "rows_after_grade_filter": 0,
        "rows_after_english_tags": 0,
        "rows_after_english_text": 0,
        "rows_after_clean_text": 0,
        "rows_after_packaging_required": 0,
        "rows_after_dedup": 0,
    }

    for i, chunk in enumerate(
        pd.read_csv(
            RAW_CSV,
            sep="\t",
            low_memory=False,
            usecols=lambda c: c in cols,
            chunksize=50_000,
        )
    ):
        chunk["countries"] = chunk["countries"].astype(str).str.lower()
        chunk = chunk[chunk["countries"].str.contains("france", na=False)]
        stats["rows_after_france_filter"] += len(chunk)

        chunk = chunk.dropna(
            subset=[
                "ingredients_text",
                "ingredients_tags",
                "environmental_score_grade",
                "main_category_en",
                "categories_en",
                "nutriscore_grade",
                "packaging_en",
            ]
        )
        stats["rows_after_metadata_filter"] += len(chunk)

        chunk["environmental_score_grade"] = (
            chunk["environmental_score_grade"].astype(str).str.lower().str.strip()
        )
        chunk["nutriscore_grade"] = (
            chunk["nutriscore_grade"].astype(str).str.lower().str.strip()
        )
        chunk = chunk[chunk["environmental_score_grade"].isin(VALID_ECO_GRADES)]
        chunk = chunk[chunk["nutriscore_grade"].isin(VALID_NUTRI_GRADES)]
        stats["rows_after_grade_filter"] += len(chunk)

        chunk = chunk[chunk["ingredients_tags"].apply(is_english_tags)]
        stats["rows_after_english_tags"] += len(chunk)

        chunk = chunk[chunk["ingredients_text"].apply(is_english_text)]
        stats["rows_after_english_text"] += len(chunk)

        chunk["clean_ingredients"] = chunk["ingredients_text"].apply(clean_text)
        chunk = chunk[chunk["clean_ingredients"].str.len() > 10]
        stats["rows_after_clean_text"] += len(chunk)

        chunk["packaging_en"] = chunk["packaging_en"].astype(str).str.strip()
        chunk["clean_packaging"] = chunk["packaging_en"].apply(clean_text)
        chunk = chunk[chunk["clean_packaging"].str.len() > 2]
        stats["rows_after_packaging_required"] += len(chunk)

        chunk["labels_en"] = chunk["labels_en"].fillna("").astype(str).str.strip()
        chunk["stage1_text"] = chunk.apply(
            lambda r: build_stage1_text(r["clean_ingredients"], r["clean_packaging"]),
            axis=1,
        )

        if len(chunk) > 0:
            valid_chunks.append(chunk)
            print(f"Chunk {i + 1}: kept {len(chunk):,} rows")

    df = pd.concat(valid_chunks, ignore_index=True)
    before_dedup = len(df)
    df = df.drop_duplicates(
        subset=["ingredients_text", "packaging_en", "environmental_score_grade"],
        keep="first",
    ).reset_index(drop=True)
    stats["rows_after_dedup"] = len(df)
    stats["duplicates_removed"] = before_dedup - len(df)

    print(f"\nCollected {len(df):,} products with ingredients + packaging.")
    grade_counts = df["environmental_score_grade"].value_counts().to_dict()
    print("Eco-score grade counts:", grade_counts)

    for col in NUTRI_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    print("Applying Z-score normalization...")
    z_stats = {}
    for col in NUTRI_COLS:
        mean = df[col].mean()
        std = df[col].std() or 1.0
        df[col] = (df[col] - mean) / std
        z_stats[col] = {"mean": float(mean), "std": float(std)}

    data_dir = BASE_DIR / "data"
    out_dir = data_dir / "mtl"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(data_dir / "z_stats.json", "w") as f:
        json.dump(z_stats, f, indent=2)

    df = df.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)
    test_df = df.iloc[:TEST_SIZE]
    val_df = df.iloc[TEST_SIZE : TEST_SIZE + VAL_SIZE]
    train_df = df.iloc[TEST_SIZE + VAL_SIZE :]

    print(f"Final splits -> Train: {len(train_df):,} | Val: {len(val_df):,} | Test: {len(test_df):,}")

    keep_cols = [
        "countries",
        "main_category_en",
        "categories_en",
        "ingredients_text",
        "clean_ingredients",
        "packaging_en",
        "clean_packaging",
        "labels_en",
        "stage1_text",
        "environmental_score_grade",
        "nutriscore_grade",
        *NUTRI_COLS,
    ]
    train_df[keep_cols].to_csv(out_dir / "train.csv", index=False)
    val_df[keep_cols].to_csv(out_dir / "val.csv", index=False)
    test_df[keep_cols].to_csv(out_dir / "test.csv", index=False)

    stats.update(
        {
            "total_rows": len(df),
            "train_rows": len(train_df),
            "val_rows": len(val_df),
            "test_rows": len(test_df),
            "eco_grade_counts": {str(k): int(v) for k, v in grade_counts.items()},
            "unique_categories": int(df["main_category_en"].nunique()),
            "rows_with_labels_en": int((df["labels_en"].str.len() > 2).sum()),
            "cluster_assignment": "run build_ingredient_clusters.py after prepare",
            "filters": {
                "country": "france",
                "english_tags": "no fr/de/es/it/pt/ru/nl/pl/sv/fi/da/no prefixes",
                "english_text": ">85% ASCII alphabetic chars",
                "nutriscore": "A-E only",
                "eco_score": "7 grades (a-plus, a, b, c, d, e, f)",
                "packaging": "required (rows without packaging dropped)",
                "labels_en": "stored for Stage 2 train-only auxiliary task",
                "stage1_input": "ingredients + packaging",
                "stage2_inference_input": "ingredients + packaging",
            },
        }
    )
    with open(out_dir / "preprocessing_stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    print(f"Data splits saved to {out_dir}")


if __name__ == "__main__":
    main()
