"""Tests 4, 5, 6, 7, 8, 14, 15, 16, 17, 18: Duplicates, conflicts, near-dups, splits, unseen, and secondary splits."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.data.audit_and_split import assign_primary_split, build_category_heldout_split
from src.data.conflict_detection import detect_label_conflicts
from src.data.duplicate_detection import run_duplicate_detection
from src.data.feature_pipeline import FeatureAllowList


def _synthetic_base_df() -> pd.DataFrame:
    rows = [
        # Pair 0 & 1: near-identical text (>=0.95) passing guards, same primary group
        (0, "c0", "b1", "Jus d'orange pur jus", "jus d orange pur jus", "jus d'orange 100% pressé", "jus d orange 100 pressé", "bouteille verre", "bouteille verre", "a", 1, "Juices", "Beverages,Juices"),
        (1, "c1", "b1", "Jus d'orange pur jus bio", "jus d orange pur jus bio", "jus d'orange 100% pressé", "jus d orange 100 pressé", "bouteille verre", "bouteille verre", "a-plus", 0, "Juices", "Beverages,Juices"),
        # Row 2: same name & packaging as row 0, completely different ingredients -> guard must reject!
        (2, "c2", "b2", "Jus d'orange pur jus", "jus d orange pur jus", "eau gazéifiée, sucre, acide citrique, arôme", "eau gazéifiée sucre acide citrique arôme", "bouteille verre", "bouteille verre", "d", 4, "Sodas", "Beverages,Sodas"),
        # Rows 3 & 4: identical name+ingredients+packaging with conflicting grade
        (3, "c3", "b3", "Chocolat noir 70%", "chocolat noir 70", "pâte de cacao, sucre, beurre de cacao", "pâte de cacao sucre beurre de cacao", "carton", "carton", "c", 3, "Chocolates", "Snacks,Chocolates"),
        (4, "c4", "b3", "Chocolat noir 70%", "chocolat noir 70", "pâte de cacao, sucre, beurre de cacao", "pâte de cacao sucre beurre de cacao", "carton", "carton", "d", 4, "Chocolates", "Snacks,Chocolates"),
        # Rows 5-9: distinct classes for split & category hierarchy tests
        (5, "c5", "b4", "Biscuits sablés", "biscuits sablés", "farine de blé, beurre, sucre, œufs", "farine de blé beurre sucre œufs", "sachet plastique", "sachet plastique", "e", 5, "Biscuits", "Snacks,Biscuits"),
        (6, "c6", "b5", "Filet de bœuf", "filet de bœuf", "viande bovine origine france", "viande bovine origine france", "barquette plastique", "barquette plastique", "f", 6, "Beef", "Meats,Beef"),
        (7, "c7", "b6", "Yaourt nature", "yaourt nature", "lait entier, ferments lactiques", "lait entier ferments lactiques", "pot plastique", "pot plastique", "b", 2, "Yogurts", "Dairy,Yogurts"),
        (8, "c8", "b7", "Lentilles vertes", "lentilles vertes", "lentilles vertes sèches", "lentilles vertes sèches", "boîte carton", "boîte carton", "a-plus", 0, "Lentils", "Groceries,Lentils"),
        (9, "c9", "b8", "Huile d'olive", "huile d olive", "huile d'olive vierge extra", "huile d olive vierge extra", "bouteille verre", "bouteille verre", "b", 2, "Olive oils", "Fats,Olive oils"),
    ]
    cols = [
        "row_id", "code", "brand_tokens",
        "product_name_normalized", "product_name_key",
        "ingredients_normalized", "ingredients_key",
        "packaging_normalized", "packaging_key",
        "environmental_score_grade", "grade_ordinal",
        "main_category_en", "categories_en",
    ]
    return pd.DataFrame(rows, columns=cols)


def test_04_05_06_07_duplicates_conflicts_near_dup_and_reproducibility(tmp_path: Path, config: dict) -> None:
    df = _synthetic_base_df()
    dup_cfg = {
        "radius_cutoff": 0.50,  # wider radius for tiny 10-row IDF test
        "ingredients_char_guard": 0.80,
        "packaging_char_guard": 0.50,
        "oversized_component_threshold": 50,
        "chunk_size": 100,
        "working_memory_mb": 256,
        "review_sample_high_n": 10,
        "review_sample_mid_n": 10,
    }
    out_df, _ = run_duplicate_detection(df, dup_cfg, tmp_path / "dup")
    pairs = pd.read_parquet(tmp_path / "dup" / "near_duplicate_pairs.parquet")

    # Near-identical pair (0, 1) must be found >= 0.95 and pass guards
    p01 = pairs[(pairs["i"] == 0) & (pairs["j"] == 1)]
    assert len(p01) == 1
    assert p01["combined_char_sim"].iloc[0] >= 0.95
    assert bool(p01["passed_field_guards"].iloc[0]) is True

    # Pair (0, 2) shares product name & packaging but differs completely in ingredients -> guard rejects if present
    p02 = pairs[(pairs["i"] == 0) & (pairs["j"] == 2)]
    if len(p02) == 1:
        assert bool(p02["passed_field_guards"].iloc[0]) is False
    assert out_df.loc[out_df["row_id"] == 0, "primary_group_id"].iloc[0] != out_df.loc[out_df["row_id"] == 2, "primary_group_id"].iloc[0]

    # Conflict detection on synthetic identical name+ingredients+packaging with different grade (rows 3 & 4)
    conf_sum = detect_label_conflicts(out_df, tmp_path / "conf")
    assert conf_sum["identical_name_ingredients_packaging_conflicting_grade"]["groups"] >= 1
    conf_csv = pd.read_csv(tmp_path / "conf" / "label_conflicts.csv")
    assert "identical_name_ingredients_packaging_conflicting_grade" in set(conf_csv["conflict_type"])

    # Primary group separation & reproducibility with seed 42
    split_df1, _ = assign_primary_split(out_df, config)
    split_df2, _ = assign_primary_split(out_df, config)
    assert split_df1["split"].tolist() == split_df2["split"].tolist()
    assert split_df1.groupby("primary_group_id")["split"].nunique().max() == 1


def test_18_synthetic_category_hierarchy_exposure(tmp_path: Path, config: dict) -> None:
    df = _synthetic_base_df()
    # Make Dairy appear as a parent token inside a non-Dairy product's categories_en
    df.loc[df["row_id"] == 5, "categories_en"] = "Snacks,Dairy,Biscuits"
    df["near_dup_group_id_095"] = [f"ND_{i}" for i in range(len(df))]
    # Force Dairy as a main_category_en on row 7 so it can be held out or exposed
    df.loc[df["row_id"] == 7, "main_category_en"] = "Dairy"
    asgn, manifest = build_category_heldout_split(df, config, tmp_path, tmp_path)
    assert len(asgn) == len(df)
    assert manifest["main_category_overlap_count"] == 0
    # Verify hierarchy exposure tracking structure exists and flags if Dairy was held out while in train categories_en
    exp_csv = tmp_path / "category_hierarchy_exposure.csv"
    assert exp_csv.exists()


def test_04_07_08_14_15_16_17_generated_splits_and_leakage(proj_dir: Path, config: dict) -> None:
    splits_dir = proj_dir / "data" / "splits"
    audit_dir = proj_dir / "results" / "audit"
    if not (splits_dir / "train.parquet").exists():
        pytest.skip("Generated splits not present yet.")

    tr = pd.read_parquet(splits_dir / "train.parquet")
    va = pd.read_parquet(splits_dir / "validation.parquet")
    te = pd.read_parquet(splits_dir / "test.parquet")

    # Test 8: Zero cross-split barcode overlap
    assert not (set(tr["code"]) & set(va["code"]))
    assert not (set(tr["code"]) & set(te["code"]))
    assert not (set(va["code"]) & set(te["code"]))

    # Test 4: Duplicate-group & primary-group separation
    assert not (set(tr["primary_group_id"]) & set(va["primary_group_id"]))
    assert not (set(tr["primary_group_id"]) & set(te["primary_group_id"]))
    assert not (set(va["primary_group_id"]) & set(te["primary_group_id"]))
    assert not (set(tr["near_dup_group_id_095"]) & set(te["near_dup_group_id_095"]))

    # Test 14: Ingredient-unseen validation
    ing_u = pd.read_parquet(splits_dir / "test_ingredient_unseen.parquet")
    tr_ing = {k for k in tr["ingredients_key"].tolist() if k}
    assert not (tr_ing & set(ing_u["ingredients_key"].tolist()))
    assert int((ing_u["ingredients_key"].fillna("") == "").sum()) == 0

    # Test 15: Name-unseen validation
    name_u = pd.read_parquet(splits_dir / "test_name_unseen.parquet")
    tr_name = {k for k in tr["product_name_key"].tolist() if k}
    assert not (tr_name & set(name_u["product_name_key"].tolist()))
    assert int((name_u["product_name_key"].fillna("") == "").sum()) == 0

    # Test 16: Brand held-out overlap == 0
    brand_m = json.loads((splits_dir / "brand_heldout_manifest.json").read_text())
    assert brand_m["brand_overlap_count"] == 0
    assert brand_m["near_dup_095_overlap_count"] == 0

    # Test 17: Category held-out main_category_en overlap == 0 and category features absent
    cat_m = json.loads((splits_dir / "category_heldout_manifest.json").read_text())
    assert cat_m["main_category_overlap_count"] == 0
    allow = FeatureAllowList(config)
    cat_cols = allow.resolve_columns("regime_B_metadata_assisted", evaluation="category_heldout")
    assert "main_category_en" not in cat_cols
    assert "categories_en" not in cat_cols
    assert (audit_dir / "category_hierarchy_exposure.csv").exists()
