"""Tests 1, 2, 3, 13, 20: 7-class mapping, Unicode preservation, nutrition bounds, fit isolation, and Z-score tiebreak logic."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.nutrition_validation import NUTRITION_COLS, NutritionPreprocessor, validate_nutrition_dataframe
from src.data.text_normalization import grouping_key, model_text, normalize_text
import reconstruct_records


def test_01_seven_class_mapping_and_ordinals(config: dict) -> None:
    classes = config["target"]["classes"]
    ordinal = config["target"]["ordinal"]
    assert classes == ["a-plus", "a", "b", "c", "d", "e", "f"]
    assert ordinal == {"a-plus": 0, "a": 1, "b": 2, "c": 3, "d": 4, "e": 5, "f": 6}
    assert sum(config["target"]["expected_counts"].values()) == config["target"]["expected_total"] == 45_502


def test_02_unicode_preservation_and_mixed_text() -> None:
    tokens = ["blé", "œufs", "crème", "arôme", "bœuf", "beurre"]
    for tok in tokens:
        assert normalize_text(tok) == tok
        assert model_text(tok) == tok
    mixed = "Farine de _blé_ 40%, _œufs_ frais, crème fraîche, arôme naturel, bœuf, beurre.\n\tSucre"
    norm = normalize_text(mixed)
    mod = model_text(mixed)
    for tok in tokens:
        assert tok in norm
        assert tok in mod
    assert "_" in norm and "_" not in mod
    # NFD decomposed input must be normalized to NFC without losing accents
    nfd_ble = "ble\u0301"
    assert normalize_text(nfd_ble) == "blé"


def test_03_nutrition_bounds_and_no_zero_fill(config: dict) -> None:
    df = pd.DataFrame([
        {
            "row_id": 0,
            "code": "111",
            "energy-kcal_100g": "25600",
            "proteins_100g": "10.0",
            "fat_100g": "5.0",
            "saturated-fat_100g": "1.0",
            "carbohydrates_100g": "20.0",
            "sugars_100g": "25.0",  # > carbs + 0.5 -> suspicious, NOT nullified
            "fiber_100g": "-2.0",     # negative -> invalid, nullified
            "salt_100g": np.nan,      # missing -> stays NaN, NOT 0.0
            "fruits-vegetables-legumes_100g": "15.0",
        }
    ])
    out, corr, _ = validate_nutrition_dataframe(df, config["nutrition_bounds"])
    assert bool(out["energy-kcal_100g_invalid_flag"].iloc[0]) is True
    assert np.isnan(out["energy-kcal_100g_validated"].iloc[0])
    assert bool(out["fiber_100g_invalid_flag"].iloc[0]) is True
    assert np.isnan(out["fiber_100g_validated"].iloc[0])
    # Missing salt must stay NaN (no zero-fill)
    assert np.isnan(out["salt_100g_validated"].iloc[0])
    assert bool(out["salt_100g_missing"].iloc[0]) is True
    # Suspicious sugars > carbs flagged but retained
    assert bool(out["sugars_100g_suspicious_flag"].iloc[0]) is True
    assert bool(out["sugars_100g_invalid_flag"].iloc[0]) is False
    assert out["sugars_100g_validated"].iloc[0] == 25.0
    assert set(corr["column"]) == {"energy-kcal_100g", "fiber_100g"}


def test_13_nutrition_preprocessor_fit_isolation_and_hash(proj_dir: Path) -> None:
    synth = pd.DataFrame({
        **{f"{c}_validated": [1.0, 2.0, np.nan, 4.0] for c in NUTRITION_COLS},
        **{f"{c}_missing": [False, False, True, False] for c in NUTRITION_COLS},
    })
    prep = NutritionPreprocessor()
    with pytest.raises(ValueError):
        prep.fit(synth, split_label="validation")
    with pytest.raises(ValueError):
        prep.fit(synth, split_label="test")

    bad_df = synth.copy()
    bad_df["environmental_score_grade"] = ["a", "b", "c", "d"]
    with pytest.raises(ValueError):
        prep.fit(bad_df, split_label="train")

    prep.fit(synth, split_label="train", row_ids=[10, 20, 30, 40])
    assert prep.fit_meta["fit_split"] == "train"
    assert prep.fit_meta["target_used"] is False

    meta_path = proj_dir / "data" / "artifacts" / "nutrition_preprocessor_meta.json"
    train_pq = proj_dir / "data" / "splits" / "train.parquet"
    if not (meta_path.exists() and train_pq.exists()):
        pytest.skip("Generated artifacts not present yet.")
    meta = json.loads(meta_path.read_text())
    tr_df = pd.read_parquet(train_pq, columns=["row_id"])
    expected_hash = hashlib.sha256(",".join(map(str, sorted(tr_df["row_id"].astype(int).tolist()))).encode("utf-8")).hexdigest()
    assert meta["fit_split"] == "train"
    assert meta["target_used"] is False
    assert meta["train_row_ids_sha256"] == expected_hash


def test_20_zscore_tolerance_and_zero_as_non_evidence() -> None:
    z_stats = {
        "energy-kcal_100g": {"mean": 200.0, "std": 100.0},
        "proteins_100g": {"mean": 10.0, "std": 5.0},
        "fat_100g": {"mean": 10.0, "std": 5.0},
        "carbohydrates_100g": {"mean": 20.0, "std": 10.0},
    }
    # Old Z-score exactly 0.0 must be treated as non-evidence even if cand differs on that col
    old_row = {
        "energy-kcal_100g": 0.0,
        "proteins_100g": 1.0,
        "fat_100g": 0.0,
        "carbohydrates_100g": -2.0,  # corresponds to missing (0.0 - 20.0) / 10.0
    }
    cand_ok = {
        "energy-kcal_100g": 500.0,  # would be z=+3.0, ignored because old_z == 0.0
        "proteins_100g": 15.0 + 1e-8,  # within Z_TOL=1e-6 of z=1.0
        "fat_100g": 25.0,  # ignored because old_z == 0.0
        "carbohydrates_100g": np.nan,  # filled with 0.0 -> z=-2.0
    }
    ok, max_diff, bad = reconstruct_records._nutrition_match_details(old_row, cand_ok, z_stats)
    assert ok is True
    assert bad == []
    assert max_diff < reconstruct_records.Z_TOL

    cand_bad = dict(cand_ok, proteins_100g=16.0)  # z=1.2 vs 1.0 -> diff 0.2 > 1e-6
    ok2, _, bad2 = reconstruct_records._nutrition_match_details(old_row, cand_bad, z_stats)
    assert ok2 is False
    assert bad2 == ["proteins_100g"]
