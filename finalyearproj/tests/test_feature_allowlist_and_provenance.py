"""Tests 9, 10, 11, 12, 19: Feature allow-list, rejected columns/IDs, provenance isolation, and record matching."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.data.feature_pipeline import (
    FeatureAllowList,
    FeatureLeakageError,
    build_feature_frame,
    load_master_for_features,
)


def _sample_master_df(config: dict) -> pd.DataFrame:
    allow = FeatureAllowList(config)
    data = {col: ["sample"] for col in allow.all_allowed_columns}
    for c in allow.allowed_groups["nutrition"]:
        data[c] = [False] if c.endswith("_missing") else [1.0]
    data["environmental_score_grade"] = ["a"]
    data["grade_ordinal"] = [1]
    data["code"] = ["3017620422003"]
    data["brands"] = ["TestBrand"]
    data["primary_group_id"] = ["PRI_00001"]
    return pd.DataFrame(data)


def test_09_allow_list_enforcement(config: dict) -> None:
    allow = FeatureAllowList(config)
    df = _sample_master_df(config)
    for regime in allow.regimes:
        feat = build_feature_frame(df, regime, config=config)
        assert list(feat.columns) == allow.resolve_columns(regime)
        assert "environmental_score_grade" not in feat.columns
        assert "grade_ordinal" not in feat.columns

    # Category override check
    cols_cat_ho = allow.resolve_columns("regime_B_metadata_assisted", evaluation="category_heldout")
    assert "main_category_en" not in cols_cat_ho
    assert "categories_en" not in cols_cat_ho


@pytest.mark.parametrize(
    "bad_col",
    [
        "environmental_score_grade",
        "grade_ordinal",
        "environmental_score_score",
        "nutriscore_grade",
        "labels_en",
        "origins_en",
        "manufacturing_places",
        "nova_group",
        "unknown_made_up_column",
    ],
)
def test_10_excluded_and_unknown_column_rejection(config: dict, bad_col: str) -> None:
    df = _sample_master_df(config)
    df[bad_col] = ["leak"]
    with pytest.raises(FeatureLeakageError):
        build_feature_frame(df, "regime_0_ingredients_only", extra_columns=[bad_col], config=config)


@pytest.mark.parametrize(
    "id_col",
    [
        "code",
        "brands",
        "row_id",
        "raw_row_idx",
        "primary_group_id",
        "exact_dup_group_id",
        "near_dup_group_id_095",
        "ingredient_group_id",
        "split",
    ],
)
def test_11_identifier_and_grouping_rejection(config: dict, id_col: str) -> None:
    df = _sample_master_df(config)
    df[id_col] = ["ID_1"]
    with pytest.raises(FeatureLeakageError):
        build_feature_frame(df, "regime_0_ingredients_only", extra_columns=[id_col], config=config)


def test_12_provenance_isolation(proj_dir: Path, config: dict) -> None:
    prov_pq = proj_dir / "data" / "raw_extracted" / "master_7grade_provenance.parquet"
    master_pq = proj_dir / "data" / "raw_extracted" / "master_7grade.parquet"

    # Refuses provenance filename even before reading or if columns contain provenance fields
    with pytest.raises(FeatureLeakageError):
        load_master_for_features(prov_pq, config=config)

    # DataFrame containing a provenance-only column must also be rejected
    df = _sample_master_df(config)
    df["labels_en"] = ["Eco-Score A"]
    with pytest.raises(FeatureLeakageError):
        build_feature_frame(df, "regime_0_ingredients_only", config=config)

    if not master_pq.exists():
        pytest.skip("Generated master parquet not present yet.")
    loaded = load_master_for_features(master_pq, config=config)
    assert not (set(loaded.columns) & set(config["provenance_only_columns"]))


def test_19_record_matching_reconciliation(proj_dir: Path) -> None:
    master_pq = proj_dir / "data" / "raw_extracted" / "master_7grade.parquet"
    dec_csv = proj_dir / "results" / "audit" / "matching_decision_log.csv"
    amb_csv = proj_dir / "results" / "audit" / "ambiguous_first_occurrence_audit.csv"
    if not (master_pq.exists() and dec_csv.exists() and amb_csv.exists()):
        pytest.skip("Generated master parquet or matching logs not present yet.")

    master = pd.read_parquet(master_pq, columns=["row_id", "code", "matching_provenance_status", "had_multi_candidate_tie_on_old_fields"])
    dec = pd.read_csv(dec_csv, dtype={"selected_code": str})
    amb = pd.read_csv(amb_csv, dtype={"rank0_code": str}).set_index("old_global_idx")

    expected_codes = []
    for r in dec.to_dict(orient="records"):
        if r["status"] == "unresolved_ambiguous":
            expected_codes.append(str(amb.loc[int(r["old_global_idx"]), "rank0_code"]))
        else:
            expected_codes.append(str(r["selected_code"]))

    master_sorted = master.sort_values("row_id").reset_index(drop=True)
    assert master_sorted["code"].astype(str).tolist() == expected_codes
    assert master_sorted["matching_provenance_status"].value_counts().to_dict() == {
        "single_match": 44_732,
        "resolved_by_nutrition_tiebreaker": 432,
        "resolved_identical_candidates_first_occurrence": 50,
        "resolved_first_occurrence_option_a_approved": 288,
    }
    assert int(master_sorted["had_multi_candidate_tie_on_old_fields"].sum()) == 69
