"""Verification tests for Phase 2A — E4-A (Complete Multi-Feature E3 M4 Without Stage 1)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.models.train_e4_a_complete_without_stage1 import (
    ALLOWED_INPUT_COLUMNS,
    EXPLICIT_DENY_LIST,
    OUT_DIR,
    normalize_category_val,
    normalize_packaging_text,
)


def test_packaging_normalization_handles_prefixes_and_unknown() -> None:
    txt, miss = normalize_packaging_text("fr:film-en-plastique")
    assert not miss
    assert txt == "film en plastique"

    txt2, miss2 = normalize_packaging_text("Box,fr:etui-en-carton,de:metall-deckel")
    assert not miss2
    assert "fr:" not in txt2 and "de:" not in txt2
    assert "box" in txt2 and "etui en carton" in txt2 and "metall deckel" in txt2

    txt_unk, miss_unk = normalize_packaging_text("Unknown")
    assert miss_unk and txt_unk == ""

    txt_emp, miss_emp = normalize_packaging_text("   ")
    assert miss_emp and txt_emp == ""


def test_category_normalization() -> None:
    c, m = normalize_category_val("  Biscuits  ")
    assert not m and c == "Biscuits"

    c2, m2 = normalize_category_val("")
    assert m2 and c2 == "missing"

    c3, m3 = normalize_category_val(None)
    assert m3 and c3 == "missing"


def test_allow_and_deny_lists_strictly_disjoint() -> None:
    assert set(ALLOWED_INPUT_COLUMNS).isdisjoint(set(EXPLICIT_DENY_LIST))
    assert "labels_en" in EXPLICIT_DENY_LIST
    assert "categories_en" in EXPLICIT_DENY_LIST
    assert "labels_en" not in ALLOWED_INPUT_COLUMNS
    assert "categories_en" not in ALLOWED_INPUT_COLUMNS
    assert "nutriscore_grade" not in ALLOWED_INPUT_COLUMNS
    assert "environmental_score_score" not in ALLOWED_INPUT_COLUMNS


def test_e4a_artifacts_and_audits_valid() -> None:
    summary_path = OUT_DIR / "e4_a_summary.json"
    assert summary_path.exists(), f"Missing {summary_path}"
    summary = json.loads(summary_path.read_text())

    assert summary["execution_status"] == "completed"
    assert summary["k_completed_of_5"] == 5
    assert summary["completed_seeds"] == [0, 1, 2, 3, 4]
    assert summary["frozen_selection"]["selection_frozen_before_test_evaluation"] is True

    # Leakage checks
    leak = summary["feature_leakage_audit"]["leakage_checks"]
    for k, v in leak.items():
        assert v is True, f"Leakage check failed: {k}"

    # Allow/deny audit
    ad = summary["allow_deny_list"]
    assert ad["audit_passed_zero_denied_in_inputs"] is True
    assert ad["categories_en_excluded"] is True
    assert ad["labels_en_excluded"] is True

    # Nutrition provenance verified
    nut_ver = summary["block_e_nutrition"]["verification"]
    assert nut_ver["fit_split"] == "train"
    assert nut_ver["train_row_ids_hash_match"] is True
    assert nut_ver["target_used"] is False

    # Predictions alignment & valid probabilities
    ens_df = pd.read_parquet(OUT_DIR / "predictions" / "e4_a_ensemble_test_predictions.parquet")
    assert len(ens_df) == 6826
    prob_cols = ["prob_a_plus", "prob_a", "prob_b", "prob_c", "prob_d", "prob_e", "prob_f"]
    p_sums = ens_df[prob_cols].to_numpy().sum(axis=1)
    assert np.allclose(p_sums, 1.0, atol=1e-6)

    # All 8 seed-0 validation ablation configs completed without test set
    abl = summary["seed0_validation_ablation"]
    assert abl["evaluation_split"] == "validation_only"
    assert abl["test_set_used"] is False
    assert abl["all_8_completed"] is True
    assert abl["completed_count"] == 8

    # Category-only baseline present
    cat_b = summary["category_only_baseline"]
    assert cat_b["fit_split"] == "train"
    assert cat_b["full_test_metrics"]["n_samples"] == 6826
    assert cat_b["canonical_unseen_test_metrics"]["n_samples"] == 4650
