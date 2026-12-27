"""Comprehensive unit and artifact integrity tests for E3 Model 1."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = BASE_DIR.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from src.evaluation.metrics import CLASSES, DISPLAY_CLASSES, ORDINAL_TO_LABEL, labels_to_ordinal  # noqa: E402
from src.models.train_e3_m1_combined_tfidf_logreg import (  # noqa: E402
    ALLOWED_INPUT_COLUMNS,
    OUT_DIR,
    READ_COLUMNS_SAFE,
    SPLITS_DIR,
    build_all_experiment_features,
    build_c2_combined_string,
    holm_adjust,
    prepare_e3_texts,
    select_best_config,
    verify_e3_splits_and_load,
)


def test_input_allowlist_target_encoding_and_c2_format() -> None:
    assert ALLOWED_INPUT_COLUMNS == ["product_name_normalized", "ingredients_normalized"]
    assert READ_COLUMNS_SAFE == ["row_id", "product_name_normalized", "ingredients_normalized", "environmental_score_grade"]
    assert CLASSES == ["a-plus", "a", "b", "c", "d", "e", "f"]
    assert DISPLAY_CLASSES == ["A+", "A", "B", "C", "D", "E", "F"]
    assert list(labels_to_ordinal(np.array(CLASSES))) == [0, 1, 2, 3, 4, 5, 6]
    assert [ORDINAL_TO_LABEL[i] for i in range(7)] == CLASSES

    df_bad = pd.DataFrame({
        "row_id": [1],
        "product_name_normalized": ["x"],
        "ingredients_normalized": ["y"],
        "nutriscore_grade": ["a"],
    })
    try:
        prepare_e3_texts(df_bad)
        raise AssertionError("Expected AssertionError on disallowed feature column")
    except AssertionError:
        pass

    assert build_c2_combined_string("Crème bio", "Lait, sucre") == "product_name: Crème bio [SEP] ingredients: Lait, sucre"


def test_splits_integrity_and_disjointness() -> None:
    tr, va, te, report = verify_e3_splits_and_load()
    assert len(tr) == 31850
    assert len(va) == 6826
    assert len(te) == 6826
    assert report["total_rows"] == 45502
    assert report["disjointness_checks"] == {
        "train_val_overlap": 0,
        "train_test_overlap": 0,
        "val_test_overlap": 0,
    }


def test_train_only_vectorizers_c1_blocks_and_empty_handling() -> None:
    tr_n = ["crème bio", "crème bio", "chocolat noir", "chocolat noir", "yaourt nature", "yaourt nature", ""]
    tr_i = ["lait sucre", "lait sucre", "cacao bio", "cacao bio", "eau sel", "eau sel", ""]
    va_n = ["unseenvalname bio", "crème bio"]
    va_i = ["lait sucre unseenvaling", "eau sel"]
    te_n = ["", "crème bio", "unseentestname"]
    te_i = ["eau sel", "", "unseentesting"]

    tr_c2 = [build_c2_combined_string(n, i) for n, i in zip(tr_n, tr_i)]
    va_c2 = [build_c2_combined_string(n, i) for n, i in zip(va_n, va_i)]
    te_c2 = [build_c2_combined_string(n, i) for n, i in zip(te_n, te_i)]

    mats, fdims, vecs = build_all_experiment_features(tr_n, tr_i, tr_c2, va_n, va_i, va_c2, te_n, te_i, te_c2)

    assert "unseenvalname" not in vecs["name_word"].vocabulary_
    assert "unseentestname" not in vecs["name_word"].vocabulary_
    assert "unseentesting" not in vecs["ing_word"].vocabulary_
    assert "unseentesting" not in vecs["c2_word"].vocabulary_

    # C1 block separation & exact ordering
    c1_info = fdims["experiments"]["C1"]
    assert c1_info["total_features"] == fdims["experiments"]["A"]["total_features"] + fdims["experiments"]["B"]["total_features"]
    offs = c1_info["block_offsets"]
    assert offs["name_word"][1] == offs["name_char"][0]
    assert offs["name_char"][1] == offs["ingredient_word"][0]
    assert offs["ingredient_word"][1] == offs["ingredient_char"][0]

    # Boundary-crossing char n-gram should NOT exist in C1 separate blocks
    assert "o [sep]" not in vecs["name_char"].vocabulary_
    assert "o [sep]" not in vecs["ing_char"].vocabulary_

    # Empty name keeps ingredient blocks non-zero and zeroes name blocks
    assert mats["C1"]["test"][0, offs["name_word"][0]:offs["name_char"][1]].nnz == 0
    assert mats["C1"]["test"][0, offs["ingredient_word"][0]:offs["ingredient_char"][1]].nnz > 0
    # Empty ingredient keeps name blocks non-zero and zeroes ingredient blocks
    assert mats["C1"]["test"][1, offs["ingredient_word"][0]:offs["ingredient_char"][1]].nnz == 0
    assert mats["C1"]["test"][1, offs["name_word"][0]:offs["name_char"][1]].nnz > 0

    for exp in ("A", "B", "C1", "C2"):
        for sp in ("train", "validation", "test"):
            arr = mats[exp][sp].data
            assert np.all(np.isfinite(arr))


def test_validation_selection_tie_breaking_and_holm_adjustment() -> None:
    candidates = [
        {"C": 10.0, "class_weight": "None", "val_macro_f1": 0.55, "val_ordinal_mae": 0.60, "final_converged": False},
        {"C": 1.0, "class_weight": "balanced", "val_macro_f1": 0.52, "val_ordinal_mae": 0.65, "final_converged": True},
        {"C": 1.0, "class_weight": "None", "val_macro_f1": 0.52, "val_ordinal_mae": 0.65, "final_converged": True},
        {"C": 0.1, "class_weight": "None", "val_macro_f1": 0.52, "val_ordinal_mae": 0.65, "final_converged": True},
        {"C": 10.0, "class_weight": "None", "val_macro_f1": 0.52, "val_ordinal_mae": 0.64, "final_converged": True},
    ]
    chosen = select_best_config(candidates)
    # Unconverged ignored; among 0.52 F1, lower MAE (0.64) wins
    assert chosen["C"] == 10.0 and chosen["val_ordinal_mae"] == 0.64

    # Equal F1 and equal MAE -> smaller C -> None over balanced
    tied = [
        {"C": 1.0, "class_weight": "None", "val_macro_f1": 0.50, "val_ordinal_mae": 0.70, "final_converged": True},
        {"C": 0.1, "class_weight": "balanced", "val_macro_f1": 0.50, "val_ordinal_mae": 0.70, "final_converged": True},
        {"C": 0.1, "class_weight": "None", "val_macro_f1": 0.50, "val_ordinal_mae": 0.70, "final_converged": True},
    ]
    chosen_tied = select_best_config(tied)
    assert chosen_tied["C"] == 0.1 and chosen_tied["class_weight"] == "None"

    # Known Holm adjustment: raw [0.01, 0.04, 0.03, 0.005] -> sorted [0.005*4, 0.01*3, 0.03*2, 0.04*1] -> [0.02, 0.03, 0.06, 0.06]
    adj = holm_adjust([0.01, 0.04, 0.03, 0.005])
    assert np.allclose(adj, [0.03, 0.06, 0.06, 0.02], atol=1e-12)


def test_e3_m1_saved_outputs_alignment_subgroups_and_api() -> None:
    required_files = [
        "experiment_report.md",
        "summary.json",
        "dataset_integrity_report.json",
        "name_seen_unseen_audit.json",
        "name_seen_test_row_ids.json",
        "name_unseen_test_row_ids.json",
        "hyperparameter_grid_results.csv",
        "selected_configurations.json",
        "feature_dimensions.json",
        "runtime_report.json",
        "validation_metrics.json",
        "test_metrics.json",
        "test_predictions.csv",
        "subgroup_metrics.json",
        "organic_cue_audit.json",
        "feature_coefficient_analysis.json",
        "paired_comparisons.json",
        "confidence_intervals.json",
        "reproducibility_metadata.json",
    ]
    for fn in required_files:
        assert (OUT_DIR / fn).exists(), f"Missing required artifact: {OUT_DIR / fn}"
    assert (OUT_DIR / "confusion_matrices").is_dir()

    summary = json.loads((OUT_DIR / "summary.json").read_text())
    grid_df = pd.read_csv(OUT_DIR / "hyperparameter_grid_results.csv", keep_default_na=False)
    assert len(grid_df) == 16
    assert set(grid_df["class_weight"].astype(str)) == {"None"}
    bal_audit = json.loads((OUT_DIR / "balanced_configurations_audit.json").read_text())
    assert len(bal_audit) == 16
    assert (OUT_DIR / "lbfgs_balanced_sensitivity.json").exists()
    assert (OUT_DIR / "config_reuse_audit.json").exists()

    seen_ids = set(json.loads((OUT_DIR / "name_seen_test_row_ids.json").read_text()))
    unseen_ids = set(json.loads((OUT_DIR / "name_unseen_test_row_ids.json").read_text()))
    te_df = pd.read_parquet(SPLITS_DIR / "test.parquet", columns=["row_id"])
    all_te_ids = set(te_df["row_id"].astype(int).tolist())
    assert len(seen_ids & unseen_ids) == 0
    assert (seen_ids | unseen_ids) == all_te_ids
    assert len(seen_ids) + len(unseen_ids) == 6826

    # Discrepancy audit resolved
    audit = summary["name_seen_unseen_audit"]
    assert audit["exact_two_row_discrepancy_cause"]["count_diff"] == 2
    assert audit["authoritative_recomputation"]["product_name_key_canonical_unseen_parquet"]["matches_saved_test_name_unseen_parquet_exact"] is True

    # Saved C1 predictions reproducible and aligned
    pred_df = pd.read_csv(OUT_DIR / "test_predictions.csv")
    assert len(pred_df) == 6826
    assert np.array_equal(pred_df["row_id"].to_numpy(), te_df["row_id"].to_numpy())
    prob_cols = ["prob_a_plus", "prob_a", "prob_b", "prob_c", "prob_d", "prob_e", "prob_f"]
    probs = pred_df[prob_cols].to_numpy(dtype=np.float64)
    assert np.all(np.isfinite(probs))
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)
    acc_from_csv = float(np.mean(pred_df["predicted_ordinal"].to_numpy() == pred_df["true_ordinal"].to_numpy()))
    assert abs(acc_from_csv - summary["test_metrics"]["C1"]["exact_accuracy"]) < 1e-6
