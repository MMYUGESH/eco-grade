"""Tests for the E1–E3 Accuracy, Seen/Unseen & Model Comparison Dashboard API and data integrity."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

from api.accuracy_explorer import load_e1_e3_accuracy_explorer, load_e3_m1_payload
from api.main import app


ROOT = Path(__file__).resolve().parents[2]
PHASE2A = ROOT / "finalyearproj" / "results" / "phase2a"


def test_e3_m1_and_accuracy_explorer_endpoints() -> None:
    client = TestClient(app)

    r_e3 = client.get("/phase2a/e3-m1")
    assert r_e3.status_code == 200
    e3 = r_e3.json()
    assert set(e3["test_metrics"].keys()) == {"A", "B", "C1", "C2"}
    assert set(e3["validation_metrics"].keys()) == {"A", "B", "C1", "C2"}

    r_e3_m2 = client.get("/phase2a/e3-m2")
    assert r_e3_m2.status_code == 200
    assert r_e3_m2.json()["k_completed_of_5"] == 5

    r_e3_m3 = client.get("/phase2a/e3-m3")
    assert r_e3_m3.status_code == 200
    assert r_e3_m3.json()["k_completed_of_5"] == 5

    r_e3_m4 = client.get("/phase2a/e3-m4")
    assert r_e3_m4.status_code == 200
    assert r_e3_m4.json()["k_completed_of_5"] == 5

    r_e3_m5 = client.get("/phase2a/e3-m5")
    assert r_e3_m5.status_code == 200
    assert r_e3_m5.json()["k_completed_of_5"] == 5

    r_exp = client.get("/phase2a/e1-e3-accuracy-explorer")
    assert r_exp.status_code == 200
    payload = r_exp.json()

    assert payload["dataset_overview"]["grade_order"] == ["A+", "A", "B", "C", "D", "E", "F"]
    assert payload["dataset_overview"]["split_counts"] == {
        "train": 31850,
        "validation": 6826,
        "test": 6826,
    }
    assert len(payload["models"]) >= 19
    assert payload["integrity_checks"]["e3_m2_predictions_verification"]["matches_saved_metric"] is True
    assert payload["integrity_checks"]["e3_m3_predictions_verification"]["matches_saved_metric"] is True
    assert payload["integrity_checks"]["e3_m4_predictions_verification"]["matches_saved_metric"] is True
    assert payload["integrity_checks"]["e3_m5_predictions_verification"]["matches_saved_metric"] is True


def test_saved_predictions_agree_with_full_test_accuracy() -> None:
    payload = load_e1_e3_accuracy_explorer(ROOT)
    by_id = {m["id"]: m for m in payload["models"]}

    # E3 C1 CSV check
    pred_check = payload["integrity_checks"]["e3_c1_predictions_verification"]
    assert pred_check["available"] is True
    assert pred_check["matches_saved_metric"] is True
    assert pred_check["total_rows"] == 6826
    assert pred_check["correct_rows"] == by_id["e3_m1_c1"]["full_test"]["correct_count"]

    # E1 M1 parquet check
    df_e1_m1 = pd.read_parquet(PHASE2A / "e1_m1_ingredients" / "predictions" / "m1_test_predictions.parquet")
    e1_m1_correct = int((df_e1_m1["true_label"] == df_e1_m1["predicted_label"]).sum())
    assert len(df_e1_m1) == 6826
    assert by_id["e1_m1"]["full_test"]["correct_count"] == e1_m1_correct

    # E2 M1 parquet check
    df_e2_m1 = pd.read_parquet(PHASE2A / "e2_m1_product_tfidf_logreg" / "predictions" / "e2_m1_test_predictions.parquet")
    e2_m1_correct = int((df_e2_m1["true_grade"] == df_e2_m1["predicted_grade"]).sum())
    assert len(df_e2_m1) == 6826
    assert by_id["e2_m1"]["full_test"]["correct_count"] == e2_m1_correct


def test_weighted_partition_and_row_id_exclusivity() -> None:
    payload = load_e1_e3_accuracy_explorer(ROOT)

    # Every weighted seen/unseen partition check reported by the API must hold exactly
    for item in payload["integrity_checks"]["weighted_partition_summary"]:
        for view_key, result in item["checks"].items():
            assert result["verified"] is True, f"{item['id']} failed {view_key}: {result}"
            assert result["abs_diff"] < 1e-12

    # Exact normalized seen/unseen row IDs must be disjoint and cover all 6,826 test rows
    e3_dir = PHASE2A / "e3_m1_combined_tfidf_logreg"
    seen_ids = set(json.loads((e3_dir / "name_seen_test_row_ids.json").read_text()))
    unseen_ids = set(json.loads((e3_dir / "name_unseen_test_row_ids.json").read_text()))
    assert len(seen_ids) == 1638
    assert len(unseen_ids) == 5188
    assert seen_ids.isdisjoint(unseen_ids)
    assert len(seen_ids | unseen_ids) == 6826


def test_definition_separation_and_missing_files_graceful(tmp_path: Path) -> None:
    # Verify real payload keeps exact_normalized_complement separate from canonical key views
    payload = load_e1_e3_accuracy_explorer(ROOT)
    by_id = {m["id"]: m for m in payload["models"]}
    assert by_id["e2_m1"]["seen_unseen"]["exact_normalized_complement"]["available"] is False
    assert by_id["e2_m1"]["seen_unseen"]["product_name_key_three_way"]["available"] is True
    assert by_id["e3_m1_c1"]["seen_unseen"]["exact_normalized_complement"]["available"] is True
    assert by_id["e3_m1_c1"]["seen_unseen"]["product_name_key_complement"]["available"] is True
    assert by_id["e3_m3"]["seen_unseen"]["exact_normalized_complement"]["available"] is False
    assert by_id["e3_m3"]["seen_unseen"]["product_name_key_complement"]["available"] is True
    assert by_id["e3_m4"]["seen_unseen"]["exact_normalized_complement"]["available"] is False
    assert by_id["e3_m4"]["seen_unseen"]["product_name_key_complement"]["available"] is True
    assert by_id["e3_m5_mpnet"]["seen_unseen"]["exact_normalized_complement"]["available"] is False
    assert by_id["e3_m5_mpnet"]["seen_unseen"]["product_name_key_complement"]["available"] is True

    # Missing directory gracefully marks models unavailable rather than hardcoding defaults
    empty_payload = load_e1_e3_accuracy_explorer(tmp_path)
    assert all(not m["available"] for m in empty_payload["models"])
    assert empty_payload["integrity_checks"]["e3_c1_predictions_verification"]["available"] is False


def test_frontend_accuracy_explorer_contains_no_hardcoded_metrics() -> None:
    tsx_path = ROOT / "eco-score-dashboard" / "src" / "components" / "AccuracyExplorerView.tsx"
    src = tsx_path.read_text()
    forbidden_literals = [
        "54.23",
        "54.41",
        "51.58",
        "49.93",
        "55.05",
        "3,702",
        "6,826",
        "4,650",
        "4,652",
        "1,638",
        "5,188",
        "2,154",
        "2,176",
        "52.02",
        "52.09",
        "49.53",
        "57.35",
        "3,551",
    ]
    for lit in forbidden_literals:
        assert lit not in src, f"Hardcoded result literal found in AccuracyExplorerView.tsx: {lit}"


def test_e3_m1_payload_matches_saved_summary() -> None:
    e3 = load_e3_m1_payload(ROOT)
    with open(PHASE2A / "e3_m1_combined_tfidf_logreg" / "paired_comparisons.json") as f:
        raw_paired = json.load(f)
    assert e3["paired_comparisons"] == raw_paired
