"""Unit tests for the 7-class evaluation harness (Phase 2A Section 4)."""

from __future__ import annotations

import numpy as np
import pytest

from src.evaluation.metrics import (
    CLASSES,
    GRADE_TO_TIER,
    LABEL_TO_ORDINAL,
    compute_all_metrics,
    compute_bootstrap_cis,
    compute_ece,
    compute_multiclass_brier_score,
    compute_multiclass_log_loss,
    labels_to_ordinal,
    ordinal_to_tier,
)


def test_seven_class_and_tier_boundary_mapping() -> None:
    ords = labels_to_ordinal(CLASSES)
    assert ords.tolist() == [0, 1, 2, 3, 4, 5, 6]
    assert LABEL_TO_ORDINAL == {"a-plus": 0, "a": 1, "b": 2, "c": 3, "d": 4, "e": 5, "f": 6}
    # Boundary checks: B (2)->Good(0), C (3)->Mid(1), D (4)->Mid(1), E (5)->Bad(2)
    tiers = ordinal_to_tier(ords)
    assert tiers.tolist() == [0, 0, 0, 1, 1, 2, 2]
    assert GRADE_TO_TIER[2] == 0 and GRADE_TO_TIER[3] == 1
    assert GRADE_TO_TIER[4] == 1 and GRADE_TO_TIER[5] == 2


def test_hand_computed_small_example_all_metrics() -> None:
    # Hand-computed 4-sample example across 7 classes
    # Sample 0: true=0 (A+), pred=0 (A+), prob=[0.8, 0.2, 0, 0, 0, 0, 0] -> exact, adj, tier 0==0, err=0
    # Sample 1: true=2 (B),  pred=3 (C),  prob=[0.1, 0.1, 0.3, 0.5, 0, 0, 0] -> not exact, adj (|2-3|=1), tier 0!=1, err=1
    # Sample 2: true=4 (D),  pred=6 (F),  prob=[0, 0, 0, 0.1, 0.2, 0.1, 0.6] -> not exact, not adj (|4-6|=2), tier 1!=2, err=2
    # Sample 3: true=5 (E),  pred=5 (E),  prob=[0, 0, 0, 0, 0.1, 0.9, 0] -> exact, adj, tier 2==2, err=0
    y_true = np.array([0, 2, 4, 5])
    y_pred = np.array([0, 3, 6, 5])
    y_prob = np.array([
        [0.8, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.1, 0.1, 0.3, 0.5, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.1, 0.2, 0.1, 0.6],
        [0.0, 0.0, 0.0, 0.0, 0.1, 0.9, 0.0],
    ])

    res = compute_all_metrics(y_true, y_pred, y_prob)

    # Exact accuracy = 2/4 = 0.5
    assert res["exact_accuracy"] == pytest.approx(0.5)
    # Adjacent accuracy = 3/4 = 0.75
    assert res["adjacent_accuracy_pm1"] == pytest.approx(0.75)
    # Three-tier accuracy: t_true=[0,0,1,2], t_pred=[0,1,2,2] -> 2/4 = 0.5
    assert res["three_tier_accuracy"] == pytest.approx(0.5)
    # MAE = (0 + 1 + 2 + 0) / 4 = 0.75
    assert res["ordinal_mae"] == pytest.approx(0.75)
    # Off by >=2 = 1/4 = 0.25
    assert res["off_by_2_or_more_rate"] == pytest.approx(0.25)

    # Per-class: A+ (P=1, R=1, F1=1), E (P=1, R=1, F1=1), others 0 -> Macro F1 = 2/7
    assert res["per_class"]["a-plus"]["f1"] == pytest.approx(1.0)
    assert res["per_class"]["e"]["f1"] == pytest.approx(1.0)
    assert res["per_class"]["b"]["f1"] == pytest.approx(0.0)
    assert res["macro_f1"] == pytest.approx(2.0 / 7.0)
    assert res["weighted_f1"] == pytest.approx(0.5)
    assert set(res["never_predicted_grades"]) == {"a", "b", "d"}

    # Confusion matrix orientation: true=rows, pred=cols
    cm7 = np.array(res["confusion_matrix_7class_counts"])
    assert cm7.shape == (7, 7)
    assert cm7[0, 0] == 1 and cm7[2, 3] == 1 and cm7[4, 6] == 1 and cm7[5, 5] == 1
    assert cm7.sum() == 4

    cm3 = np.array(res["confusion_matrix_3tier_counts"])
    assert cm3.tolist() == [[1, 1, 0], [0, 0, 1], [0, 0, 1]]

    # Log loss = -mean([ln(0.8), ln(0.3), ln(0.2), ln(0.9)])
    expected_ll = -np.mean(np.log([0.8, 0.3, 0.2, 0.9]))
    assert res["multiclass_log_loss"] == pytest.approx(expected_ll, abs=1e-12)

    # Brier:
    # s0: (0.8-1)^2 + 0.2^2 = 0.08
    # s1: 0.1^2 + 0.1^2 + (0.3-1)^2 + 0.5^2 = 0.76
    # s2: 0.1^2 + (0.2-1)^2 + 0.1^2 + 0.6^2 = 1.02
    # s3: 0.1^2 + (0.9-1)^2 = 0.02
    # mean = (0.08 + 0.76 + 1.02 + 0.02) / 4 = 0.47
    assert res["multiclass_brier_score"] == pytest.approx(0.47, abs=1e-12)

    # ECE (10 bins):
    # confs = [0.8 (bin 8, corr=1), 0.5 (bin 5, corr=0), 0.6 (bin 6, corr=0), 0.9 (bin 9, corr=1)]
    # gaps: bin8 |1-0.8|=0.2, bin5 |0-0.5|=0.5, bin6 |0-0.6|=0.6, bin9 |1-0.9|=0.1
    # ECE = (0.2 + 0.5 + 0.6 + 0.1) / 4 = 0.35
    assert res["ece"] == pytest.approx(0.35, abs=1e-12)
    # Empty bins handled cleanly
    bins = res["calibration_spec"]["ece_bins"]
    assert bins[0]["count"] == 0 and bins[0]["abs_gap"] == 0.0

    # QWK perfect agreement == 1.0
    perfect = compute_all_metrics(y_true, y_true, np.eye(7)[y_true])
    assert perfect["qwk"] == pytest.approx(1.0)
    assert res["qwk"] > 0.0


def test_ece_closed_upper_bin_and_clipping() -> None:
    y_true = np.array([0, 1])
    y_pred = np.array([0, 1])
    y_prob = np.zeros((2, 7))
    y_prob[0, 0] = 1.0  # exactly 1.0 must land in bin 9
    y_prob[1, 1] = 1.0
    ece_res = compute_ece(y_true, y_pred, y_prob, n_bins=10)
    assert ece_res["ece"] == pytest.approx(0.0)
    assert ece_res["bins"][9]["count"] == 2

    # Log loss clipping avoids -inf when true prob is 0.0
    ll = compute_multiclass_log_loss(np.array([0]), np.array([[0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]]))
    assert np.isfinite(ll) and ll > 30.0


def test_bootstrap_ci_reproducibility() -> None:
    rng = np.random.default_rng(7)
    y_true = rng.integers(0, 7, size=50)
    y_prob = rng.dirichlet(np.ones(7), size=50)
    y_pred = y_prob.argmax(axis=1)

    ci1 = compute_bootstrap_cis(y_true, y_pred, y_prob, n_resamples=100, seed=42)
    ci2 = compute_bootstrap_cis(y_true, y_pred, y_prob, n_resamples=100, seed=42)
    for k in ci1:
        assert ci1[k]["ci_95_low"] == pytest.approx(ci2[k]["ci_95_low"])
        assert ci1[k]["ci_95_high"] == pytest.approx(ci2[k]["ci_95_high"])
        assert ci1[k]["ci_95_low"] <= ci1[k]["mean"] <= ci1[k]["ci_95_high"]
