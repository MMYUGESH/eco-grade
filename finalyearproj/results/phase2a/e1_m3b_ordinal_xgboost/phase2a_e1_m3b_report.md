# Phase 2A — E1 / Model M3b (Ordinal XGBoost) Report

> **Scope & Interpretation Notice:** This model predicts existing Open Food Facts Eco-Grade labels (`environmental_score_grade`) from `ingredients_normalized` only. It does **not** independently calculate lifecycle environmental impact.

## 1. Objective & Ordinal Threshold Formulation
- Evaluates whether decomposing the 7-class Eco-Grade problem into 6 cumulative binary thresholds (`q_k = P(y > k | x)` for `k = 0..5`) improves ordinal alignment, adjacent accuracy, and grade-distance errors over multiclass `XGBoostBaseline`.

## 2. TF-IDF Feature Extraction
- Reused and verified the fitted `XGBoostBaseline` vectorizers (`15,000` word `(1,2)` + `15,000` char_wb `(3,5)` = `30,000` sparse features, `min_df=2`, `sublinear_tf=True`, `lowercase=True`, `strip_accents=None`, `float64`).
- Transformation time across Train/Val/Test: `4.507s`.

## 3. Binary Class Distributions & Seed-0 Best Iterations

| Threshold | Meaning | Train Pos (%) | Val Pos (%) | Test Pos (%) | Best Iter (0-idx) | Frozen `n_estimators` | Val LogLoss |
|---|---|---:|---:|---:|---:|---:|---:|
| T0 | y > 0 (A..F vs A+) | 26,807 (84.17%) | 5,745 (84.16%) | 5,745 (84.16%) | 199 | 200 | 0.2679 |
| T1 | y > 1 (B..F vs <=A) | 21,071 (66.16%) | 4,516 (66.16%) | 4,516 (66.16%) | 199 | 200 | 0.3596 |
| T2 | y > 2 (C..F vs <=B) | 14,881 (46.72%) | 3,189 (46.72%) | 3,189 (46.72%) | 199 | 200 | 0.3721 |
| T3 | y > 3 (D..F vs <=C) | 9,236 (29.0%) | 1,980 (29.01%) | 1,980 (29.01%) | 199 | 200 | 0.3354 |
| T4 | y > 4 (E..F vs <=D) | 4,212 (13.22%) | 903 (13.23%) | 903 (13.23%) | 199 | 200 | 0.2065 |
| T5 | y > 5 (F vs <=E) | 1,045 (3.28%) | 224 (3.28%) | 224 (3.28%) | 199 | 200 | 0.0667 |

## 4. Monotonicity Correction & Probability Reconstruction
- **Seed-0 Test raw monotonicity violations:** `826 / 6,826` rows (`12.10%`), max violation `0.2044`.
- Applied row-wise non-increasing Pool Adjacent Violators Algorithm (PAVA) onto `[0, 1]`, followed by `p_0 = 1 - q_0`, `p_j = q_{j-1} - q_j` (`j=1..5`), `p_6 = q_5`.

## 5. Five-Seed Test Results (Seeds 0–4, Fixed Per-Threshold Boosting Rounds)
- **Exact Accuracy:** 50.20% ± 0.14%
- **Adjacent Accuracy (±1):** 86.82% ± 0.30%
- **Three-Tier Accuracy:** 77.32% ± 0.43%
- **Macro-F1:** 0.5035 ± 0.0022
- **Ordinal MAE:** 0.6760 ± 0.0050
- **QWK:** 0.7862 ± 0.0032
- **Log Loss:** 1.3775 ± 0.0361
- **Brier Score:** 0.6206 ± 0.0017
- **ECE (10-bin):** 0.0469 ± 0.0021

## 6. Seed-0 Per-Class Test Performance (Grades E and F)
- **Grade E (`support=679`):** Precision `0.5849`, Recall `0.5582`, F1 `0.5712`.
- **Grade F (`support=224`):** Precision `0.6909`, Recall `0.3393`, F1 `0.4551`.

## 7. Runtime & Memory
- **Seed-0 selection (6 thresholds):** `639.75s`.
- **5-seed total fit (30 binary models):** `835.13s` (mean `166.81s` per seed).
- **Total execution:** `1481.65s` | **Peak RSS:** `6696.28 MB`.
- Selective prediction: Neither M1 nor XGBoostBaseline has a completed selective prediction analysis, so none is included.

## 8. Comparison Summary
See `comparison_m1_m2_xgb_m3b.md` for the full comparison table against M1, M2, and XGBoostBaseline.
