# Phase 2A — E1 / XGBoostBaseline Report

> **Scope & Interpretation Notice:** This model predicts existing Open Food Facts Eco-Grade labels (`environmental_score_grade`) from normalized ingredient text (`ingredients_normalized`) only. It does **not** independently calculate lifecycle environmental impact.

## 1. Why the Original M3a Grid Search Was Abandoned
- The previous M3a experiment (`train_m3a_ingredients_tfidf_xgboost.py`, `task-339`) attempted a 16-configuration hyperparameter search over 30,000 sparse TF-IDF features with up to 1,000 boosting rounds per configuration, making execution excessively slow.
- It was replaced by `XGBoostBaseline`: a single predefined multiclass configuration (`n_estimators=200`, `early_stopping_rounds=25`) with Seed-0 validation early stopping followed by 5-seed fixed-round evaluation.

## 2. Incomplete M3a Artifacts Removed
- Removed script: `finalyearproj/src/models/train_m3a_ingredients_tfidf_xgboost.py`
- Removed incomplete directory: `finalyearproj/results/phase2a/e1_m3a_xgboost/` (which contained only `vectorizers/word_tfidf.joblib`, `vectorizers/char_tfidf.joblib`, `vectorizers/feature_metadata.json`, and empty `checkpoints/`, `confusion_matrices/`, `hyperparameter_search/`, `metrics/`, `plots/`, `predictions/` subdirectories).
- Preserved all approved splits (`finalyearproj/data/splits/`), audit records, M1 results, M2 results, and M2 LaBSE cache (`finalyearproj/data/cache/embeddings/LaBSE/`).

## 3. XGBoostBaseline Configuration
- **XGBoost version:** `2.1.4`
- **Early-stopping API:** `XGBClassifier(..., early_stopping_rounds=25, eval_metric='mlogloss').fit(X_tr, y_tr, eval_set=[(X_va, y_va)])`
- **Hyperparameters:** `objective=multi:softprob`, `num_class=7`, `n_estimators=200` (max), `max_depth=6`, `learning_rate=0.08`, `subsample=0.85`, `colsample_bytree=0.75`, `reg_lambda=1.0`, `min_child_weight=3`, `eval_metric=mlogloss`, `tree_method=hist`, `n_jobs=-1`, `early_stopping_rounds=25` (Seed 0 selection only).
- **Class balancing:** None (natural training distribution).

## 4. TF-IDF Feature Extraction & Vocabulary Sizes
- **Word TF-IDF (`word`, `(1,2)`, `min_df=2`, `max_features=15000`):** 15,000 features.
- **Char TF-IDF (`char_wb`, `(3,5)`, `min_df=2`, `max_features=15000`):** 15,000 features.
- **Combined sparse matrix:** 30,000 features; train shape `[31850, 30000]` (10,662,090 nnz, sparsity 98.8841%).
- **Vectorization time:** 5.063s.

## 5. Seed-0 Validation Results & Best Iteration
- **Best iteration (0-indexed):** `199` → **Frozen `n_estimators`:** `200`.
- **Validation mlogloss (early stopping):** `1.2713`.
- **Seed-0 validation exact accuracy:** `51.58%`, **macro-F1:** `0.5331`, **QWK:** `0.7861`.

## 6. Training Time & Memory Usage
- **Seed-0 early-stopping run:** `293.71s`.
- **5-seed fixed-round training total:** `1043.78s` (mean `208.63s` per seed).
- **Total script execution:** `1344.95s`.
- **Peak RSS memory:** `7561.83 MB`.

## 7. Five-Seed Results & Variability (Test Set, Seeds 0–4)
- Seeds `0, 1, 2, 3, 4` were trained without early stopping using fixed `n_estimators=200` from Seed-0 selection.
- **Exact Accuracy:** 50.42% ± 0.16%
- **Adjacent Accuracy (±1):** 85.23% ± 0.33%
- **Three-Tier Accuracy:** 76.77% ± 0.32%
- **Macro-F1:** 0.5112 ± 0.0024
- **Ordinal MAE:** 0.7089 ± 0.0055
- **QWK:** 0.7675 ± 0.0029
- **Multiclass Log Loss:** 1.2724 ± 0.0023
- **Brier Score:** 0.6289 ± 0.0010
- **ECE (10-bin):** 0.0837 ± 0.0015

## 8. Complete Seed-0 Test Metrics & 95% Bootstrap CIs (1,000 resamples, seed=42)
- **Exact Accuracy:** 50.62% (95% CI: [49.37%, 51.76%])
- **Adjacent Accuracy (±1):** 85.26% (95% CI: [84.41%, 86.11%])
- **Three-Tier Accuracy:** 76.62% (95% CI: [75.58%, 77.56%])
- **Macro-F1:** 0.5135 (95% CI: [0.4993, 0.5264])
- **Weighted-F1:** 0.5047
- **Ordinal MAE:** 0.7069 (95% CI: [0.6868, 0.7291])
- **QWK:** 0.7665
- **Off-by-≥2 Rate:** 14.74%

## 9. Per-Class Performance (Seed 0 Test), Especially Grades E and F

| Grade | Support | Predicted | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| A+ | 1,081 | 1,090 | 0.6000 | 0.6050 | 0.6025 |
| A | 1,229 | 1,530 | 0.4549 | 0.5663 | 0.5045 |
| B | 1,327 | 1,005 | 0.5124 | 0.3881 | 0.4417 |
| C | 1,209 | 1,361 | 0.4489 | 0.5054 | 0.4755 |
| D | 1,077 | 1,009 | 0.4797 | 0.4494 | 0.4640 |
| E | 679 | 695 | 0.5770 | 0.5906 | 0.5837 |
| F | 224 | 136 | 0.6912 | 0.4196 | 0.5222 |

- **Grade E (support 679):** Precision `0.5770`, Recall `0.5906`, F1 `0.5837`.
- **Grade F (support 224):** Precision `0.6912`, Recall `0.4196`, F1 `0.5222`.

## 10. Confusion Matrix & Probability Calibration
- Confusion matrices (7-class counts, 7-class normalized, 3-tier counts) and calibration plot are saved under `confusion_matrices/` and `plots/`.
- Seed-0 Test Log Loss: `1.2718`, Brier: `0.6287`, ECE: `0.0856`.
- Selective prediction: M1 has no completed selective prediction analysis, so it is not available for this comparison.

## 11. Top 30 Gain-Importance Features (Descriptive Only)
- Extracted from Seed-0 final model (`importance_type='gain'`). These reflect predictive splits on TF-IDF tokens for Open Food Facts Eco-Grade labels, **not** causal environmental impact.

| Rank | Type | Feature | Gain |
|---:|---|---|---:|
| 1 | char | `cao, ` | 220.5418 |
| 2 | char | `log` | 159.6562 |
| 3 | char | `chai` | 138.8806 |
| 4 | char | `ao, ` | 138.8190 |
| 5 | char | `mmes ` | 122.0637 |
| 6 | char | `bio` | 121.5532 |
| 7 | char | `vitam` | 103.8650 |
| 8 | char | `chair` | 101.8552 |
| 9 | char | `ijon ` | 92.5623 |
| 10 | char | `eurre` | 89.2543 |
| 11 | char | `vita` | 76.1029 |
| 12 | char | `nitr` | 74.1170 |
| 13 | char | ` agen` | 71.4212 |
| 14 | char | `cao*` | 69.2199 |
| 15 | char | ` alli` | 68.0811 |
| 16 | char | ` vach` | 66.1952 |
| 17 | word | `chair` | 66.1691 |
| 18 | char | `cith` | 64.9545 |
| 19 | char | `tin` | 64.5590 |
| 20 | char | `thin` | 61.9964 |
| 21 | char | `evet` | 61.7063 |
| 22 | char | `tter,` | 59.0748 |
| 23 | char | `aque` | 58.8164 |
| 24 | char | `ardi` | 58.2969 |
| 25 | char | `cacao` | 57.7111 |
| 26 | word | `filet de` | 56.5671 |
| 27 | char | `quer` | 56.4989 |
| 28 | char | `gent` | 54.9882 |
| 29 | char | `icul` | 54.6606 |
| 30 | char | `ocoa ` | 53.8958 |

## 12. Comparison with M1 and M2
See `comparison_m1_m2.md` for the full metric-by-metric table.

## 13. Limitations & Retention Recommendation
- Capped 15k+15k TF-IDF vocabulary (vs. M1's 136,962 features) trades rare-token coverage for tractable tree training.
- Axis-aligned tree splits on high-dimensional sparse TF-IDF features are typically less sample-efficient than linear/multinomial models (M1) on bag-of-ngrams text, while being much faster than M3a's abandoned 16-config grid search.
- Retain `XGBoostBaseline` as the clean, reproducible tree-based E1 benchmark alongside M1 (linear TF-IDF) and M2 (LaBSE dense).
