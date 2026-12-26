# Phase 2A — E2 / Model 2: Product-Only TF-IDF + Multiclass XGBoost

> **Scope & Fairness Notice:** Evaluates existing Open Food Facts 7-class grades from **`product_name_normalized` only**. Uses capped **15,000 word + 15,000 char (`30,000`) TF-IDF** (differing from E2 M1's uncapped 55,437-d TF-IDF). Product names embed brand/category shortcuts and textual organic cues rather than direct ingredient composition.

## 1. Configuration & Approved Split
- **Split:** Strategy A (`31,850` train / `6,826` val / `6,826` test); SHA-256 hashes verified unchanged before and after training.
- **Empty `product_name_normalized` counts:** Train `228`, Validation `32`, Test `22` (`nnz = 0` verified).
- **TF-IDF:** Word `(1,2)` = `15,000` | Char `char_wb (3,5)` = `15,000` | Combined = `30,000` (`X_train` nnz = `1,779,043`).
- **XGBoost (`2.1.4`):** `multi:softprob`, `num_class=7`, `n_estimators=250` max, `max_depth=6`, `lr=0.08`, `subsample=0.85`, `colsample_bytree=0.75`, `reg_lambda=1.0`, `min_child_weight=3`, `tree_method=hist`, `early_stopping_rounds=25`.

## 2. Five-Seed Individual & Ensemble Test Results

| Seed | Best Iter | Val Acc | Val Macro-F1 | Val mlogloss | Test Acc | Test Adj ±1 | Test 3-Tier | Test Macro-F1 | Test QWK | Test MAE | Fit Sec |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 249 | 47.03% | 0.4809 | 1.4091 | 46.26% | 81.26% | 73.06% | 0.4618 | 0.7225 | 0.7981 | 126.4s |
| 1 | 249 | 47.25% | 0.4865 | 1.4051 | 46.47% | 81.35% | 73.16% | 0.4646 | 0.7201 | 0.7984 | 125.9s |
| 2 | 249 | 47.11% | 0.4830 | 1.4081 | 46.47% | 81.00% | 73.51% | 0.4658 | 0.7199 | 0.7986 | 121.8s |
| 3 | 249 | 46.86% | 0.4817 | 1.4083 | 46.29% | 80.82% | 72.93% | 0.4635 | 0.7165 | 0.8053 | 121.2s |
| 4 | 249 | 46.72% | 0.4785 | 1.4076 | 46.35% | 81.37% | 73.01% | 0.4638 | 0.7216 | 0.7955 | 121.9s |

- **Per-Seed Mean ± Std (Test):** Exact Acc `46.37% ± 0.10%`, Macro-F1 `0.4639 ± 0.0015`, QWK `0.7201 ± 0.0023`.

### Probability-Averaged 5-Seed Ensemble Generalization
| Slice | Rows (% Test) | Exact Acc [95% CI] | Adj ±1 | 3-Tier | Macro-F1 | MAE ↓ | QWK ↑ | Off-by-≥2 ↓ | Log Loss ↓ | Brier ↓ | ECE ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Full Test** | 6,826 (100%) | 46.59% [45.37%, 47.74%] | 81.23% | 73.15% | 0.4659 | 0.7958 | 0.7216 | 18.77% | 1.4117 | 0.6776 | 0.0860 |
| **`test_name_unseen`** | 4,650 (68.12%) | 44.47% [42.99%, 45.94%] | 79.59% | 71.12% | 0.4364 | 0.8488 | 0.6845 | 20.41% | 1.4550 | 0.6939 | 0.0787 |
| **`test_name_seen`** | 2,154 (31.56%) | 51.49% [49.40%, 53.53%] | 85.19% | 77.81% | 0.5282 | 0.6727 | 0.8004 | 14.81% | 1.3133 | 0.6407 | 0.1036 |

- **Grade E (`679`) Ensemble F1:** `0.4380` | **Grade F (`224`) Ensemble F1:** `0.4744`.

## 3. Paired Comparisons (Identical Row IDs)
- **vs. E2 M1 (Product TF-IDF LogReg, Full Test):** Δ Exact Acc `-3.34 pp` (McNemar `p=3.439e-10`, only E2M2 `543`, only E2M1 `771`).
- **vs. E2 M1 (`test_name_unseen`, `n=4,650`):** Δ Exact Acc `-3.74 pp` (McNemar `p=6.755e-08`).
- **vs. E1 M1 (Ingredients TF-IDF LogReg, Full Test):** Δ Exact Acc `-5.00 pp` (`test_name_unseen`: `-5.96 pp`).

## 4. Subgroups & Feature Importance
- **Empty Names (`n=22`):** Exact Acc `13.64%`, Adj ±1 `40.91%`, 3-Tier `45.45%`, Predicted dist `{'A+': 0, 'A': 0, 'B': 22, 'C': 0, 'D': 0, 'E': 0, 'F': 0}`.
- **Organic Cues (`n=405` test):** Exact Acc `55.31%` vs. absent `46.04%`.
- **Validation Block Permutation Importance (Macro-F1 drop):** Word block `-0.2662` | Char block `-0.4733`.
- **Runtime & Peak Memory:** `653.22s` total (`617.21s` fit) | `5412.00 MB` peak RSS.
