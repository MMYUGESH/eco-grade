# Phase 2A — E3 / Model 1: Combined Product Name + Ingredients TF-IDF Logistic Regression Report

> **Scope & Interpretation Notice:** E3 M1 evaluates four controlled TF-IDF Logistic Regression baselines/combinations (`A`: ingredients-only, `B`: product-name-only, `C1`: primary 4-block combined, `C2`: single combined string) strictly using `product_name_normalized` and `ingredients_normalized` on Strategy A (`31,850` / `6,826` / `6,826`). Models predict existing Open Food Facts Eco-Grade labels rather than measuring lifecycle impacts.

## 1. Dataset & Split Integrity Verification
- **Strategy:** `A_conservative` | Total verified rows: `45502` | Train/Val/Test overlap: `{'train_val_overlap': 0, 'train_test_overlap': 0, 'val_test_overlap': 0}`.
- **SHA-256 Hashes Verified:** Train `15620bffae661d6111a437415bd311dd9d88128e540466fd43878810c7e6b36a`, Val `1228a54c17fd1404dbd9d6dc58183c3a7a81c9b313096417d2a6bc0325bc6eda`, Test `a9801f1f33f28cdac17f82b22af0b503ee98a18aefd2ccbc9fa19b950bb8ff6b`.

## 2. Resolution of the 4,650 vs. 4,652 Discrepancy
- **Root Cause:** The exact difference between 4,650 (`product_name_key`) and 4,652 (`product_name_normalized.str.lower()`) is caused by 2 test rows (`row_id` 34263 and 43221) whose normalized product name has a trailing period (`'Double concentré de tomates.'`), whereas training has `'Double concentré de tomates'` without a period. Stripping punctuation in `product_name_key` matches them (2,154 seen -> 4,650 unseen), whereas exact lowercased string comparison does not (2,152 seen -> 4,652 non-empty unseen).
- **Canonical Counts (`n=6,826` test):** Exact case-sensitive `product_name_normalized` (empty treated as unseen): `name_seen=1638`, `name_unseen=5188` (exact complement). Using `product_name_key` (`test_name_unseen.parquet`): `2,154` non-empty seen + `22` empty vs **`4,650`** unseen (`diff vs lowercased 4,652 = 2 rows: row_id 34263 & 43221`).

## 3. Runtime Guard & Feature Dimensions
- **Runtime Guard (6h = 21,600s limit):** First-config probe total = `15.32s`; projected worst-case grid+retry runtime = `275.75s` (0.0766h) -> `PASS_WITHIN_6H`.
- **Feature Counts:** A=`136,962` | B=`55,437` | C1=`192,399` (`nw=15,373, nc=40,064, iw=50,762, ic=86,200`) | C2=`174,125`.

## 4. Validation-Selected Configurations (Macro-F1 Primary Criterion)
| Exp | Best C | class_weight | Final Max Iter | n_iter | Val Exact Acc | Val Macro-F1 | Val MAE | Val QWK |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| A | 1.0 | None | 1000 | 79 | 51.17% | 0.5234 | 0.6790 | 0.7950 |
| B | 1.0 | None | 1000 | 27 | 49.72% | 0.5013 | 0.6979 | 0.7849 |
| C1 | 1.0 | None | 1000 | 147 | 54.73% | 0.5591 | 0.5946 | 0.8327 |
| C2 | 1.0 | None | 1000 | 87 | 55.11% | 0.5611 | 0.5957 | 0.8299 |

## 5. Full-Test Comparison of A, B, C1, and C2 (`n=6,826`)
| Exp | Exact Acc (95% CI) | Adj ±1 | 3-Tier | Macro-F1 | Weighted-F1 | MAE | QWK | Log Loss | Brier | ECE |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 51.58% [50.29%, 52.75%] | 86.01% | 77.03% | 0.5185 | 0.5143 | 0.6767 | 0.7869 | 1.1967 | 0.6146 | 0.0238 |
| B | 49.94% [48.64%, 51.08%] | 84.88% | 76.87% | 0.5057 | 0.4984 | 0.6976 | 0.7846 | 1.2428 | 0.6314 | 0.0230 |
| C1 | 54.23% [52.94%, 55.32%] | 88.09% | 79.14% | 0.5525 | 0.5421 | 0.6109 | 0.8215 | 1.1191 | 0.5845 | 0.0352 |
| C2 | 54.41% [53.24%, 55.58%] | 88.29% | 79.21% | 0.5518 | 0.5435 | 0.6112 | 0.8175 | 1.1234 | 0.5827 | 0.0199 |

## 6. Name-Seen vs. Name-Unseen Generalization Gap (Section 8)
### 6a. Exact `product_name_normalized` Complement (`name_seen=1,638` vs `name_unseen=5,188`)
| Exp | Subgroup | n | Exact Acc | Adj ±1 | 3-Tier | Macro-F1 | MAE | QWK | Seen−Unseen Acc Gap |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | Name-seen | 1638 | 55.49% | 89.19% | 80.83% | 0.5449 | 0.5977 | 0.8247 | +5.15 pp |
| A | Name-unseen | 5188 | 50.35% | 85.00% | 75.83% | 0.5085 | 0.7016 | 0.7744 | — |
| B | Name-seen | 1638 | 54.46% | 88.83% | 81.68% | 0.5596 | 0.5836 | 0.8518 | +5.94 pp |
| B | Name-unseen | 5188 | 48.52% | 83.64% | 75.35% | 0.4874 | 0.7336 | 0.7617 | — |
| C1 | Name-seen | 1638 | 58.91% | 90.78% | 83.03% | 0.6048 | 0.5226 | 0.8633 | +6.16 pp |
| C1 | Name-unseen | 5188 | 52.76% | 87.24% | 77.91% | 0.5349 | 0.6388 | 0.8077 | — |
| C2 | Name-seen | 1638 | 57.75% | 90.72% | 82.48% | 0.5800 | 0.5452 | 0.8494 | +4.40 pp |
| C2 | Name-unseen | 5188 | 53.35% | 87.53% | 78.18% | 0.5418 | 0.6320 | 0.8070 | — |

### 6b. Canonical `product_name_key` Complement (`test_name_unseen=4,650` vs `rest=2,176`)
| Exp | Subgroup | n | Exact Acc | Adj ±1 | 3-Tier | Macro-F1 | MAE | QWK |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| A | Seen+Empty | 2176 | 54.04% | 87.96% | 79.78% | 0.5350 | 0.6314 | 0.8093 |
| A | Key-Unseen | 4650 | 50.43% | 85.10% | 75.74% | 0.5099 | 0.6978 | 0.7758 |
| B | Seen+Empty | 2176 | 53.58% | 87.68% | 80.61% | 0.5544 | 0.6066 | 0.8413 |
| B | Key-Unseen | 4650 | 48.24% | 83.57% | 75.12% | 0.4812 | 0.7402 | 0.7560 |
| C1 | Seen+Empty | 2176 | 57.77% | 90.12% | 82.22% | 0.5996 | 0.5432 | 0.8554 |
| C1 | Key-Unseen | 4650 | 52.58% | 87.14% | 77.70% | 0.5293 | 0.6426 | 0.8049 |
| C2 | Seen+Empty | 2176 | 56.89% | 89.75% | 81.71% | 0.5828 | 0.5634 | 0.8435 |
| C2 | Key-Unseen | 4650 | 53.25% | 87.61% | 78.04% | 0.5367 | 0.6335 | 0.8048 |

## 7. C1 vs. A & C1 vs. C2 Paired Comparisons and Holm Correction
- **C1 vs. A (Ingredients-Only):** Full Test Δ Acc = `+2.65 pp`, Δ Macro-F1 = `+0.0340`, Δ QWK = `+0.0346` (`p_raw=2.465e-07` vs E1 M1 / internal A: `2.465e-07`).
- **C1 vs. C2 (Separate Blocks vs Combined String):** Full Test Δ Acc = `-0.18 pp`, Δ Macro-F1 = `+0.0007` (`p_raw=6.872e-01`).

| Slice | Comparator | Comparison Type | Δ Acc (pp) | Δ Macro-F1 | Δ QWK | Raw McNemar p | Holm-Adjusted p |
|---|---|---|---:|---:|---:|---:|---:|
| Full Test | vs_E1_M1_A | same_family_controlled | +2.65 | +0.0340 | +0.0346 | 2.465e-07 | 4.930e-07 |
| Full Test | vs_E2_M1_B | same_family_controlled | +4.31 | +0.0469 | +0.0369 | 2.167e-16 | 8.668e-16 |
| Full Test | vs_E1_M6b_StrongestE1 | exploratory_cross_family | -0.82 | -0.0061 | -0.0207 | 1.926e-01 | 1.926e-01 |
| Full Test | vs_E2_M2_XGB | exploratory_cross_family | +7.65 | +0.0866 | +0.0999 | 5.340e-36 | 2.670e-35 |
| Full Test | vs_E2_M3_LaBSE_CORAL | exploratory_cross_family | +8.69 | +0.0946 | +0.0613 | 1.084e-38 | 6.504e-38 |
| Full Test | vs_E2_M4_LaBSE_SVD | exploratory_cross_family | +4.07 | +0.0426 | +0.0382 | 4.870e-11 | 1.461e-10 |
| Full Test | vs_E2_M5_MPNet | exploratory_cross_family | +9.16 | +0.0977 | +0.1078 | 6.167e-44 | 4.317e-43 |
| Key-Unseen (4,650) | vs_E1_M1_A | same_family_controlled | +2.15 | +0.0194 | +0.0290 | 7.164e-04 | 1.433e-03 |
| Key-Unseen (4,650) | vs_E2_M1_B | same_family_controlled | +4.37 | +0.0483 | +0.0489 | 2.346e-11 | 9.385e-11 |
| Key-Unseen (4,650) | vs_E1_M6b_StrongestE1 | exploratory_cross_family | -1.05 | -0.0182 | -0.0228 | 1.727e-01 | 1.727e-01 |
| Key-Unseen (4,650) | vs_E2_M2_XGB | exploratory_cross_family | +8.11 | +0.0929 | +0.1204 | 1.358e-25 | 6.789e-25 |
| Key-Unseen (4,650) | vs_E2_M3_LaBSE_CORAL | exploratory_cross_family | +9.61 | +0.0970 | +0.0877 | 1.310e-29 | 7.860e-29 |
| Key-Unseen (4,650) | vs_E2_M4_LaBSE_SVD | exploratory_cross_family | +4.56 | +0.0481 | +0.0540 | 5.156e-09 | 1.547e-08 |
| Key-Unseen (4,650) | vs_E2_M5_MPNet | exploratory_cross_family | +10.30 | +0.1114 | +0.1448 | 3.856e-35 | 2.699e-34 |

## 8. Organic-Cue & Missing-Modality Subgroups + Minority Grades
- **Organic/Bio Cues (`n=405` present vs `6421` absent on Test):** C1 Exact Acc present = `58.02%` vs absent = `53.99%`.
- **Empty-Modality Descriptive Subgroups (`<50` rows, underpowered):** Empty product name (`n=22`): C1 Acc `36.36%` vs A Acc `50.00%`. Empty ingredients count in test = `0`.
- **C1 Minority Grades:** `E` (`support=679`): P=`0.5559`, R=`0.5714`, F1=`0.5635`; `F` (`support=224`): P=`0.6936`, R=`0.5357`, F1=`0.6045`.

## 9. Approved Grid Deviation, Balanced Configurations Audit & LBFGS Sensitivity
- **Deviation Rationale (Option 1):** Under the original 8-config SAGA grid (`task-1114`), 6 balanced runs (`A 1.0/10.0`, `B 1.0/10.0`, `C1 0.1/1.0`) failed to converge after `max_iter=3000` (`~10–15 min` each), hitting the 70-minute stop at `C1 10.0 balanced`. All 16 balanced runs are excluded from selection and reported below by exact status (`5` converged, `6` failed to converge after `max_iter=3000`, `5` not run).

| Exp | C | Balanced Status | SAGA n_iter | Val Exact Acc | Val Macro-F1 |
|---|---:|---|---:|---:|---:|
| A | 0.01 | converged | 24 | 39.86% | 0.3837 |
| A | 0.1 | converged | 47 | 46.16% | 0.4602 |
| A | 1.0 | failed to converge after max_iter=3000 | 3000 | 49.52% | 0.4891 |
| A | 10.0 | failed to converge after max_iter=3000 | 3000 | 50.35% | 0.5108 |
| B | 0.01 | converged | 22 | 41.74% | 0.4106 |
| B | 0.1 | converged | 50 | 46.73% | 0.4700 |
| B | 1.0 | failed to converge after max_iter=3000 | 3000 | 49.44% | 0.4992 |
| B | 10.0 | failed to converge after max_iter=3000 | 3000 | 47.95% | 0.4829 |
| C1 | 0.01 | converged | 25 | 44.74% | 0.4377 |
| C1 | 0.1 | failed to converge after max_iter=3000 | 3000 | 51.93% | 0.5230 |
| C1 | 1.0 | failed to converge after max_iter=3000 | 3000 | 54.53% | 0.5565 |
| C1 | 10.0 | not run (stopped by the runtime guard) | — | — | — |
| C2 | 0.01 | not run (stopped by the runtime guard) | — | — | — |
| C2 | 0.1 | not run (stopped by the runtime guard) | — | — | — |
| C2 | 1.0 | not run (stopped by the runtime guard) | — | — | — |
| C2 | 10.0 | not run (stopped by the runtime guard) | — | — | — |

### Optional LBFGS Sensitivity Analysis (`class_weight='balanced'`, Validation-Only, 15m Cap)
| Exp | C | LBFGS Status | n_iter | Converged | Val Exact Acc | Val Macro-F1 | Val MAE | Time (s) |
|---|---:|---|---:|---|---:|---:|---:|---:|
| A | 1.0 | completed | 185 | True | 50.69% | 0.5158 | 0.6976 | 30.93 |
| B | 1.0 | completed | 145 | True | 50.00% | 0.5052 | 0.7200 | 6.11 |
| C1 | 1.0 | completed | 140 | True | 54.64% | 0.5580 | 0.6053 | 28.93 |
| C2 | 1.0 | completed | 145 | True | 54.44% | 0.5527 | 0.6222 | 32.05 |
