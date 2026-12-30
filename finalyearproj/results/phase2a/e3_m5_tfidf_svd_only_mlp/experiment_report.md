# Phase 2A — E3 / Model 5: TF-IDF/SVD-Only MLP Report

> **Scope & Interpretation Notice:** E3 M5 predicts existing Open Food Facts 7-class Eco-Grade labels (`A+..F`) strictly from `product_name_normalized` and `ingredients_normalized` using ONLY E3 M4's 256-dimensional compressed lexical Block C (zero LaBSE embeddings). It does not independently calculate environmental impact or perform lifecycle assessment (LCA).

## 1. Objective and Motivation
- Determine how much of E3 M4's predictive performance can be reproduced using ONLY Block C (four-block TF-IDF compressed via train-fitted 256-component TruncatedSVD + train-fitted StandardScaler) without Block A (joined LaBSE) or Block B (M6-F ingredient position-weighted LaBSE pooling).

## 2. Dataset and Approved Split Verification
- Primary split: `A_conservative` verified against `/Users/yugesh/Documents/AI/case study/finalyearproj/results/audit/checkpoint3_2/primary_split_approval.json`.
- All three SHA-256 hashes, row counts (`31,850` / `6,826` / `6,826`), zero row-ID overlap, and exact 7-class counts (`a-plus, a, b, c, d, e, f`) matched before and after training.

## 3. Feature Construction
- Input fields strictly restricted to `product_name_normalized` and `ingredients_normalized`.
- Four independent TF-IDF vectorizers matching E3 M4 (`min_df=2`, `max_df=1.0`, `sublinear_tf=True`, `strip_accents=None`, `lowercase=True`, `dtype=float64`, word `(1,2)`, char_wb `(3,5)`), horizontally concatenated in exact order `[name_word | name_char | ingredient_word | ingredient_char]`:
  - `name_word`: `15,373` | `name_char`: `40,064` | `ingredient_word`: `50,762` | `ingredient_char`: `86,200` -> **Total `192,399`** sparse features.

## 4. SVD Details and Explained Variance
- Train-fitted `TruncatedSVD(n_components=256, random_state=42)` -> **Cumulative Explained Variance = `31.53%`** (matches E3 M4's saved `31.53%` exactly).
- Vectorization: `5.32s` | SVD train fit+transform: `18.90s` | Val transform: `0.15s` | Test transform: `0.15s`.
- Dedicated cache saved to `/Users/yugesh/Documents/AI/case study/finalyearproj/data/cache/e3_m5_tfidf_svd` (E3 M4 did not persist raw SVD `.npy` or scaler files on disk; E3 M4 caches untouched).

## 5. Scaling Procedure
- Applied train-only `StandardScaler(with_mean=True, with_std=True)` matching E3 M4's verified Block C scaling (`svd_standardized=True` in E3 M4).
- Train raw SVD stats: mean=`0.00093`, std=`0.071493`, L2 norm mean=`1.101982`.
- Train scaled SVD stats: mean=`0.0`, std=`1.0`, L2 norm mean=`15.454711`.

## 6. Model Architecture
- `256 -> 512 -> 256 -> 7`, `ReLU`, `Dropout(0.4)`, `CrossEntropyLoss` only (no CORAL, no ordinal auxiliary loss, no class weights).

## 7. Training Configuration
- `Adam(lr=1e-3, weight_decay=1e-4)`, `batch_size=256`, `max_epochs=100`, early stopping on **validation macro-F1** (`patience=10`), best validation macro-F1 checkpoint saved per seed.

## 8. Runtime Details
- Total wall-clock elapsed: **`72.43s`** on `cpu` (well within 3,600s cap / 600s reserve).
- Feature prep & caching: `24.95s` | 5-seed training sum: `45.20s` | Post-freeze eval & save: `1.85s` | Peak RSS: `2667.5 MB`.

## 9. Completed and Failed Seed Information
- Completed seeds: **`5/5`** (`[0, 1, 2, 3, 4]`), failed seeds: `[]`.

## 10. Individual-Seed Results (Validation & Post-Freeze Test)
| Seed | Best Ep | Val Acc | Val Macro-F1 | Test Acc | Test Adj ±1 | Test 3-Tier | Test Macro-F1 | Test MAE | Test QWK | Test Log Loss | Test ECE | Fit (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 21 | 56.36% | 0.5794 | 55.24% | 89.33% | 79.97% | 0.5570 | 0.5858 | 0.8343 | 1.1134 | 0.0735 | 8.93 |
| 1 | 29 | 56.33% | 0.5794 | 54.91% | 89.23% | 80.05% | 0.5494 | 0.5883 | 0.8322 | 1.1306 | 0.0828 | 11.14 |
| 2 | 17 | 56.93% | 0.5825 | 55.58% | 89.99% | 80.65% | 0.5607 | 0.5779 | 0.8335 | 1.0956 | 0.0552 | 7.75 |
| 3 | 26 | 56.09% | 0.5758 | 54.73% | 88.81% | 80.41% | 0.5504 | 0.5965 | 0.8325 | 1.1087 | 0.0832 | 10.27 |
| 4 | 15 | 56.27% | 0.5773 | 54.85% | 89.33% | 80.25% | 0.5562 | 0.5894 | 0.8372 | 1.0845 | 0.0600 | 7.11 |
- **Individual-Seed Mean ± Std (Test):** Exact Acc `55.06% ± 0.35%` | Macro-F1 `0.5547 ± 0.0047` | QWK `0.8339 ± 0.0020` | MAE `0.5876 ± 0.0067`.

## 11. Ensemble Test Results (5-Seed Probability Ensemble) with 95% Bootstrap CIs
- **Exact Accuracy:** 56.59% [55.24%, 57.74%]
- **Adjacent Accuracy (±1):** 89.79% [89.03%, 90.45%]
- **Three-Tier Accuracy:** 80.82% [79.87%, 81.76%]
- **Macro-F1:** 0.5722 [0.5574, 0.5853] | **Weighted-F1:** `0.5659`
- **Ordinal MAE:** 0.5683 [0.5504, 0.5872] | **QWK:** `0.8386` | **Off-by-≥2:** `10.21%`
- **Log Loss:** 1.0453 [1.0215, 1.0692] | **Brier Score:** 0.5544 [0.5439, 0.5654] | **ECE:** 0.0390 [0.0305, 0.0527]

## 12. Per-Grade Performance (Ensemble, `n=6,826`)
| Grade | Support | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| A+ | 1081 | 0.6879 | 0.6605 | 0.6739 |
| A | 1229 | 0.5568 | 0.5541 | 0.5555 |
| B | 1327 | 0.5510 | 0.4883 | 0.5178 |
| C | 1209 | 0.5171 | 0.5633 | 0.5392 |
| D | 1077 | 0.5272 | 0.5497 | 0.5382 |
| E | 679 | 0.5697 | 0.6141 | 0.5911 |
| F | 224 | 0.5991 | 0.5804 | 0.5896 |

## 13. Confusion Matrix
- Saved to `confusion_matrix_7class.png` and `e3_m5_summary.json`.

## 14. Canonical Seen / Unseen Results (`product_name_key`)
| Partition | Rows | Exact Acc | Adj ±1 | 3-Tier | Macro-F1 | MAE | QWK |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full Test | 6,826 | 56.59% | 89.79% | 80.82% | 0.5722 | 0.5683 | 0.8386 |
| Canonical Unseen | 4,650 | 55.29% | 88.95% | 79.59% | 0.5529 | 0.5966 | 0.8216 |
| Seen + Empty | 2,176 | 59.38% | 91.59% | 83.46% | 0.6098 | 0.5078 | 0.8729 |
- Disjoint & complete verification: `(1292 + 2571) / 6826 = 3863 / 6826` (`verified=True`).

## 15. Organic-Cue Subgroup Results
- Reused E3 M4 `has_organic_cue` / `ORGANIC_CUE_TERMS` on `product_name_normalized` (descriptive subgroup only; not certification proof).
- **Cue-Present (`n=405`):** Exact Acc `66.17%`, Macro-F1 `0.4469`, QWK `0.8689`.
- **Cue-Absent (`n=6421`):** Exact Acc `55.99%`, Macro-F1 `0.5677`, QWK `0.8330`.

## 16. Missing-Modality Subgroup Results
- **Empty `product_name_normalized` (`n=22`, descriptive only):** Exact Acc `54.55%`, Adj ±1 `90.91%`, Macro-F1 `0.5023`, QWK `0.8383`.
- **Empty `ingredients_normalized` (`n=0`, descriptive only):** Zero test rows in this subgroup.

## 17, 18 & 19. Statistical Comparisons (E3 M4 Primary + E3 M1 & E1 M4 Contextual) & Holm Families
- **Comparator Verification Note:** Verified from results/phase2a/e1_m4_labse_softmax/predictions/test/m4_seed{0..4}.parquet: 51.76% is the 5-seed probability-averaged ensemble exact accuracy; the 5-seed individual-seed mean is 50.70% (Seed 0 = 50.47%). E3 M1 C1 is a deterministic single model (`54.23%`). E3 M4 completed `5/5` seeds.

### Family 1: Full Test Set Ensemble Comparisons (`n=6,826`, 3 Hypotheses)
| Comparison | Comp Acc | Δ Acc (pp) [95% Paired CI] | Δ Macro-F1 | Δ Adj ±1 (pp) | Δ MAE | Δ QWK | Raw p | Holm p | Sig |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| Primary: M5 (5-seed ensemble) vs M4 (5-seed ensemble) | 57.65% | -1.05 [-1.74, -0.37] | -0.0127 | -0.70 | +0.0258 | -0.0130 | 4.442e-03 | 4.442e-03 | True |
| Deterministic single model vs M5 ensemble (5-seed) | 54.23% | +2.36 [+1.23, +3.44] | +0.0197 | +1.70 | -0.0426 | +0.0171 | 3.047e-05 | 6.094e-05 | True |
| Contextual (ingredients-only): M5 (5-seed ensemble) vs E1 M4 (5-seed probability ensemble; 5-seed individual mean = 50.70%) | 51.76% | +4.83 [+3.54, +6.12] | +0.0507 | +0.48 | -0.0595 | +0.0205 | 3.180e-14 | 9.541e-14 | True |

### Family 2: Canonical Unseen Ensemble Comparisons (`n=4,650`, 3 Hypotheses, Separate Holm Family)
| Comparison | Comp Unseen Acc | Δ Acc (pp) [95% Paired CI] | Δ Macro-F1 | Δ MAE | Δ QWK | Raw p | Holm p | Sig |
|---|---:|---|---:|---:|---:|---:|---:|---|
| Primary: M5 (5-seed ensemble) vs M4 (5-seed ensemble) | 56.19% | -0.90 [-1.78, -0.02] | -0.0134 | +0.0256 | -0.0158 | 4.894e-02 | 4.894e-02 | True |
| Deterministic single model vs M5 ensemble (5-seed) | 52.58% | +2.71 [+1.35, +4.04] | +0.0236 | -0.0460 | +0.0167 | 1.325e-04 | 2.649e-04 | True |
| Contextual (ingredients-only): M5 (5-seed ensemble) vs E1 M4 (5-seed probability ensemble) | 50.45% | +4.84 [+3.38, +6.34] | +0.0388 | -0.0578 | +0.0178 | 3.296e-10 | 9.888e-10 | True |

### Family 3: Seed-0 Full Test Comparisons (`n=6,826`, 3 Hypotheses, Separate Holm Family)
| Comparison | M5 Seed-0 Acc | Comp Acc | Δ Acc (pp) [95% Paired CI] | Raw p | Holm p | Sig |
|---|---:|---:|---|---:|---:|---|
| Matched single-seed: M5 seed 0 vs M4 seed 0 | 55.24% | 55.95% | -0.70 [-1.60, +0.26] | 1.624e-01 | 1.716e-01 | False |
| Deterministic single model vs M5 seed 0 | 55.24% | 54.23% | +1.01 [-0.12, +2.11] | 8.580e-02 | 1.716e-01 | False |
| Contextual matched single-seed: M5 seed 0 vs E1 M4 seed 0 | 55.24% | 50.47% | +4.78 [+3.52, +6.14] | 5.423e-13 | 1.627e-12 | True |

## 20. Error Analysis (Ensemble, `n=6,826`)
- Total incorrect: `2,963` (`43.41%`).
- Within ±1 grade: `2,266` (`76.48%` of errors).
- Off by ≥2 grades: `697` (`10.21%` of test); off by ≥3 grades: `152` (`2.23%` of test).

## 21. Limitations
- Predicts Open Food Facts Eco-Grade labels from text only; does not measure lifecycle environmental impact, packaging, origin, or certifications.
- Compressing 192,399 sparse lexical features to 256 SVD dimensions retains 31.53% variance; any gap vs E3 M4 reflects both SVD compression and/or complementary LaBSE semantic information.

## 22. Research Interpretation and Conclusion
- On Full Test (`6,826`), E3 M5 achieves `56.59%` (`Δ vs E3 M4 = -1.05 pp`, Holm `p=4.442e-03`; `Δ vs E3 M1 C1 = +2.36 pp`, Holm `p=6.094e-05`).
- On Canonical Unseen (`4,650`), E3 M5 achieves `55.29%` (`Δ vs E3 M4 = -0.90 pp`, Holm `p=4.894e-02`).
- Comparing M5 against both E3 M4 and full-sparse E3 M1 C1 separates lexical SVD compression behavior from the additional gain provided by combining LaBSE semantic representations with TF-IDF/SVD in E3 M4.

## 23. Reproducibility and Integrity Checks
- Post-training split SHA-256 re-verification: `all_matched=True`.
- Exact paths: script `finalyearproj/src/models/train_e3_m5_tfidf_svd_only_mlp.py`, cache `/Users/yugesh/Documents/AI/case study/finalyearproj/data/cache/e3_m5_tfidf_svd`, outputs `finalyearproj/results/phase2a/e3_m5_tfidf_svd_only_mlp/`.
