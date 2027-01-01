# Phase 2A — E4-A: Complete Multi-Feature Eco-Grade Prediction Using E3 M4 (Without Stage 1)

> **Research Framing:** E4-A is **metadata-assisted Eco-Grade prediction using formula-related inputs**. Packaging and category are directly related to inputs used in the official Open Food Facts Eco-Score calculation (Agribalyse base category score and packaging malus). High predictive accuracy does **not** constitute independent estimation of environmental impact or lifecycle assessment (LCA).

## 1. Executive Summary
- **Model:** `E4_A_Complete_MultiFeature_E3M4_Without_Stage1` (`2208-d -> 512 -> 256 -> 7`, ReLU, Dropout `0.4`, CrossEntropyLoss, unchanged E3 M4 architecture & training protocol).
- **Completed Seeds:** `5/5` (`[0, 1, 2, 3, 4]`), reported as **5-Seed Probability Ensemble**.
- **Full Test (`n=6,826`) Ensemble:** Exact Acc **61.56% [60.45%, 62.66%]**, Adj ±1 **92.16% [91.56%, 92.81%]**, 3-Tier **83.43% [82.54%, 84.30%]**, Macro-F1 **0.6173 [0.6046, 0.6302]**, Weighted-F1 **`0.6160`**, MAE **0.4826 [0.4663, 0.4981]**, QWK **`0.8698`**, Off-by-≥2 **`7.84%`**, Log Loss **0.9820 [0.9534, 1.0098]**, Brier **0.5170 [0.5040, 0.5295]**, ECE **0.0650 [0.0556, 0.0770]**.
- **Side-by-Side Full Test (`n=6,826`):** Category-Only Lookup `48.07%` | E3 M4 (5-Seed) `57.65%` | **E4-A (5-Seed) `61.56%`** (Δ vs E3 M4: `+3.91 pp`, Holm p = `2.184e-13`).
- **Side-by-Side Canonical Unseen (`n=4,650`):** Category-Only Lookup `46.90%` | E3 M4 (5-Seed) `56.19%` | **E4-A (5-Seed) `60.37%`** (Δ vs E3 M4: `+4.17 pp`, Holm p = `3.402e-10`).

## 2. Split Protection, Allow-List, Deny-List & Leakage Audit
- Approved Strategy A (`A_conservative`: `31,850` / `6,826` / `6,826` = `45,502`) SHA-256 hashes verified identically against `/Users/yugesh/Documents/AI/case study/finalyearproj/results/audit/checkpoint3_2/primary_split_approval.json`.
- Permitted input columns (22): `product_name_normalized, ingredients_normalized, packaging_model_text, energy-kcal_100g_validated, proteins_100g_validated, fat_100g_validated, saturated-fat_100g_validated, carbohydrates_100g_validated, sugars_100g_validated, fiber_100g_validated, salt_100g_validated, fruits-vegetables-legumes_100g_validated, energy-kcal_100g_missing, proteins_100g_missing, fat_100g_missing, saturated-fat_100g_missing, carbohydrates_100g_missing, sugars_100g_missing, fiber_100g_missing, salt_100g_missing, fruits-vegetables-legumes_100g_missing, main_category_en`.
- Explicitly excluded / denied columns verified absent from model inputs: `labels_en`, `origins_en`, `manufacturing_places`, `nova_group`, `brands`, `nutriscore_grade`, `environmental_score_score`, `environmental_score_grade`, `categories_en`, `code`/barcode, and all provenance/grouping IDs.
- Phase 1 `NutritionPreprocessor` verified: `fit_split='train'`, `n_fit_rows=31850`, `train_row_ids_sha256=414cffa79ea5ee8a992d772143b6db4e66d0578be4e9f9c38815520d354493cd` (exact match), `target_used=False`.

## 3. Feature Blocks, Concatenation Order & Scale Audit (Train Split)
- **Concatenation Order:** `[Block A: Joined LaBSE (768) | Block B: M6-F Ing Pooling LaBSE (768) | Block C: 4-Block Text TF-IDF SVD Std (256) | Block D: Packaging TF-IDF SVD Std (64) | Block E: Phase 1 Nutrition (18) | Block F: Category One-Hot (334)]` -> **Total `2208-d`**.

| Block | Raw Dim | Final Dim | Mean | Std | Min | Max | L2 Norm Mean ± Std | Scaling / Notes |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Block A — Joined LaBSE | 768 | 768 | -0.01605 | 0.03232 | -0.1343 | 0.0947 | 1.0000 ± 0.0000 | L2-normalized frozen LaBSE (unchanged from E3 M4) |
| Block B — M6-F Ingredient Pooling LaBSE | 768 | 768 | -0.01230 | 0.02390 | -0.1715 | 0.1136 | 0.7381 ± 0.0994 | 1/i position-weighted pooling (unchanged from E3 M4) |
| Block C — 4-Block Text TF-IDF SVD | 192399 | 256 | 0.00000 | 1.00000 | -8.2936 | 12.8181 | 15.4547 ± 4.1415 | Train-only StandardScaler (unchanged from E3 M4) |
| Block D — Packaging TF-IDF SVD | 3349 | 64 | -0.00000 | 1.00000 | -8.3583 | 15.9884 | 7.4004 ± 3.0387 | Train-only StandardScaler on 64-d SVD |
| Block E — Phase 1 Nutrition | 18 | 18 | 0.01227 | 0.71562 | -1.5106 | 51.5046 | 2.7539 ± 1.2793 | Reused Phase 1 NutritionPreprocessor (9 train-StandardScaled + 9 binary flags) |
| Block F — Category One-Hot | 4882 | 334 | 0.00299 | 0.05464 | 0.0000 | 1.0000 | 1.0000 ± 0.0000 | Unscaled binary one-hot (exact row L2 norm = 1.0) |

## 4. Per-Seed Validation & Post-Freeze Test Results
| Seed | Best Ep | Val Acc | Val Macro-F1 | Val QWK | Test Acc | Test Adj ±1 | Test 3-Tier | Test Macro-F1 | Test MAE | Test QWK | Test LogLoss | Fit (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 13 | 60.01% | 0.6071 | 0.8635 | 59.41% | 91.31% | 82.93% | 0.5963 | 0.5163 | 0.8561 | 1.1178 | 9.24 |
| 1 | 15 | 59.84% | 0.6060 | 0.8610 | 59.01% | 91.00% | 82.61% | 0.5958 | 0.5221 | 0.8574 | 1.1700 | 9.79 |
| 2 | 9 | 60.12% | 0.6086 | 0.8642 | 60.18% | 91.53% | 83.43% | 0.6063 | 0.5048 | 0.8630 | 1.0366 | 7.36 |
| 3 | 17 | 59.46% | 0.6072 | 0.8617 | 59.01% | 91.33% | 82.73% | 0.5970 | 0.5163 | 0.8621 | 1.2009 | 10.61 |
| 4 | 9 | 59.45% | 0.6074 | 0.8620 | 58.47% | 90.92% | 81.51% | 0.5878 | 0.5306 | 0.8517 | 1.0601 | 7.37 |

## 5. Final Ensemble Per-Class Test Metrics (5-Seed Probability Ensemble)
| Grade | Support | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| A+ | 1081 | 0.7144 | 0.6735 | 0.6933 |
| A | 1229 | 0.6083 | 0.6469 | 0.6270 |
| B | 1327 | 0.6248 | 0.5772 | 0.6001 |
| C | 1209 | 0.5716 | 0.6203 | 0.5950 |
| D | 1077 | 0.5598 | 0.5692 | 0.5645 |
| E | 679 | 0.6373 | 0.6082 | 0.6225 |
| F | 224 | 0.6256 | 0.6116 | 0.6185 |

## 6. Primary Statistical Comparisons (Paired McNemar + Separate Holm Corrections)
### Full Test Family (`n=6,826`)
| Comparison | Type | E4-A Acc | Comp Acc | Δ Acc (pp) | Δ Macro-F1 | Δ MAE | Δ QWK | Discordant (E4A✓ / Comp✓) | Raw p | Holm p | Sig (α=0.05) |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---|
| E4-A (5-Seed Ens) vs E3 M4 (5-Seed Ens) | `primary_ensemble_vs_ensemble` | 61.56% | 57.65% | +3.91 | +0.0324 | -0.0599 | +0.0182 | 779 / 512 | 1.092e-13 | 2.184e-13 | True |
| E4-A (Seed 0) vs E3 M4 (Seed 0) | `primary_seed0_vs_seed0` | 59.41% | 55.95% | +3.46 | +0.0288 | -0.0517 | +0.0139 | 950 / 714 | 7.915e-09 | 7.915e-09 | True |
| E4-A (5-Seed Ens) vs Category-Only Lookup (Deterministic) | `secondary_ensemble_vs_deterministic_not_seed_matched` | 61.56% | 48.07% | +13.49 | +0.1226 | -0.2476 | +0.1005 | 1672 / 751 | 6.900e-80 | 2.070e-79 | True |

### Canonical Unseen Product-Name Family (`n=4,650`)
| Comparison | Type | E4-A Acc | Comp Acc | Δ Acc (pp) | Δ Macro-F1 | Δ MAE | Δ QWK | Discordant (E4A✓ / Comp✓) | Raw p | Holm p | Sig (α=0.05) |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---|
| E4-A (5-Seed Ens) vs E3 M4 (5-Seed Ens) | `primary_ensemble_vs_ensemble` | 60.37% | 56.19% | +4.17 | +0.0352 | -0.0686 | +0.0230 | 557 / 363 | 1.701e-10 | 3.402e-10 | True |
| E4-A (Seed 0) vs E3 M4 (Seed 0) | `primary_seed0_vs_seed0` | 58.45% | 54.43% | +4.02 | +0.0343 | -0.0662 | +0.0219 | 674 / 487 | 4.496e-08 | 4.496e-08 | True |
| E4-A (5-Seed Ens) vs Category-Only Lookup (Deterministic) | `secondary_ensemble_vs_deterministic_not_seed_matched` | 60.37% | 46.90% | +13.46 | +0.1218 | -0.2546 | +0.1079 | 1173 / 547 | 1.816e-52 | 5.449e-52 | True |

## 7. Required Test Subgroup Evaluation (E4-A vs E3 M4 Ensemble)
| Subgroup | n | Descriptive Only (<50) | E4-A Acc | E3 M4 Acc | Δ Acc (pp) | E4-A Macro-F1 | E3 M4 Macro-F1 | E4-A QWK |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| 1. Full test set | 6,826 | No | 61.56% | 57.65% | +3.91 | 0.6173 | 0.5849 | 0.8698 |
| 2. Canonical unseen product-name | 4,650 | No | 60.37% | 56.19% | +4.17 | 0.6015 | 0.5663 | 0.8603 |
| 3. Seen + empty product-name | 2,176 | No | 64.11% | 60.75% | +3.35 | 0.6500 | 0.6230 | 0.8891 |
| 4. Organic-cue-present | 405 | No | 69.88% | 65.93% | +3.95 | 0.4920 | 0.4444 | 0.8719 |
| 5. Organic-cue-absent | 6,421 | No | 61.03% | 57.13% | +3.91 | 0.6131 | 0.5812 | 0.8662 |
| 6. Empty-name | 22 | Yes | 54.55% | 54.55% | +0.00 | 0.5054 | 0.5229 | 0.8491 |
| 7. Empty-ingredient | 0 | Yes | N/A | N/A | N/A | N/A | N/A | N/A |
| 8. Missing-packaging | 0 | Yes | N/A | N/A | N/A | N/A | N/A | N/A |
| 9. Missing-nutrition (all 4 core) | 48 | Yes | 47.92% | 35.42% | +12.50 | 0.3773 | 0.3461 | 0.2816 |
| 9b. Missing-fiber (reported separately) | 893 | No | 61.03% | 54.87% | +6.16 | 0.5820 | 0.5242 | 0.8308 |
| 10. Missing-category | 0 | Yes | N/A | N/A | N/A | N/A | N/A | N/A |

## 8. Seed-0 Validation-Only Feature-Group Ablation (Separate 30-Min Budget)
- Completed `8/8` configurations (`all_8_completed=True`) in `64.91s` (validation only; test set never touched).

| Configuration | Dim | Best Ep | Val Exact Acc | Val Adj ±1 | Val 3-Tier | Val Macro-F1 | Val MAE | Val QWK | Fit (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E3 M4 baseline | 1792 | 11 | 56.56% | 90.24% | 81.31% | 0.5812 | 0.5557 | 0.8513 | 8.11 |
| E3 M4 + packaging | 1856 | 8 | 57.95% | 90.11% | 81.92% | 0.5901 | 0.5429 | 0.8530 | 6.80 |
| E3 M4 + nutrition | 1810 | 10 | 57.50% | 91.05% | 81.75% | 0.5859 | 0.5382 | 0.8579 | 7.43 |
| E3 M4 + category | 2126 | 11 | 57.97% | 91.31% | 82.30% | 0.5936 | 0.5294 | 0.8608 | 8.15 |
| Full E4-A minus packaging | 2144 | 15 | 57.90% | 91.18% | 81.88% | 0.5942 | 0.5322 | 0.8589 | 9.63 |
| Full E4-A minus nutrition | 2190 | 11 | 59.27% | 91.22% | 82.99% | 0.6060 | 0.5151 | 0.8631 | 8.35 |
| Full E4-A minus category | 1874 | 8 | 58.73% | 90.49% | 82.46% | 0.5983 | 0.5294 | 0.8576 | 6.77 |
| Full E4-A | 2208 | 13 | 60.01% | 91.03% | 83.15% | 0.6071 | 0.5097 | 0.8635 | 8.97 |

## 9. Bootstrap & Runtime Provenance
- **Bootstrap Protocol Reused:** `n_resamples=1000`, `seed=42`, 95% percentile CI (source: `src/models/train_e3_m4_labse_ingredient_pooling_tfidf_svd_mlp.py` and `results/phase2a/e3_m4_labse_ingredient_pooling_tfidf_svd_mlp/metrics/bootstrap_cis.json`).
- **Main Run Runtime:** `75.95s` on `cpu` (feature prep `29.16s`, 5-seed training `44.37s`, post-freeze eval `1.50s`, category baseline `0.06s`), Peak RSS `4377.4 MB`.
- **Separate Ablation Runtime:** `64.91s` (within `1800s` budget).
