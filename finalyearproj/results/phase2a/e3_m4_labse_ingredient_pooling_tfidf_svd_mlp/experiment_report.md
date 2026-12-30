# Phase 2A — E3 / Model 4: Combined LaBSE + Ingredient Position-Weighted Pooling + TF-IDF/SVD MLP

> **Scope & Interpretation Notice:** E3 M4 predicts existing Open Food Facts 7-class Eco-Grade labels (`A+..F`) strictly from `product_name_normalized` and `ingredients_normalized` on the approved Strategy A (`A_conservative`: `31,850` / `6,826` / `6,826`) split. Text-based predictions do not independently calculate environmental impact or perform lifecycle assessment (LCA).

## 1. Executive Summary
- **Model:** `E3_M4_LaBSE_IngredientPooling_TFIDF_SVD_MLP` (`[Block A: 768-d joined LaBSE | Block B: 768-d M6-F position-weighted ingredient LaBSE | Block C: 256-d 4-block TF-IDF TruncatedSVD]` = `1,792-d`, Softmax-only MLP `1792 -> 512 -> 256 -> 7`).
- **Completed Seeds:** `5/5` (`[0, 1, 2, 3, 4]`), reported as **5-Seed Probability Ensemble**.
- **Full Test (`n=6,826`) Ensemble:** Exact Acc **57.65% [56.31%, 58.82%]**, Adj ±1 **90.49% [89.82%, 91.18%]**, 3-Tier **81.66% [80.72%, 82.57%]**, Macro-F1 **0.5849 [0.5701, 0.5982]**, MAE **0.5425 [0.5258, 0.5611]**, QWK **0.8516**, Log Loss **1.0455 [1.0202, 1.0706]**, Brier **0.5534 [0.5425, 0.5649]**, ECE **0.0575 [0.0475, 0.0685]**.
- **Canonical Seen/Unseen (`product_name_key`):** Unseen (`4,650`) Exact Acc `56.19%` vs Seen+Empty (`2,176`) `60.75%` (exact partition identity verified: `True`).
- **Main Run Runtime (excluding separate embedding prep):** `121.96s` on `cpu` (Peak RSS `3675.1 MB`).

## 2. Dataset & Split Verification
- Strategy: `A_conservative` verified against `/Users/yugesh/Documents/AI/case study/finalyearproj/results/audit/checkpoint3_2/primary_split_approval.json`.
- All three SHA-256 hashes, row counts (`31,850` / `6,826` / `6,826`), row-ID uniqueness/disjointness (`0` overlap), and 7-class grade counts matched exactly.
- Input columns strictly limited to `product_name_normalized` and `ingredients_normalized`.

## 3. Cache Provenance & Embedding Preparation
- **Block A (Joined-Text LaBSE):** Dedicated cache at `/Users/yugesh/Documents/AI/case study/finalyearproj/data/cache/embeddings/LaBSE/e3_m4_joined_text`, encoder `sentence-transformers/LaBSE` (rev `836121a0533e5664b21c7aacc5d22951f2b8b25b`), `max_seq_length=256`, `768-d`, `normalize_embeddings=True`, `float32`, `preprocessing_version=e3_m4_joined_v1`. All 13 integrity checks (text SHA-256, row-ID SHA-256, cache key, file SHA-256, unit norms, finiteness) passed on all 3 splits.
- **Block B (M6-F Position-Weighted Ingredient Pooling):** Reused verified cache at `/Users/yugesh/Documents/AI/case study/finalyearproj/data/cache/m6a_individual_ingredients_labse` without modification. Spot-check recomputation against `unique_embeddings.npy` matched with max abs diff `<= 0.00e+00`.

## 4. Block A Joined-Text Construction & Truncation Audit
- Format (`e3_m4_joined_v1`): `product name: {product_name_normalized} ingredients: {ingredients_normalized}` when product name is non-empty; `ingredients: {ingredients_normalized}` when product name is empty.

| Split | Rows | Truncated (>256 tok) | % Truncated | Median Tok | Mean Tok | P95 Tok | Max Tok | Mean Ing Chars (Trunc vs Non-Trunc) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| train | 31,850 | 121 | 0.38% | 59 | 71.0 | 156 | 1667 | 1065 vs 181 |
| validation | 6,826 | 5 | 0.07% | 35 | 48.3 | 129 | 435 | 1119 vs 110 |
| test | 6,826 | 13 | 0.19% | 34 | 48.5 | 128 | 579 | 950 vs 110 |
- **Total Truncated:** `139 / 45,502` (`0.31%`). Truncation disproportionately affects products with long ingredient lists, cutting off tail ingredients (often minor additives, preservatives, or sub-ingredients), which Block B (individual-ingredient pooling) and Block C (full-list TF-IDF) remain able to see.

## 5. Block B Ingredient Parsing & Position-Weighted Pooling
- Reused `parse_ingredients` and `pool_position_weighted` from `src/models/m6a_ingredient_features.py`: `93,369` unique ingredient strings across `307,452` occurrences, `0` empty/invalid parses across all 45,502 rows.
- Original ingredient order strictly preserved (no alphabetical sorting); weights `w_i = 1 / i` for `i = 1..n`, normalized by `sum(w_i)`. Ingredient rank is a listing-order proxy, not measured physical quantity.

## 6. Block C TF-IDF Dimensions & SVD Results
- **Configuration:** `E3_M1_C1_uncapped_primary` (`used_fallback=False`).
- **Block Dimensions (`[name_word | name_char | ingredient_word | ingredient_char]`):** `name_word=15,373`, `name_char=40,064`, `ingredient_word=50,762`, `ingredient_char=86,200` -> **Total `192,399`** sparse features (`nnz=13,345,443`, `152.85 MB`).
- **TruncatedSVD (train-fitted only):** `n_components=256`, **Cumulative Explained Variance = `31.53%`** (top-10 EVR: `[0.006295, 0.00988, 0.008354, 0.007089, 0.006312]`).
- **Timing:** Vectorization `5.85s` | SVD train fit+transform `26.87s` | Val transform `0.21s` | Test transform `0.20s`.

## 7. Feature-Scale Statistics (Train Split)
| Block | Mean | Std | Min | Max | L2 Norm Mean ± Std |
|---|---:|---:|---:|---:|---:|
| Block A (Joined LaBSE, 768) | -0.01605 | 0.03232 | -0.1343 | 0.0947 | 1.0000 ± 0.0000 |
| Block B (Ing Pos-Weighted LaBSE, 768) | -0.01230 | 0.02390 | -0.1715 | 0.1136 | 0.7381 ± 0.0994 |
| Block C Raw (TF-IDF SVD, 256) | 0.00093 | 0.07149 | -0.9319 | 1.0749 | 1.1020 ± 0.3072 |
- **SVD Standardization Decision (`svd_standardized=True`):** Raw SVD scale differed substantially from LaBSE blocks (std_ratio=2.544, norm_ratio=1.268, threshold=2.0); applied train-only StandardScaler to Block C.

## 8. Architecture & Training Configuration
- MLP: `1792 -> 512 -> 256 -> 7`, ReLU, Dropout `0.4`, CrossEntropyLoss only (no CORAL / ordinal auxiliary loss).
- Optimizer: `Adam(lr=1e-3, weight_decay=1e-4)`, `batch_size=256`, `max_epochs=100`, early stopping on **validation macro-F1** (`patience=10`), best validation macro-F1 checkpoint saved per seed.

## 9. Per-Seed Validation Results
| Seed | Best Epoch | Stopped Epoch | Val Exact Acc | Val Macro-F1 | Val MAE | Val QWK | Val Log Loss | Fit (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 11 | 21 | 56.56% | 0.5812 | 0.5557 | 0.8513 | 1.1140 | 8.31 |
| 1 | 15 | 25 | 56.43% | 0.5789 | 0.5546 | 0.8513 | 1.1359 | 9.12 |
| 2 | 10 | 20 | 56.52% | 0.5812 | 0.5549 | 0.8532 | 1.0954 | 7.36 |
| 3 | 20 | 30 | 56.74% | 0.5828 | 0.5554 | 0.8504 | 1.1788 | 10.90 |
| 4 | 14 | 24 | 56.91% | 0.5846 | 0.5459 | 0.8559 | 1.1339 | 9.43 |

## 10. Per-Seed Test Results (Evaluated Strictly Post-Freeze)
| Seed | Test Exact Acc | Adj ±1 | 3-Tier | Macro-F1 | Weighted-F1 | MAE | QWK | Off-by-≥2 | Log Loss | Brier | ECE |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 55.95% | 89.98% | 80.84% | 0.5675 | 0.5592 | 0.5680 | 0.8422 | 10.02% | 1.1082 | 0.5716 | 0.0834 |
| 1 | 55.57% | 89.76% | 80.28% | 0.5614 | 0.5565 | 0.5730 | 0.8408 | 10.24% | 1.1424 | 0.5833 | 0.1036 |
| 2 | 55.57% | 89.61% | 80.69% | 0.5659 | 0.5541 | 0.5769 | 0.8405 | 10.39% | 1.0889 | 0.5696 | 0.0688 |
| 3 | 54.97% | 89.04% | 80.06% | 0.5557 | 0.5499 | 0.5873 | 0.8356 | 10.96% | 1.1872 | 0.5939 | 0.1253 |
| 4 | 55.19% | 90.05% | 80.47% | 0.5607 | 0.5529 | 0.5750 | 0.8401 | 9.95% | 1.1377 | 0.5860 | 0.1071 |

## 11. Final Ensemble Test Results (5-Seed Probability Ensemble) with 95% Bootstrap CIs
- **Exact Accuracy:** 57.65% [56.31%, 58.82%]
- **Adjacent Accuracy (±1):** 90.49% [89.82%, 91.18%]
- **Three-Tier Accuracy:** 81.66% [80.72%, 82.57%]
- **Macro-F1:** 0.5849 [0.5701, 0.5982] | **Weighted-F1:** `0.5769`
- **Ordinal MAE:** 0.5425 [0.5258, 0.5611] | **QWK:** `0.8516` | **Off-by-≥2:** `9.51%`
- **Log Loss:** 1.0455 [1.0202, 1.0706] | **Brier Score:** 0.5534 [0.5425, 0.5649] | **ECE:** 0.0575 [0.0475, 0.0685]

| Grade | Support | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| A+ | 1081 | 0.7025 | 0.6707 | 0.6862 |
| A | 1229 | 0.5656 | 0.5509 | 0.5581 |
| B | 1327 | 0.5650 | 0.5109 | 0.5366 |
| C | 1209 | 0.5278 | 0.5724 | 0.5492 |
| D | 1077 | 0.5229 | 0.5729 | 0.5467 |
| E | 679 | 0.5878 | 0.6112 | 0.5993 |
| F | 224 | 0.6550 | 0.5848 | 0.6179 |

## 12. Canonical Seen / Unseen Product-Name Results (`product_name_key`)
| Partition | Rows | Exact Acc | Adj ±1 | 3-Tier | Macro-F1 | MAE | QWK | Log Loss | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Full Test | 6,826 | 57.65% | 90.49% | 81.66% | 0.5849 | 0.5425 | 0.8516 | 1.0455 | 0.0575 |
| Canonical Unseen | 4,650 | 56.19% | 89.57% | 80.26% | 0.5663 | 0.5710 | 0.8374 | 1.0786 | 0.0556 |
| Seen + Empty | 2,176 | 60.75% | 92.46% | 84.65% | 0.6230 | 0.4816 | 0.8808 | 0.9748 | 0.0685 |
- **Exact Partition Check:** `(1322 + 2613) / 6826 = 3935 / 6826` (`verified=True`).

## 13. Organic-Cue Subgroup Results
- Reused `ORGANIC_CUE_TERMS` / `has_organic_cue` from E3 M1/M3 (descriptive subgroup analysis only).
- **Cue-Present (`n=405`):** Exact Acc `65.93%`, Macro-F1 `0.4444`, QWK `0.8689`.
- **Cue-Absent (`n=6421`):** Exact Acc `57.13%`, Macro-F1 `0.5812`, QWK `0.8470`.

## 14. Missing-Modality Analysis
- Empty `product_name_normalized`: Train `228`, Validation `32`, Test `22` (represented in Block A as `ingredients: {ingredients_normalized}`; all rows retained).
- Empty `ingredients_normalized`: `0` across all three splits; `0` invalid parses in Block B; `0` rows excluded.

## 15 & 16. Comparisons & Statistical Significance (Paired McNemar + Holm)
### Full Test Set (`n=6,826`, Ensemble vs Comparator)
| Comparator | Type | Comp Acc | Δ Acc (pp) | Comp Adj ±1 | Comp 3-Tier | Comp Macro-F1 | Comp MAE | Comp QWK | Raw p | Holm p | Sig (α=0.05) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| E1 M4 — Ingredients LaBSE Softmax (5-Seed) | `exploratory_different_input_representation` | 51.76% | +5.89 | 89.31% | 78.77% | 0.5214 | 0.6277 | 0.8181 | 5.135e-21 | 2.568e-20 | True |
| E2 M4 — Product-Name LaBSE + TF-IDF/SVD (5-Seed) | `exploratory_different_input_representation` | 50.16% | +7.49 | 85.44% | 77.20% | 0.5099 | 0.6946 | 0.7833 | 6.988e-33 | 4.193e-32 | True |
| E3 M1 C1 — Combined 4-Block TF-IDF LogReg (Deterministic) | `controlled_same_input_columns_different_model_family` | 54.23% | +3.41 | 88.09% | 79.14% | 0.5525 | 0.6109 | 0.8215 | 2.647e-09 | 2.647e-09 | True |
| E3 M2 C1 — Combined 4-Block TF-IDF XGBoost (5-Seed) | `controlled_same_input_columns_different_model_family` | 53.18% | +4.47 | 86.76% | 78.32% | 0.5385 | 0.6550 | 0.7928 | 3.451e-15 | 1.035e-14 | True |
| E3 M3 — Combined LaBSE Dual CORAL/Softmax MLP (5-Seed) | `controlled_same_input_columns_same_mlp_family` | 52.02% | +5.63 | 90.17% | 78.82% | 0.5289 | 0.6012 | 0.8339 | 1.718e-18 | 6.873e-18 | True |
| M6-F — Full-List + Position-Weighted Ingredient LaBSE (5-Seed, Exploratory) | `exploratory_different_input_representation` | 52.78% | +4.86 | 90.05% | 79.61% | 0.5409 | 0.6062 | 0.8277 | 4.460e-15 | 1.035e-14 | True |

### Canonical Unseen Product Names (`n=4,650`, Ensemble vs Comparator)
| Comparator | Comp Unseen Acc | Δ Acc (pp) | Comp Macro-F1 | Comp QWK | Raw p | Holm p | Sig (α=0.05) |
|---|---:|---:|---:|---:|---:|---:|---|
| E1 M4 — Ingredients LaBSE Softmax (5-Seed) | 50.45% | +5.74 | 0.5141 | 0.8038 | 3.146e-14 | 1.258e-13 | True |
| E2 M4 — Product-Name LaBSE + TF-IDF/SVD (5-Seed) | 48.02% | +8.17 | 0.4812 | 0.7508 | 4.415e-25 | 2.649e-24 | True |
| E3 M1 C1 — Combined 4-Block TF-IDF LogReg (Deterministic) | 52.58% | +3.61 | 0.5293 | 0.8049 | 5.371e-07 | 5.371e-07 | True |
| E3 M2 C1 — Combined 4-Block TF-IDF XGBoost (5-Seed) | 51.38% | +4.82 | 0.5185 | 0.7776 | 3.885e-12 | 7.769e-12 | True |
| E3 M3 — Combined LaBSE Dual CORAL/Softmax MLP (5-Seed) | 49.53% | +6.67 | 0.5065 | 0.8138 | 2.994e-17 | 1.497e-16 | True |
| M6-F — Full-List + Position-Weighted Ingredient LaBSE (5-Seed, Exploratory) | 50.92% | +5.27 | 0.5242 | 0.8120 | 1.990e-12 | 5.969e-12 | True |

### Matched Seed-0 vs Seed-0 Full Test (`n=6,826`)
| Comparator | E3 M4 Seed-0 Acc | Comp Seed-0 Acc | Δ Acc (pp) | Raw p | Holm p |
|---|---:|---:|---:|---:|---:|
| E1 M4 — Ingredients LaBSE Softmax (5-Seed) | 55.95% | 50.47% | +5.48 | 1.639e-17 | 6.558e-17 |
| E2 M4 — Product-Name LaBSE + TF-IDF/SVD (5-Seed) | 55.95% | 48.56% | +7.38 | 8.363e-28 | 4.181e-27 |
| E3 M2 C1 — Combined 4-Block TF-IDF XGBoost (5-Seed) | 55.95% | 52.84% | +3.11 | 1.580e-07 | 1.580e-07 |
| E3 M3 — Combined LaBSE Dual CORAL/Softmax MLP (5-Seed) | 55.95% | 50.82% | +5.13 | 1.768e-14 | 5.305e-14 |
| M6-F — Full-List + Position-Weighted Ingredient LaBSE (5-Seed, Exploratory) | 55.95% | 51.89% | +4.06 | 3.722e-10 | 7.444e-10 |

## 17. Error Analysis (Final Ensemble, `n=6,826`)
- **Total Incorrect:** `2,891` (`42.35%` of test set).
- **Within 1 grade (adjacent errors):** `2,242` (`32.84%` of all test, `77.55%` of all errors).
- **Off by ≥2 grades:** `649` (`9.51%` of all test, `22.45%` of all errors).
- **Off by ≥3 grades:** `119` (`1.74%` of all test).
- Confusion matrix saved in `confusion_matrix_7class.png` and `e3_m4_summary.json`.

## 18. Optional Validation-Only Drop-One-Block Ablations (Seed 0)
| Variant | Retained Blocks | Dim | Best Epoch | Val Exact Acc | Val Macro-F1 | Fit (s) |
|---|---|---:|---:|---:|---:|---:|
| Drop Block A (Keep B + C) | Block B (768) + Block C (256) | 1024 | 19 | 56.81% | 0.5823 | 10.28 |
| Drop Block B (Keep A + C) | Block A (768) + Block C (256) | 1024 | 18 | 56.64% | 0.5791 | 9.64 |
| Drop Block C (Keep A + B) | Block A (768) + Block B (768) | 1536 | 41 | 54.18% | 0.5571 | 18.87 |

## 19. Limitations & Interpretation
- E3 M4 predicts Open Food Facts Eco-Grade labels from normalized text only; it does not verify lifecycle assessment, ingredient mass fractions, origin, packaging, or certification.
- Truncation in Block A affects long ingredient lists (>256 tokens), partially mitigated by Block B (per-ingredient pooling) and Block C (full-list TF-IDF/SVD).
- Seen vs unseen product-name accuracy gaps reflect product-name memorization/lexical cues present in repeated product titles across barcodes.

## 20. Runtime & Resource Usage
- Main pipeline elapsed: `121.96s` (within 3,600s cap; reserve 600s preserved).
- Feature prep: `35.50s` | Seed training sum: `45.12s` | Post-freeze eval & save: `2.13s` | Ablations: `38.88s` | Peak RSS: `3675.1 MB`.
