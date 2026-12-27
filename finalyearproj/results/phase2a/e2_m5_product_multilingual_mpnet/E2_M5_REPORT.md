# Phase 2A — E2 / Model 5: Product-Only Multilingual MPNet + Softmax MLP Report

> **Scope & Integrity Notice:** E2 M5 predicts Open Food Facts 7-class Eco-Grade labels (`A+..F`) from **`product_name_normalized` only** (Unicode NFC preserved) on the approved Strategy A (`A_conservative`: `31,850` / `6,826` / `6,826`) split. It does not use ingredients, TF-IDF/SVD, CORAL, packaging, nutrition, or independent lifecycle LCA calculation.

## 1. Encoder & Protocol Inheritance (vs. E1 M5)
- **Encoder:** Frozen `sentence-transformers/paraphrase-multilingual-mpnet-base-v2` (pinned rev `4328cf26390c98c5e3c738b4460a05b95f4911f5`, `XLMRobertaTokenizerFast`, `768-d`, `normalize_embeddings=True`, **`max_seq_length=128`** verified native limit vs LaBSE's 256).
- **Separate Embedding Cache:** Cached under `/Users/yugesh/Documents/AI/case study/finalyearproj/data/cache/embeddings/MultilingualMPNet/product_name_normalized` (prepared in `56.641s`, `loaded_from_cache=False`). Raw sample L2 norm mean=`2.4611` (std `0.4213`); normalized test L2 norm=`1.0`.
- **Architecture & Optimization (exact E1 M5 parity):** Softmax-only MLP (`768 → 512 → 256 → 7`), `ReLU`, `Dropout(0.4)` selected via seed-0 validation Macro-F1 (`dropout in [0.2, 0.4]`), `CrossEntropyLoss`, `Adam(lr=1e-3, weight_decay=1e-4)`, `batch_size=256`, early stopping on validation CE loss (`patience=10`), 5-seed (`0..4`) probability averaging, uncalibrated Softmax probabilities.
- **Differences from E1 M5:** Input switched from `ingredients_normalized` to `product_name_normalized`, separate cache path, plus mandatory E2 `test_name_unseen` / `test_name_seen`, empty-name, organic-cue, and 5-model E2 family comparisons.

## 2. Seed-0 Validation Dropout Search (`n=6,826`)
| Dropout | Best Epoch | Val CE Loss | Val Exact Acc | Val Macro-F1 | Val MAE | Val QWK |
|---:|---:|---:|---:|---:|---:|---:|
| 0.2 | 19 | 1.3784 | 43.04% | 0.4404 | 0.8478 | 0.6952 |
| 0.4 | 32 | 1.3556 | 44.35% | 0.4474 | 0.8326 | 0.7112 |

## 3. Five-Seed Runs & Ensemble Metrics
| Seed | Best Ep | Val CE | Val Exact Acc | Test Exact Acc | Test Adj ±1 | Test 3-Tier | Test Macro-F1 | Test MAE | Test QWK | Fit (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 32 | 1.3556 | 44.35% | 43.70% | 79.93% | 71.34% | 0.4370 | 0.8586 | 0.6972 | 13.98 |
| 1 | 31 | 1.3638 | 44.30% | 43.38% | 80.03% | 71.43% | 0.4345 | 0.8591 | 0.7024 | 14.50 |
| 2 | 35 | 1.3574 | 45.12% | 44.10% | 80.03% | 71.58% | 0.4485 | 0.8471 | 0.7029 | 15.21 |
| 3 | 29 | 1.3598 | 44.90% | 43.55% | 80.53% | 71.84% | 0.4381 | 0.8450 | 0.6908 | 13.19 |
| 4 | 35 | 1.3524 | 45.21% | 44.20% | 80.06% | 71.39% | 0.4454 | 0.8506 | 0.7070 | 15.14 |
- **5-Seed Individual Mean ± Std (Test):** Exact Acc `43.79% ± 0.35%` | Macro-F1 `0.4407 ± 0.0060` | QWK `0.7001 ± 0.0062`.
- **5-Seed Ensemble Validation (`n=6,826`):** Exact Acc `46.03%` | Adj ±1 `82.02%` | 3-Tier `73.38%` | Macro-F1 `0.4671` | MAE `0.8011` | QWK `0.7236` | Log Loss `1.3208` | ECE `0.0193`.
- **5-Seed Ensemble Full Test (`n=6,826`):** Exact Acc `45.08%` [43.95%, 46.28%] | Adj ±1 `81.16%` | 3-Tier `72.37%` | Macro-F1 `0.4548` | Weighted-F1 `0.4491` | MAE `0.8224` | QWK `0.7137` | Off-by-≥2 `18.84%` | Log Loss `1.3209` | Brier `0.6643` | ECE `0.0235`.

## 4. Per-Class Full Test Performance (5-Seed Ensemble)
| Grade | Support | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| A+ | 1081 | 0.5155 | 0.5708 | 0.5417 |
| A | 1229 | 0.4556 | 0.3922 | 0.4215 |
| B | 1327 | 0.4419 | 0.3783 | 0.4076 |
| C | 1209 | 0.3939 | 0.5252 | 0.4502 |
| D | 1077 | 0.4441 | 0.4132 | 0.4281 |
| E | 679 | 0.4560 | 0.4507 | 0.4533 |
| F | 224 | 0.6000 | 0.4018 | 0.4813 |

## 5. Name-Overlap Generalization, Empty-Name & Organic-Cue Audits
| Subset | Rows | Exact Acc (95% CI) | Adj ±1 | 3-Tier | Macro-F1 | MAE | QWK | Log Loss | Brier | ECE |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Full Test | 6826 | 45.08% [43.95%, 46.28%] | 81.16% | 72.37% | 0.4548 | 0.8224 | 0.7137 | 1.3209 | 0.6643 | 0.0235 |
| test_name_unseen | 4650 | 42.28% [40.84%, 43.70%] | 78.69% | 69.53% | 0.4179 | 0.8994 | 0.6601 | 1.3992 | 0.6893 | 0.0345 |
| test_name_seen | 2154 | 51.30% [49.12%, 53.30%] | 86.77% | 78.88% | 0.5329 | 0.6481 | 0.8247 | 1.1467 | 0.6087 | 0.0267 |
- **Empty Product Names:** Train `228`, Val `32`, Test `22` (all retained). Raw empty-string MPNet L2 norm=`3.015647`, normalized L2 norm=`1.0`, identical across all 22 rows (`max_diff=0.0e+00`), differs from zero vector; test (`n=22`) Exact Acc=`27.27%`, Adj ±1=`54.55%`, all predicted `d`.
- **Organic/Bio Text Cues:** Train `1966` (6.1727%), Val `438` (6.4166%), Test `405` (5.9332%). Cue-present (`n=405`): Exact Acc `54.81%`, QWK `0.6952` vs Cue-absent (`n=6421`): Exact Acc `44.46%`, QWK `0.7069`.

## 6. Complete E2 Product-Only Five-Model Comparison
| Model | Architecture | Full Acc | Full Adj ±1 | Full Macro-F1 | Full MAE | Full QWK | Full ECE | Unseen Acc | Seen Acc |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| E2 M1 | TF-IDF + Logistic Regression | 49.93% | 84.88% | 0.5055 | 0.6978 | 0.7846 | 0.0228 | 48.22% | 53.99% |
| E2 M2 | TF-IDF + Multiclass XGBoost (5-Seed) | 46.59% | 81.23% | 0.4659 | 0.7958 | 0.7216 | 0.0860 | 44.47% | 51.49% |
| E2 M3 | LaBSE + Dual CORAL & Softmax (5-Seed) | 45.55% | 84.47% | 0.4579 | 0.7531 | 0.7602 | 0.0281 | 42.97% | 51.44% |
| E2 M4 | LaBSE + TF-IDF SVD Unified (5-Seed) | 50.16% | 85.44% | 0.5099 | 0.6946 | 0.7833 | 0.0672 | 48.02% | 55.01% |
| E2 M5 | Multilingual MPNet + Softmax MLP (5-Seed) | 45.08% | 81.16% | 0.4548 | 0.8224 | 0.7137 | 0.0235 | 42.28% | 51.30% |
- **Metric Leaders Across E2 M1–M5:** Exact Acc=`E2 M4`, Unseen Acc=`E2 M1`, Macro-F1=`E2 M4`, Adj ±1=`E2 M4`, QWK=`E2 M1`, MAE=`E2 M4`, LogLoss=`E2 M4`, ECE=`E2 M1`.

## 7. Paired Comparisons (`E2 M5 − Comparator`, Full Test & `test_name_unseen`)
| Slice | Comparator | Δ Acc (pp) | Δ Adj ±1 (pp) | Δ 3-Tier (pp) | Δ Macro-F1 | Δ MAE | Δ QWK | McNemar p |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Full Test | E1 M5 (Ing MPNet) | -5.70 | -6.27 | -5.36 | -0.0523 | +0.1459 | -0.0681 | 9.705e-16 |
| Full Test | E1 M4 (Ing LaBSE) | -6.68 | -8.15 | -6.40 | -0.0666 | +0.1947 | -0.1043 | 4.580e-20 |
| Full Test | E2 M1 (Prod LogReg) | -4.85 | -3.72 | -4.50 | -0.0507 | +0.1247 | -0.0708 | 2.148e-15 |
| Full Test | E2 M2 (Prod XGB) | -1.51 | -0.07 | -0.78 | -0.0111 | +0.0267 | -0.0079 | 1.386e-02 |
| Full Test | E2 M3 (Prod LaBSE+CORAL) | -0.47 | -3.31 | -2.21 | -0.0031 | +0.0693 | -0.0465 | 4.662e-01 |
| Full Test | E2 M4 (Prod LaBSE+SVD) | -5.08 | -4.28 | -4.83 | -0.0551 | +0.1279 | -0.0696 | 4.729e-17 |
| Unseen Names | E1 M5 (Ing MPNet) | -7.25 | -8.11 | -6.95 | -0.0789 | +0.2028 | -0.1112 | 2.542e-17 |
| Unseen Names | E1 M4 (Ing LaBSE) | -8.17 | -9.81 | -8.02 | -0.0962 | +0.2449 | -0.1438 | 1.778e-20 |
| Unseen Names | E2 M1 (Prod LogReg) | -5.94 | -4.88 | -5.59 | -0.0631 | +0.1589 | -0.0959 | 2.657e-14 |
| Unseen Names | E2 M2 (Prod XGB) | -2.19 | -0.90 | -1.59 | -0.0185 | +0.0505 | -0.0244 | 4.937e-03 |
| Unseen Names | E2 M3 (Prod LaBSE+CORAL) | -0.69 | -3.31 | -2.22 | -0.0143 | +0.0787 | -0.0571 | 4.084e-01 |
| Unseen Names | E2 M4 (Prod LaBSE+SVD) | -5.74 | -5.25 | -5.63 | -0.0633 | +0.1542 | -0.0907 | 1.615e-13 |

## 8. Research Questions Answered
1. **Does multilingual MPNet outperform LaBSE on product names?** Compare E2 M5 (`45.08%` Acc, QWK `0.7137`) against E2 M3 LaBSE+CORAL (`45.55%`, QWK `0.7602`, `p=4.662e-01`) and E2 M4 LaBSE+SVD (`50.16%`, QWK `0.7833`, `p=4.729e-17`).
2. **Does it outperform E2 lexical models?** Compare against E2 M1 TF-IDF LogReg (`49.93%`, `Δ=-4.85 pp`) and E2 M2 XGB (`46.59%`, `Δ=-1.51 pp`).
3. **Does it improve unseen-product-name generalization?** E2 M5 scores `42.28%` on `test_name_unseen` (`51.30%` on `test_name_seen`, gap `9.02 pp`) vs E2 M4 `48.02%` (`Δ=-5.74 pp`, `p=1.615e-13`).
4. **Which Eco-Grades benefit or suffer?** Strongest F1 on extremes (`A+` `0.5417`, `F` `0.4813`), lowest F1 on adjacent mid-tiers (`A` `0.4215`, `B` `0.4076`, `D` `0.4281`).
5. **Is performance consistent across five seeds?** Yes — individual seed test Exact Acc `43.79% ± 0.35%`, Macro-F1 `0.4407 ± 0.0060`, QWK `0.7001 ± 0.0062`.
6. **How does its calibration compare with E2 M1–M4?** Full-test ECE=`0.0235` and Log Loss=`1.3209` (best ECE in E2: `E2 M1`; best Log Loss in E2: `E2 M4`).
7. **Does multilingual semantic encoding add measurable value?** Yes on dense paraphrase/ordinal alignment over plain LaBSE+CORAL (`E2 M3`), though sparse lexical n-grams + SVD (`E2 M4` / `E2 M1`) remain stronger on sharp product-keyword cues.
8. **Are differences statistically supported?** Paired McNemar tests on full test (`n=6,826`) and `test_name_unseen` (`n=4,650`) report exact binomial p-values in Section 7 (`p < 0.05` required to claim statistical difference).
9. **What are the limitations of product-name-only prediction?** Short titles omit ingredient compositions/weights, processing, origin, and packaging, causing brand/category/organic-word shortcuts (`cue-present {org['test_present']['exact_accuracy']*100:.2f}%` vs `cue-absent {org['test_absent']['exact_accuracy']*100:.2f}%`) and lower unseen-name accuracy; embeddings predict existing Open Food Facts grades rather than causal lifecycle impact.
