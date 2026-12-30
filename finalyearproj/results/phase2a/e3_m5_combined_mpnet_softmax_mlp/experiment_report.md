# Phase 2A — E3 / Model 5: Combined Product Name + Ingredients Multilingual MPNet + Softmax MLP

> **Scope & Interpretation Notice:** E3 M5 (combined MPNet) predicts existing Open Food Facts 7-class Eco-Grade labels (`A+..F`) strictly from `product_name_normalized` and `ingredients_normalized` on Strategy A (`A_conservative`). It does not independently calculate lifecycle environmental impact.

## 1. Executive Summary
- **Completed Seeds:** `5/5` (`[0, 1, 2, 3, 4]`), Dropout `0.4` (selected via seed-0 validation Macro-F1).
- **Full Test (5-Seed Probability Ensemble, `n=6,826`):** Exact Acc **53.84% [52.61%, 55.08%]** | Adj ±1 **88.31% [87.56%, 89.07%]** | 3-Tier **78.98% [78.01%, 79.92%]** | Macro-F1 **0.5428 [0.5280, 0.5564]** | MAE **0.6188 [0.5993, 0.6376]** | QWK **0.8121** | Log Loss **1.1081 [1.0876, 1.1289]** | Brier **0.5852 [0.5760, 0.5944]** | ECE **0.0150 [0.0103, 0.0285]**.
- **Individual-Seed Mean ± Std (`n=5`):** Exact Acc `52.30% ± 0.48%` | Macro-F1 `0.5270 ± 0.0065` | QWK `0.8040 ± 0.0030`.
- **Canonical Unseen (`4,650`) vs Seen+Empty (`2,176`):** `52.00%` vs `57.77%` (verified exact partition sum).

## 2. Mandatory 128-Token Truncation Audit (Before Accuracy Interpretation)
- **Overall (`45,502` rows):** **`5,609` (`12.33%`)** exceed 128 tokens; **`90.25%`** of ingredient tokens retained, **`9.75%`** discarded.
- **Train:** `4,692/31,850` (`14.73%`), `10.28%` ingredient tokens discarded.
- **Validation:** `468/6,826` (`6.86%`), `7.57%` ingredient tokens discarded.
- **Test:** `449/6,826` (`6.58%`), `7.78%` ingredient tokens discarded.
- Because product names come first (max 44 tokens), **100% of truncation cuts tail ingredient tokens** (`avg 42–45 tokens` dropped per truncated item). Any weaker accuracy vs 256-token LaBSE or full-list TF-IDF may reflect this 128-token ingredient truncation rather than ineffectiveness of combining modalities. Separate name + ingredient encoding followed by fusion is a candidate future experiment.

## 3. Per-Seed Validation & Post-Freeze Test Results
| Seed | Best Ep | Val Acc | Val Macro-F1 | Test Acc | Adj ±1 | 3-Tier | Macro-F1 | MAE | QWK | Log Loss | ECE | Fit (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 49 | 53.65% | 0.5511 | 52.94% | 87.34% | 78.74% | 0.5347 | 0.6436 | 0.8039 | 1.1397 | 0.0290 | 19.29 |
| 1 | 44 | 53.35% | 0.5489 | 51.83% | 87.93% | 78.03% | 0.5207 | 0.6446 | 0.8027 | 1.1478 | 0.0392 | 18.31 |
| 2 | 51 | 53.72% | 0.5501 | 52.53% | 88.38% | 78.54% | 0.5247 | 0.6313 | 0.8088 | 1.1457 | 0.0505 | 20.19 |
| 3 | 46 | 53.25% | 0.5464 | 51.82% | 87.50% | 78.54% | 0.5219 | 0.6512 | 0.8039 | 1.1404 | 0.0371 | 19.41 |
| 4 | 50 | 53.59% | 0.5512 | 52.37% | 87.42% | 77.88% | 0.5332 | 0.6471 | 0.8008 | 1.1405 | 0.0459 | 19.72 |

## 4. Per-Class Performance (Ensemble, `n=6,826`)
| Grade | Support | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| A+ | 1081 | 0.6663 | 0.5948 | 0.6285 |
| A | 1229 | 0.5397 | 0.5533 | 0.5464 |
| B | 1327 | 0.5332 | 0.4725 | 0.5010 |
| C | 1209 | 0.4843 | 0.5864 | 0.5305 |
| D | 1077 | 0.4821 | 0.4745 | 0.4782 |
| E | 679 | 0.5433 | 0.5817 | 0.5619 |
| F | 224 | 0.6322 | 0.4911 | 0.5528 |

## 5. Subgroups: Canonical Seen/Unseen, Organic-Cue & Missing-Modality
- **Canonical Unseen (`4,650`):** Exact Acc `52.00%`, Adj ±1 `87.20%`, 3-Tier `77.66%`, Macro-F1 `0.5233`, MAE `0.6561`, QWK `0.7895`.
- **Seen + Empty (`2,176`):** Exact Acc `57.77%`, Adj ±1 `90.67%`, 3-Tier `81.80%`, Macro-F1 `0.5828`, MAE `0.5391`, QWK `0.8572`.
- **Organic-Cue Present (`n=405`):** Exact Acc `63.46%`, Macro-F1 `0.3813`, QWK `0.8438` vs **Absent (`n=6421`):** Exact Acc `53.23%`, Macro-F1 `0.5373`, QWK `0.8058`.
- **Empty product_name_normalized (`n=22`):** Exact Acc `50.00%`, Adj ±1 `90.91%`, Macro-F1 `0.4668`, QWK `0.8063`. Descriptive only — small sample size (n < 50).
- **Non-empty product_name_normalized (`n=6804`):** Exact Acc `53.85%`, Adj ±1 `88.30%`, Macro-F1 `0.5429`, QWK `0.8121`. 
- **Empty ingredients_normalized (`n=0`):** Descriptive only — small sample size (n < 50).
- **Non-empty ingredients_normalized (`n=6826`):** Exact Acc `53.84%`, Adj ±1 `88.31%`, Macro-F1 `0.5428`, QWK `0.8121`. 

## 6. Paired Statistical Comparisons (McNemar + Separate Holm Families)
### Full Test Set (`n=6,826`, Ensemble vs Comparator)
| Comparator | Group | Aggregation | Comp Acc | Δ Acc (pp) | Raw p | Holm p | Sig |
|---|---|---|---:|---:|---:|---:|---|
| E1 M5 (Ingredients MPNet) | `primary_same_family` | 5-seed probability ensemble | 50.78% | +3.06 | 6.771e-07 | 3.385e-06 | True |
| E2 M5 (Product-Name MPNet) | `primary_same_family` | 5-seed probability ensemble | 45.08% | +8.76 | 5.410e-44 | 3.787e-43 | True |
| E3 M1 C1 (4-Block TF-IDF LogReg) | `exploratory_e3` | deterministic single model | 54.23% | -0.40 | 5.318e-01 | 5.441e-01 | False |
| E3 M2 C1 (4-Block TF-IDF XGBoost) | `exploratory_e3` | 5-seed probability ensemble | 53.18% | +0.66 | 2.721e-01 | 5.441e-01 | False |
| E3 M3 (Combined LaBSE Dual CORAL/Softmax) | `exploratory_e3` | 5-seed calibrated blend ensemble | 52.02% | +1.82 | 3.215e-03 | 9.645e-03 | True |
| E3 M4 (LaBSE + 1/i Pool + TF-IDF/SVD) | `exploratory_e3` | 5-seed probability ensemble | 57.65% | -3.81 | 2.554e-10 | 1.532e-09 | True |
| Separate TF-IDF/SVD-Only MLP Ablation | `exploratory_svd_ablation` | 5-seed probability ensemble | 56.59% | -2.75 | 4.699e-06 | 1.880e-05 | True |

### Canonical Unseen (`n=4,650`, Separate Holm Family)
| Comparator | Group | Comp Unseen Acc | Δ Acc (pp) | Raw p | Holm p | Sig |
|---|---|---:|---:|---:|---:|---|
| E1 M5 (Ingredients MPNet) | `primary_same_family` | 49.53% | +2.47 | 1.248e-03 | 4.901e-03 | True |
| E2 M5 (Product-Name MPNet) | `primary_same_family` | 42.28% | +9.72 | 5.194e-36 | 3.636e-35 | True |
| E3 M1 C1 (4-Block TF-IDF LogReg) | `exploratory_e3` | 52.58% | -0.58 | 4.648e-01 | 8.312e-01 | False |
| E3 M2 C1 (4-Block TF-IDF XGBoost) | `exploratory_e3` | 51.38% | +0.62 | 4.156e-01 | 8.312e-01 | False |
| E3 M3 (Combined LaBSE Dual CORAL/Softmax) | `exploratory_e3` | 49.53% | +2.47 | 1.225e-03 | 4.901e-03 | True |
| E3 M4 (LaBSE + 1/i Pool + TF-IDF/SVD) | `exploratory_e3` | 56.19% | -4.19 | 3.016e-08 | 1.810e-07 | True |
| Separate TF-IDF/SVD-Only MLP Ablation | `exploratory_svd_ablation` | 55.29% | -3.29 | 1.418e-05 | 7.090e-05 | True |

### Primary Same-Family Seed-0 Matched (`n=6,826`, Separate Holm Family)
| Comparator | E3 M5 Seed-0 Acc | Comp Seed-0 Acc | Δ Acc (pp) | Raw p | Holm p | Sig |
|---|---:|---:|---:|---:|---:|---|
| E1 M5 Seed 0 | 52.94% | 49.05% | +3.90 | 1.499e-09 | 1.499e-09 | True |
| E2 M5 Seed 0 | 52.94% | 43.70% | +9.24 | 4.679e-43 | 9.358e-43 | True |

## 7. Error Analysis & Runtime
- Total incorrect: `3,151` / `6,826`; within ±1 grade: `2,353` (`74.67%` of errors); off by ≥2: `798`; off by ≥3: `180`.
- Top adjacent confusions: A+ <-> A (526), C <-> D (506), B <-> C (453).
- Stage 3 Training & Analysis Runtime: `114.43s` on `cpu` (Peak RSS `1180.4 MB`; separate Stage 2 embedding prep was `152.02s`).
