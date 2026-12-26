# Phase 2A — E2 / Model 1: Product-Only TF-IDF + Multinomial Logistic Regression

> **Scope & Limitation Notice:** This model predicts existing Open Food Facts 7-class `environmental_score_grade` labels using **`product_name_normalized` only** (Unicode NFC preserved). It does **not** measure actual ingredient composition or lifecycle impact, and product names can embed brand cues, category keywords, and textual organic cues.

---

## 1. Approved Dataset & Preprocessing Verification
- **Split Strategy:** `Strategy A (A_conservative)` (`31,850` train / `6,826` val / `6,826` test = `45,502` total).
- **SHA-256 Verified (Before & After):**
  - Train: `15620bffae661d6111a437415bd311dd9d88128e540466fd43878810c7e6b36a`
  - Validation: `1228a54c17fd1404dbd9d6dc58183c3a7a81c9b313096417d2a6bc0325bc6eda`
  - Test: `a9801f1f33f28cdac17f82b22af0b503ee98a18aefd2ccbc9fa19b950bb8ff6b`
- **Empty / Missing `product_name_normalized` Counts (rows retained, all-zero TF-IDF vector verified):**
  - Train: `228` (`0.7159%`) — NA: `0` | Accented non-ASCII rows: `12,475` | Non-NFC: `0`
  - Validation: `32` (`0.4688%`) — NA: `0` | Accented non-ASCII rows: `2,604`
  - Test: `22` (`0.3223%`) — NA: `0` | Accented non-ASCII rows: `2,611`

## 2. TF-IDF Configuration & Hyperparameter Tuning (Validation Only)
- **Word TF-IDF (`word`, `(1,2)`, `min_df=2`, `sublinear_tf=True`, `strip_accents=None`, `float64`):** vocab = `15,373`
- **Char TF-IDF (`char_wb`, `(3,5)`, `min_df=2`, `sublinear_tf=True`, `strip_accents=None`, `float64`):** vocab = `40,064`
- **Combined Sparse Matrix:** `55,437` features (`X_train` `[31850, 55437]`, `21.61` MB sparse).

| C | Val Exact Acc | Val Adj (±1) | Val 3-Tier | Val Macro-F1 | Val MAE | Val QWK | Iter / Max | Converged | Time |
|---:|---:|---:|---:|---:|---:|---:|---:|:---:|---:|
| 0.01 | 37.84% | 72.85% | 66.79% | 0.2933 | 1.0356 | 0.4852 | 20/1000 | Yes | 0.62s |
| 0.1 | 46.37% | 82.07% | 73.62% | 0.4420 | 0.7867 | 0.7173 | 23/1000 | Yes | 0.70s |
| 1 | 49.72% | 85.20% | 76.40% | 0.5013 | 0.6979 | 0.7849 | 28/1000 | Yes | 0.86s |
| 10 | 48.74% | 84.71% | 76.09% | 0.4966 | 0.7121 | 0.7828 | 88/1000 | Yes | 2.66s |

- **Selected Configuration:** `C = 1`, `solver = saga`, `random_state = 0`, `class_weight = None`, `max_iter = 1000` (converged in `28` iterations).
- **Validation-Only Feature Ablation (`C = 1`):**
  - Word-only (`15,373` feats): Exact Acc `49.11%`, Macro-F1 `0.4941`, QWK `0.7753`
  - Char-only (`40,064` feats): Exact Acc `47.80%`, Macro-F1 `0.4775`, QWK `0.7514`
  - Combined Word+Char (`55,437` feats): Exact Acc `49.72%`, Macro-F1 `0.5013`, QWK `0.7849`

## 3. Test Generalization: Full Test vs. `test_name_unseen` vs. `test_name_seen`

| Subset | Rows (% Test) | Exact Acc [95% CI] | Adj ±1 | 3-Tier | Macro-F1 | Ordinal MAE ↓ | QWK ↑ | Off-by-≥2 ↓ | Log Loss ↓ | Brier ↓ | ECE (10-bin) ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Full Test** | 6,826 (100%) | 49.93% [48.62%, 51.07%] | 84.88% | 76.87% | 0.5055 | 0.6978 | 0.7846 | 15.12% | 1.2428 | 0.6314 | 0.0228 |
| **`test_name_unseen`** | 4,650 (68.12%) | 48.22% [46.82%, 49.61%] | 83.57% | 75.12% | 0.4810 | 0.7404 | 0.7559 | 16.43% | 1.2896 | 0.6464 | 0.0234 |
| **`test_name_seen`** | 2,154 (31.56%) | 53.99% [51.81%, 55.85%] | 88.16% | 80.97% | 0.5579 | 0.5961 | 0.8465 | 11.84% | 1.1352 | 0.5967 | 0.0338 |

### Per-Class Performance (Full Test, n=6,826)
| Grade | Support | Predicted | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| A+ | 1,081 | 1,214 | 0.5552 | 0.6235 | 0.5874 |
| A | 1,229 | 1,119 | 0.4879 | 0.4443 | 0.4651 |
| B | 1,327 | 1,286 | 0.4806 | 0.4657 | 0.4730 |
| C | 1,209 | 1,372 | 0.4621 | 0.5244 | 0.4913 |
| D | 1,077 | 1,030 | 0.4845 | 0.4633 | 0.4737 |
| E | 679 | 645 | 0.5147 | 0.4890 | 0.5015 |
| F | 224 | 160 | 0.6562 | 0.4688 | 0.5469 |

## 4. Paired Comparison Against E1 M1 (Ingredients-Only TF-IDF + LogReg) on Identical Row IDs

| Slice (n) | E2 M1 Acc | E1 M1 Acc | Δ Acc (pp) | Δ Adj ±1 (pp) | Δ 3-Tier (pp) | Δ Macro-F1 | Δ MAE | Δ QWK | McNemar p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Full Test (`6,826`)** | 49.93% | 51.58% | -1.66 | -1.13 | -0.16 | -0.0130 | +0.0211 | -0.0023 | 1.486e-02 |
| **`test_name_unseen` (`4,650`)** | 48.22% | 50.43% | -2.22 | -1.53 | -0.62 | -0.0288 | +0.0426 | -0.0199 | 8.059e-03 |
| **`test_name_seen` (`2,154`)** | 53.99% | 54.09% | -0.09 | +0.19 | +1.07 | +0.0223 | -0.0344 | +0.0368 | 9.680e-01 |

## 5. Empty-Name Subgroup (`n = 22`, `0.3223%` of Test)
> **All 22 empty-name test rows have verified all-zero TF-IDF vectors (`nnz = 0`) and are predicted solely from the Logistic Regression intercept.**

- Exact Accuracy: `13.64%` | Adjacent ±1: `40.91%` | Three-Tier: `45.45%`
- True distribution: `{'A+': 3, 'A': 4, 'B': 3, 'C': 2, 'D': 6, 'E': 4, 'F': 0}`
- Predicted distribution: `{'A+': 0, 'A': 0, 'B': 22, 'C': 0, 'D': 0, 'E': 0, 'F': 0}`

## 6. Organic-Cue Subgroup & Limitation Audit
- **Organic-Cue Prevalence (`product_name_normalized`):**
  - Train: `1,966` / `31,850` (`6.17%`)
  - Validation: `438` / `6,826` (`6.42%`)
  - Test: `405` / `6,826` (`5.93%`)
- **Test Organic-Cue Performance:**
  - Organic-cue present (`n=405`): Exact Acc `57.78%`, Adj ±1 `85.43%`, QWK `0.6807`
  - Organic-cue absent (`n=6421`): Exact Acc `49.43%`, Adj ±1 `84.85%`, QWK `0.7842`
- **Runtime & Peak Memory:** `15.55s` total execution | `0.0044s` val+test inference | `393.61 MB` peak RSS.
