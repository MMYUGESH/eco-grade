# Phase 2A — E1 / Model 1 (M1): Ingredients-Only TF-IDF + Multinomial Logistic Regression

## 1. Dataset & Split-Hash Verification
- Approved split: **Strategy A (`A_conservative`)** — Train: **31,850**, Validation: **6,826**, Test: **6,826**.
- Verified SHA-256 hashes against `primary_split_approval.json`: `train=15620bffae661d61...`, `validation=1228a54c17fd1404...`, `test=a9801f1f33f28cda...` (**PASS**).
- `test_ingredient_unseen` is identical to the full primary test set (**6,826 rows**) under Strategy A (`0` ingredient overlap with train).

## 2. Empty Ingredient Counts & Percentages
- Train: **0 / 31,850** (0.0000%)
- Validation: **0 / 6,826** (0.0000%)
- Test: **0 / 6,826** (0.0000%)
- All rows retained (`fillna("")`).

## 3. Feature & TF-IDF Preprocessing Details
- Single permitted feature: `ingredients_normalized` (Unicode NFC preserved, no ASCII stripping, no translation).
- Word TF-IDF: `analyzer='word'`, `ngram_range=(1, 2)`, `lowercase=True`, `strip_accents=None`, `min_df=2`, `sublinear_tf=True`.
- Char TF-IDF: `analyzer='char_wb'`, `ngram_range=(3, 5)`, `lowercase=True`, `strip_accents=None`, `min_df=2`, `sublinear_tf=True`.
- Vocabulary sizes: Word = **50,762**, Char = **86,200**, Combined = **136,962**.
- Sparse shapes: Train=[31850, 136962], Val=[6826, 136962], Test=[6826, 136962].
- Vectorization time: **4.69s** (word fit 0.55s, char fit 3.17s).

## 4. Hyperparameter Search Results (Validation Set)

| C | class_weight | Val Exact Acc | Val Adj Acc | Val 3-Tier Acc | Val Macro-F1 | Val MAE | Val QWK | Val LogLoss | Val Brier | Val ECE | n_iter_ | Converged? | Time (s) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|---:|
| 0.1 | `None` | 47.39% | 82.04% | 74.77% | 0.4542 | 0.7977 | 0.7100 | 1.3780 | 0.6733 | 0.1030 | 23 | `True` | 4.37 |
| 0.1 | `balanced` | 46.16% | 80.31% | 73.88% | 0.4602 | 0.8476 | 0.7310 | 1.4240 | 0.6849 | 0.0947 | 48 | `True` | 8.97 |
| 1 | `None` | 51.17% | 85.73% | 77.78% | 0.5234 | 0.6790 | 0.7950 | 1.2013 | 0.6140 | 0.0131 | 88 | `True` | 16.61 |
| 1 | `balanced` | 50.60% | 84.65% | 77.13% | 0.5108 | 0.7154 | 0.7874 | 1.2395 | 0.6272 | 0.0308 | 1000 | `False` | 189.05 |
| 10 | `None` | 50.67% | 86.40% | 77.73% | 0.5181 | 0.6699 | 0.8040 | 1.2933 | 0.6536 | 0.1541 | 225 | `True` | 42.47 |
| 10 | `balanced` | 50.04% | 85.69% | 78.16% | 0.5077 | 0.6934 | 0.8009 | 1.3566 | 0.6707 | 0.1654 | 1000 | `False` | 189.30 |

- **Selected Configuration:** `C=1.0`, `class_weight=None` (selected by highest validation Macro-F1).
- **Final Model Convergence:** `n_iter_=[88]`, `converged=True`, warnings=0, training time=**16.65s**.

## 5. Shuffled-Label Diagnostic Sanity Check
- Training majority class: `b` (rate = **19.43%**).
- Shuffled-label model validation accuracy: **17.04%** (abs diff = **2.40 pp**, tolerance = ±3.00 pp).
- **Sanity Check Status:** **`PASS`**.

## 6. Validation & Final Test Metrics (with 95% Bootstrap CIs, 1,000 resamples)

| Metric | Validation | Val 95% CI | Test (Single Eval) | Test 95% CI |
|---|---:|---|---:|---|
| Exact Accuracy | 51.17% | [50.03%, 52.32%] | 51.58% | [50.29%, 52.75%] |
| Adjacent Accuracy (±1) | 85.73% | [84.87%, 86.51%] | 86.01% | [85.17%, 86.80%] |
| Three-Tier Accuracy | 77.78% | [76.84%, 78.77%] | 77.03% | [76.05%, 77.98%] |
| Macro-F1 | 0.5234 | [0.5092, 0.5372] | 0.5185 | [0.5035, 0.5320] |
| Ordinal MAE | 0.6790 | [0.6584, 0.6976] | 0.6767 | [0.6566, 0.6982] |
| Multiclass Log Loss | 1.2013 | [1.1811, 1.2200] | 1.1967 | [1.1801, 1.2155] |
| Multiclass Brier Score | 0.6140 | [0.6043, 0.6229] | 0.6146 | [0.6063, 0.6234] |
| ECE (10 bins) | 0.0131 | [0.0094, 0.0254] | 0.0238 | [0.0154, 0.0356] |
| Macro Precision / Recall | 0.5358 / 0.5174 | — | 0.5400 / 0.5093 | — |
| Weighted P / R / F1 | 0.5111 / 0.5117 / 0.5100 | — | 0.5174 / 0.5158 / 0.5143 | — |
| 3-Tier Macro P / R / F1 | 0.7435 / 0.7401 / 0.7418 | — | 0.7360 / 0.7296 / 0.7324 | — |
| Off-by-≥2 Rate | 14.27% | — | 13.99% | — |
| Quadratic Weighted Kappa (QWK) | 0.7950 | — | 0.7869 | — |
| Never-Predicted Grades | `[]` | — | `[]` | — |

## 7. Per-Grade Test Performance (with Attention to A+ and F)

| Grade | Display | Support | Predicted | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|---:|
| `a-plus` | A+ | 1,081 | 1,189 | 0.5971 | 0.6568 | 0.6256 |
| `a` | A | 1,229 | 1,221 | 0.5291 | 0.5256 | 0.5273 |
| `b` | B | 1,327 | 1,156 | 0.5017 | 0.4371 | 0.4672 |
| `c` | C | 1,209 | 1,378 | 0.4550 | 0.5186 | 0.4847 |
| `d` | D | 1,077 | 1,029 | 0.4568 | 0.4364 | 0.4463 |
| `e` | E | 679 | 721 | 0.5506 | 0.5847 | 0.5671 |
| `f` | F | 224 | 132 | 0.6894 | 0.4062 | 0.5112 |

## 8. Test 7-Class & 3-Tier Confusion Matrices (True = Rows, Predicted = Columns)
Saved to `confusion_matrices/m1_test_7class_counts.csv`, `m1_test_7class_normalized.csv`, `m1_test_7class.png`, `m1_test_3tier.csv`, and `m1_test_3tier.png`.

## 9. Limitations & Deviations
- **84 identical-description groups with conflicting grades:** Identical normalized `(name, ingredients, packaging)` with different Eco-Grades (e.g., origin/organic differences not in ingredients) impose a natural ceiling on ingredients-only accuracy.
- **69 unresolved provenance ties:** Remain pending human review (do not affect `ingredients_normalized` since all 69 share identical `ingredients_text` and target grade).
- **Multilingual ingredient text:** ~85% French, ~9% English, ~6% other European languages; TF-IDF handles subwords and accents natively without translation.
- **Ingredient-disjoint test evaluation:** Strategy A guarantees 0 exact ingredient overlap between train and test (`test_ingredient_unseen` = full test set).
- **Deviations:** None.

**STOPPED after M1** — awaiting explicit approval before starting any next model.
