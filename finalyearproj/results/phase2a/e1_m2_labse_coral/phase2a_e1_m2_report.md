# Phase 2A — E1 / Model 2 (M2): Ingredients-Only Frozen LaBSE + MLP (Dual CORAL + Softmax)

## 1. Dataset, Split-Hash & Empty-Text Verification
- Approved split: **Strategy A (`A_conservative`)** — Train: 31,850, Validation: 6,826, Test: 6,826 (`test_ingredient_unseen` = full test set).
- SHA-256 verified against `primary_split_approval.json`: `train=15620bffae661d61...`, `val=1228a54c17fd1404...`, `test=a9801f1f33f28cda...` (**PASS**).
- Empty `ingredients_normalized` counts: train=0, validation=0, test=0.

## 2. Frozen LaBSE Embedding Cache
- Model: `sentence-transformers/LaBSE` (pinned revision `836121a0533e5664b21c7aacc5d22951f2b8b25b`), dim=`768`, max_seq_length=`256`, `normalize_embeddings=True`, frozen.
- Cache: `finalyearproj/data/cache/embeddings/LaBSE/ingredients_normalized/`
  - Train: 31,850 unique / 31,850 rows on `mps` in **115.5s**
  - Validation: 4,921 unique / 6,826 rows on `mps` in **14.1s**
  - Test: 4,874 unique / 6,826 rows on `mps` in **14.5s**

## 3. Architecture, Dropout Selection & Validation-Tuned Blend
- Shared MLP trunk `768 -> 512 -> 256` (ReLU + Dropout) + True CORAL head (shared weights + 6 monotonically ordered biases) + 7-class Softmax head; `total_loss = softmax_CE + 1.0 * coral_loss`; Adam (`lr=1e-3, wd=1e-4, bs=256, max_epochs=100, patience=10`).

| Dropout | Best Ep | Val Loss | Val CORAL F1 / MAE | Val Softmax F1 / MAE | Tuned `w` / `T` | Val Blend F1 | Val Blend MAE | Val Blend LogLoss |
|---:|---:|---:|---|---|---|---:|---:|---:|
| 0.2 | 37 | 2.8859 | 0.4391 / 0.7086 | 0.5149 / 0.6534 | 0.1 / 1.2377 | 0.5166 | 0.6506 | 1.2220 |
| 0.4 | 36 | 2.8602 | 0.4343 / 0.7274 | 0.5073 / 0.6691 | 0.0 / 1.1115 | 0.5073 | 0.6691 | 1.2193 |

- **Frozen Selected Config:** `dropout=0.2`, `w_coral=0.1` (`w_softmax=0.9`), `temperature=1.2377`.

## 4. Five-Seed Test Summary (Mean ± Std across Seeds 0–4) & Seed-0 95% Bootstrap CIs

| Metric | CORAL-only (5-seed) | Softmax-only (5-seed) | Blend (5-seed) | Blend Seed-0 95% CI |
|---|---:|---:|---:|---|
| Exact Accuracy | 43.05% ± 1.35% | 48.49% ± 0.69% | **48.46% ± 0.71%** | [46.97%, 49.46%] |
| Adjacent Accuracy (±1) | 86.48% ± 1.20% | 88.19% ± 0.12% | **88.22% ± 0.26%** | [87.06%, 88.73%] |
| Three-Tier Accuracy | 76.36% ± 0.53% | 77.05% ± 0.55% | **77.10% ± 0.50%** | [75.90%, 77.85%] |
| Macro-F1 | 0.4196 ± 0.0214 | 0.4947 ± 0.0110 | **0.4937 ± 0.0114** | [0.4741, 0.5033] |
| Ordinal MAE | 0.7329 ± 0.0275 | 0.6718 ± 0.0070 | **0.6700 ± 0.0084** | [0.6513, 0.6902] |
| Quadratic Weighted Kappa (QWK) | 0.8004 ± 0.0076 | 0.7997 ± 0.0044 | **0.8017 ± 0.0048** | — |
| Off-by-≥2 Rate | 13.5218 ± 1.1986 | 11.8078 ± 0.1167 | **11.7814 ± 0.2586** | — |
| Multiclass Log Loss | 1.3221 ± 0.0147 | 1.2213 ± 0.0092 | **1.2211 ± 0.0123** | [1.1979, 1.2394] |
| Multiclass Brier Score | 0.6783 ± 0.0081 | 0.6309 ± 0.0044 | **0.6311 ± 0.0059** | [0.6228, 0.6387] |
| ECE (10 bins) | 0.0455 ± 0.0128 | 0.0343 ± 0.0174 | **0.0308 ± 0.0132** | [0.0113, 0.0301] |

## 5. Per-Grade Test Performance (Blend, Seed 0 + 5-Seed F1)

| Grade | Display | Support | Seed-0 Precision | Seed-0 Recall | Seed-0 F1 | 5-Seed F1 Mean ± Std |
|---|---|---:|---:|---:|---:|---:|
| `a-plus` | A+ | 1,081 | 0.7071 | 0.4579 | 0.5559 | 0.5807 ± 0.0177 |
| `a` | A | 1,229 | 0.4760 | 0.5720 | 0.5196 | 0.5133 ± 0.0074 |
| `b` | B | 1,327 | 0.4274 | 0.3640 | 0.3932 | 0.3991 ± 0.0232 |
| `c` | C | 1,209 | 0.4061 | 0.5988 | 0.4840 | 0.4702 ± 0.0129 |
| `d` | D | 1,077 | 0.4560 | 0.3993 | 0.4257 | 0.4282 ± 0.0188 |
| `e` | E | 679 | 0.5534 | 0.5493 | 0.5514 | 0.5520 ± 0.0152 |
| `f` | F | 224 | 0.7143 | 0.3795 | 0.4956 | 0.5126 ± 0.0467 |

## 6. Per-Seed Training Log (Frozen Config)

| Seed | Best Epoch | Stopped Epoch | Best Val Loss | Duration (s) | Test Blend Acc | Test Blend Macro-F1 |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 37 | 47 | 2.8859 | 16.77 | 48.24% | 0.4893 |
| 1 | 18 | 28 | 2.9045 | 10.03 | 48.15% | 0.4927 |
| 2 | 20 | 30 | 2.8959 | 10.78 | 47.61% | 0.4782 |
| 3 | 29 | 39 | 2.8855 | 13.43 | 48.80% | 0.4997 |
| 4 | 28 | 38 | 2.8910 | 13.09 | 49.47% | 0.5087 |

## 7. Comparison with Completed M1 (Ingredients-Only TF-IDF + LogReg)

| Metric (Full Test, 6,826 rows) | M1 (TF-IDF + LogReg) | M2 Blend (LaBSE + MLP, 5-seed) | Difference (M2 − M1) |
|---|---:|---:|---:|
| Exact Accuracy | 51.58% | 48.46% ± 0.71% | -3.13 pp |
| Adjacent Accuracy (±1) | 86.01% | 88.22% ± 0.26% | +2.21 pp |
| Three-Tier Accuracy | 77.03% | 77.10% ± 0.50% | +0.07 pp |
| Macro-F1 | 0.5185 | 0.4937 ± 0.0114 | -0.0248 |
| Ordinal MAE | 0.6767 | 0.6700 ± 0.0084 | -0.0067 |
| QWK | 0.7869 | 0.8017 ± 0.0048 | +0.0149 |
| Multiclass Log Loss | 1.1967 | 1.2211 ± 0.0123 | +0.0244 |
| Multiclass Brier Score | 0.6146 | 0.6311 ± 0.0059 | +0.0166 |
| ECE | 0.0238 | 0.0308 ± 0.0132 | +0.0070 |

## 8. Limitations & Deviations
- 84 identical-description groups with conflicting grades; 69 provenance ties remain pending human review; multilingual ingredient text; Strategy A ingredient-disjoint test evaluation.
- Statistical significance is not claimed from overlapping confidence intervals alone.

**STOPPED after M2** — awaiting explicit approval before starting M3a or any other model.
