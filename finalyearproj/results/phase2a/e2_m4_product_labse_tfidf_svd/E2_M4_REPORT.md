# Phase 2A — E2 / Model 4: Product-Only LaBSE + TF-IDF SVD (Unified Softmax MLP) Report

> **Scope & Integrity Notice:** E2 M4 predicts Open Food Facts 7-class Eco-Grade labels (`A+..F`) using **only** `product_name_normalized` (Unicode NFC preserved) on the approved Strategy A (`A_conservative`: `31,850` / `6,826` / `6,826`) split. It uses Softmax `CrossEntropyLoss` only (no CORAL head) and does not compute lifecycle LCA scores.

## 1. Architecture & Configuration Inheritance (vs. E1 M4)
- **Reused Components:** Approved Strategy A hashes & loader (`train_e2_m1`), verified frozen LaBSE cache (`sentence-transformers/LaBSE` rev `836121a0533e5664b21c7aacc5d22951f2b8b25b`, `768-d`, `max_seq_length=256`, L2-normalized) from E2 M3 (`1.103s` verification load), and unified evaluation/bootstrap helpers.
- **Inherited from E1 M4:** Frozen LaBSE embeddings, 2-hidden-layer MLP `(512, 256)` with ReLU + Dropout, `Adam(lr=1e-3, weight_decay=1e-4)`, `batch_size=256`, `patience=10`, Softmax `CrossEntropyLoss` only, 5-seed ensemble averaging, and no test-set temperature calibration.
- **New Hybrid Components:** Train-only Word TF-IDF `(1,3)` [max `15,000`, actual `15000`] + Char TF-IDF `(3,5)` [max `15,000`, actual `15000`] -> `30000` sparse features -> Train-only `TruncatedSVD(256, random_state=42)` (cumulative explained variance `38.9888%`) concatenated with `768-d` LaBSE = **`1,024-d`** input into `1024 → 512 → 256 → 7`.
- **Product-Name-Specific & Selection Update:** Selected dropout (`0.4`) and per-epoch best checkpoints via validation **Macro-F1** (Section 5 protocol; E1 M4 used validation loss for epoch checkpointing and validation Macro-F1 for dropout choice).

## 2. Controlled Validation Ablations (5 Seeds, Validation Split n=6,826 Only)
| Ablation | Input Representation | Dim | Val Exact Acc (Mean±Std) | Val Macro-F1 (Mean±Std) | Val QWK (Mean±Std) | Val MAE |
|---|---|---:|---:|---:|---:|---:|
| A | LaBSE Only (768-d) | 768 | 46.99% ± 0.28% | 0.4774 ± 0.0040 | 0.7380 ± 0.0016 | 0.7847 |
| B | TF-IDF + SVD Only (256-d) | 256 | 49.44% ± 0.28% | 0.5063 ± 0.0020 | 0.7787 ± 0.0035 | 0.7041 |
| C | Unified LaBSE + TF-IDF SVD (1,024-d) | 1024 | 49.53% ± 0.21% | 0.5076 ± 0.0033 | 0.7785 ± 0.0017 | 0.7075 |

- **Validation Decision:** Hybrid (C, 1,024-d) achieves the highest 5-seed validation Macro-F1 (0.5076) and Exact Accuracy (49.53%), beating LaBSE-only (0.4774) and TF-IDF/SVD-only (0.5063).

## 3. Five-Seed Hybrid (1,024-d) Runs & Final Ensemble
| Seed | Best Epoch | Val Macro-F1 | Val Exact Acc | Test Exact Acc | Test Adj ±1 | Test 3-Tier | Test Macro-F1 | Test MAE | Test QWK | Fit (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 19 | 0.5075 | 49.62% | 48.56% | 84.69% | 76.12% | 0.4914 | 0.7203 | 0.7717 | 9.91 |
| 1 | 14 | 0.5031 | 49.28% | 48.81% | 85.17% | 76.19% | 0.4942 | 0.7104 | 0.7791 | 8.13 |
| 2 | 22 | 0.5107 | 49.62% | 49.52% | 84.65% | 76.30% | 0.5030 | 0.7124 | 0.7747 | 10.79 |
| 3 | 15 | 0.5110 | 49.78% | 48.73% | 84.27% | 76.15% | 0.4919 | 0.7252 | 0.7682 | 8.46 |
| 4 | 23 | 0.5059 | 49.34% | 48.87% | 84.12% | 76.28% | 0.4987 | 0.7288 | 0.7708 | 11.24 |
- **5-Seed Individual Mean ± Std (Test):** Exact Acc `48.90% ± 0.36%` | Macro-F1 `0.4958 ± 0.0049` | QWK `0.7729 ± 0.0042`.
- **5-Seed Ensemble Validation (`n=6,826`):** Exact Acc `51.36%` | Adj ±1 `86.04%` | 3-Tier `77.64%` | Macro-F1 `0.5255` | MAE `0.6740` | QWK `0.7923` | Log Loss `1.2141` | ECE `0.0569`.
- **5-Seed Ensemble Full Test (`n=6,826`):** Exact Acc `50.16%` [48.90%, 51.38%] | Adj ±1 `85.44%` | 3-Tier `77.20%` | Macro-F1 `0.5099` | Weighted-F1 `0.5007` | MAE `0.6946` | QWK `0.7833` | Off-by-≥2 `14.56%` | Log Loss `1.2171` | Brier `0.6275` | ECE `0.0672`.

## 4. Per-Class Full Test Performance (5-Seed Ensemble)
| Grade | Support | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| A+ | 1081 | 0.5704 | 0.6068 | 0.5881 |
| A | 1229 | 0.4907 | 0.4288 | 0.4577 |
| B | 1327 | 0.4894 | 0.4695 | 0.4792 |
| C | 1209 | 0.4724 | 0.5517 | 0.5090 |
| D | 1077 | 0.4667 | 0.4615 | 0.4641 |
| E | 679 | 0.5045 | 0.4993 | 0.5019 |
| F | 224 | 0.6389 | 0.5134 | 0.5693 |

## 5. Name-Overlap Generalization & Empty-Name Audit
| Subset | Rows | Exact Acc (95% CI) | Adj ±1 | 3-Tier | Macro-F1 | MAE | QWK | Log Loss | Brier | ECE |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Full Test | 6826 | 50.16% [48.90%, 51.38%] | 85.44% | 77.20% | 0.5099 | 0.6946 | 0.7833 | 1.2171 | 0.6275 | 0.0672 |
| test_name_unseen | 4650 | 48.02% [46.58%, 49.44%] | 83.94% | 75.16% | 0.4812 | 0.7452 | 0.7508 | 1.2851 | 0.6477 | 0.0719 |
| test_name_seen | 2154 | 55.01% [52.83%, 57.06%] | 89.00% | 82.03% | 0.5723 | 0.5757 | 0.8539 | 1.0642 | 0.5818 | 0.0653 |
- **Empty Product Names:** Train `228`, Validation `32`, Test `22` (0% removed). TF-IDF & SVD vectors for empty strings are all-zero, whereas LaBSE produces a finite identical L2-normalized vector (`norm=1.0`, max diff `0.0e+00`); on test (`n=22`), Exact Acc = `27.27%`, Adj ±1 = `54.55%`, all predicted `d`.

## 6. Paired Comparisons (Same Row IDs, Full Test & `test_name_unseen`)
| Slice | Comparator | Δ Exact Acc (pp) | Δ Adj ±1 (pp) | Δ 3-Tier (pp) | Δ Macro-F1 | Δ MAE | Δ QWK | McNemar p-value |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Full Test | E1 M1 (Ing LogReg) | -1.42 | -0.57 | +0.18 | -0.0086 | +0.0179 | -0.0036 | 4.449e-02 |
| Full Test | E1 M4 (Ing LaBSE Softmax) | -1.60 | -3.87 | -1.57 | -0.0115 | +0.0668 | -0.0348 | 2.808e-02 |
| Full Test | E2 M1 (Prod TF-IDF LogReg) | +0.23 | +0.56 | +0.34 | +0.0043 | -0.0032 | -0.0013 | 6.846e-01 |
| Full Test | E2 M2 (Prod TF-IDF XGB) | +3.57 | +4.20 | +4.06 | +0.0440 | -0.1012 | +0.0617 | 9.019e-11 |
| Full Test | E2 M3 (Prod LaBSE+CORAL) | +4.61 | +0.97 | +2.62 | +0.0520 | -0.0586 | +0.0231 | 3.296e-16 |
| Unseen Names | E1 M1 (Ing LogReg) | -2.41 | -1.16 | -0.58 | -0.0287 | +0.0473 | -0.0250 | 5.563e-03 |
| Unseen Names | E1 M4 (Ing LaBSE Softmax) | -2.43 | -4.56 | -2.39 | -0.0329 | +0.0908 | -0.0530 | 6.160e-03 |
| Unseen Names | E2 M1 (Prod TF-IDF LogReg) | -0.19 | +0.37 | +0.04 | +0.0002 | +0.0047 | -0.0051 | 8.067e-01 |
| Unseen Names | E2 M2 (Prod TF-IDF XGB) | +3.55 | +4.34 | +4.04 | +0.0448 | -0.1037 | +0.0663 | 6.709e-07 |
| Unseen Names | E2 M3 (Prod LaBSE+CORAL) | +5.05 | +1.94 | +3.42 | +0.0489 | -0.0755 | +0.0336 | 2.419e-12 |

## 7. Organic/Bio Textual Cue Audit & Direct Research Answers
- **Organic/Bio Cues:** Train `1966` (6.1727%), Val `438` (6.4166%), Test `405` (5.9332%). Cue-present Exact Acc (`n=405`): `65.19%` vs Cue-absent (`n=6421`): `49.21%`.
- **Does Hybrid (1,024-d) outperform LaBSE-only (768-d) on validation?** Yes (Hybrid `49.53%` / Macro-F1 `0.5076` vs LaBSE-only `46.99%` / Macro-F1 `0.4774`).
- **Does Hybrid outperform TF-IDF/SVD-only (256-d) on validation?** Yes (Hybrid `49.53%` / Macro-F1 `0.5076` vs SVD-only `49.44%` / Macro-F1 `0.5063`).
- **Key Takeaway on Product-Name-Only Limits:** While adding TF-IDF SVD(256) helps close much of the gap against E2 M1 compared to plain LaBSE+CORAL (E2 M3), short names lack full ingredient weights, origin, and packaging data—producing higher seen-name memorization (`55.01%`) vs unseen names (`48.02%`).
