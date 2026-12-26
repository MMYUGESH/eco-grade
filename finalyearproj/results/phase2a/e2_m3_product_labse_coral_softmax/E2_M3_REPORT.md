# Phase 2A — E2 / Model 3: Product-Only LaBSE + Dual CORAL & Softmax MLP

> **Controlled Modality Comparison:** Strictly reproduces E1 M2's frozen LaBSE (`768-d`), shared MLP (`768→512→256`), dual CORAL+Softmax loss (`lambda_coral=1.0`), Adam (`lr=1e-3, wd=1e-4`), and validation-only blend/temperature selection on **`product_name_normalized`** (Unicode NFC preserved).

## 1. Configuration & Frozen Selection
- **Encoder:** `sentence-transformers/LaBSE` (rev `836121a0533e5664b21c7aacc5d22951f2b8b25b`), frozen, `max_seq_length=256`, `normalize_embeddings=True`, `cpu`.
- **Empty String Diagnostic (`n=22`):** Raw L2 norm `1.0`, normalized `1.0`, identical across all empty rows (`diff=0.0e+00`), differs from zero vector.
- **Seed-0 Selection (`dropout in [0.2, 0.4]`):** Selected **`dropout=0.4`**, **`w_coral=0.1`**, **`T=1.1620`**.
- **CORAL Monotonicity Violations:** `0` (ordered biases enforced via `cumsum(softplus)`).

## 2. Five-Seed Individual & Ensemble Results
| Seed | Best Ep | Val Loss | Test Blend Acc | Adj ±1 | 3-Tier | Macro-F1 | QWK | Softmax Acc | CORAL Acc |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 26 | 3.1939 | 44.61% | 83.31% | 73.89% | 0.4511 | 0.7460 | 44.61% | 39.39% |
| 1 | 24 | 3.1656 | 43.70% | 83.49% | 73.67% | 0.4353 | 0.7519 | 43.85% | 39.17% |
| 2 | 30 | 3.1403 | 44.54% | 83.30% | 74.07% | 0.4513 | 0.7431 | 44.71% | 40.24% |
| 3 | 26 | 3.1840 | 44.73% | 83.17% | 73.51% | 0.4471 | 0.7446 | 44.86% | 39.50% |
| 4 | 39 | 3.1610 | 45.22% | 83.62% | 73.75% | 0.4576 | 0.7509 | 45.37% | 40.40% |

- **Per-Seed Mean ± Std (Blend Test):** Exact Acc `44.56% ± 0.55%`, Macro-F1 `0.4485 ± 0.0083`, QWK `0.7473 ± 0.0039`.

### Head Diagnostics & Temperature Scaling (5-Seed Ensemble, Full Test)
| Head / Stage | Exact Acc | Adj ±1 | 3-Tier | Macro-F1 | MAE ↓ | QWK ↑ | Log Loss ↓ | ECE ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **CORAL Head** | 41.33% | 83.49% | 74.60% | 0.3927 | 0.7952 | 0.7645 | 1.3915 | 0.0506 |
| **Softmax Head** | 45.74% | 84.21% | 74.61% | 0.4630 | 0.7561 | 0.7567 | 1.3103 | 0.0198 |
| **Final Blended (`w=0.1, T=1.162`)** | 45.55% | 84.47% | 74.58% | 0.4579 | 0.7531 | 0.7602 | 1.3105 | 0.0281 |

### Ensemble Overlap Generalization
| Slice | Rows (% Test) | Exact Acc [95% CI] | Adj ±1 | 3-Tier | Macro-F1 | MAE ↓ | QWK ↑ | Off-by-≥2 ↓ | Log Loss ↓ | Brier ↓ | ECE ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Full Test** | 6,826 (100%) | 45.55% [44.34%, 46.79%] | 84.47% | 74.58% | 0.4579 | 0.7531 | 0.7602 | 15.53% | 1.3105 | 0.6612 | 0.0281 |
| **`test_name_unseen`** | 4,650 (68.12%) | 42.97% [41.51%, 44.28%] | 82.00% | 71.74% | 0.4322 | 0.8206 | 0.7172 | 18.00% | 1.3911 | 0.6849 | 0.0173 |
| **`test_name_seen`** | 2,154 (31.56%) | 51.44% [49.26%, 53.34%] | 90.25% | 81.01% | 0.5149 | 0.5984 | 0.8504 | 9.75% | 1.1304 | 0.6079 | 0.0598 |

- **Grade E (`679`) F1:** `0.4618` | **Grade F (`224`) F1:** `0.4646`.

## 3. Paired Comparisons (Identical Row IDs)
- **vs. E2 M1 (`Product LogReg`, Full Test):** Δ Exact Acc `-4.38 pp`, Δ QWK `-0.0243` (`McNemar p=1.425e-12`) | Unseen Δ Acc `-5.25 pp` (`p=4.636e-11`).
- **vs. E2 M2 (`Product XGBoost`, Full Test):** Δ Exact Acc `-1.04 pp`, Δ QWK `+0.0386` (`McNemar p=8.773e-02`) | Unseen Δ Acc `-1.51 pp` (`p=5.355e-02`).
- **vs. E1 M1 (`Ingredients LogReg`, Full Test):** Δ Exact Acc `-6.04 pp`, Δ QWK `-0.0266` (`McNemar p=2.291e-17`).
- **Empty Names (`n=22`):** Exact Acc `13.64%`, Adj ±1 `40.91%`, Predicted `{'A+': 0, 'A': 0, 'B': 22, 'C': 0, 'D': 0, 'E': 0, 'F': 0}`.
- **Organic Cues (`n=405`):** Present `54.81%` vs. absent `44.96%`.
- **Runtime & Peak Memory:** `151.28s` total (`51.57s` LaBSE, `72.10s` fit) | `1905.28 MB` peak RSS.
