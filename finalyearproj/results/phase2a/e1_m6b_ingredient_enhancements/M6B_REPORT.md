# Phase 2A — E1 / Model M6b (Ingredient-Aware Enhancements) Report

> **Scope & Interpretation Notice:** M6b predicts existing Open Food Facts Eco-Grade labels from `ingredients_normalized` only. It does **not** independently calculate lifecycle environmental impact.

## 1. M6a Baseline Reused
- Reused **M6-F** (`Full-list LaBSE 768-d + 1/i position-weighted individual-ingredient pooling 768-d = 1,536-d`), MLP `1536 → 512 → 256 → 7`, Dropout `0.4`, Adam `lr=1e-3`, `weight_decay=1e-4`, `batch_size=256`.

## 2. Controlled Enhancement Findings
- **Salient-First Compaction (Task 4):** At `token_budget=180` (LaBSE 256-subword limit), only `0.0628%` of train, `0.0%` of validation, and `0.0293%` of test lists exceeded the budget (avg `27.7` tokens in train, `16.83` in val).
- **TF-IDF + TruncatedSVD(256) (Task 5):** Word `(1,3)` vocab `15,000` (exp. var `0.3711`), Char `(3,5)` vocab `15,000` (exp. var `0.5909`), Combined exp. var `0.4547`.
- **Unsupervised KMeans Soft Clusters (Task 6):** Tested `K in [10, 20, 30, 40]` on train LaBSE embeddings only; selected `K=10` (`temperature=0.1`).

## 3. Three-Seed Validation Ablations (`M6b-A .. M6b-F`)

| Code | Description | Dim | Val Macro-F1 | Val Exact Acc | Val MAE | Val QWK | Runtime |
|---|---|---:|---:|---:|---:|---:|---:|
| M6b-A | M6a control (Full-list + 1/i pooling) | 1536 | 0.5320 ± 0.0019 | 51.93% | 0.6459 | 0.8100 | 39.79s |
| M6b-B | M6a + salient-first compaction | 1536 | 0.5339 ± 0.0070 | 51.96% | 0.6381 | 0.8173 | 41.46s |
| M6b-C | M6a + Word TF-IDF (1,3) SVD-256 | 1792 | 0.5523 ± 0.0031 | 53.73% | 0.6027 | 0.8345 | 32.46s |
| M6b-D | M6a + Char TF-IDF (3,5) SVD-256 | 1792 | 0.5551 ± 0.0056 | 54.05% | 0.5982 | 0.8348 | 30.16s |
| M6b-E | M6a + Word+Char TF-IDF SVD-256 | 1792 | 0.5669 ± 0.0047 | 54.81% | 0.5857 | 0.8396 | 30.74s |
| M6b-F | M6a + Unsupervised Soft Clusters (K=10) | 1546 | 0.5361 ± 0.0046 | 52.03% | 0.6390 | 0.8177 | 39.81s |

- **Selected Configuration (Task 9.2 Rule):** **`M6b-E`** (`M6a + Word+Char TF-IDF SVD-256`, tolerance `0.0050`).

## 4. Final Five-Seed Test Results & Paired M4 Comparison
- **Exact Accuracy:** 54.00% ± 0.54%
- **Adjacent Accuracy (±1):** 89.74% ± 0.13%
- **Three-Tier Accuracy:** 79.85% ± 0.46%
- **Macro-F1 / QWK / MAE:** 0.5493 ± 0.0067 | QWK 0.8327 | MAE 0.5958
- **Grade E (`support=679`) F1:** `0.5917` | **Grade F (`support=224`) F1:** `0.5867`.
- **Paired vs M4 (2,000 bootstrap, Seed 0):** Δ Exact Acc `+3.96%` (95% CI `[+2.93%, +5.04%]`), McNemar `p=4.162e-13`.

## 5. Subgroup Analysis (Organic & Origin Text Cues)
- **Test organic-cue rows (`n=468`):** Exact Acc `65.60%` vs non-cue (`n=6358`): `53.59%`.
- **Test origin-cue rows (`n=701`):** Exact Acc `67.19%` vs non-cue (`n=6125`): `52.95%`.
- **Total execution:** `422.47s` | **Peak RSS:** `2228.05 MB`.
