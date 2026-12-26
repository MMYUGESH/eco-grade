# Phase 2A — E1 / Model M6a (Core Ingredient-Aware LaBSE Hybrid) Report

> **Scope & Interpretation Notice:** M6a predicts existing Open Food Facts Eco-Grade labels from `ingredients_normalized` only. It does **not** independently calculate lifecycle environmental impact.

## 1. M4 Reproduction Validation (M6-A, 5 Seeds)
- **M6-A 5-seed Exact Accuracy:** `50.70%` vs. **M4 Reference:** `50.70%` (diff `0.0000 pp` < `0.50 pp` — **PASS**).

## 2. Individual-Ingredient Parsing & Deduplication
- Parsed `307,452` ingredient occurrences into **`93,369`** unique strings (`0` empty/invalid parses).
- Individual LaBSE encoding time: `182.94s` | Cache size: `273.54 MB`.

## 3. Three-Seed Validation Ablations (M6-A .. M6-G)

| Code | Description | Dim | Val Macro-F1 | Val Exact Acc | Val MAE | Val QWK | Runtime |
|---|---|---:|---:|---:|---:|---:|---:|
| M6-A | Full-list LaBSE only | 768 | 0.5214 ± 0.0048 | 50.83% | 0.6708 | 0.7989 | 41.35s |
| M6-B | Full-list LaBSE + numerical features | 777 | 0.5218 ± 0.0039 | 50.73% | 0.6721 | 0.7947 | 44.28s |
| M6-C | Full-list LaBSE + max pooling | 1536 | 0.5264 ± 0.0078 | 51.29% | 0.6543 | 0.8051 | 34.68s |
| M6-D | Full-list LaBSE + mean pooling | 1536 | 0.5186 ± 0.0024 | 50.75% | 0.6657 | 0.8013 | 39.5s |
| M6-E | Full-list LaBSE + max+mean pooling | 2304 | 0.5389 ± 0.0038 | 52.57% | 0.6359 | 0.8132 | 46.56s |
| M6-F | Full-list LaBSE + position-weighted mean pooling | 1536 | 0.5320 ± 0.0019 | 51.93% | 0.6459 | 0.8100 | 39.62s |
| M6-G | Full-list LaBSE + max_mean pooling + numerical + multilingual indicators | 2338 | 0.5411 ± 0.0111 | 52.67% | 0.6246 | 0.8216 | 44.82s |

- **Selected Configuration (Task 8.2 Rule):** **`M6-F`** (`Full-list LaBSE + position-weighted mean pooling`, tolerance `0.0111`).

## 4. Final Five-Seed Test Results & Paired M4 Comparison
- **Exact Accuracy:** 51.85% ± 0.46% (Seed-0 CI: [50.66%, 53.05%])
- **Adjacent Accuracy (±1):** 89.14% ± 0.40%
- **Three-Tier Accuracy:** 78.72% ± 0.50%
- **Macro-F1:** 0.5270 ± 0.0046
- **Ordinal MAE / QWK:** MAE 0.6281 ± 0.0083 | QWK 0.8186 ± 0.0024
- **Paired Bootstrap Δ Exact Acc (M6a − M4, Seed 0):** `+1.41%` (95% CI: `[+0.48%, +2.40%]`)
- **McNemar's Test (M4 vs M6a Seed 0):** discordant `M4✓/M6✗=555`, `M4✗/M6✓=652`, exact p-value `0.005701`.

## 5. Organic-Cue Subgroup & Explainability
- **Test rows with organic cues:** `468` (M4 acc `61.54%` vs M6a `62.39%`).
- **Test rows without organic cues:** `6358` (M4 acc `49.65%` vs M6a `51.12%`).
- **Total execution:** `623.46s` | **Peak RSS:** `2662.36 MB`.
