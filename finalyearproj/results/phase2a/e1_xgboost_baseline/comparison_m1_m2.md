# Phase 2A — E1 Comparison: M1 vs M2 vs XGBoostBaseline

## Methodological Disclosure
- **M1 (TF-IDF + Logistic Regression):** Single-seed (`solver_seed=0`) over the full `min_df=2` vocabulary (50,762 word + 86,200 char = 136,962 features).
- **M2 (LaBSE + MLP / CORAL / Blend):** Five-seed (`0..4`) mean ± std over frozen 768-d LaBSE embeddings.
- **XGBoostBaseline:** Five-seed (`0..4`) mean ± std over capped 15,000 word + 15,000 char (`30,000` total) TF-IDF features, with Seed-0 early stopping (`best_iteration=199`, `n_estimators=200`) frozen for all 5 seeds.

## Test-Set Comparison Table (6,826 rows)

| Metric | M1 (Single Seed 0) | M2 Softmax (5-Seed Mean±Std) | M2 CORAL (5-Seed Mean±Std) | M2 Blend (5-Seed Mean±Std) | XGBoostBaseline (5-Seed Mean±Std) | XGBoostBaseline (Seed 0 + 95% Bootstrap CI) |
|---|---:|---:|---:|---:|---:|---:|
| Exact Accuracy | 51.58% | 48.49% ± 0.69% | 43.05% ± 1.35% | 48.46% ± 0.71% | 50.42% ± 0.16% | 50.62% [49.37%, 51.76%] |
| Adjacent Accuracy (±1) | 86.01% | 88.19% ± 0.12% | 86.48% ± 1.20% | 88.22% ± 0.26% | 85.23% ± 0.33% | 85.26% [84.41%, 86.11%] |
| Three-Tier Accuracy | 77.03% | 77.05% ± 0.55% | 76.36% ± 0.53% | 77.10% ± 0.50% | 76.77% ± 0.32% | 76.62% [75.58%, 77.56%] |
| Macro-F1 | 0.5185 | 0.4947 ± 0.0110 | 0.4196 ± 0.0214 | 0.4937 ± 0.0114 | 0.5112 ± 0.0024 | 0.5135 [0.4993, 0.5264] |
| Weighted-F1 | 0.5143 | 0.4847 ± 0.0075 | 0.4147 ± 0.0253 | 0.4845 ± 0.0077 | 0.5025 ± 0.0016 | 0.5047 |
| Ordinal MAE | 0.6767 | 0.6718 ± 0.0070 | 0.7329 ± 0.0275 | 0.6700 ± 0.0084 | 0.7089 ± 0.0055 | 0.7069 [0.6868, 0.7291] |
| QWK | 0.7869 | 0.7997 ± 0.0044 | 0.8004 ± 0.0076 | 0.8017 ± 0.0048 | 0.7675 ± 0.0029 | 0.7665 |
| Off-by-≥2 Rate | 13.99% | 11.81% ± 0.12% | 13.52% ± 1.20% | 11.78% ± 0.26% | 14.77% ± 0.33% | 14.74% |
| Log Loss | 1.1967 | 1.2213 ± 0.0092 | 1.3221 ± 0.0147 | 1.2211 ± 0.0123 | 1.2724 ± 0.0023 | 1.2718 [1.2567, 1.2867] |
| Brier Score | 0.6146 | 0.6309 ± 0.0044 | 0.6783 ± 0.0081 | 0.6311 ± 0.0059 | 0.6289 ± 0.0010 | 0.6287 [0.6215, 0.6357] |
| ECE (10-bin) | 0.0238 | 0.0343 ± 0.0174 | 0.0455 ± 0.0128 | 0.0308 ± 0.0132 | 0.0837 ± 0.0015 | 0.0856 [0.0741, 0.0966] |
| Train Duration (per final run) | 16.65s | N/A | N/A | N/A | 208.63s (5-seed total 1043.78s) | 204.86s |
| Test Inference Duration | N/A | N/A | N/A | N/A | 0.030s | 0.034s |
