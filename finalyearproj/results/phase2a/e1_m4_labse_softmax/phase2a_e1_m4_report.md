# Phase 2A — E1 / Model 4 (M4: LaBSE + MLP Softmax-Only) Report

> **Scope & Interpretation Notice:** M4 predicts existing Open Food Facts Eco-Grade labels (`environmental_score_grade`) from `ingredients_normalized` only. It does **not** independently calculate lifecycle environmental impact.

## 1. Objective & Architecture
- Standard 7-class MLP (`768 → 512 → 256 → 7`) trained with `CrossEntropyLoss` only on frozen `sentence-transformers/LaBSE` (`max_seq_length=256`, L2-normalized) embeddings — isolating the effect of LaBSE embeddings from M2's CORAL auxiliary loss.

## 2. Embedding Cache Provenance & Training Configuration
- Reused verified M2 LaBSE cache (`/Users/yugesh/Documents/AI/case study/finalyearproj/data/cache/embeddings/LaBSE/ingredients_normalized`), loaded in `0.17s` (`float32`, shapes `[31850, 768]`, `[6826, 768]`, `[6826, 768]`).
- **Selected Dropout (Seed-0 Val):** `0.4` (Adam `lr=0.001`, `weight_decay=0.0001`, `batch_size=256`, `patience=10`, `device=cpu`).

## 3. Five-Seed Test Results (Seeds 0–4)
- **Exact Accuracy:** 50.70% ± 0.60%
- **Adjacent Accuracy (±1):** 88.17% ± 0.26%
- **Three-Tier Accuracy:** 77.99% ± 0.09%
- **Macro-F1:** 0.5124 ± 0.0099
- **Ordinal MAE:** 0.6542 ± 0.0088
- **QWK:** 0.8060 ± 0.0047
- **Log Loss:** 1.1813 ± 0.0050
- **Brier Score:** 0.6125 ± 0.0030
- **ECE (10-bin):** 0.0293 ± 0.0046

## 4. Minority Classes (Seed 0 Test)
- **Grade E (`support=679`):** Precision `0.5318`, Recall `0.6289`, F1 `0.5762`.
- **Grade F (`support=224`):** Precision `0.6643`, Recall `0.4241`, F1 `0.5177`.

## 5. Runtime, Explainability & Comparison
- **5-seed total training time:** `68.10s` | **Total execution:** `93.98s` | **Peak RSS:** `852.77 MB`.
- **Explainability:** Dense 768-d LaBSE embeddings do not support token-level TF-IDF feature importance.
- **Selective prediction:** Not included (no prior model has a completed selective prediction analysis).
- See `comparison_m1_m2_xgb_m3b_m4.md` for the full 5-model table and M2 vs. M4 comparison.
