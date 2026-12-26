# Phase 2A — E1 / Model 5 (M5: Multilingual MPNet + MLP Softmax-Only) Report

> **Scope & Interpretation Notice:** M5 predicts existing Open Food Facts Eco-Grade labels (`environmental_score_grade`) from `ingredients_normalized` only. It does **not** independently calculate lifecycle environmental impact.

## 1. Objective & Encoder Provenance
- Evaluates `sentence-transformers/paraphrase-multilingual-mpnet-base-v2` (pinned commit `4328cf26390c98c5e3c738b4460a05b95f4911f5`, `XLMRobertaTokenizerFast`, `max_seq_length=128`, L2-normalized `768-d` embeddings) with the exact same `768 → 512 → 256 → 7` Softmax-only MLP used in M4.
- **Sequence length disclosure:** `paraphrase-multilingual-mpnet-base-v2` has native `max_seq_length=128` in `sentence_bert_config.json` & `tokenizer_config.json`, whereas M4 (`LaBSE`) used `256`.

## 2. Embedding Cache & Training Configuration
- **Cache:** `/Users/yugesh/Documents/AI/case study/finalyearproj/data/cache/m5_multilingual_mpnet` (total encoding time `233.06s` on `cpu`; cache load `0.03s`).
- **Selected Dropout (Seed-0 Val):** `0.4` (Adam `lr=0.001`, `weight_decay=0.0001`, `batch_size=256`, `patience=10`).

## 3. Five-Seed Test Results (Seeds 0–4)
- **Exact Accuracy:** 49.45% ± 0.53%
- **Adjacent Accuracy (±1):** 86.60% ± 0.67%
- **Three-Tier Accuracy:** 77.04% ± 0.36%
- **Macro-F1:** 0.4962 ± 0.0068
- **Ordinal MAE:** 0.7026 ± 0.0150
- **QWK:** 0.7723 ± 0.0062
- **Log Loss:** 1.2011 ± 0.0049
- **Brier Score:** 0.6231 ± 0.0018
- **ECE (10-bin):** 0.0319 ± 0.0090

## 4. Minority Classes (Seed 0 Test)
- **Grade E (`support=679`):** Precision `0.5436`, Recall `0.5140`, F1 `0.5284`.
- **Grade F (`support=224`):** Precision `0.6515`, Recall `0.3839`, F1 `0.4831`.

## 5. Runtime, Explainability & Comparison
- **5-seed training time:** `87.48s` | **Total execution:** `351.98s` | **Peak RSS:** `2207.94 MB`.
- **Explainability:** Dense 768-d MPNet embeddings do not support token-level TF-IDF feature importance.
- **Selective prediction:** Not included (no prior model has a completed selective prediction analysis).
- See `comparison_m1_to_m5.md` for the full 6-model comparison and M4-vs-M5 analysis.
