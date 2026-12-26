# Checkpoint 3.2 — Provenance Human Review & Phase 2 Baseline Preparation Summary

## Part A — Provenance Review Preparation (69 Groups / 167 Candidates)
- Independently verified against `provenance_tie_recovery.csv`: **69** groups, **167** candidates.
- Identical ingredients: **69/69** | Identical packaging: **69/69** | Identical Eco-Grade: **69/69**.
- Differing product names: **66/69** | Differing secondary nutrition: **15/69**.
- Created `provenance_group_review.csv` (69 rows, empty `human_decision`/`human_notes`), `provenance_candidate_review.csv` (167 rows, full text), `provenance_review_guide.md`, and `provenance_human_decisions_template.csv`.

## Part B — Primary Split Freeze & Limitations
- Recorded `primary_strategy = A_conservative` (`approval_status = user_approved`) in `primary_split_approval.json`.
- SHA-256 hashes of `data/splits/{train,validation,test}.parquet` match `data/splits_candidates/conservative/` byte-for-byte (`split_regenerated = false`, `authoritative_split_modified = false`).
- Documented Strategy A (`0 / 6,826` ingredient overlap; `2,152 / 6,826` = `31.53%` name overlap) vs. Strategy B (`1,300 / 6,826` ingredient overlap; `2,098 / 6,826` = `30.74%` name overlap).

## Part C — Phase 2 Baseline Preparation (No Models Trained)
- Created `phase2_feature_allowlist.json` covering all columns in `train.parquet` plus provenance-only columns.
- Defined `E0–E5` under **Regime 1 (Strict Text/Composition)** and `E5_meta` under **Regime 2 (Metadata-Enabled)**.
- Prepared specs for `LaBSE`, `paraphrase-multilingual-mpnet-base-v2`, and `multilingual-e5-base` (Unicode preserved, no ASCII stripping, no translation) and candidate baseline models (Majority, TF-IDF + LogReg, TF-IDF + XGBoost Multiclass/CORAL, Multilingual Encoder + MLP CORAL).

**STOPPED at Checkpoint 3.2** — zero models trained, awaiting your Phase 2 go-ahead (and optional provenance tie decisions).
