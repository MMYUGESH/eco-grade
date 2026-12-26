# Checkpoint 3.1 — Primary Split Verification, Name-Overlap Audit, Provenance Tie Recovery & Human-Review Preparation

- **Execution timestamp (UTC):** `2026-12-17T17:31:26.830954+00:00`
- **Reproducible command:** `python3 finalyearproj/src/data/checkpoint3_1_audit.py`

## Explicit Answers to Checkpoint 3.1 Questions

1. **Is Strategy A an exact verified copy of the current primary split?** **[Verified]** **Yes** (`strategy_a_is_exact_verified_copy = True`). All 3 Parquet files have identical SHA-256 hashes, row IDs, barcodes, and 7-grade counts; no copy was needed.
2. **Were any rows moved or groups regenerated?** **[Verified]** **No.** Zero rows were moved and no split-generation function was called.
3. **Is Strategy B unchanged?** **[Verified]** **Yes.** Existing `finalyearproj/data/splits_candidates/refined/` files were read-only verified.
4. **Is the approximately 32% product-name overlap confirmed?** **[Automatically Computed]** **Yes** — exact normalized product-name overlap in test is **31.53%** (Strategy A) and **30.74%** (Strategy B).
5. **Exact product-name overlap percentages:** Strategy A = **31.53%** of test records (2,152 / 6,826); Strategy B = **30.74%** (2,098 / 6,826).
6. **Exact ingredient overlap percentages:** Strategy A = **0.00%** (0 / 6,826); Strategy B = **19.04%** (1,300 / 6,826).
7. **Were all 69 provenance tie groups and 167 candidates independently verified?** **[Automatically Computed]** **Yes** — 69 groups, 167 candidate rows recovered and verified (`discrepancies = 0`).
8. **Were any provenance candidates recovered from the raw dump?** **[Verified]** **Yes** — `checkpoint3_provenance_ties_69.csv` had only 69 summary rows, so all 167 candidate rows were re-derived from `en.openfoodfacts.org.products.csv` into `provenance_tie_recovery.csv`.
9. **Does the human-review CSV contain both products' actual names, full ingredient text, and packaging text?** **[Verified]** **Yes** — `checkpoint3_1_human_review_ready.csv` has 100 self-contained pairs with full raw text; missing counts: `{}`.
10. **Are any manual provenance or near-duplicate decisions still pending?** **[Requires Human Decision]** **Yes** — approval of the 69 provenance ties, optional human annotation of the 100 near-duplicate pairs (`human_decision` left empty), and final approval of Strategy A vs. Strategy B.
11. **Did the checkpoint modify any authoritative data or train any models?** **[Verified]** **No** — zero authoritative files modified, zero models trained.

## Task 0 — Primary Split vs. Strategy A Hash & Count Verification `[Verified]`

| Split | Auth Rows | Strategy A Rows | Auth SHA-256 (prefix) | Strategy A SHA-256 (prefix) | Exact Match? |
|---|---:|---:|---|---|:---:|
| `train` | 31,850 | 31,850 | `15620bffae661d61` | `15620bffae661d61` | `True` |
| `validation` | 6,826 | 6,826 | `1228a54c17fd1404` | `1228a54c17fd1404` | `True` |
| `test` | 6,826 | 6,826 | `a9801f1f33f28cda` | `a9801f1f33f28cda` | `True` |

## Task 1 — Independent Provenance Tie Recovery (69 Groups, 167 Candidates) `[Automatically Computed]`
- Identical `ingredients_text` within group: **69 / 69**
- Identical `packaging_en` within group: **69 / 69**
- Identical `environmental_score_grade` within group: **69 / 69**
- Groups with differing `product_name`: **66 / 69**
- Groups with differing secondary nutrition: **15 / 69**

## Task 2 — Product-Name Overlap Comparison `[Automatically Computed]`

| Metric | Strategy A — Conservative | Strategy B — Refined |
|---|---:|---:|
| Train records | 31,850 | 31,850 |
| Test records | 6,826 | 6,826 |
| Test records with usable names | 6,804 | 6,796 |
| Test records with a name present in train | 2,152 | 2,098 |
| Test name overlap (% of test records) | 31.53% | 30.74% |
| `test_name_unseen` records | 4,652 | 4,698 |
| `test_name_unseen` (% of test records) | 68.15% | 68.83% |
| Distinct train names | 25,988 | 25,422 |
| Distinct test names | 5,375 | 5,888 |
| Shared distinct names | 1,056 | 1,296 |

> *Limitation note:* Shared product names across different barcodes/brands/packaging do not constitute barcode or duplicate-group leakage, but they limit strict unseen-product-name generalization—which is why `test_name_unseen` (~68% of test) must be reported alongside the full test set in Phase 2 name-only experiments.

## Task 3 — Self-Contained Human-Review Table `[AI-Proposed, Not Human-Verified]`
- Output: `finalyearproj/results/audit/checkpoint3_1/checkpoint3_1_human_review_ready.csv` (**100** pairs).
- AI-proposed category counts: `{'Same ingredients but different product': 32, 'Near-duplicate product': 26, 'Similar category but different product': 16, 'Uncertain — requires manual decision': 12, 'False-positive similarity': 12, 'Exact duplicate': 2}`.
- Missing text fields: `{}` (all pairs have full product names, ingredients, and packaging for independent review).
- Suggested `human_decision` vocabulary: `['same_product', 'near_duplicate', 'different_products', 'uncertain', 'false_positive', 'not_reviewed']` (`human_decision` and `human_notes` left empty).

## Task 4 — Strategy Integrity Summary `[Automatically Computed]`

| Check (Train–Val / Train–Test / Val–Test shared keys) | Strategy A — Conservative | Strategy B — Refined |
|---|---|---|
| `barcode` | 0 / 0 / 0 | 0 / 0 / 0 |
| `exact_dup_group` | 0 / 0 / 0 | 0 / 0 / 0 |
| `near_dup_095` | 0 / 0 / 0 | 0 / 0 / 0 |
| `primary_group` | 0 / 0 / 0 | 748 / 766 / 307 |
| `ingredients_key` | 0 / 0 / 0 | 777 / 795 / 318 |
| `product_name_normalized_exact` | 1076 / 1056 / 560 | 1346 / 1296 / 614 |

**STOPPED at Checkpoint 3.1** — awaiting explicit approval before Phase 2 model development.
