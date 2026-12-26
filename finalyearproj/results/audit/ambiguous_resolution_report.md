# Phase 1 — Task 1.2: Ambiguous Record Provenance Verification Report

## 1. Inputs & Scope Verified
- Ambiguous groups audited: **288** (`candidate_rank == 0` verified: **288**)
- Total candidate rows audited across ambiguous groups: **654**
- Verified against original processed records in `finalyearproj/data/mtl/{train,val,test}.csv` and raw dump `en.openfoodfacts.org.products.csv`.
- `candidate_rank == 0` equals true pre-tiebreak minimum `raw_row_idx` (`keep="first"` in `prepare_mtl_dataset.py`): **288 / 288**

## 2. First-Occurrence (`candidate_rank == 0`) Verification Summary
- **Complete matches on all 15 original processed fields:** **288 / 288**
  - Unique match among group candidates (only `candidate_rank == 0` matches all 15 original fields): **219**
  - Multi-candidate tie on all 15 original fields (other candidates also match all 15 original fields; differ only on fields absent from old CSV): **69**
- **Partial matches (discrepancy on ≥1 original field):** **0**
- **`categories_en` agreement for `candidate_rank == 0`:** **288 / 288** (discrepancies: **0**)

## 3. Per-Field Verification Against Original Processed Records

| Field | Status in Old CSV | Matches (`rank == 0`) | Mismatches (`rank == 0`) | Groups Where Candidates Differ |
|---|---|---:|---:|---:|
| `ingredients_text` | Present | 288 | 0 | 0 |
| `packaging_en` | Present | 288 | 0 | 0 |
| `environmental_score_grade` | Present | 288 | 0 | 0 |
| `main_category_en` | Present | 288 | 0 | 81 |
| `categories_en` | Present | 288 | 0 | 144 |
| `countries` | Present | 288 | 0 | 35 |
| `labels_en` | Present | 288 | 0 | 171 |
| `nutriscore_grade` | Present | 288 | 0 | 4 |
| `clean_ingredients` | Present | 288 | 0 | 0 |
| `clean_packaging` | Present | 288 | 0 | 0 |
| `stage1_text` | Present | 288 | 0 | 0 |
| `energy-kcal_100g` | Present | 288 | 0 | 0 |
| `proteins_100g` | Present | 288 | 0 | 6 |
| `fat_100g` | Present | 288 | 0 | 4 |
| `carbohydrates_100g` | Present | 288 | 0 | 4 |
| `product_name` | Absent from old CSV | N/A | N/A | 258 |
| `saturated-fat_100g` | Absent from old CSV | N/A | N/A | 25 |
| `sugars_100g` | Absent from old CSV | N/A | N/A | 18 |
| `fiber_100g` | Absent from old CSV | N/A | N/A | 32 |
| `salt_100g` | Absent from old CSV | N/A | N/A | 39 |
| `fruits-vegetables-legumes_100g` | Absent from old CSV | N/A | N/A | 10 |

## 4. Discrepancy & Provenance Explanation
- **Discrepancies between `candidate_rank == 0` and old processed fields:** **0**
- All 288/288 `candidate_rank == 0` rows correspond to the exact minimum `raw_row_idx` among all pre-tiebreak candidates, matching pandas `drop_duplicates(subset=['ingredients_text', 'packaging_en', 'environmental_score_grade'], keep='first')` in `prepare_mtl_dataset.py`.
- All 288/288 `candidate_rank == 0` rows match `categories_en` exactly (and 288/288 match `main_category_en`, `countries`, `labels_en`, `nutriscore_grade`, `ingredients_text`, `packaging_en`, `clean_ingredients`, `clean_packaging`, `stage1_text`, `environmental_score_grade`, and all 4 original nutrition Z-scores).
- Out of 288 groups, 219 groups are UNIQUELY disambiguated to `candidate_rank == 0` when considering all 15 original processed fields (such as `main_category_en`, `categories_en`, `labels_en`, `countries`, `nutriscore_grade`), because competing raw candidates fail on one or more of those original fields.
- For the remaining 69 groups, multiple raw candidates match all 15 original processed fields and differ ONLY on fields absent from the original CSV (`product_name` and/or the 5 extra nutrition columns: `saturated-fat_100g`, `sugars_100g`, `fiber_100g`, `salt_100g`, `fruits-vegetables-legumes_100g`). Because `prepare_mtl_dataset.py` ran `drop_duplicates(..., keep='first')` directly on the raw stream, `candidate_rank == 0` is deterministically the exact row that produced the processed record in all 288/288 groups.

## 5. Unresolved Provenance Issues & Recommendation
- **Unresolved provenance issues:** 1
- In 69 groups, >1 candidate barcode satisfies all 15 fields stored in the legacy/authoritative CSV (differing only on `product_name` or the 5 additional nutrition columns not stored in the original CSV). While `candidate_rank == 0` (`keep='first'`) is proven with 100% fidelity to be the exact source occurrence selected by `prepare_mtl_dataset.py`, explicit user approval of Option A is required before locking those 69 + 219 = 288 barcode assignments into `master_7grade.parquet`.

### Recommendation: **APPROVE OPTION A (Select candidate_rank == 0 matching keep='first' provenance, with provenance flag)**
`candidate_rank == 0` achieves 288/288 (100.0%) exact agreement across ALL 15 columns present in the original processed dataset (including `categories_en`: 288/288, `main_category_en`: 288/288, `labels_en`: 288/288, `countries`: 288/288, `nutriscore_grade`: 288/288, and all 4 Z-scored nutrition columns), and is the exact first raw-file occurrence (`min(raw_row_idx)`) in 288/288 cases. Accepting Option A faithfully reproduces `prepare_mtl_dataset.py` (`45,502` total records, exact 7-class counts preserved) while preserving full auditability via a `matching_provenance_status` / `had_multi_candidate_tie_on_old_fields` flag.

**STOPPED at Task 1.2 Checkpoint — awaiting explicit approval before proceeding to Task 1.2 master dataset creation or any subsequent tasks.**
