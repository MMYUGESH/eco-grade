# Phase 1 — Checkpoint 1: Original 45,502-Record Matching Report

## 1. Legacy vs. Authoritative Processed Files
- **Legacy 5-class (`data/mtl/`)**: 36,804 rows (train=26,804, val=5,000, test=5,000) — grades: `{'b': 8844, 'a': 8194, 'c': 8063, 'd': 7178, 'e': 4525}`
- **Authoritative 7-class (`finalyearproj/data/mtl/`)**: 45,502 rows (train=35,502, val=5,000, test=5,000)
- **Cross-split exact/text repetition in authoritative splits**: `clean_ingredients` val-in-train=1,247, test-in-train=1,202; `stage1_text` val-in-train=315, test-in-train=290

## 2. Raw Open Food Facts Selection Reproduction
- Raw rows scanned: **4,532,767**
- Filtered candidate pool (`rows_after_packaging_required`): **46,659** (expected from `preprocessing_stats.json`: **46659**)

## 3. Record Matching Summary
1. **Total old records inspected:** 45,502
2. **Zero-match count:** 0
3. **Single-match count:** 44,732 (nutrition check failures: 0, max abs Z-diff: 8.882e-16)
4. **Multiple-match count (before tie-breaking):** 770 (total candidate occurrences involved: 1,927)
5. **Resolved multiple-match count:** 482
   - Resolved uniquely by nutrition tie-breaker: 432
   - Resolved as identical across all approved fields (first raw occurrence): 50
6. **Unresolved ambiguous count:** 288 (nutrition mismatch on multi: 0)
   - Differing-field breakdown among unresolved ambiguous records: `{'product_name': 258, 'salt_100g': 39, 'fruits-vegetables-legumes_100g': 10, 'saturated-fat_100g': 25, 'sugars_100g': 18, 'main_category_en': 81, 'categories_en': 144, 'fiber_100g': 32, 'proteins_100g': 6, 'fat_100g': 4, 'carbohydrates_100g': 4}`

## 4. Exact Nutrition Transformation Recovered
- Artifact: `/Users/yugesh/Documents/AI/case study/finalyearproj/data/z_stats.json`
- Missing-value rule: `pd.to_numeric(col, errors='coerce').fillna(0.0) prior to global (x - mean) / std` | Tolerance: `1e-06` | Zero-evidence epsilon: `1e-12`

| Column | Global Mean | Global Std |
|---|---:|---:|
| `energy-kcal_100g` | 282.959217368961504 | 266.514513301024124 |
| `proteins_100g` | 7.834145960517950 | 7.899121786254847 |
| `fat_100g` | 15.125858846177657 | 18.947978581263161 |
| `carbohydrates_100g` | 27.377836251826704 | 28.261229228632985 |

## 5. Total & Seven-Class Reconciliation
- **Expected total:** 45,502 | **Inspected total:** 45,502 | **Exact 45,502 total match:** `True`
- **Strictly resolved to unique/identical raw candidate:** 45,214 | **Unresolved (requiring review):** 288

| Raw Grade | Expected | Inspected Old | Strictly Resolved | Unresolved Ambiguous | Zero Match | Reconciled? |
|---|---:|---:|---:|---:|---:|:---:|
| `a-plus` | 7,205 | 7,205 | 7,150 | 55 | 0 | `True` |
| `a` | 8,194 | 8,194 | 8,144 | 50 | 0 | `True` |
| `b` | 8,844 | 8,844 | 8,802 | 42 | 0 | `True` |
| `c` | 8,063 | 8,063 | 8,027 | 36 | 0 | `True` |
| `d` | 7,178 | 7,178 | 7,117 | 61 | 0 | `True` |
| `e` | 4,525 | 4,525 | 4,497 | 28 | 0 | `True` |
| `f` | 1,493 | 1,493 | 1,477 | 16 | 0 | `True` |

## 6. Unresolved Issues & Checkpoint 1 Stop Status
- **Checkpoint 1 Gate Status:** `STOP_FOR_REVIEW_UNRESOLVED_AMBIGUITIES`
- 288 multiple-candidate records still have >1 candidate after approved nutrition tie-breaking and differ in approved source/predictive fields ({'product_name': 258, 'salt_100g': 39, 'fruits-vegetables-legumes_100g': 10, 'saturated-fat_100g': 25, 'sugars_100g': 18, 'main_category_en': 81, 'categories_en': 144, 'fiber_100g': 32, 'proteins_100g': 6, 'fat_100g': 4, 'carbohydrates_100g': 4}). See results/audit/ambiguous_records.csv for full candidate comparison before Task 1.2.
