# Phase 1 — Checkpoint 2: Final 7-Class Dataset, Quality, Duplicate & Leakage Audit Report

## Executive Summary & Checklist Classification (Task 15 Items 1–29)

| # | Task 15 Audit Item | Classification | Summary |
|---:|---|---|---|
| 1 | Original and final record counts | **PASS** | Reconstructed **45,502 / 45,502** records; 0 records deleted |
| 2 | Exact 45,502-record reconciliation | **PASS** | 100% matched and re-verified against original CSV |
| 3 | Matching results (0 / 1 / multi) | **PASS** | Zero=0, Single=44,732, Multi=770 |
| 4 | Multiple-match resolution | **PASS** | 432 nutrition tiebreak + 50 identical + 288 approved Option A `rank==0` (219 unique on old fields, 69 tied) |
| 5 | Seven expected class counts | **PASS** | Exact match across all 7 grades (`a-plus`..`f`) |
| 6 | Primary 70/15/15 split distribution | **PENDING HUMAN REVIEW** | Train=31,850, Val=6,826, Test=6,826; status=`PROVISIONAL_PENDING_HUMAN_REVIEW` |
| 7 | Exact duplicate groups | **PASS** | 45,288 groups (184 groups >1) |
| 8 | Near-duplicate counts (0.85/0.90/0.95) | **PASS** | Pairs passing guards: 0.85=4,853, 0.90=2,668, 0.95=1,042 |
| 9 | Candidate-generation & exhaustiveness | **PASS** | Sparse brute-force cosine radius=0.20; exhaustive within combined_char/combined_word TF-IDF only |
| 10 | Oversized components (>50) | **PENDING HUMAN REVIEW** | Primary groups >50: 4 (exported to `oversized_components.csv`) |
| 11 | Manual-review flags | **PENDING HUMAN REVIEW** | 100 sampled near-dup pairs + oversized components + primary split marked provisional |
| 12 | Near-duplicate review CSV | **PASS** | `finalyearproj/results/audit/near_duplicate_review_sample.csv` (50 ≥0.90 + 50 in 0.80–0.90) |
| 13 | Conflicting-label report | **WARNING** | Exported 5,943 rows across conflict types (`label_conflicts.csv`); 0 cross-split high-confidence conflicts |
| 14 | Cross-split leakage audit | **PASS** | Zero barcode, exact, near-dup 0.95, primary-group, and ingredient-key overlap |
| 15 | Ingredient-only duplicates & legacy overlap | **PASS** | 2,462 multi-row groups; legacy test-in-train=838 -> new=0 |
| 16 | Ingredient-unseen subset | **PASS** | 6,826 rows (equals full test set by primary grouping construction) |
| 17 | Name-unseen subset | **PASS** | 4,650 rows retained; 2,154 excluded overlap; 22 empty excluded |
| 18 | Brand-held-out split | **PASS** | 6,784 held-out (15.01% of eligible), 0 brand overlap, 0 ND095 overlap |
| 19 | Category-held-out split | **WARNING** | Strict hierarchy-coupled infeasible (99.38% max component); fallback held-out=7,107 (15.62%) |
| 20 | Category hierarchy exposure | **WARNING** | 50 held-out main categories appear in train `categories_en`; strict unseen claim disallowed |
| 21 | Nutrition validation | **PASS** | Out-of-bounds nullified to NaN (no zero-fill); suspicious flagged; train-only imputer+scaler fitted |
| 22 | Unicode preservation | **PASS** | 6/6 required tokens preserved unchanged; 0 dataset non-ASCII losses |
| 23 | Language distribution | **PASS** | Lingua detection on all 45,502 product names and ingredients (reporting only) |
| 24 | Excluded feature list | **PASS** | `labels_en` (42 eco-score, 7239 nutri-score), `environmental_score_score`, `nutriscore_grade`, origins, NOVA, IDs excluded |
| 25 | Feature allow-list enforcement | **PASS** | Deliberate leakage & provenance-loading rejections verified |
| 26 | Legacy pipeline differences | **PASS** | Documented below |
| 27 | Unit test results | **PASS** | 29/29 passed (skipped=0, failures=0) |
| 28 | Reproducible rebuild command | **PASS** | Documented below |
| 29 | Limitations & human-review items | **PENDING HUMAN REVIEW** | Listed below |

## 1. Master Dataset & Seven-Class Distribution
- **Master predictive dataset:** `finalyearproj/data/raw_extracted/master_7grade.parquet` (**45,502 rows**, zero provenance-only columns)
- **Provenance table:** `finalyearproj/data/raw_extracted/master_7grade_provenance.parquet` (**45,502 rows**)

| Grade | Total | Total % | Primary Train | Primary Val | Primary Test | Brand Held-Out | Category Held-Out |
|---|---:|---:|---:|---:|---:|---:|---:|
| `a-plus` | 7,205 | 15.83% | 5,043 | 1,081 | 1,081 | 1,198 | 954 |
| `a` | 8,194 | 18.01% | 5,736 | 1,229 | 1,229 | 1,286 | 1,440 |
| `b` | 8,844 | 19.44% | 6,190 | 1,327 | 1,327 | 1,378 | 1,519 |
| `c` | 8,063 | 17.72% | 5,645 | 1,209 | 1,209 | 1,176 | 1,177 |
| `d` | 7,178 | 15.78% | 5,024 | 1,077 | 1,077 | 1,024 | 1,327 |
| `e` | 4,525 | 9.94% | 3,167 | 679 | 679 | 548 | 617 |
| `f` | 1,493 | 3.28% | 1,045 | 224 | 224 | 174 | 73 |

## 2. Provenance Reconciliation & Labels Exclusion
- `single_match`: **44,732** | `resolved_by_nutrition_tiebreaker`: **432** | `resolved_identical_candidates_first_occurrence`: **50** | `resolved_first_occurrence_option_a_approved`: **288** (219 unique on all 15 old fields, 69 multi-candidate ties on old fields).
- **`labels_en` provenance audit (never used as predictive feature):** 35,499 non-empty rows; 42 explicit Eco-Score strings; 24 Planet-Score strings; 7,239 Nutri-Score strings; certifications={'organic_or_bio': 8384, 'fair_trade': 963, 'msc_or_asc': 395, 'rainforest_or_utz': 714, 'pdo_pgi_label_rouge': 1466}.

## 3. Nutrition Validation Summary
- Rows with any invalid nutrition value nullified to `NaN`: **140** | Rows with any suspicious flag: **369**

| Column | Orig Missing | Non-Numeric | Invalid (Nullified) | Suspicious (Flagged) | Retained | Final Missing |
|---|---:|---:|---:|---:|---:|---:|
| `energy-kcal_100g` | 240 | 0 | 32 | 179 | 45,230 | 272 |
| `proteins_100g` | 239 | 0 | 1 | 159 | 45,262 | 240 |
| `fat_100g` | 239 | 0 | 1 | 168 | 45,262 | 240 |
| `saturated-fat_100g` | 283 | 0 | 0 | 9 | 45,219 | 283 |
| `carbohydrates_100g` | 253 | 0 | 9 | 173 | 45,240 | 262 |
| `sugars_100g` | 250 | 0 | 6 | 14 | 45,246 | 256 |
| `fiber_100g` | 6,965 | 0 | 9 | 159 | 38,528 | 6,974 |
| `salt_100g` | 239 | 0 | 0 | 14 | 45,263 | 239 |
| `fruits-vegetables-legumes_100g` | 721 | 0 | 92 | 0 | 44,689 | 813 |

## 4. Duplicate, Conflict & Primary Grouping Analysis
- **Candidate pairs (>=0.80 cosine in combined_char or combined_word):** 23,431
- **Threshold sensitivity (combined_char >= t / operational edges passing guards / guard-rejected):**
  - `t=0.85`: combined_char=10,889, combined_word=4,614, operational_edges=4,853, rejected_by_guards=6,036; components max_size=43, >50=0
  - `t=0.90`: combined_char=4,590, combined_word=2,270, operational_edges=2,668, rejected_by_guards=1,922; components max_size=32, >50=0
  - `t=0.95`: combined_char=1,367, combined_word=946, operational_edges=1,042, rejected_by_guards=325; components max_size=14, >50=0
- **Ingredient-only groups:** 39,247 groups (2,462 size>1 covering 8,717 rows); 1,275 groups have conflicting grades (51.8% of multi-row groups).
- **Primary grouping (`exact` U `near_dup_095` U `ingredients_key`):** 38,945 groups, max_size=132, groups >50=4.

## 5. Multilingual Text & Language Distribution
- **Unicode preservation:** All 6 test tokens (`blé`, `œufs`, `crème`, `arôme`, `bœuf`, `beurre`) preserved; dataset non-ASCII loss rows = `{'ingredients': 0, 'product_name': 0}`.
- **Top ingredient languages (lingua 2.0.2):** `{'fr': 38649, 'en': 4087, 'de': 804, 'it': 456, 'es': 356, 'da': 254}` | statuses: `{'ok': 38852, 'low_confidence': 4019, 'short_text_unreliable': 2631}`
- **Top product-name languages:** `{'fr': 31747, 'en': 5289, 'it': 2075, 'de': 1038, 'es': 720, 'nl': 612}` | statuses: `{'short_text_unreliable': 16178, 'ok': 16061, 'low_confidence': 12981, 'empty': 282}`

## 6. Feature Allow-List & Regimes
- `regime_0_ingredients_only`: `['ingredients_model_text']` — *Ingredients text only; zero packaging, category, or label metadata.*
- `regime_N_product_name_only`: `['product_name_model_text']` — *Product name text only; zero ingredients, packaging, category, or label metadata.*
- `name_plus_ingredients`: `['product_name_model_text', 'ingredients_model_text']` — *Product name and ingredients only; no packaging or official Eco-Score formula metadata.*
- `ingredients_plus_packaging`: `['ingredients_model_text', 'packaging_model_text']` — *Packaging contributes directly to the official Eco-Score packaging malus; not a purely independent impact estimate.*
- `name_ingredients_packaging`: `['product_name_model_text', 'ingredients_model_text', 'packaging_model_text']` — *Packaging contributes directly to the official Eco-Score packaging malus; not a purely independent impact estimate.*
- `regime_A_composition_packaging`: `['product_name_model_text', 'ingredients_model_text', 'packaging_model_text', 'energy-kcal_100g_validated', 'proteins_100g_validated', 'fat_100g_validated', 'saturated-fat_100g_validated', 'carbohydrates_100g_validated', 'sugars_100g_validated', 'fiber_100g_validated', 'salt_100g_validated', 'fruits-vegetables-legumes_100g_validated', 'energy-kcal_100g_missing', 'proteins_100g_missing', 'fat_100g_missing', 'saturated-fat_100g_missing', 'carbohydrates_100g_missing', 'sugars_100g_missing', 'fiber_100g_missing', 'salt_100g_missing', 'fruits-vegetables-legumes_100g_missing']` — *Packaging contributes to the official Eco-Score formula, so this is not an independent impact estimate.*
- `regime_B_metadata_assisted`: `['product_name_model_text', 'ingredients_model_text', 'packaging_model_text', 'energy-kcal_100g_validated', 'proteins_100g_validated', 'fat_100g_validated', 'saturated-fat_100g_validated', 'carbohydrates_100g_validated', 'sugars_100g_validated', 'fiber_100g_validated', 'salt_100g_validated', 'fruits-vegetables-legumes_100g_validated', 'energy-kcal_100g_missing', 'proteins_100g_missing', 'fat_100g_missing', 'saturated-fat_100g_missing', 'carbohydrates_100g_missing', 'sugars_100g_missing', 'fiber_100g_missing', 'salt_100g_missing', 'fruits-vegetables-legumes_100g_missing', 'main_category_en', 'categories_en']` — *Category drives the official Agribalyse base score and packaging contributes to the Eco-Score malus; this regime does not independently calculate environmental impact or perform a full LCA.*

## 7. Leakage Verification Results
- **Overall critical status:** `PASS`
- `primary_barcode_overlap`: **PASS** — train-val=0, train-test=0, val-test=0
- `primary_exact_group_overlap`: **PASS** — train-val=0, train-test=0, val-test=0
- `primary_near_dup_095_overlap`: **PASS** — train-val=0, train-test=0, val-test=0
- `primary_group_overlap`: **PASS** — train-val=0, train-test=0, val-test=0
- `primary_ingredient_key_overlap`: **PASS** — train-val=0, train-test=0, val-test=0
- `high_confidence_conflicts_single_split`: **PASS** — Cross-split high-confidence conflict groups: 0
- `master_excludes_provenance_only_columns`: **PASS** — Provenance-only columns found in master: []
- `all_regimes_allow_list_clean`: **PASS** — All regimes contain strictly allow-listed columns.
- `deliberate_feature_and_provenance_rejection`: **PASS** — Rejected bad columns={'environmental_score_grade': True, 'grade_ordinal': True, 'labels_en': True, 'code': True, 'primary_group_id': True, 'nutriscore_grade': True, 'unknown_col': True}, rejected provenance parquet=True
- `preprocessing_train_only_and_no_embeddings_cache`: **PASS** — fit_split=train, target_used=False, hash_match=True, artifacts=['nutrition_preprocessor.joblib', 'nutrition_preprocessor_meta.json'], cache_exists=False
- `seven_class_label_integrity`: **PASS** — counts_match=True, ordinal_ok=True
- `ingredient_unseen_subset`: **PASS** — retained=6826, overlap_with_train=0, empty=0
- `name_unseen_subset`: **PASS** — retained=4650, overlap_with_train=0, empty=0
- `brand_heldout_zero_overlap`: **PASS** — brand_overlap=0, near_dup_095_overlap=0
- `category_heldout_zero_main_overlap_and_excluded_features`: **PASS** — main_cat_overlap=0, near_dup_095_overlap=0, category_fields_excluded=True
- `category_hierarchy_exposure`: **WARNING** — 50 held-out main categories appear inside training categories_en hierarchies; strict unseen-category claim disallowed.
- `primary_split_oversized_group_review`: **PENDING HUMAN REVIEW** — Max primary_group_id size is 132 (>50); primary split marked provisional.

## 8. Differences From Legacy Preprocessing Pipeline
- Preserves Unicode NFC accents and multilingual text (removed destructive `[^a-z\s,]` ASCII stripping).
- Preserves missing nutrition values as `NaN` with explicit `*_missing` indicators (removed silent `fillna(0.0)`), and fits imputer/scaler strictly on primary `train`.
- Replaces row-random split with group-stratified primary split locking barcodes, exact duplicates, near-duplicates (0.95 with field guards), and identical normalized ingredients together.
- Completely excludes `labels_en`, `nutriscore_grade`, `environmental_score_score`, `origins_en`, `manufacturing_places`, `nova_group`, and identifiers from predictive features.
- Retains barcodes (`code`), `product_name`, `brands`, and all 9 validated nutrition columns across all 7 Eco-Grades (`a-plus`..`f`).

## 9. Automated Test Results & Reproducible Rebuild Command
- **Pytest summary:** `{'present': True, 'tests': 29, 'passed': 29, 'failures': 0, 'errors': 0, 'skipped': 0, 'time_sec': 1.317, 'status': 'PASS', 'xml_path': '/Users/yugesh/Documents/AI/case study/finalyearproj/results/audit/pytest_results.xml'}`

```bash
python3 finalyearproj/experiments/run_data_audit.py
python3 -m pytest finalyearproj/tests -q --junitxml=finalyearproj/results/audit/pytest_results.xml
python3 finalyearproj/experiments/run_data_audit.py --report-only
```

## 10. Limitations & Outstanding Human-Review Decisions
- **Primary split status (`PROVISIONAL_PENDING_HUMAN_REVIEW`):** 4 primary groups exceed 50 records (max size=132); marked provisional pending human review of oversized groups.
- **Near-duplicate human review sample:** 100 pairs exported to `finalyearproj/results/audit/near_duplicate_review_sample.csv` (`requires_human_review=True`); no human precision/recall metrics are claimed.
- **Strict category-held-out infeasibility:** Largest hierarchy-coupled component contains 45,222 / 45,502 records (99.38% > 50% threshold) because broad parent labels such as 'Groceries', 'Biscuits', 'Cheeses', and 'Beverages' appear as both main_category_en and parent tokens in categories_en. Fallback split exhibits 50 exposed held-out main categories in train `categories_en`.

**STOPPED at Phase 1 Checkpoint 2 — awaiting explicit approval before Phase 2 or any model experiments.**
