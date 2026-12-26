# Phase 1 — Checkpoint 3: Human Review, Primary Split Verification & Candidate Split Analysis

> **Verification Distinction Key:** Every item below is explicitly labeled **[Automatically Verified]**, **[AI-Proposed, Not Human-Verified]**, or **[Requires Human Decision]**.

## 1. Current Primary Split Verification [Automatically Verified]
- Verified directly on `finalyearproj/data/splits/{train,validation,test}.parquet` and `split_manifest.json`.
- Counts: **Train = 31,850**, **Validation = 6,826**, **Test = 6,826** (Total = **45,502**).

## 2. Why Validation and Test Have Identical Sizes (6,826) and Identical Grade Counts [Automatically Verified]
1. **Identical target ratios:** In `configs/experiment_config.yaml` and `assign_primary_split()` (`src/data/audit_and_split.py`), both validation and test share the exact same target ratio (`0.15`), so `targets[1] == targets[2] == 0.15 * total_class_counts`.
2. **Abundant singleton groups:** Out of **38,945** primary groups, **36,427 (93.53%)** are singletons (`size = 1`).
3. **Deterministic greedy balancing:** The algorithm sorts groups descending by size (with seeded tie-breaking `seed=42`) and assigns each group to whichever split minimizes `sum_s sum_c ((trial[s,c] - targets[s,c]) / max(targets[s,c], 1))^2`. After large groups are placed early, the 36,427 singletons act as unit-step fillers that drive both `validation` and `test` to the exact same integer-rounded target vector (`1081, 1229, 1327, 1209, 1077, 679, 224` = **6,826**).
4. **No row movement / no split alteration / no post-processing:** Zero groups were split, zero rows were moved between groups, and no post-processing was applied—it is purely a natural mathematical consequence of the greedy stratified group algorithm with equal 0.15 ratios and abundant singletons.

## 3. Direct Group-Disjointness Verification [Automatically Verified]

| Check | Train–Validation (Shared / Rows) | Train–Test (Shared / Rows) | Validation–Test (Shared / Rows) |
|---|---|---|---|
| Barcode overlap (`code`) | 0 / 0 | 0 / 0 | 0 / 0 |
| Exact group overlap (`exact_dup_group_id`) | 0 / 0 | 0 / 0 | 0 / 0 |
| Near-duplicate 0.95 overlap (`near_dup_group_id_095`) | 0 / 0 | 0 / 0 | 0 / 0 |
| Primary group overlap (`primary_group_id`) | 0 / 0 | 0 / 0 | 0 / 0 |
| Ingredient-key overlap (`ingredients_key`) | 0 / 0 | 0 / 0 | 0 / 0 |

## 4. Four Oversized Primary Components [Automatically Verified]

| Group ID | Commodity | Split | Rows | % of Split | Single Split? | Brands | Conflicting Grades? | 7-Grade Counts (`a-plus`..`f`) |
|---|---|---|---:|---:|:---:|---:|:---:|---|
| `PRI_00113` | Olive oil | `validation` | 132 | 1.93% | `True` | 92 | `True` | b:28, c:41, d:60, e:3 |
| `PRI_00440` | Orange juice | `test` | 99 | 1.45% | `True` | 40 | `True` | a:2, b:14, c:38, d:44, e:1 |
| `PRI_00653` | Apple juice | `test` | 66 | 0.97% | `True` | 49 | `True` | a-plus:7, a:32, b:11, c:16 |
| `PRI_01309` | Smoked salmon | `test` | 56 | 0.82% | `True` | 13 | `True` | c:6, d:31, e:11, f:8 |

## 5. Provenance Tie Analysis (69 Multi-Candidate Ties) [Automatically Verified + Requires Human Decision]
- **69 / 69** tie groups (**167** candidate rows) share identical `ingredients_text`, `packaging_en`, and `environmental_score_grade`, and **69 / 69** have identical target grades across all tied candidates.
- Differences across tied barcodes: `product_name` differs in **66** groups, `main_category_en` in **3**, and secondary nutrition columns in **15**.
- Exported full comparison to `finalyearproj/results/audit/checkpoint3_provenance_ties_69.csv`.

## 6. AI-Proposed Near-Duplicate Review (100 Pairs) [AI-Proposed, Not Human-Verified]
- **CRITICAL:** Every classification in `finalyearproj/results/audit/checkpoint3_ai_near_dup_review.csv` has `classification_status = "AI-proposed, not human-verified"` and an **empty `human_decision` column**.
- Overall AI-proposed counts (100 pairs): `{'Same ingredients but different product': 32, 'Near-duplicate product': 26, 'Similar category but different product': 16, 'Exact duplicate': 2, 'Uncertain — requires manual decision': 12, 'False-positive similarity': 12}`
- Band `ge_0.90` (50 pairs): `{'Near-duplicate product': 26, 'Same ingredients but different product': 18, 'Exact duplicate': 2, 'Uncertain — requires manual decision': 2, 'Similar category but different product': 1, 'False-positive similarity': 1}`
- Band `0.80_to_0.90` (50 pairs): `{'Similar category but different product': 15, 'Same ingredients but different product': 14, 'False-positive similarity': 11, 'Uncertain — requires manual decision': 10}`

| pair_id | product_a | product_b | ing_sim | pkg_sim | comb_sim | ai_proposed_classification | classification_status | human_decision |
|---|---|---|---:|---:|---:|---|---|---|
| PAIR_000 | Roquefort bio A.O.P. 32% Mat | Roquefort A.O.P. 32% Mat. Gr | 1.00 | 0.22 | 0.94 | Same ingredients but different product | AI-proposed, not human-verified | `nan` |
| PAIR_001 | Frites spécial friteuse | Frites spécial friteuse | 1.00 | 0.03 | 0.93 | Same ingredients but different product | AI-proposed, not human-verified | `nan` |
| PAIR_002 | Lassos citriques goût fraise | Bandes citriques goût fraise | 1.00 | 1.00 | 0.95 | Near-duplicate product | AI-proposed, not human-verified | `nan` |
| PAIR_003 | Jambon cuit choix | Jambon cuit choix | 1.00 | 0.10 | 0.98 | Same ingredients but different product | AI-proposed, not human-verified | `nan` |
| PAIR_004 | Cerneaux de Noix | Cerneaux de noix | 0.92 | 0.00 | 0.91 | Similar category but different product | AI-proposed, not human-verified | `nan` |
| PAIR_005 | Jambon supérieur Sans couenn | Jambon supérieur sans couenn | 0.88 | 1.00 | 0.93 | Near-duplicate product | AI-proposed, not human-verified | `nan` |
| PAIR_006 | Huile d'olive Vierge Extra | Huile d'olive vierge extra | 1.00 | 1.00 | 1.00 | Exact duplicate | AI-proposed, not human-verified | `nan` |
| PAIR_007 | Confit de canard | Confit de canard | 1.00 | 0.57 | 0.95 | Near-duplicate product | AI-proposed, not human-verified | `nan` |
| PAIR_008 | Sauce poivre | Sauce poivre | 1.00 | 0.00 | 0.94 | Same ingredients but different product | AI-proposed, not human-verified | `nan` |
| PAIR_009 | Huile d'olive vierge extra | Huile d'olive vierge extra | 1.00 | 0.00 | 0.91 | Same ingredients but different product | AI-proposed, not human-verified | `nan` |
| PAIR_010 | Biscuit petit beurre Tablett | Biscuits tablette chocolat a | 0.97 | 0.04 | 0.93 | Same ingredients but different product | AI-proposed, not human-verified | `nan` |
| PAIR_011 | 100% jus de pamplemousse | Jus de pamplemousse rose | 0.94 | 1.00 | 0.94 | Near-duplicate product | AI-proposed, not human-verified | `nan` |
| PAIR_012 | Moutarde de Dijon | Moutarde de Dijon forte | 0.94 | 1.00 | 0.91 | Near-duplicate product | AI-proposed, not human-verified | `nan` |
| PAIR_013 | Yaourt à boire framboise | Yaourt à boire framboise | 0.83 | 1.00 | 0.91 | Uncertain — requires manual decision | AI-proposed, not human-verified | `nan` |
| PAIR_014 | Delacre sprits chocolat lait | Delacre sprits chocolat noir | 0.95 | 0.54 | 0.92 | Near-duplicate product | AI-proposed, not human-verified | `nan` |
*(Showing first 15 of 100 rows; full 100-row table saved at `finalyearproj/results/audit/checkpoint3_ai_near_dup_review.csv`.)*

## 7. Oversized Group Classification [AI-Proposed, Not Human-Verified]
- **`PRI_00113` (size=132, 92 brands):** **B. Different products sharing generic ingredient descriptions (+ transitive ND095/ingredient chaining)** (`AI-proposed, not human-verified`). 92 distinct brands selling generic single-ingredient commodity in varied packaging; merged via identical ingredients_key (10 keys) and 91 local near_dup_095 edges.
- **`PRI_00440` (size=99, 40 brands):** **B. Different products sharing generic ingredient descriptions (+ transitive ND095/ingredient chaining)** (`AI-proposed, not human-verified`). 40 distinct brands selling generic single-ingredient commodity in varied packaging; merged via identical ingredients_key (2 keys) and 2 local near_dup_095 edges.
- **`PRI_00653` (size=66, 49 brands):** **B. Different products sharing generic ingredient descriptions (+ transitive ND095/ingredient chaining)** (`AI-proposed, not human-verified`). 49 distinct brands selling generic single-ingredient commodity in varied packaging; merged via identical ingredients_key (1 keys) and 9 local near_dup_095 edges.
- **`PRI_01309` (size=56, 13 brands):** **B. Different products sharing generic ingredient descriptions (+ transitive ND095/ingredient chaining)** (`AI-proposed, not human-verified`). 13 distinct brands selling generic single-ingredient commodity in varied packaging; merged via identical ingredients_key (3 keys) and 10 local near_dup_095 edges.

## 8. Conservative vs. Refined Candidate Split Comparison [Automatically Verified]
Saved exclusively under `finalyearproj/data/splits_candidates/conservative/` and `finalyearproj/data/splits_candidates/refined/` (existing `finalyearproj/data/splits/` untouched).

| Metric | Strategy A — Conservative (`primary_group_id`) | Strategy B — Refined (`exact` U `near_dup_095`) |
|---|---:|---:|
| Total groups | 38,945 | 44,706 |
| Largest group size | 132 | 14 |
| Oversized groups (>50) | 4 | 0 |
| Train / Val / Test counts | 31,850 / 6,826 / 6,826 | 31,850 / 6,826 / 6,826 |
| Barcode overlap (T-V / T-Te / V-Te) | 0 / 0 / 0 | 0 / 0 / 0 |
| Exact group overlap (T-V / T-Te / V-Te) | 0 / 0 / 0 | 0 / 0 / 0 |
| Near-dup 0.95 overlap (T-V / T-Te / V-Te) | 0 / 0 / 0 | 0 / 0 / 0 |
| Conflicting-label ingredient overlap (Train–Test groups) | 0 | 498 |

## 9 & 10. Exact Normalized Ingredient Overlap & `test_ingredient_unseen` Analysis [Automatically Verified]

| Metric | Strategy A — Conservative | Strategy B — Refined |
|---|---:|---:|
| Shared exact normalized ingredient strings (Train vs Test) | 0 | 795 |
| Affected test records whose exact ingredient string is in Train | 0 | 1,300 |
| Test records with ingredient strings unseen in Train | 6,826 | 5,526 |
| Rows remaining in `test_ingredient_unseen` | 6,826 | 5,526 |
| **Preserves full primary test ingredient-disjoint claim?** | **YES (`True`)** | **NO (`False`)** |

> **Important Methodological Note:** Splitting oversized commodity ingredient groups in Strategy B introduces exact ingredient overlap between train and test, invalidating the full-test ingredient-disjoint claim for Strategy B (requiring `test_ingredient_unseen` as a separate subset), whereas Strategy A preserves full ingredient-disjointness across the entire primary test set.

## 11. Category-Held-Out Limitations [Automatically Verified]
- Fallback split holds out **66** `main_category_en` values (**7,107** rows, 15.62%), with 0 `main_category_en` overlap and category features excluded.
- Strict hierarchy-coupled separation is infeasible because broad tags (`Groceries`, `Biscuits`, `Cheeses`, `Beverages`) couple **45,222 / 45,502 (99.38%)** rows into one component; **50** held-out categories appear in training `categories_en`. Strict unseen-category generalization cannot be claimed.

## 12. Recommended Primary Split Strategy [AI-Proposed, Requires Human Decision]
- **Recommendation:** Retain **Strategy A (Conservative)** as the primary split (keeping `finalyearproj/data/splits/` unchanged once you approve), because it strictly preserves **both** product-level near-duplicate separation (`near_dup_095 = 0` overlap) **and** exact ingredient-disjointness (`ingredients_key = 0` overlap) across train/val/test—essential for the research objective comparing product names vs. ingredients—while the 4 oversized commodity groups represent only 0.82%–1.93% of their respective splits.
- Optionally evaluate **Strategy B (Refined)** as a secondary sensitivity check alongside `test_ingredient_unseen`.

## 13. Remaining Human Decisions [Requires Human Decision]
1. Approve promoting **Strategy A (Conservative)** (or selecting **Strategy B (Refined)**) as the final primary split.
2. Confirm acceptance of the 69 provenance ties (`checkpoint3_provenance_ties_69.csv`) under `keep="first"` (all 69 share identical target grades).
3. Optionally annotate `human_decision` in `checkpoint3_ai_near_dup_review.csv` if human validation metrics are desired for publication.

## 14. Final Leakage Verification [Automatically Verified]
- Current primary split (`data/splits/`): **0** barcode overlap, **0** exact group overlap, **0** near-dup 0.95 overlap, **0** primary group overlap, **0** ingredient-key overlap.
- Candidate splits (`data/splits_candidates/{conservative,refined}/`): **0** barcode, exact-group, and near-dup 0.95 overlap in both candidates.

**STOPPED at Checkpoint 3 — awaiting your explicit approval before promoting any split or starting Phase 2.**
