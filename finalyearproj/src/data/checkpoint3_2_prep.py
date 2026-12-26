"""Checkpoint 3.2 — Provenance Human Review & Phase 2 Baseline Preparation.

Strictly obeys all Checkpoint 3.2 restrictions:
- Works exclusively inside `finalyearproj/`.
- Never regenerates Strategy A, never modifies authoritative splits or Strategy B.
- Never auto-approves the 69 provenance tie groups or fills human decisions.
- Never trains models or generates embeddings.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.data.feature_pipeline import load_config  # noqa: E402

OUT_DIR = BASE_DIR / "results" / "audit" / "checkpoint3_2"
CP31_DIR = BASE_DIR / "results" / "audit" / "checkpoint3_1"

NUTRITION_COLS = [
    "energy-kcal_100g",
    "proteins_100g",
    "fat_100g",
    "saturated-fat_100g",
    "carbohydrates_100g",
    "sugars_100g",
    "fiber_100g",
    "salt_100g",
    "fruits-vegetables-legumes_100g",
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _clean_opt_str(val: Any) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return ""
    s = str(val)
    return "" if s.strip().lower() == "nan" else s


def part_a_provenance_review() -> dict[str, Any]:
    rec_df = pd.read_csv(CP31_DIR / "provenance_tie_recovery.csv", dtype={"code": str})
    ver_json = json.loads((CP31_DIR / "provenance_tie_verification.json").read_text())

    assert len(rec_df) == 167, f"Expected 167 candidate rows, got {len(rec_df)}"
    assert rec_df["provenance_tie_group_id"].nunique() == 69, "Expected 69 unique tie groups"

    # Independently recompute consistency checks across all 69 groups
    ing_identical_n = 0
    pkg_identical_n = 0
    grade_identical_n = 0
    pn_differ_n = 0
    sec_nutri_differ_n = 0
    sec_nutri_cols = ["saturated-fat_100g", "sugars_100g", "fiber_100g", "salt_100g", "fruits-vegetables-legumes_100g"]

    group_rows: list[dict[str, Any]] = []
    cand_rows: list[dict[str, Any]] = []
    decision_template_rows: list[dict[str, Any]] = []

    for gid, grp in rec_df.groupby("provenance_tie_group_id", sort=True):
        grp = grp.sort_values("candidate_rank")
        ing_id = grp["ingredients_text"].fillna("").astype(str).nunique() == 1
        pkg_id = grp["packaging_en"].fillna("").astype(str).str.strip().nunique() == 1
        grd_id = grp["environmental_score_grade"].fillna("").astype(str).str.lower().str.strip().nunique() == 1

        names_list = [_clean_opt_str(v) or "[MISSING]" for v in grp["product_name"].tolist()]
        unique_names = len(set(names_list))
        pn_differs = unique_names > 1

        nutri_diff_cols = [
            c for c in NUTRITION_COLS
            if grp[c].round(4).nunique(dropna=False) > 1
        ]
        sec_diff = any(
            grp[c].round(4).nunique(dropna=False) > 1 for c in sec_nutri_cols
        )

        if ing_id:
            ing_identical_n += 1
        if pkg_id:
            pkg_identical_n += 1
        if grd_id:
            grade_identical_n += 1
        if pn_differs:
            pn_differ_n += 1
        if sec_diff:
            sec_nutri_differ_n += 1

        barcodes = [str(c) for c in grp["code"].tolist()]
        grades = [str(g) for g in grp["environmental_score_grade"].tolist()]
        brands_list = [_clean_opt_str(b) or "[MISSING]" for b in grp["brands"].tolist()]

        if pn_differs and nutri_diff_cols:
            ai_interp = (
                "AI-proposed (not human-verified): Same ingredients, packaging, and target grade across barcodes, "
                "but product names and secondary nutrition differ (likely distinct variants/pack sizes); keep='first' selected rank 0."
            )
        elif pn_differs:
            ai_interp = (
                "AI-proposed (not human-verified): Same ingredients, packaging, nutrition, and target grade across barcodes, "
                "but product names differ (likely pack-size/brand variants); keep='first' selected rank 0."
            )
        else:
            ai_interp = (
                "AI-proposed (not human-verified): Identical product name, ingredients, packaging, and target grade across barcodes "
                "(likely duplicate/re-packaged entry); keep='first' selected rank 0."
            )

        review_summary = (
            f"{len(grp)} candidates | brands: {' | '.join(brands_list)} | "
            f"nutri_diff: {','.join(nutri_diff_cols) if nutri_diff_cols else 'none'}"
        )

        group_rows.append({
            "group_id": str(gid),
            "candidate_count": int(len(grp)),
            "candidate_barcodes": " | ".join(barcodes),
            "candidate_product_names": " | ".join(names_list),
            "unique_product_name_count": int(unique_names),
            "ingredients_identical": bool(ing_id),
            "packaging_identical": bool(pkg_id),
            "grade_identical": bool(grd_id),
            "nutrition_differs": bool(len(nutri_diff_cols) > 0),
            "differing_nutrition_columns": ",".join(nutri_diff_cols),
            "candidate_grades": " | ".join(grades),
            "review_summary": review_summary,
            "ai_proposed_interpretation": ai_interp,
            "human_decision": "",
            "human_notes": "",
        })

        decision_template_rows.append({
            "group_id": str(gid),
            "candidate_count": int(len(grp)),
            "rank0_barcode": barcodes[0],
            "rank0_product_name": names_list[0],
            "human_decision": "",
            "human_notes": "",
        })

        for r in grp.to_dict(orient="records"):
            rank = int(r["candidate_rank"])
            cand_rows.append({
                "group_id": str(gid),
                "candidate_id": f"{gid}_C{rank}",
                "barcode": str(r["code"]),
                "brands": _clean_opt_str(r.get("brands")),
                "product_name": _clean_opt_str(r.get("product_name")),
                "ingredients_text": str(r["ingredients_text"]),
                "packaging_en": str(r["packaging_en"]),
                "environmental_score_grade": str(r["environmental_score_grade"]),
                "main_category_en": str(r["main_category_en"]),
                "categories_en": str(r["categories_en"]),
                **{nc: r.get(nc) for nc in NUTRITION_COLS},
                "source_row_reference": f"raw_row_idx={int(r['raw_row_idx'])};raw_line_no={int(r['raw_line_no'])};old_global_idx={int(r['old_global_idx'])}",
                "candidate_selection_status": (
                    "selected_by_legacy_keep_first_rank0 (pending_human_approval)"
                    if rank == 0
                    else "non_selected_candidate (rank>=1)"
                ),
                "human_notes": "",
            })

    pd.DataFrame(group_rows).to_csv(OUT_DIR / "provenance_group_review.csv", index=False)
    pd.DataFrame(cand_rows).to_csv(OUT_DIR / "provenance_candidate_review.csv", index=False)
    pd.DataFrame(decision_template_rows).to_csv(OUT_DIR / "provenance_human_decisions_template.csv", index=False)

    guide_md = """# Provenance Tie Group Human Review Guide

## 1. What does a provenance tie group mean?
The original processed dataset (`finalyearproj/data/mtl/`) did not store barcodes (`code`) or `product_name`. When we reconstructed the 45,502 records from the raw Open Food Facts dump (`en.openfoodfacts.org.products.csv`), **69 records** matched **multiple raw barcodes** (167 candidates total) that agreed on *every* field saved in the original processed CSV (ingredients, packaging, Eco-Grade, category, Nutri-Score, and the 4 original nutrition columns).

## 2. Why can multiple products share the same ingredient description?
Food manufacturers frequently sell multiple pack sizes (e.g., *Semoule fine 500g* vs *1kg*), minor product-name variants, or private-label equivalents using the exact same single or simple ingredient list (e.g., `100% semoule de BLE dur de qualité supérieure`).

## 3. Why matching ingredients and packaging do not necessarily mean two products are identical
Even when `ingredients_text` and `packaging_en` match word-for-word, two barcodes may represent different product weights, different textures (*Semoule fine* vs *Semoule moyenne*), or different brands that happened to reuse the same generic packaging tag (e.g., `Envelope` or `Plastic`).

## 4. Why different brands and product names matter
In Phase 2, **E2 (Product name only)** and **E3 (Product name + ingredients)** use `product_name` as a model input, and **E4/E5** use the 5 secondary nutrition columns. Choosing which raw barcode represents the record determines which `product_name` and secondary nutrition values enter the dataset—though in **all 69/69 groups**, the target `environmental_score_grade` is **identical** across all candidates.

## 5. What evidence you should consider
- **Group-level summary:** `provenance_group_review.csv` (one row per group, showing all candidate barcodes, readable product names, and whether nutrition differs).
- **Full candidate details:** `provenance_candidate_review.csv` (all 167 candidates with full `ingredients_text`, `packaging_en`, nutrition values, and raw line numbers).
- **Important scope note:** You are reviewing **source-record provenance** (whether selecting the first raw occurrence `candidate_rank == 0` matching `drop_duplicates(..., keep="first")` is acceptable), **not** recalculating the official Eco-Grade.

## 6. Available human decisions (record in `provenance_human_decisions_template.csv`)
- `accept_existing_resolution`: Keep `candidate_rank == 0` (reproduces original `keep="first"` selection; target grade is identical across candidates).
- `flag_for_investigation`: Mark the group for deeper inspection (e.g., if secondary nutrition differs substantially).
- `reject_existing_resolution`: Reject `candidate_rank == 0` and specify a preferred candidate or exclusion rule in `human_notes`.
- `uncertain`: Defer decision pending further check.

*(Note: Different product names alone do **not** automatically require rejecting `candidate_rank == 0`, since `keep="first"` deterministically selected one valid product with the exact same ingredients, packaging, and Eco-Grade.)*
"""
    (OUT_DIR / "provenance_review_guide.md").write_text(guide_md)

    recomputed = {
        "tie_groups_verified": len(group_rows),
        "candidate_records_verified": len(cand_rows),
        "identical_ingredients_groups": ing_identical_n,
        "identical_packaging_groups": pkg_identical_n,
        "identical_grade_groups": grade_identical_n,
        "groups_with_different_product_names": pn_differ_n,
        "groups_with_different_secondary_nutrition": sec_nutri_differ_n,
        "matches_checkpoint3_1_verification": (
            len(group_rows) == ver_json["tie_groups_count"]
            and len(cand_rows) == ver_json["total_candidate_rows_recovered"]
            and ing_identical_n == ver_json["identical_ingredients_groups"]
            and pkg_identical_n == ver_json["identical_packaging_groups"]
            and grade_identical_n == ver_json["identical_target_grade_groups"]
            and pn_differ_n == ver_json["groups_with_differing_product_names"]
            and sec_nutri_differ_n == ver_json["groups_with_differing_secondary_nutrition"]
        ),
    }
    assert recomputed["matches_checkpoint3_1_verification"] is True
    return recomputed


def part_b_freeze_primary_split(config: dict[str, Any]) -> dict[str, Any]:
    auth_dir = BASE_DIR / "data" / "splits"
    cons_dir = BASE_DIR / "data" / "splits_candidates" / "conservative"
    classes = list(config["target"]["classes"])

    verification: dict[str, Any] = {}
    for s in ("train", "validation", "test"):
        ap = auth_dir / f"{s}.parquet"
        cp = cons_dir / f"{s}.parquet"
        ah = _sha256_file(ap)
        ch = _sha256_file(cp)
        adf = pd.read_parquet(ap, columns=["row_id", "code", "environmental_score_grade"])
        cdf = pd.read_parquet(cp, columns=["row_id", "code", "environmental_score_grade"])
        assert ah == ch, f"Hash mismatch for {s}"
        assert set(adf["row_id"]) == set(cdf["row_id"])
        assert adf["environmental_score_grade"].value_counts().to_dict() == cdf["environmental_score_grade"].value_counts().to_dict()
        verification[s] = {
            "rows": int(len(adf)),
            "sha256": ah,
            "strategy_a_exact_copy": True,
            "grade_counts": {c: int((adf["environmental_score_grade"] == c).sum()) for c in classes},
        }

    name_ov = pd.read_csv(CP31_DIR / "name_overlap_comparison.csv")
    ing_ov = pd.read_csv(CP31_DIR / "ingredient_overlap_comparison.csv")

    approval = {
        "primary_strategy": "A_conservative",
        "approval_status": "user_approved",
        "approval_context": "explicit user approval provided on 2026-12-17",
        "provenance_69_ties_approval_status": "pending_separate_human_review",
        "train_rows": 31850,
        "validation_rows": 6826,
        "test_rows": 6826,
        "total_rows": 45502,
        "strategy_b_status": "secondary_comparison_only",
        "split_regenerated": False,
        "authoritative_split_modified": False,
        "split_verification": verification,
        "documented_split_limitations": {
            "strategy_a_exact_ingredient_overlap_in_test": f"{int(ing_ov.iloc[0]['test_records_with_ingredient_in_train'])} / 6826 (0.00%)",
            "strategy_b_exact_ingredient_overlap_in_test": f"{int(ing_ov.iloc[1]['test_records_with_ingredient_in_train'])} / 6826 ({ing_ov.iloc[1]['test_ingredient_overlap_pct']:.2f}%)",
            "strategy_a_ingredient_unseen_test_records": int(ing_ov.iloc[0]["test_ingredient_unseen_records"]),
            "strategy_b_ingredient_unseen_test_records": int(ing_ov.iloc[1]["test_ingredient_unseen_records"]),
            "strategy_a_exact_product_name_overlap_in_test": f"{int(name_ov.iloc[0]['test_records_with_name_in_train'])} / 6826 ({name_ov.iloc[0]['test_name_overlap_pct_of_test_records']:.2f}%)",
            "strategy_b_exact_product_name_overlap_in_test": f"{int(name_ov.iloc[1]['test_records_with_name_in_train'])} / 6826 ({name_ov.iloc[1]['test_name_overlap_pct_of_test_records']:.2f}%)",
            "notes": [
                "Strategy A provides exact ingredient-string-disjoint testing across all 6,826 test rows.",
                "Strategy A does not provide completely unseen product names (~31.53% test overlap); evaluate E2/E3 on both full test and test_name_unseen.",
                "Shared product names across distinct barcodes/packaging are not automatically target leakage, but limit unseen-name generalization claims.",
                "Strategy B is not ingredient-disjoint and is retained strictly as a secondary comparison.",
            ],
        },
    }
    (OUT_DIR / "primary_split_approval.json").write_text(json.dumps(approval, indent=2))
    return approval


def part_c_phase2_prep(config: dict[str, Any]) -> dict[str, Any]:
    tr = pd.read_parquet(BASE_DIR / "data" / "splits" / "train.parquet")
    full = pd.concat(
        [pd.read_parquet(BASE_DIR / "data" / "splits" / f"{s}.parquet") for s in ("train", "validation", "test")],
        ignore_index=True,
    )

    # Task C3: Comprehensive feature allow-list audit for EVERY column in train.parquet + provenance-only fields
    allow_groups = config["allowed_feature_groups"]
    col_to_group = {c: g for g, cols in allow_groups.items() for c in cols}
    excl_reasons = config["excluded_features"]
    id_set = set(config["identifiers_and_grouping"])
    non_feat = set(config["non_feature_derived_columns"])

    exp_map = {
        "product_name": ["E2", "E3", "E5"],
        "ingredients": ["E1", "E3", "E4", "E5"],
        "packaging": ["E4", "E5"],
        "nutrition": ["E4", "E5"],
        "category": ["E5_metadata_regime_only"],
    }

    allowlist_entries: list[dict[str, Any]] = []
    for col in list(tr.columns) + ["labels_en", "origins_en", "manufacturing_places", "nova_group", "nutriscore_grade", "environmental_score_score"]:
        dtype_str = str(tr[col].dtype) if col in tr.columns else "provenance_only"
        if col in col_to_group:
            grp = col_to_group[col]
            strict_ok = grp != "category"
            meta_ok = True
            leak_risk = "medium_formula_proxy" if grp in ("packaging", "category") else "low"
            reason = (
                "Approved strict composition/text feature."
                if strict_ok
                else "Category drives official Agribalyse base score; allowed ONLY in Regime 2 (metadata-enabled), excluded from Regime 1 (strict)."
            )
            perm_exps = exp_map[grp]
        elif col in excl_reasons:
            grp = "excluded_target_or_leakage"
            strict_ok = False
            meta_ok = False
            leak_risk = "critical_forbidden"
            reason = str(excl_reasons[col])
            perm_exps = []
        elif col in id_set:
            grp = "identifier_or_grouping"
            strict_ok = False
            meta_ok = False
            leak_risk = "high_identifier_or_split_leak"
            reason = "Identifier, provenance metadata, or split/duplicate group ID; never a predictive feature."
            perm_exps = []
        elif col in non_feat:
            grp = "derived_audit_or_raw"
            strict_ok = False
            meta_ok = False
            leak_risk = "audit_only_or_redundant"
            reason = "Raw unvalidated value, quality flag, language diagnostic, length, or grouping key; reporting/audit only."
            perm_exps = []
        else:
            grp = "raw_source_nutrition"
            strict_ok = False
            meta_ok = False
            leak_risk = "unvalidated_raw"
            reason = "Unvalidated raw string nutrition column; use `<col>_validated` + `<col>_missing` instead."
            perm_exps = []

        allowlist_entries.append({
            "feature_name": col,
            "feature_group": grp,
            "data_type": dtype_str,
            "permitted_experiment_ids": perm_exps,
            "strict_regime_eligible": strict_ok,
            "metadata_regime_eligible": meta_ok,
            "leakage_risk": leak_risk,
            "reason": reason,
        })

    (OUT_DIR / "phase2_feature_allowlist.json").write_text(json.dumps(allowlist_entries, indent=2))

    # Task C1, C2, C4, C5: Experiment matrix, regimes, multilingual text specs, encoders, and candidate models
    lang_dist = json.loads((BASE_DIR / "results" / "audit" / "language_distribution.json").read_text())
    missing_text_rates = {
        "product_name_missing_or_empty": int((full["product_name_model_text"].fillna("") == "").sum()),
        "product_name_missing_pct": round(float((full["product_name_model_text"].fillna("") == "").mean() * 100.0), 4),
        "ingredients_missing_or_empty": int((full["ingredients_model_text"].fillna("") == "").sum()),
        "packaging_missing_or_empty": int((full["packaging_model_text"].fillna("") == "").sum()),
    }

    plan = {
        "primary_split": "Strategy A — Conservative (31,850 train / 6,826 val / 6,826 test)",
        "secondary_evaluations": [
            "test_name_unseen (4,652 rows in Strategy A)",
            "brand_heldout (6,784 rows)",
            "category_heldout_exploratory (7,107 rows, category features excluded, hierarchy exposure disclosed)",
            "Strategy B refined sensitivity comparison",
        ],
        "regimes": {
            "Regime_1_Strict_Text_Composition": {
                "role": "Primary scientific comparison",
                "permitted_groups": ["product_name", "ingredients", "packaging", "nutrition"],
                "excluded": [
                    "code", "brands", "row_id", "environmental_score_score", "environmental_score_grade",
                    "grade_ordinal", "nutriscore_grade", "labels_en", "origins_en", "manufacturing_places",
                    "nova_group", "main_category_en", "categories_en",
                ],
                "disclosure": "Packaging contributes to the official Eco-Score packaging malus; E4/E5 are composition+packaging estimates rather than pure LCA.",
            },
            "Regime_2_Metadata_Enabled": {
                "role": "Secondary metadata-assisted benchmark (must be labelled separately)",
                "permitted_groups": ["product_name", "ingredients", "packaging", "nutrition", "category"],
                "note": "Category (`main_category_en`, `categories_en`) drives the official Agribalyse base score. `labels_en` remains excluded unless explicitly de-leaked and audited separately.",
            },
        },
        "experiment_matrix": [
            {"id": "E0", "regime": "Reference", "inputs": [], "purpose": "Majority-class (and stratified) reference baseline"},
            {"id": "E1", "regime": "Regime_1_Strict", "inputs": ["ingredients_model_text"], "purpose": "Measure ingredient-only signal"},
            {"id": "E2", "regime": "Regime_1_Strict", "inputs": ["product_name_model_text"], "purpose": "Measure product-name-only signal (evaluate on full test + test_name_unseen)"},
            {"id": "E3", "regime": "Regime_1_Strict", "inputs": ["product_name_model_text", "ingredients_model_text"], "purpose": "Measure combined vs. separate text fusion"},
            {"id": "E4", "regime": "Regime_1_Strict", "inputs": ["ingredients_model_text", "packaging_model_text", "nutrition_validated+missing"], "purpose": "Measure composition + packaging + nutrition"},
            {"id": "E5", "regime": "Regime_1_Strict", "inputs": ["product_name_model_text", "ingredients_model_text", "packaging_model_text", "nutrition_validated+missing"], "purpose": "Complete strict multi-feature fusion"},
            {"id": "E5_meta", "regime": "Regime_2_Metadata_Enabled", "inputs": ["E5_inputs", "main_category_en", "categories_en"], "purpose": "Metadata-assisted benchmark (explicitly disclosed)"},
        ],
        "multilingual_text_preparation": {
            "policy": "Preserve Unicode NFC accents and original ingredient ordering; NO ASCII stripping; NO LLM translation.",
            "input_views": [
                "ingredients_only: ingredients_model_text",
                "product_name_only: product_name_model_text",
                "product_name_plus_ingredients: separate embeddings AND formatted combined string `product: {name} | ingredients: {ing}`",
                "ingredients_plus_packaging: separate embeddings AND formatted combined string `ingredients: {ing} | packaging: {pkg}`",
            ],
            "language_distribution_summary": {
                "ingredients_top": dict(list(lang_dist["ingredients"]["language_counts"].items())[:6]),
                "product_name_top": dict(list(lang_dist["product_name"]["language_counts"].items())[:6]),
            },
            "missing_text_rates": missing_text_rates,
            "candidate_multilingual_encoders": [
                {
                    "model_id": "sentence-transformers/LaBSE",
                    "embedding_dim": 768,
                    "max_seq_tokens": 256,
                    "pooling": "CLS / SentenceTransformers default pooling",
                    "normalization": "L2-normalized embeddings; no prefix required",
                },
                {
                    "model_id": "sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
                    "embedding_dim": 768,
                    "max_seq_tokens": 128,
                    "pooling": "Mean pooling",
                    "normalization": "L2-normalized embeddings; no prefix required",
                },
                {
                    "model_id": "intfloat/multilingual-e5-base",
                    "embedding_dim": 768,
                    "max_seq_tokens": 512,
                    "pooling": "Mean pooling",
                    "normalization": "L2-normalized embeddings; REQUIRES `'passage: '` prefix for product texts",
                },
            ],
        },
        "candidate_baseline_models": [
            {"name": "Majority-Class Baseline", "family": "Dummy", "objective": "Most frequent train grade (`b`)"},
            {"name": "Multilingual TF-IDF (word 1-2 + char_wb 3-5) + Logistic Regression", "family": "Linear", "objective": "Balanced Multinomial Cross-Entropy"},
            {"name": "TF-IDF + Structured + XGBoost (Multiclass)", "family": "GBDT", "objective": "multi:softprob (7 classes)"},
            {"name": "TF-IDF + Structured + XGBoost (CORAL Ordinal)", "family": "GBDT-Ordinal", "objective": "6 binary ordinal threshold classifiers (y > k)"},
            {"name": "Multilingual Dense Encoder + MLP (CORAL + Softmax, val-tuned blend)", "family": "Neural-Ordinal", "objective": "6-threshold CORAL BCE + Weighted CE with validation-tuned blend & temperature"},
        ],
    }
    (OUT_DIR / "phase2_experiment_plan.json").write_text(json.dumps(plan, indent=2))
    return plan


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    config = load_config()

    print("Part A: Preparing 69-group and 167-candidate human-review deliverables...")
    part_a = part_a_provenance_review()

    print("Part B: Verifying and recording Strategy A approval...")
    part_b = part_b_freeze_primary_split(config)

    print("Part C: Generating Phase 2 feature allow-list, multilingual specs, and E0-E5 baseline plan...")
    part_c = part_c_phase2_prep(config)

    summary_lines = [
        "# Checkpoint 3.2 — Provenance Human Review & Phase 2 Baseline Preparation Summary",
        "",
        "## Part A — Provenance Review Preparation (69 Groups / 167 Candidates)",
        f"- Independently verified against `provenance_tie_recovery.csv`: **{part_a['tie_groups_verified']}** groups, **{part_a['candidate_records_verified']}** candidates.",
        f"- Identical ingredients: **{part_a['identical_ingredients_groups']}/69** | Identical packaging: **{part_a['identical_packaging_groups']}/69** | Identical Eco-Grade: **{part_a['identical_grade_groups']}/69**.",
        f"- Differing product names: **{part_a['groups_with_different_product_names']}/69** | Differing secondary nutrition: **{part_a['groups_with_different_secondary_nutrition']}/69**.",
        "- Created `provenance_group_review.csv` (69 rows, empty `human_decision`/`human_notes`), `provenance_candidate_review.csv` (167 rows, full text), `provenance_review_guide.md`, and `provenance_human_decisions_template.csv`.",
        "",
        "## Part B — Primary Split Freeze & Limitations",
        f"- Recorded `primary_strategy = {part_b['primary_strategy']}` (`approval_status = {part_b['approval_status']}`) in `primary_split_approval.json`.",
        "- SHA-256 hashes of `data/splits/{train,validation,test}.parquet` match `data/splits_candidates/conservative/` byte-for-byte (`split_regenerated = false`, `authoritative_split_modified = false`).",
        "- Documented Strategy A (`0 / 6,826` ingredient overlap; `2,152 / 6,826` = `31.53%` name overlap) vs. Strategy B (`1,300 / 6,826` ingredient overlap; `2,098 / 6,826` = `30.74%` name overlap).",
        "",
        "## Part C — Phase 2 Baseline Preparation (No Models Trained)",
        "- Created `phase2_feature_allowlist.json` covering all columns in `train.parquet` plus provenance-only columns.",
        "- Defined `E0–E5` under **Regime 1 (Strict Text/Composition)** and `E5_meta` under **Regime 2 (Metadata-Enabled)**.",
        "- Prepared specs for `LaBSE`, `paraphrase-multilingual-mpnet-base-v2`, and `multilingual-e5-base` (Unicode preserved, no ASCII stripping, no translation) and candidate baseline models (Majority, TF-IDF + LogReg, TF-IDF + XGBoost Multiclass/CORAL, Multilingual Encoder + MLP CORAL).",
        "",
        "**STOPPED at Checkpoint 3.2** — zero models trained, awaiting your Phase 2 go-ahead (and optional provenance tie decisions).",
        "",
    ]
    (OUT_DIR / "checkpoint3_2_summary.md").write_text("\n".join(summary_lines))
    print("Checkpoint 3.2 preparation complete.")


if __name__ == "__main__":
    main()
