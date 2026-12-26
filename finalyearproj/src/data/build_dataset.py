"""Build predictive master dataset and provenance table from Checkpoint 1/Task 1.2 outputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.text_normalization import (
    LINGUA_LANGUAGE_NAMES,
    build_lingua_detector,
    detect_languages,
    grouping_key,
    model_text,
    normalize_brand_tokens,
    normalize_text,
)

BASE_DIR = Path(__file__).resolve().parents[2]
ROOT_DIR = BASE_DIR.parent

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

PROVENANCE_COLS = [
    "labels_en",
    "origins_en",
    "manufacturing_places",
    "nova_group",
    "nutriscore_grade",
    "environmental_score_score",
]

STATUS_TO_RULE = {
    "single_match": "unique_primary_key_match",
    "resolved_by_nutrition_tiebreaker": "nutrition_zscore_tiebreak",
    "resolved_identical_candidates_first_occurrence": "identical_candidates_first_raw_occurrence",
    "resolved_first_occurrence_option_a_approved": "first_raw_occurrence_keep_first",
}


def _resolve_selected_raw_indices(audit_dir: Path) -> pd.DataFrame:
    """Resolve the authoritative raw_row_idx for every one of the 45,502 records using Option A."""
    dec_df = pd.read_csv(audit_dir / "matching_decision_log.csv", dtype={"selected_code": str})
    amb_audit = pd.read_csv(
        audit_dir / "ambiguous_first_occurrence_audit.csv",
        dtype={"rank0_code": str},
    )

    amb_map = amb_audit.set_index("old_global_idx").to_dict(orient="index")
    rows: list[dict[str, Any]] = []

    for rec in dec_df.to_dict(orient="records"):
        old_idx = int(rec["old_global_idx"])
        status = str(rec["status"])
        if status == "unresolved_ambiguous":
            amb_info = amb_map[old_idx]
            raw_idx = int(amb_info["rank0_raw_row_idx"])
            raw_line = int(amb_info["rank0_raw_line_no"])
            code = str(amb_info["rank0_code"])
            prov_status = "resolved_first_occurrence_option_a_approved"
            had_tie = int(amb_info["n_candidates_matching_all_15_old_fields"]) > 1
        else:
            raw_idx = int(rec["selected_raw_row_idx"])
            raw_line = int(rec["selected_raw_line_no"])
            code = str(rec["selected_code"])
            prov_status = status
            had_tie = False

        assert prov_status in STATUS_TO_RULE, f"Unexpected provenance status: {prov_status}"
        rows.append({
            "row_id": old_idx,
            "legacy_split": str(rec["source_split"]),
            "legacy_split_row_idx": int(rec["split_row_idx"]),
            "expected_code": code,
            "raw_row_idx": raw_idx,
            "raw_line_no": raw_line,
            "matching_candidate_count": int(rec["n_candidates_before"]),
            "matching_provenance_status": prov_status,
            "had_multi_candidate_tie_on_old_fields": bool(had_tie),
            "matching_selection_rule": STATUS_TO_RULE[prov_status],
        })

    sel_df = pd.DataFrame(rows).sort_values("row_id").reset_index(drop=True)
    assert len(sel_df) == 45_502, f"Expected 45,502 selected records, got {len(sel_df)}"
    assert sel_df["raw_row_idx"].nunique() == 45_502, "Raw row indices must be 45,502 unique rows"
    return sel_df


def _stream_selected_raw_rows(raw_off_path: Path, target_indices: set[int]) -> dict[int, dict[str, Any]]:
    """Stream raw Open Food Facts TSV once with dtype=str and retain only target raw indices."""
    read_cols = [
        "code",
        "brands",
        "product_name",
        "ingredients_text",
        "packaging_en",
        "main_category_en",
        "categories_en",
        "environmental_score_grade",
        *NUTRITION_COLS,
        *PROVENANCE_COLS,
    ]
    found: dict[int, dict[str, Any]] = {}
    offset = 0
    for chunk in pd.read_csv(
        raw_off_path,
        sep="\t",
        low_memory=False,
        dtype=str,
        keep_default_na=False,
        usecols=lambda c: c in read_cols,
        chunksize=50_000,
    ):
        n = len(chunk)
        lo, hi = offset, offset + n
        local_hits = [idx - offset for idx in target_indices if lo <= idx < hi]
        if local_hits:
            sub = chunk.iloc[local_hits]
            for local_i, rec in zip(local_hits, sub.to_dict(orient="records")):
                found[offset + local_i] = rec
        offset = hi
        if len(found) == len(target_indices):
            break

    assert len(found) == len(target_indices), (
        f"Expected {len(target_indices)} raw rows from {raw_off_path}, found {len(found)}"
    )
    return found


def build_master_and_provenance(config: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Reconstruct raw-selected master + provenance DataFrames and run Task 1.2/1.3 assertions."""
    paths = config["paths"]
    audit_dir = BASE_DIR / paths["audit_dir"]
    legacy_dir = BASE_DIR / paths["legacy_7grade_dir"]
    raw_off_path = (BASE_DIR / paths["raw_openfoodfacts"]).resolve()

    sel_df = _resolve_selected_raw_indices(audit_dir)
    raw_lookup = _stream_selected_raw_rows(raw_off_path, set(sel_df["raw_row_idx"].tolist()))

    # Load immutable 7-class processed splits in exact concatenation order for re-verification
    old_frames = [
        pd.read_csv(legacy_dir / f"{s}.csv", low_memory=False)
        for s in ("train", "val", "test")
    ]
    old_df = pd.concat(old_frames, ignore_index=True)
    assert len(old_df) == 45_502

    ordinal_map: dict[str, int] = dict(config["target"]["ordinal"])

    master_records: list[dict[str, Any]] = []
    prov_records: list[dict[str, Any]] = []

    for sel in sel_df.to_dict(orient="records"):
        rid = int(sel["row_id"])
        raw = raw_lookup[int(sel["raw_row_idx"])]
        old = old_df.iloc[rid]

        raw_code = str(raw["code"]).strip()
        assert raw_code == sel["expected_code"], f"Row {rid}: code mismatch {raw_code!r} vs {sel['expected_code']!r}"

        raw_ing = str(raw["ingredients_text"])
        raw_pkg = str(raw["packaging_en"]).strip()
        raw_grade = str(raw["environmental_score_grade"]).lower().strip()

        old_ing = "" if pd.isna(old["ingredients_text"]) else str(old["ingredients_text"])
        old_pkg = "" if pd.isna(old["packaging_en"]) else str(old["packaging_en"]).strip()
        old_grade = "" if pd.isna(old["environmental_score_grade"]) else str(old["environmental_score_grade"]).lower().strip()

        if raw_ing != old_ing or raw_pkg != old_pkg or raw_grade != old_grade:
            raise AssertionError(
                f"Re-verification failed at row_id={rid} (raw_row_idx={sel['raw_row_idx']}): "
                f"raw=({len(raw_ing)}, {raw_pkg!r}, {raw_grade!r}) vs old=({len(old_ing)}, {old_pkg!r}, {old_grade!r})"
            )

        pn_raw = str(raw["product_name"])
        pn_norm = normalize_text(pn_raw)
        pn_model = model_text(pn_raw)
        pn_key = grouping_key(pn_raw)

        ing_norm = normalize_text(raw_ing)
        ing_model = model_text(raw_ing)
        ing_key = grouping_key(raw_ing)

        pkg_raw_orig = str(raw["packaging_en"])
        pkg_norm = normalize_text(pkg_raw_orig)
        pkg_model = model_text(pkg_raw_orig)
        pkg_key = grouping_key(pkg_raw_orig)

        rec: dict[str, Any] = {
            "row_id": rid,
            "code": raw_code,
            "brands": normalize_text(raw["brands"]),
            "brand_tokens": normalize_brand_tokens(raw["brands"]),
            "raw_row_idx": int(sel["raw_row_idx"]),
            "raw_line_no": int(sel["raw_line_no"]),
            "legacy_split": sel["legacy_split"],
            "legacy_split_row_idx": int(sel["legacy_split_row_idx"]),
            "matching_candidate_count": int(sel["matching_candidate_count"]),
            "matching_provenance_status": sel["matching_provenance_status"],
            "had_multi_candidate_tie_on_old_fields": bool(sel["had_multi_candidate_tie_on_old_fields"]),
            "matching_selection_rule": sel["matching_selection_rule"],
            "environmental_score_grade": raw_grade,
            "grade_ordinal": int(ordinal_map[raw_grade]),
            "product_name_raw": pn_raw,
            "product_name_normalized": pn_norm,
            "product_name_model_text": pn_model,
            "product_name_key": pn_key,
            "product_name_char_len": len(pn_norm),
            "product_name_token_len": len(pn_norm.split()) if pn_norm else 0,
            "ingredients_raw": raw_ing,
            "ingredients_normalized": ing_norm,
            "ingredients_model_text": ing_model,
            "ingredients_key": ing_key,
            "ingredients_char_len": len(ing_norm),
            "ingredients_token_len": len(ing_norm.split()) if ing_norm else 0,
            "packaging_raw": pkg_raw_orig,
            "packaging_normalized": pkg_norm,
            "packaging_model_text": pkg_model,
            "packaging_key": pkg_key,
            "packaging_char_len": len(pkg_norm),
            "packaging_token_len": len(pkg_norm.split()) if pkg_norm else 0,
            "main_category_en": normalize_text(raw["main_category_en"]),
            "categories_en": normalize_text(raw["categories_en"]),
        }
        for ncol in NUTRITION_COLS:
            rec[ncol] = raw[ncol]
        master_records.append(rec)

        prov_rec: dict[str, Any] = {
            "row_id": rid,
            "code": raw_code,
            "raw_row_idx": int(sel["raw_row_idx"]),
            "matching_provenance_status": sel["matching_provenance_status"],
            "had_multi_candidate_tie_on_old_fields": bool(sel["had_multi_candidate_tie_on_old_fields"]),
            "matching_selection_rule": sel["matching_selection_rule"],
        }
        for pcol in PROVENANCE_COLS:
            prov_rec[pcol] = raw[pcol]
        prov_records.append(prov_rec)

    master_df = pd.DataFrame(master_records)
    prov_df = pd.DataFrame(prov_records)

    # Language identification (reporting only, never filters records)
    detector = build_lingua_detector()
    pn_langs = detect_languages(master_df["product_name_normalized"].tolist(), is_product_name=True, detector=detector)
    ing_langs = detect_languages(master_df["ingredients_normalized"].tolist(), is_product_name=False, detector=detector)

    master_df["product_name_lang"] = [r["lang"] for r in pn_langs]
    master_df["product_name_lang_conf"] = [r["confidence"] for r in pn_langs]
    master_df["product_name_lang_status"] = [r["status"] for r in pn_langs]
    master_df["ingredients_lang"] = [r["lang"] for r in ing_langs]
    master_df["ingredients_lang_conf"] = [r["confidence"] for r in ing_langs]
    master_df["ingredients_lang_status"] = [r["status"] for r in ing_langs]

    # Assertions required by plan section 4.6
    assert len(master_df) == int(config["target"]["expected_total"])
    grade_vc = master_df["environmental_score_grade"].value_counts().to_dict()
    for g, exp_n in config["target"]["expected_counts"].items():
        assert grade_vc.get(g, 0) == int(exp_n), f"Grade {g} count {grade_vc.get(g, 0)} != {exp_n}"

    status_vc = master_df["matching_provenance_status"].value_counts().to_dict()
    assert status_vc == {
        "single_match": 44_732,
        "resolved_by_nutrition_tiebreaker": 432,
        "resolved_identical_candidates_first_occurrence": 50,
        "resolved_first_occurrence_option_a_approved": 288,
    }, f"Unexpected provenance status counts: {status_vc}"
    assert int(master_df["had_multi_candidate_tie_on_old_fields"].sum()) == 69

    # Ensure zero provenance-only columns leak into master_df
    leak_prov = set(master_df.columns) & set(config["provenance_only_columns"])
    assert not leak_prov, f"Provenance-only columns leaked into master_df: {leak_prov}"

    unique_codes = int(master_df["code"].nunique())
    build_meta = {
        "total_rows": int(len(master_df)),
        "unique_codes": unique_codes,
        "codes_all_unique": unique_codes == len(master_df),
        "provenance_status_counts": {k: int(v) for k, v in status_vc.items()},
        "had_multi_candidate_tie_count": int(master_df["had_multi_candidate_tie_on_old_fields"].sum()),
        "lingua_languages": LINGUA_LANGUAGE_NAMES,
    }
    return master_df, prov_df, build_meta
