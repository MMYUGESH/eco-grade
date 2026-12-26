"""Task 1.1 — Reproduce the exact original 45,502-record selection and reconcile barcodes.

Strictly adheres to Phase 1 Checkpoint 1 constraints:
- Does NOT modify any files outside `finalyearproj/`.
- Does NOT create `master_7grade.parquet` or dataset splits (Task 1.2+).
- Does NOT train models or generate embeddings.
"""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
ROOT_DIR = BASE_DIR.parent
RAW_OFF_PATH = ROOT_DIR / "en.openfoodfacts.org.products.csv"

LEGACY_MTL_DIR = ROOT_DIR / "data" / "mtl"
LEGACY_Z_STATS_PATH = ROOT_DIR / "data" / "z_stats.json"

AUTH_MTL_DIR = BASE_DIR / "data" / "mtl"
AUTH_Z_STATS_PATH = BASE_DIR / "data" / "z_stats.json"
AUTH_PREP_STATS_PATH = AUTH_MTL_DIR / "preprocessing_stats.json"

AUDIT_DIR = BASE_DIR / "results" / "audit"

NON_ENGLISH_TAG_PREFIXES = (
    "fr:", "de:", "es:", "it:", "pt:", "ru:", "nl:", "pl:", "sv:", "fi:", "da:", "no:",
)
VALID_ECO_GRADES_7 = ["a-plus", "a", "b", "c", "d", "e", "f"]
VALID_ECO_SET_7 = set(VALID_ECO_GRADES_7)
VALID_NUTRI_SET_5 = {"a", "b", "c", "d", "e"}
EXPECTED_7CLASS_COUNTS = {
    "a-plus": 7205,
    "a": 8194,
    "b": 8844,
    "c": 8063,
    "d": 7178,
    "e": 4525,
    "f": 1493,
}
EXPECTED_TOTAL_ROWS = 45_502

TIEBREAKER_NUTRI_COLS = [
    "energy-kcal_100g",
    "proteins_100g",
    "fat_100g",
    "carbohydrates_100g",
]
ALL_APPROVED_NUTRI_COLS = [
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
APPROVED_EQUALITY_TEXT_COLS = [
    "product_name",
    "ingredients_text",
    "packaging_en",
    "main_category_en",
    "categories_en",
    "environmental_score_grade",
]

Z_TOL = 1e-6
ZERO_EVIDENCE_EPS = 1e-12
FLOAT_EQ_TOL = 1e-9


def is_english_tags(tags: Any) -> bool:
    if not isinstance(tags, str) or not tags.strip() or tags == "nan":
        return False
    return not any(t.strip().startswith(NON_ENGLISH_TAG_PREFIXES) for t in tags.split(","))


def is_english_text(text: Any) -> bool:
    if not isinstance(text, str):
        return False
    ascii_chars = len(re.findall(r"[a-zA-Z]", text))
    total_alpha = len(re.findall(r"[a-zA-ZÀ-ÿ]", text))
    if total_alpha == 0:
        return False
    return (ascii_chars / total_alpha) > 0.85


def clean_text(text: Any) -> str:
    """Legacy cleaning function used ONLY to reproduce original row filtering."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"\d+(?:\.\d+)?\s*%", "", text)
    text = re.sub(r"\[.*?\]", "", text)
    text = re.sub(r"\(.*?\)", "", text)
    text = re.sub(r"[^a-z\s,]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def inspect_processed_directory(mtl_dir: Path, z_stats_path: Path, label: str) -> dict[str, Any]:
    split_counts: dict[str, int] = {}
    frames: list[pd.DataFrame] = []
    columns_by_split: dict[str, list[str]] = {}

    for split_name in ("train", "val", "test"):
        csv_path = mtl_dir / f"{split_name}.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"Missing expected processed split: {csv_path}")
        df = pd.read_csv(csv_path, low_memory=False)
        split_counts[split_name] = int(len(df))
        columns_by_split[split_name] = list(df.columns)
        df = df.copy()
        df["_source_split"] = split_name
        df["_split_row_idx"] = np.arange(len(df), dtype=int)
        frames.append(df)

    full = pd.concat(frames, ignore_index=True)
    grade_counts = {
        str(k): int(v)
        for k, v in full["environmental_score_grade"].astype(str).value_counts(dropna=False).to_dict().items()
    }

    exact_3 = full[["ingredients_text", "packaging_en", "environmental_score_grade"]].fillna("").astype(str)
    stripped_3 = exact_3.apply(lambda col: col.str.strip())
    stripped_3["environmental_score_grade"] = stripped_3["environmental_score_grade"].str.lower()

    cross_split_summary = {}
    for name, key_series in [
        ("exact_ingredients_packaging_grade", pd.Series(list(map(tuple, exact_3.values)))),
        ("stripped_ingredients_packaging_grade", pd.Series(list(map(tuple, stripped_3.values)))),
        ("clean_ingredients", full["clean_ingredients"].fillna("").astype(str)),
        ("stage1_text", full["stage1_text"].fillna("").astype(str)),
    ]:
        dup_extra = int(key_series.duplicated(keep="first").sum())
        tr_keys = set(key_series[full["_source_split"] == "train"].tolist())
        va_keys = set(key_series[full["_source_split"] == "val"].tolist())
        te_keys = set(key_series[full["_source_split"] == "test"].tolist())
        va_in_tr = int(sum(k in tr_keys for k in key_series[full["_source_split"] == "val"].tolist()))
        te_in_tr = int(sum(k in tr_keys for k in key_series[full["_source_split"] == "test"].tolist()))
        te_in_va = int(sum(k in va_keys for k in key_series[full["_source_split"] == "test"].tolist()))
        cross_split_summary[name] = {
            "duplicate_extra_rows": dup_extra,
            "val_in_train": va_in_tr,
            "test_in_train": te_in_tr,
            "test_in_val": te_in_va,
            "unique_keys": int(key_series.nunique()),
        }

    with open(z_stats_path) as f:
        z_stats = json.load(f)

    prep_stats_path = mtl_dir / "preprocessing_stats.json"
    prep_stats = json.loads(prep_stats_path.read_text()) if prep_stats_path.exists() else {}

    return {
        "label": label,
        "directory": str(mtl_dir),
        "z_stats_path": str(z_stats_path),
        "total_rows": int(len(full)),
        "split_counts": split_counts,
        "columns": columns_by_split["train"],
        "grade_counts": grade_counts,
        "z_stats": z_stats,
        "preprocessing_stats": prep_stats,
        "cross_split_repetition": cross_split_summary,
        "dataframe": full,
    }


def scan_raw_openfoodfacts(raw_path: Path) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Stream raw OFF TSV and reproduce exact original filtering with row tracking."""
    read_cols = [
        "code",
        "brands",
        "product_name",
        "countries",
        "main_category_en",
        "categories_en",
        "ingredients_text",
        "ingredients_tags",
        "environmental_score_grade",
        "environmental_score_score",
        "nutriscore_grade",
        "packaging_en",
        "labels_en",
        "origins_en",
        "manufacturing_places",
        "nova_group",
        *ALL_APPROVED_NUTRI_COLS,
    ]
    filter_stats = {
        "raw_total_rows_scanned": 0,
        "rows_after_france_filter": 0,
        "rows_after_metadata_filter": 0,
        "rows_after_grade_filter": 0,
        "rows_after_english_tags": 0,
        "rows_after_english_text": 0,
        "rows_after_clean_text": 0,
        "rows_after_packaging_required": 0,
    }
    candidates: list[dict[str, Any]] = []

    reader = pd.read_csv(
        raw_path,
        sep="\t",
        low_memory=False,
        dtype={"code": str},
        usecols=lambda c: c in read_cols,
        chunksize=50_000,
    )

    global_row_offset = 0
    for chunk in reader:
        chunk_len = len(chunk)
        filter_stats["raw_total_rows_scanned"] += chunk_len
        chunk = chunk.copy()
        chunk["_raw_row_idx"] = np.arange(global_row_offset, global_row_offset + chunk_len, dtype=np.int64)
        global_row_offset += chunk_len

        chunk["countries"] = chunk["countries"].astype(str).str.lower()
        chunk = chunk[chunk["countries"].str.contains("france", na=False)]
        filter_stats["rows_after_france_filter"] += len(chunk)

        chunk = chunk.dropna(
            subset=[
                "ingredients_text",
                "ingredients_tags",
                "environmental_score_grade",
                "main_category_en",
                "categories_en",
                "nutriscore_grade",
                "packaging_en",
            ]
        )
        filter_stats["rows_after_metadata_filter"] += len(chunk)

        chunk["environmental_score_grade"] = (
            chunk["environmental_score_grade"].astype(str).str.lower().str.strip()
        )
        chunk["nutriscore_grade"] = chunk["nutriscore_grade"].astype(str).str.lower().str.strip()
        chunk = chunk[chunk["environmental_score_grade"].isin(VALID_ECO_SET_7)]
        chunk = chunk[chunk["nutriscore_grade"].isin(VALID_NUTRI_SET_5)]
        filter_stats["rows_after_grade_filter"] += len(chunk)

        chunk = chunk[chunk["ingredients_tags"].apply(is_english_tags)]
        filter_stats["rows_after_english_tags"] += len(chunk)

        chunk = chunk[chunk["ingredients_text"].apply(is_english_text)]
        filter_stats["rows_after_english_text"] += len(chunk)

        chunk["_clean_ingredients"] = chunk["ingredients_text"].apply(clean_text)
        chunk = chunk[chunk["_clean_ingredients"].str.len() > 10]
        filter_stats["rows_after_clean_text"] += len(chunk)

        chunk["packaging_en"] = chunk["packaging_en"].astype(str).str.strip()
        chunk["_clean_packaging"] = chunk["packaging_en"].apply(clean_text)
        chunk = chunk[chunk["_clean_packaging"].str.len() > 2]
        filter_stats["rows_after_packaging_required"] += len(chunk)

        if len(chunk) == 0:
            continue

        for col in ALL_APPROVED_NUTRI_COLS:
            if col in chunk.columns:
                chunk[col] = pd.to_numeric(chunk[col], errors="coerce")
            else:
                chunk[col] = np.nan

        for rec in chunk.to_dict(orient="records"):
            rec["_raw_line_no"] = int(rec["_raw_row_idx"]) + 2
            candidates.append(rec)

    return candidates, filter_stats


def _norm_str(val: Any) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return ""
    return str(val)


def _compute_cand_z(cand: dict[str, Any], z_stats: dict[str, dict[str, float]]) -> dict[str, float]:
    out: dict[str, float] = {}
    for col in TIEBREAKER_NUTRI_COLS:
        raw_val = cand.get(col)
        val = float(raw_val) if (raw_val is not None and not pd.isna(raw_val) and np.isfinite(float(raw_val))) else 0.0
        mean = float(z_stats[col]["mean"])
        std = float(z_stats[col]["std"]) or 1.0
        out[col] = (val - mean) / std
    return out


def _nutrition_match_details(
    old_row: dict[str, Any],
    cand: dict[str, Any],
    z_stats: dict[str, dict[str, float]],
) -> tuple[bool, float, list[str]]:
    cand_z = _compute_cand_z(cand, z_stats)
    max_diff = 0.0
    mismatched_cols: list[str] = []
    for col in TIEBREAKER_NUTRI_COLS:
        old_z = float(old_row[col])
        if abs(old_z) <= ZERO_EVIDENCE_EPS:
            continue
        diff = abs(cand_z[col] - old_z)
        if diff > max_diff:
            max_diff = diff
        if diff > Z_TOL:
            mismatched_cols.append(col)
    return len(mismatched_cols) == 0, max_diff, mismatched_cols


def _candidates_equal_across_approved(cands: list[dict[str, Any]]) -> tuple[bool, list[str]]:
    """Check whether all remaining candidates are identical across all approved source/predictive fields."""
    if len(cands) <= 1:
        return True, []
    ref = cands[0]
    differing: list[str] = []

    for col in APPROVED_EQUALITY_TEXT_COLS:
        ref_val = _norm_str(ref.get(col))
        if any(_norm_str(c.get(col)) != ref_val for c in cands[1:]):
            differing.append(col)

    for col in ALL_APPROVED_NUTRI_COLS:
        ref_v = ref.get(col)
        ref_na = ref_v is None or pd.isna(ref_v)
        for c in cands[1:]:
            cv = c.get(col)
            c_na = cv is None or pd.isna(cv)
            if ref_na != c_na:
                differing.append(col)
                break
            if not ref_na and abs(float(ref_v) - float(cv)) > FLOAT_EQ_TOL:
                differing.append(col)
                break

    return len(differing) == 0, differing


def _build_md_report(report: dict[str, Any]) -> str:
    s = report["summary"]
    z = report["nutrition_transformation"]
    rec = report["reconciliation"]
    lines = [
        "# Phase 1 — Checkpoint 1: Original 45,502-Record Matching Report",
        "",
        "## 1. Legacy vs. Authoritative Processed Files",
        f"- **Legacy 5-class (`data/mtl/`)**: {report['legacy_inspection']['total_rows']:,} rows "
        f"(train={report['legacy_inspection']['split_counts']['train']:,}, "
        f"val={report['legacy_inspection']['split_counts']['val']:,}, "
        f"test={report['legacy_inspection']['split_counts']['test']:,}) — grades: `{report['legacy_inspection']['grade_counts']}`",
        f"- **Authoritative 7-class (`finalyearproj/data/mtl/`)**: {report['authoritative_inspection']['total_rows']:,} rows "
        f"(train={report['authoritative_inspection']['split_counts']['train']:,}, "
        f"val={report['authoritative_inspection']['split_counts']['val']:,}, "
        f"test={report['authoritative_inspection']['split_counts']['test']:,})",
        f"- **Cross-split exact/text repetition in authoritative splits**: "
        f"`clean_ingredients` val-in-train={report['authoritative_inspection']['cross_split_repetition']['clean_ingredients']['val_in_train']:,}, "
        f"test-in-train={report['authoritative_inspection']['cross_split_repetition']['clean_ingredients']['test_in_train']:,}; "
        f"`stage1_text` val-in-train={report['authoritative_inspection']['cross_split_repetition']['stage1_text']['val_in_train']:,}, "
        f"test-in-train={report['authoritative_inspection']['cross_split_repetition']['stage1_text']['test_in_train']:,}",
        "",
        "## 2. Raw Open Food Facts Selection Reproduction",
        f"- Raw rows scanned: **{report['raw_filter_stats']['raw_total_rows_scanned']:,}**",
        f"- Filtered candidate pool (`rows_after_packaging_required`): **{report['raw_filter_stats']['rows_after_packaging_required']:,}** "
        f"(expected from `preprocessing_stats.json`: **{report['authoritative_inspection']['preprocessing_stats'].get('rows_after_packaging_required')}**)",
        "",
        "## 3. Record Matching Summary",
        f"1. **Total old records inspected:** {s['total_old_records_inspected']:,}",
        f"2. **Zero-match count:** {s['zero_match_count']:,}",
        f"3. **Single-match count:** {s['single_match_count']:,} (nutrition check failures: {s['single_match_nutrition_mismatch_count']:,}, max abs Z-diff: {s['max_single_match_abs_z_diff']:.3e})",
        f"4. **Multiple-match count (before tie-breaking):** {s['multiple_match_before_tiebreaker_count']:,} (total candidate occurrences involved: {s['total_candidates_before_tiebreaker_on_multi']:,})",
        f"5. **Resolved multiple-match count:** {s['resolved_multiple_match_count']:,}",
        f"   - Resolved uniquely by nutrition tie-breaker: {s['resolved_by_nutrition_tiebreaker_count']:,}",
        f"   - Resolved as identical across all approved fields (first raw occurrence): {s['resolved_identical_candidates_first_occurrence_count']:,}",
        f"6. **Unresolved ambiguous count:** {s['unresolved_ambiguous_count']:,} (nutrition mismatch on multi: {s['unresolved_nutrition_mismatch_count']:,})",
        f"   - Differing-field breakdown among unresolved ambiguous records: `{s['unresolved_differing_field_counts']}`",
        "",
        "## 4. Exact Nutrition Transformation Recovered",
        f"- Artifact: `{z['artifact_path']}`",
        f"- Missing-value rule: `{z['missing_value_rule']}` | Tolerance: `{z['z_tolerance']}` | Zero-evidence epsilon: `{z['zero_evidence_eps']}`",
        "",
        "| Column | Global Mean | Global Std |",
        "|---|---:|---:|",
    ]
    for col, st in z["stats"].items():
        lines.append(f"| `{col}` | {st['mean']:.15f} | {st['std']:.15f} |")

    lines.extend([
        "",
        "## 5. Total & Seven-Class Reconciliation",
        f"- **Expected total:** {rec['expected_total']:,} | **Inspected total:** {rec['inspected_total']:,} | **Exact 45,502 total match:** `{rec['total_count_reconciled']}`",
        f"- **Strictly resolved to unique/identical raw candidate:** {rec['strictly_resolved_count']:,} | **Unresolved (requiring review):** {rec['unresolved_count']:,}",
        "",
        "| Raw Grade | Expected | Inspected Old | Strictly Resolved | Unresolved Ambiguous | Zero Match | Reconciled? |",
        "|---|---:|---:|---:|---:|---:|:---:|",
    ])
    for g in VALID_ECO_GRADES_7:
        gr = rec["per_class"][g]
        lines.append(
            f"| `{g}` | {gr['expected']:,} | {gr['inspected_old']:,} | {gr['strictly_resolved']:,} | "
            f"{gr['unresolved_ambiguous']:,} | {gr['zero_match']:,} | `{gr['old_matches_expected']}` |"
        )

    lines.extend([
        "",
        "## 6. Unresolved Issues & Checkpoint 1 Stop Status",
        f"- **Checkpoint 1 Gate Status:** `{report['checkpoint_1_status']}`",
    ])
    for issue in report["unresolved_issues"]:
        lines.append(f"- {issue}")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)

    print("1/4 Inspecting legacy (data/mtl) and authoritative (finalyearproj/data/mtl) datasets...")
    legacy_info = inspect_processed_directory(LEGACY_MTL_DIR, LEGACY_Z_STATS_PATH, "legacy_5grade")
    auth_info = inspect_processed_directory(AUTH_MTL_DIR, AUTH_Z_STATS_PATH, "authoritative_7grade")

    old_df: pd.DataFrame = auth_info["dataframe"].copy()
    z_stats: dict[str, dict[str, float]] = auth_info["z_stats"]

    # Verify exact expected 7-class counts in authoritative processed dataset
    assert len(old_df) == EXPECTED_TOTAL_ROWS, f"Expected {EXPECTED_TOTAL_ROWS}, got {len(old_df)}"
    for g, exp_n in EXPECTED_7CLASS_COUNTS.items():
        got_n = auth_info["grade_counts"].get(g, 0)
        assert got_n == exp_n, f"Grade {g}: expected {exp_n}, got {got_n}"

    print(f"2/4 Streaming raw Open Food Facts TSV: {RAW_OFF_PATH} ...")
    raw_candidates, raw_filter_stats = scan_raw_openfoodfacts(RAW_OFF_PATH)
    print(f"    Filtered candidate pool: {len(raw_candidates):,} rows (expected {auth_info['preprocessing_stats'].get('rows_after_packaging_required')})")

    # Build primary key index: (ingredients_text, packaging_en_stripped, environmental_score_grade)
    primary_index: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    crlf_index: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for cand in raw_candidates:
        ing = _norm_str(cand.get("ingredients_text"))
        pkg = _norm_str(cand.get("packaging_en")).strip()
        grd = _norm_str(cand.get("environmental_score_grade")).strip().lower()
        primary_index[(ing, pkg, grd)].append(cand)
        crlf_index[(ing.replace("\r\n", "\n"), pkg.replace("\r\n", "\n"), grd)].append(cand)

    print("3/4 Matching all 45,502 authoritative records and applying nutrition tie-breaker...")
    decision_rows: list[dict[str, Any]] = []
    unmatched_rows: list[dict[str, Any]] = []
    multi_cand_rows: list[dict[str, Any]] = []
    ambiguous_rows: list[dict[str, Any]] = []

    counts = {
        "zero_match": 0,
        "single_match": 0,
        "single_match_nutrition_mismatch": 0,
        "multiple_match_before_tiebreaker": 0,
        "total_candidates_before_tiebreaker_on_multi": 0,
        "total_candidates_after_tiebreaker_on_multi": 0,
        "resolved_by_nutrition_tiebreaker": 0,
        "resolved_identical_candidates_first_occurrence": 0,
        "unresolved_nutrition_mismatch": 0,
        "unresolved_ambiguous": 0,
        "crlf_fallback_used": 0,
    }
    max_single_abs_z_diff = 0.0
    max_resolved_multi_abs_z_diff = 0.0
    differing_field_counts: dict[str, int] = defaultdict(int)
    per_class_status: dict[str, dict[str, int]] = {
        g: {
            "expected": EXPECTED_7CLASS_COUNTS[g],
            "inspected_old": 0,
            "strictly_resolved": 0,
            "single_match": 0,
            "resolved_by_nutrition_tiebreaker": 0,
            "resolved_identical_candidates_first_occurrence": 0,
            "unresolved_ambiguous": 0,
            "unresolved_nutrition_mismatch": 0,
            "zero_match": 0,
        }
        for g in VALID_ECO_GRADES_7
    }

    for old_idx, row in enumerate(old_df.to_dict(orient="records")):
        ing = _norm_str(row["ingredients_text"])
        pkg = _norm_str(row["packaging_en"]).strip()
        grd = _norm_str(row["environmental_score_grade"]).strip().lower()
        per_class_status[grd]["inspected_old"] += 1

        cands = primary_index.get((ing, pkg, grd), [])
        norm_mode = "exact_primary_key"
        if not cands:
            cands = crlf_index.get((ing.replace("\r\n", "\n"), pkg.replace("\r\n", "\n"), grd), [])
            if cands:
                norm_mode = "crlf_normalized_key"
                counts["crlf_fallback_used"] += 1

        n_before = len(cands)
        base_old_meta = {
            "old_global_idx": old_idx,
            "source_split": row["_source_split"],
            "split_row_idx": int(row["_split_row_idx"]),
            "environmental_score_grade": grd,
            "old_main_category_en": _norm_str(row["main_category_en"]),
            "old_nutriscore_grade": _norm_str(row["nutriscore_grade"]),
            "old_energy_kcal_z": float(row["energy-kcal_100g"]),
            "old_proteins_z": float(row["proteins_100g"]),
            "old_fat_z": float(row["fat_100g"]),
            "old_carbohydrates_z": float(row["carbohydrates_100g"]),
            "key_normalization": norm_mode,
        }

        if n_before == 0:
            counts["zero_match"] += 1
            per_class_status[grd]["zero_match"] += 1
            unmatched_rows.append({**base_old_meta, "ingredients_text": ing, "packaging_en": pkg})
            decision_rows.append({
                **base_old_meta,
                "n_candidates_before": 0,
                "n_candidates_after_nutri": 0,
                "status": "zero_match",
                "selected_code": "",
                "selected_raw_row_idx": -1,
                "selected_raw_line_no": -1,
                "max_abs_z_diff": np.nan,
                "differing_fields": "",
            })
            continue

        if n_before == 1:
            cand = cands[0]
            ok, max_diff, bad_cols = _nutrition_match_details(row, cand, z_stats)
            max_single_abs_z_diff = max(max_single_abs_z_diff, max_diff)
            if not ok:
                counts["single_match_nutrition_mismatch"] += 1
            counts["single_match"] += 1
            per_class_status[grd]["single_match"] += 1
            per_class_status[grd]["strictly_resolved"] += 1
            decision_rows.append({
                **base_old_meta,
                "n_candidates_before": 1,
                "n_candidates_after_nutri": 1 if ok else 0,
                "status": "single_match" if ok else "single_match_nutrition_mismatch",
                "selected_code": _norm_str(cand["code"]),
                "selected_raw_row_idx": int(cand["_raw_row_idx"]),
                "selected_raw_line_no": int(cand["_raw_line_no"]),
                "max_abs_z_diff": max_diff,
                "differing_fields": ",".join(bad_cols),
            })
            continue

        # Multiple raw candidates
        counts["multiple_match_before_tiebreaker"] += 1
        counts["total_candidates_before_tiebreaker_on_multi"] += n_before

        passing: list[tuple[dict[str, Any], float]] = []
        for cand in cands:
            ok, max_diff, _ = _nutrition_match_details(row, cand, z_stats)
            if ok:
                passing.append((cand, max_diff))

        n_after = len(passing)
        counts["total_candidates_after_tiebreaker_on_multi"] += n_after

        for rank, cand in enumerate(cands):
            ok_c, max_diff_c, bad_cols_c = _nutrition_match_details(row, cand, z_stats)
            multi_cand_rows.append({
                **base_old_meta,
                "candidate_rank_before": rank,
                "n_candidates_before": n_before,
                "n_candidates_after_nutri": n_after,
                "passed_nutrition_tiebreaker": ok_c,
                "max_abs_z_diff": max_diff_c,
                "nutri_mismatch_cols": ",".join(bad_cols_c),
                "code": _norm_str(cand.get("code")),
                "raw_row_idx": int(cand["_raw_row_idx"]),
                "raw_line_no": int(cand["_raw_line_no"]),
                "product_name": _norm_str(cand.get("product_name")),
                "brands": _norm_str(cand.get("brands")),
                "main_category_en": _norm_str(cand.get("main_category_en")),
                "categories_en": _norm_str(cand.get("categories_en")),
                "energy-kcal_100g": cand.get("energy-kcal_100g"),
                "proteins_100g": cand.get("proteins_100g"),
                "fat_100g": cand.get("fat_100g"),
                "carbohydrates_100g": cand.get("carbohydrates_100g"),
            })

        if n_after == 1:
            cand, max_diff = passing[0]
            max_resolved_multi_abs_z_diff = max(max_resolved_multi_abs_z_diff, max_diff)
            counts["resolved_by_nutrition_tiebreaker"] += 1
            per_class_status[grd]["resolved_by_nutrition_tiebreaker"] += 1
            per_class_status[grd]["strictly_resolved"] += 1
            decision_rows.append({
                **base_old_meta,
                "n_candidates_before": n_before,
                "n_candidates_after_nutri": 1,
                "status": "resolved_by_nutrition_tiebreaker",
                "selected_code": _norm_str(cand["code"]),
                "selected_raw_row_idx": int(cand["_raw_row_idx"]),
                "selected_raw_line_no": int(cand["_raw_line_no"]),
                "max_abs_z_diff": max_diff,
                "differing_fields": "",
            })
            continue

        if n_after == 0:
            counts["unresolved_nutrition_mismatch"] += 1
            per_class_status[grd]["unresolved_nutrition_mismatch"] += 1
            for rank, cand in enumerate(cands):
                _, max_diff_c, bad_cols_c = _nutrition_match_details(row, cand, z_stats)
                ambiguous_rows.append({
                    **base_old_meta,
                    "ambiguity_type": "unresolved_nutrition_mismatch",
                    "candidate_rank": rank,
                    "n_candidates_before": n_before,
                    "n_candidates_after_nutri": 0,
                    "differing_fields": ",".join(bad_cols_c),
                    "max_abs_z_diff": max_diff_c,
                    "code": _norm_str(cand.get("code")),
                    "raw_row_idx": int(cand["_raw_row_idx"]),
                    "raw_line_no": int(cand["_raw_line_no"]),
                    "product_name": _norm_str(cand.get("product_name")),
                    "brands": _norm_str(cand.get("brands")),
                    "main_category_en": _norm_str(cand.get("main_category_en")),
                    "categories_en": _norm_str(cand.get("categories_en")),
                    "ingredients_text": ing,
                    "packaging_en": pkg,
                    "matches_old_main_category": _norm_str(cand.get("main_category_en")) == base_old_meta["old_main_category_en"],
                    "matches_old_nutriscore": _norm_str(cand.get("nutriscore_grade")) == base_old_meta["old_nutriscore_grade"],
                })
            decision_rows.append({
                **base_old_meta,
                "n_candidates_before": n_before,
                "n_candidates_after_nutri": 0,
                "status": "unresolved_nutrition_mismatch",
                "selected_code": "",
                "selected_raw_row_idx": -1,
                "selected_raw_line_no": -1,
                "max_abs_z_diff": np.nan,
                "differing_fields": "nutrition_mismatch",
            })
            continue

        # n_after > 1: check strict equality across ALL approved source and predictive fields
        rem_cands = [c for c, _ in passing]
        rem_diffs = [d for _, d in passing]
        all_equal, differing = _candidates_equal_across_approved(rem_cands)

        if all_equal:
            # Select first raw-file occurrence deterministically
            first_idx = int(np.argmin([int(c["_raw_row_idx"]) for c in rem_cands]))
            cand = rem_cands[first_idx]
            max_diff = rem_diffs[first_idx]
            max_resolved_multi_abs_z_diff = max(max_resolved_multi_abs_z_diff, max_diff)
            counts["resolved_identical_candidates_first_occurrence"] += 1
            per_class_status[grd]["resolved_identical_candidates_first_occurrence"] += 1
            per_class_status[grd]["strictly_resolved"] += 1
            decision_rows.append({
                **base_old_meta,
                "n_candidates_before": n_before,
                "n_candidates_after_nutri": n_after,
                "status": "resolved_identical_candidates_first_occurrence",
                "selected_code": _norm_str(cand["code"]),
                "selected_raw_row_idx": int(cand["_raw_row_idx"]),
                "selected_raw_line_no": int(cand["_raw_line_no"]),
                "max_abs_z_diff": max_diff,
                "differing_fields": "",
            })
        else:
            counts["unresolved_ambiguous"] += 1
            per_class_status[grd]["unresolved_ambiguous"] += 1
            for f_name in differing:
                differing_field_counts[f_name] += 1
            for rank, (cand, max_diff_c) in enumerate(passing):
                ambiguous_rows.append({
                    **base_old_meta,
                    "ambiguity_type": "unresolved_ambiguous",
                    "candidate_rank": rank,
                    "n_candidates_before": n_before,
                    "n_candidates_after_nutri": n_after,
                    "differing_fields": ",".join(differing),
                    "max_abs_z_diff": max_diff_c,
                    "code": _norm_str(cand.get("code")),
                    "raw_row_idx": int(cand["_raw_row_idx"]),
                    "raw_line_no": int(cand["_raw_line_no"]),
                    "product_name": _norm_str(cand.get("product_name")),
                    "brands": _norm_str(cand.get("brands")),
                    "main_category_en": _norm_str(cand.get("main_category_en")),
                    "categories_en": _norm_str(cand.get("categories_en")),
                    "ingredients_text": ing,
                    "packaging_en": pkg,
                    "energy-kcal_100g": cand.get("energy-kcal_100g"),
                    "proteins_100g": cand.get("proteins_100g"),
                    "fat_100g": cand.get("fat_100g"),
                    "saturated-fat_100g": cand.get("saturated-fat_100g"),
                    "carbohydrates_100g": cand.get("carbohydrates_100g"),
                    "sugars_100g": cand.get("sugars_100g"),
                    "fiber_100g": cand.get("fiber_100g"),
                    "salt_100g": cand.get("salt_100g"),
                    "fruits-vegetables-legumes_100g": cand.get("fruits-vegetables-legumes_100g"),
                    "matches_old_main_category": _norm_str(cand.get("main_category_en")) == base_old_meta["old_main_category_en"],
                    "matches_old_nutriscore": _norm_str(cand.get("nutriscore_grade")) == base_old_meta["old_nutriscore_grade"],
                })
            decision_rows.append({
                **base_old_meta,
                "n_candidates_before": n_before,
                "n_candidates_after_nutri": n_after,
                "status": "unresolved_ambiguous",
                "selected_code": "",
                "selected_raw_row_idx": -1,
                "selected_raw_line_no": -1,
                "max_abs_z_diff": np.nan,
                "differing_fields": ",".join(differing),
            })

    print("4/4 Writing Checkpoint 1 audit artifacts...")
    pd.DataFrame(decision_rows).to_csv(AUDIT_DIR / "matching_decision_log.csv", index=False)
    pd.DataFrame(unmatched_rows).to_csv(AUDIT_DIR / "unmatched_records.csv", index=False)
    pd.DataFrame(multi_cand_rows).to_csv(AUDIT_DIR / "multiple_candidate_records.csv", index=False)
    pd.DataFrame(ambiguous_rows).to_csv(AUDIT_DIR / "ambiguous_records.csv", index=False)

    resolved_multi = counts["resolved_by_nutrition_tiebreaker"] + counts["resolved_identical_candidates_first_occurrence"]
    strictly_resolved_total = counts["single_match"] + resolved_multi
    unresolved_total = counts["zero_match"] + counts["unresolved_nutrition_mismatch"] + counts["unresolved_ambiguous"]

    per_class_rec = {}
    for g in VALID_ECO_GRADES_7:
        st = per_class_status[g]
        per_class_rec[g] = {
            **st,
            "old_matches_expected": st["inspected_old"] == st["expected"],
            "strictly_resolved_matches_expected": st["strictly_resolved"] == st["expected"],
        }

    unresolved_issues: list[str] = []
    if counts["zero_match"] > 0:
        unresolved_issues.append(f"{counts['zero_match']} old records had zero raw matches.")
    if counts["single_match_nutrition_mismatch"] > 0:
        unresolved_issues.append(f"{counts['single_match_nutrition_mismatch']} single-match records exceeded Z-tolerance {Z_TOL}.")
    if counts["unresolved_nutrition_mismatch"] > 0:
        unresolved_issues.append(f"{counts['unresolved_nutrition_mismatch']} multiple-candidate records failed nutrition tie-breaking.")
    if counts["unresolved_ambiguous"] > 0:
        unresolved_issues.append(
            f"{counts['unresolved_ambiguous']} multiple-candidate records still have >1 candidate after approved nutrition tie-breaking "
            f"and differ in approved source/predictive fields ({dict(differing_field_counts)}). "
            f"See results/audit/ambiguous_records.csv for full candidate comparison before Task 1.2."
        )
    if not unresolved_issues:
        unresolved_issues.append("None — all 45,502 records strictly reconciled with zero unresolved ambiguities.")

    checkpoint_status = (
        "RECONCILED_CLEANLY_AWAITING_APPROVAL"
        if unresolved_total == 0 and counts["single_match_nutrition_mismatch"] == 0
        else "STOP_FOR_REVIEW_UNRESOLVED_AMBIGUITIES"
    )

    report = {
        "checkpoint_1_status": checkpoint_status,
        "legacy_inspection": {k: v for k, v in legacy_info.items() if k != "dataframe"},
        "authoritative_inspection": {k: v for k, v in auth_info.items() if k != "dataframe"},
        "raw_filter_stats": raw_filter_stats,
        "summary": {
            "total_old_records_inspected": int(len(old_df)),
            "zero_match_count": counts["zero_match"],
            "single_match_count": counts["single_match"],
            "single_match_nutrition_mismatch_count": counts["single_match_nutrition_mismatch"],
            "max_single_match_abs_z_diff": float(max_single_abs_z_diff),
            "multiple_match_before_tiebreaker_count": counts["multiple_match_before_tiebreaker"],
            "total_candidates_before_tiebreaker_on_multi": counts["total_candidates_before_tiebreaker_on_multi"],
            "total_candidates_after_tiebreaker_on_multi": counts["total_candidates_after_tiebreaker_on_multi"],
            "resolved_multiple_match_count": resolved_multi,
            "resolved_by_nutrition_tiebreaker_count": counts["resolved_by_nutrition_tiebreaker"],
            "resolved_identical_candidates_first_occurrence_count": counts["resolved_identical_candidates_first_occurrence"],
            "max_resolved_multi_abs_z_diff": float(max_resolved_multi_abs_z_diff),
            "unresolved_nutrition_mismatch_count": counts["unresolved_nutrition_mismatch"],
            "unresolved_ambiguous_count": counts["unresolved_ambiguous"],
            "unresolved_differing_field_counts": dict(differing_field_counts),
            "crlf_fallback_used_count": counts["crlf_fallback_used"],
        },
        "nutrition_transformation": {
            "artifact_path": str(AUTH_Z_STATS_PATH),
            "missing_value_rule": "pd.to_numeric(col, errors='coerce').fillna(0.0) prior to global (x - mean) / std",
            "z_tolerance": Z_TOL,
            "zero_evidence_eps": ZERO_EVIDENCE_EPS,
            "stats": z_stats,
        },
        "reconciliation": {
            "expected_total": EXPECTED_TOTAL_ROWS,
            "inspected_total": int(len(old_df)),
            "total_count_reconciled": int(len(old_df)) == EXPECTED_TOTAL_ROWS,
            "strictly_resolved_count": strictly_resolved_total,
            "unresolved_count": unresolved_total,
            "all_strictly_resolved": strictly_resolved_total == EXPECTED_TOTAL_ROWS,
            "per_class": per_class_rec,
        },
        "artifacts": {
            "report_json": str(AUDIT_DIR / "record_matching_report.json"),
            "report_md": str(AUDIT_DIR / "record_matching_report.md"),
            "unmatched_records_csv": str(AUDIT_DIR / "unmatched_records.csv"),
            "ambiguous_records_csv": str(AUDIT_DIR / "ambiguous_records.csv"),
            "multiple_candidate_records_csv": str(AUDIT_DIR / "multiple_candidate_records.csv"),
            "matching_decision_log_csv": str(AUDIT_DIR / "matching_decision_log.csv"),
        },
        "unresolved_issues": unresolved_issues,
    }

    (AUDIT_DIR / "record_matching_report.json").write_text(json.dumps(report, indent=2))
    (AUDIT_DIR / "record_matching_report.md").write_text(_build_md_report(report))

    print("\n=== CHECKPOINT 1 SUMMARY ===")
    print(f"Status: {checkpoint_status}")
    print(f"Total inspected: {len(old_df):,}")
    print(f"Zero-match: {counts['zero_match']:,}")
    print(f"Single-match: {counts['single_match']:,} (nutri mismatch: {counts['single_match_nutrition_mismatch']:,}, max diff: {max_single_abs_z_diff:.3e})")
    print(f"Multiple-match before tie-breaker: {counts['multiple_match_before_tiebreaker']:,} (candidates: {counts['total_candidates_before_tiebreaker_on_multi']:,} -> {counts['total_candidates_after_tiebreaker_on_multi']:,})")
    print(f"Resolved multiple-match: {resolved_multi:,} (nutri={counts['resolved_by_nutrition_tiebreaker']:,}, identical_first={counts['resolved_identical_candidates_first_occurrence']:,})")
    print(f"Unresolved ambiguous: {counts['unresolved_ambiguous']:,} | Unresolved nutri mismatch: {counts['unresolved_nutrition_mismatch']:,}")


if __name__ == "__main__":
    main()
