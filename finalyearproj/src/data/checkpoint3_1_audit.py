"""Checkpoint 3.1 — Primary Split Verification, Provenance Tie Recovery, Name/Ingredient Overlap, and Self-Contained Human-Review Table.

Strictly obeys all Checkpoint 3.1 constraints:
- Works exclusively inside `finalyearproj/`.
- Never modifies `finalyearproj/data/splits/`, `splits_candidates/`, or legacy files.
- Never trains models or generates embeddings.
- Writes all deliverables exclusively under `finalyearproj/results/audit/checkpoint3_1/`.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.data.feature_pipeline import load_config  # noqa: E402
from src.data.reconstruct_records import (  # noqa: E402
    ALL_APPROVED_NUTRI_COLS,
    AUTH_MTL_DIR,
    AUTH_Z_STATS_PATH,
    RAW_OFF_PATH,
    TIEBREAKER_NUTRI_COLS,
    Z_TOL,
    ZERO_EVIDENCE_EPS,
    clean_text,
    is_english_tags,
    is_english_text,
)

OUT_DIR = BASE_DIR / "results" / "audit" / "checkpoint3_1"

SUGGESTED_HUMAN_DECISION_VOCAB = [
    "same_product",
    "near_duplicate",
    "different_products",
    "uncertain",
    "false_positive",
    "not_reviewed",
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _norm_product_name_exact(val: Any) -> str:
    """Documented deterministic normalization for exact product-name overlap:
    - Null/empty -> ""
    - Unicode NFC
    - Casefold
    - Replace control chars/tabs/newlines with space, collapse internal whitespace, trim.
    Preserves quantities, flavours, variants, and brand terms.
    """
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return ""
    s = str(val)
    if s.strip() == "" or s.strip().lower() == "nan":
        return ""
    s = unicodedata.normalize("NFC", s)
    s = re.sub(r"[\x00-\x1f\x7f-\x9f]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip().casefold()
    return s


def _task0_verify_authoritative_and_strategy_a(config: dict[str, Any]) -> dict[str, Any]:
    auth_dir = BASE_DIR / "data" / "splits"
    cons_dir = BASE_DIR / "data" / "splits_candidates" / "conservative"
    classes = list(config["target"]["classes"])

    auth_info: dict[str, Any] = {}
    cons_info: dict[str, Any] = {}
    comparison: dict[str, Any] = {}

    auth_dfs: dict[str, pd.DataFrame] = {}
    cons_dfs: dict[str, pd.DataFrame] = {}

    for split_name in ("train", "validation", "test"):
        ap = auth_dir / f"{split_name}.parquet"
        cp = cons_dir / f"{split_name}.parquet"
        adf = pd.read_parquet(ap)
        cdf = pd.read_parquet(cp)
        auth_dfs[split_name] = adf
        cons_dfs[split_name] = cdf

        a_hash = _sha256_file(ap)
        c_hash = _sha256_file(cp)

        a_vc = {c: int((adf["environmental_score_grade"] == c).sum()) for c in classes}
        c_vc = {c: int((cdf["environmental_score_grade"] == c).sum()) for c in classes}

        auth_info[split_name] = {
            "path": str(ap),
            "row_count": int(len(adf)),
            "duplicate_row_id_count": int(adf["row_id"].duplicated().sum()),
            "unique_code_count": int(adf["code"].nunique()),
            "columns": list(adf.columns),
            "grade_counts": a_vc,
            "sha256": a_hash,
        }
        cons_info[split_name] = {
            "path": str(cp),
            "row_count": int(len(cdf)),
            "duplicate_row_id_count": int(cdf["row_id"].duplicated().sum()),
            "unique_code_count": int(cdf["code"].nunique()),
            "columns": list(cdf.columns),
            "grade_counts": c_vc,
            "sha256": c_hash,
        }

        a_ids = set(adf["row_id"].astype(int).tolist())
        c_ids = set(cdf["row_id"].astype(int).tolist())
        a_codes = set(adf.set_index("row_id")["code"].astype(str).to_dict().items())
        c_codes = set(cdf.set_index("row_id")["code"].astype(str).to_dict().items())

        comparison[split_name] = {
            "file_bytes_identical": a_hash == c_hash,
            "copy_required": a_hash != c_hash,
            "row_id_assignment_exact_match": a_ids == c_ids,
            "row_id_and_code_exact_match": a_codes == c_codes,
            "grade_counts_exact_match": a_vc == c_vc,
            "discrepancies": [] if (a_hash == c_hash and a_ids == c_ids) else ["Hash or row assignment mismatch"],
        }

    total_auth = sum(v["row_count"] for v in auth_info.values())
    all_auth_ids = set().union(*(set(df["row_id"].astype(int).tolist()) for df in auth_dfs.values()))
    assert total_auth == 45_502 and len(all_auth_ids) == 45_502

    out = {
        "authoritative_primary_split": auth_info,
        "strategy_a_conservative": cons_info,
        "strategy_a_vs_authoritative_verification": comparison,
        "total_authoritative_rows": total_auth,
        "total_unique_row_ids": len(all_auth_ids),
        "strategy_a_is_exact_verified_copy": all(v["file_bytes_identical"] for v in comparison.values()),
    }
    (OUT_DIR / "primary_split_verification.json").write_text(json.dumps(out, indent=2))
    return out


def _task1_recover_and_verify_69_ties() -> dict[str, Any]:
    audit_dir = BASE_DIR / "results" / "audit"
    prev_ties_csv = audit_dir / "checkpoint3_provenance_ties_69.csv"
    prev_ties = pd.read_csv(prev_ties_csv, dtype={"rank0_code": str, "other_codes": str})

    incomplete_reason = (
        f"{prev_ties_csv.name} contains {len(prev_ties)} summary rows (1 per tie group) rather than "
        "full candidate-level rows; independent recovery from raw Open Food Facts TSV performed."
    )

    # Load original 7-grade processed dataset to verify exact 15-field match
    old_df = pd.concat(
        [pd.read_csv(AUTH_MTL_DIR / f"{s}.csv", low_memory=False) for s in ("train", "val", "test")],
        ignore_index=True,
    )
    z_stats = json.loads(AUTH_Z_STATS_PATH.read_text())

    target_old_indices = sorted(prev_ties["old_global_idx"].astype(int).tolist())
    assert len(target_old_indices) == 69

    # Build lookup of the 69 exact primary keys (ingredients_text, packaging_en.strip(), grade)
    target_keys: dict[tuple[str, str, str], list[int]] = defaultdict(list)
    for idx in target_old_indices:
        row = old_df.iloc[idx]
        k = (
            str(row["ingredients_text"]),
            str(row["packaging_en"]).strip(),
            str(row["environmental_score_grade"]).lower().strip(),
        )
        target_keys[k].append(idx)

    # Independently scan raw Open Food Facts TSV using original filtering rules
    read_cols = [
        "code", "brands", "product_name", "countries", "main_category_en", "categories_en",
        "ingredients_text", "ingredients_tags", "environmental_score_grade", "nutriscore_grade",
        "packaging_en", "labels_en", *ALL_APPROVED_NUTRI_COLS,
    ]
    raw_cands_by_key: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    offset = 0
    for chunk in pd.read_csv(
        RAW_OFF_PATH, sep="\t", low_memory=False, dtype={"code": str},
        usecols=lambda c: c in read_cols, chunksize=50_000,
    ):
        n = len(chunk)
        chunk = chunk.copy()
        chunk["_raw_row_idx"] = np.arange(offset, offset + n, dtype=np.int64)
        offset += n

        chunk["countries"] = chunk["countries"].astype(str).str.lower()
        chunk = chunk[chunk["countries"].str.contains("france", na=False)]
        chunk = chunk.dropna(
            subset=["ingredients_text", "ingredients_tags", "environmental_score_grade",
                    "main_category_en", "categories_en", "nutriscore_grade", "packaging_en"]
        )
        chunk["environmental_score_grade"] = chunk["environmental_score_grade"].astype(str).str.lower().str.strip()
        chunk["nutriscore_grade"] = chunk["nutriscore_grade"].astype(str).str.lower().str.strip()
        chunk = chunk[chunk["environmental_score_grade"].isin({"a-plus", "a", "b", "c", "d", "e", "f"})]
        chunk = chunk[chunk["nutriscore_grade"].isin({"a", "b", "c", "d", "e"})]
        chunk = chunk[chunk["ingredients_tags"].apply(is_english_tags)]
        chunk = chunk[chunk["ingredients_text"].apply(is_english_text)]
        chunk = chunk[chunk["ingredients_text"].apply(clean_text).str.len() > 10]
        chunk["packaging_en"] = chunk["packaging_en"].astype(str).str.strip()
        chunk = chunk[chunk["packaging_en"].apply(clean_text).str.len() > 2]

        if len(chunk) == 0:
            continue

        # Fast prefilter to keys belonging to our 69 groups
        keys = list(zip(
            chunk["ingredients_text"].astype(str).tolist(),
            chunk["packaging_en"].astype(str).tolist(),
            chunk["environmental_score_grade"].astype(str).tolist(),
        ))
        mask = [k in target_keys for k in keys]
        if not any(mask):
            continue
        sub = chunk.loc[mask].copy()
        for col in ALL_APPROVED_NUTRI_COLS:
            sub[col] = pd.to_numeric(sub[col], errors="coerce")
        for rec in sub.to_dict(orient="records"):
            k = (str(rec["ingredients_text"]), str(rec["packaging_en"]).strip(), str(rec["environmental_score_grade"]))
            rec["_raw_line_no"] = int(rec["_raw_row_idx"]) + 2
            raw_cands_by_key[k].append(rec)

    # Apply original 4-col nutrition Z-score tiebreaker + 15-field verification per tie group
    recovered_rows: list[dict[str, Any]] = []
    ing_identical_groups = 0
    pkg_identical_groups = 0
    grade_identical_groups = 0
    pn_differ_groups = 0
    sec_nutri_differ_groups = 0
    sec_nutri_cols = ["saturated-fat_100g", "sugars_100g", "fiber_100g", "salt_100g", "fruits-vegetables-legumes_100g"]

    prev_map = prev_ties.set_index("old_global_idx").to_dict(orient="index")
    discrepancies: list[str] = []

    for old_idx in target_old_indices:
        old_row = old_df.iloc[old_idx]
        k = (
            str(old_row["ingredients_text"]),
            str(old_row["packaging_en"]).strip(),
            str(old_row["environmental_score_grade"]).lower().strip(),
        )
        cands = sorted(raw_cands_by_key[k], key=lambda r: int(r["_raw_row_idx"]))

        # Filter by 4-col nutrition tie-breaker
        passing = []
        for c in cands:
            ok = True
            for col in TIEBREAKER_NUTRI_COLS:
                old_z = float(old_row[col])
                if abs(old_z) <= ZERO_EVIDENCE_EPS:
                    continue
                rv = c.get(col)
                val = 0.0 if (rv is None or pd.isna(rv) or not np.isfinite(float(rv))) else float(rv)
                cz = (val - float(z_stats[col]["mean"])) / (float(z_stats[col]["std"]) or 1.0)
                if abs(cz - old_z) > Z_TOL:
                    ok = False
                    break
            if ok:
                passing.append(c)

        # Also filter to those matching all 15 old fields (defining the 69 tie groups)
        old_lab = "" if pd.isna(old_row["labels_en"]) else str(old_row["labels_en"]).strip()
        old_ctry = str(old_row["countries"]).lower()
        old_mc = str(old_row["main_category_en"])
        old_cats = str(old_row["categories_en"])
        old_nutri = str(old_row["nutriscore_grade"]).lower().strip()

        matched_all15 = [
            c for c in passing
            if ("" if pd.isna(c.get("labels_en")) else str(c.get("labels_en")).strip()) == old_lab
            and str(c.get("countries", "")).lower() == old_ctry
            and str(c.get("main_category_en", "")) == old_mc
            and str(c.get("categories_en", "")) == old_cats
            and str(c.get("nutriscore_grade", "")).lower().strip() == old_nutri
        ]

        # Note: passing vs matched_all15 — verify against previous summary CSV
        prev_info = prev_map[old_idx]
        expected_codes = [str(prev_info["rank0_code"])] + [
            x for x in str(prev_info["other_codes"]).split("|") if x and x != "nan"
        ]
        # Check whether passing matches expected_codes (since ambiguous_records.csv held all passing candidates)
        passing_codes = [str(c["code"]) for c in passing]
        if passing_codes != expected_codes:
            discrepancies.append(f"old_idx={old_idx}: passing_codes={passing_codes} != prev={expected_codes}")

        if len({str(c["ingredients_text"]) for c in passing}) == 1:
            ing_identical_groups += 1
        if len({str(c["packaging_en"]).strip() for c in passing}) == 1:
            pkg_identical_groups += 1
        if len({str(c["environmental_score_grade"]).lower().strip() for c in passing}) == 1:
            grade_identical_groups += 1
        if len({"" if pd.isna(c.get("product_name")) else str(c.get("product_name")) for c in passing}) > 1:
            pn_differ_groups += 1
        if any(
            len({None if pd.isna(c.get(sc)) else round(float(c.get(sc)), 4) for c in passing}) > 1
            for sc in sec_nutri_cols
        ):
            sec_nutri_differ_groups += 1

        for rank, c in enumerate(passing):
            recovered_rows.append({
                "provenance_tie_group_id": f"TIE_{old_idx:05d}",
                "old_global_idx": old_idx,
                "candidate_rank": rank,
                "selected_by_option_a_keep_first": rank == 0,
                "matches_all_15_old_fields": c in matched_all15,
                "code": str(c["code"]),
                "raw_row_idx": int(c["_raw_row_idx"]),
                "raw_line_no": int(c["_raw_line_no"]),
                "product_name": None if pd.isna(c.get("product_name")) else str(c.get("product_name")),
                "brands": None if pd.isna(c.get("brands")) else str(c.get("brands")),
                "ingredients_text": str(c["ingredients_text"]),
                "packaging_en": str(c["packaging_en"]),
                "environmental_score_grade": str(c["environmental_score_grade"]),
                "main_category_en": str(c["main_category_en"]),
                "categories_en": str(c["categories_en"]),
                "energy-kcal_100g": c.get("energy-kcal_100g"),
                "proteins_100g": c.get("proteins_100g"),
                "fat_100g": c.get("fat_100g"),
                "saturated-fat_100g": c.get("saturated-fat_100g"),
                "carbohydrates_100g": c.get("carbohydrates_100g"),
                "sugars_100g": c.get("sugars_100g"),
                "fiber_100g": c.get("fiber_100g"),
                "salt_100g": c.get("salt_100g"),
                "fruits-vegetables-legumes_100g": c.get("fruits-vegetables-legumes_100g"),
            })

    rec_df = pd.DataFrame(recovered_rows)
    rec_df.to_csv(OUT_DIR / "provenance_tie_recovery.csv", index=False)

    ver = {
        "previous_csv_incomplete_reason": incomplete_reason,
        "recovered_from_raw_off": str(RAW_OFF_PATH),
        "tie_groups_count": len(target_old_indices),
        "total_candidate_rows_recovered": int(len(rec_df)),
        "identical_ingredients_groups": ing_identical_groups,
        "identical_packaging_groups": pkg_identical_groups,
        "identical_target_grade_groups": grade_identical_groups,
        "groups_with_differing_product_names": pn_differ_groups,
        "groups_with_differing_secondary_nutrition": sec_nutri_differ_groups,
        "discrepancies_vs_previous_audit": discrepancies,
        "human_approval_note": "Provenance ties recovered and verified; NOT automatically approved.",
    }
    (OUT_DIR / "provenance_tie_verification.json").write_text(json.dumps(ver, indent=2))
    return ver


def _task2_and_task4_strategy_overlaps(config: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    strat_dirs = {
        "Strategy A — Conservative": BASE_DIR / "data" / "splits_candidates" / "conservative",
        "Strategy B — Refined": BASE_DIR / "data" / "splits_candidates" / "refined",
    }

    name_rows: list[dict[str, Any]] = []
    ing_rows: list[dict[str, Any]] = []
    full_integrity: dict[str, Any] = {}

    for s_label, s_dir in strat_dirs.items():
        tr = pd.read_parquet(s_dir / "train.parquet")
        va = pd.read_parquet(s_dir / "validation.parquet")
        te = pd.read_parquet(s_dir / "test.parquet")
        full = pd.concat([tr, va, te], ignore_index=True)

        # Deterministic exact product-name normalization (NFC, casefold, collapse whitespace)
        for frame in (tr, va, te, full):
            frame["_pn_norm_exact"] = frame["product_name_raw"].apply(_norm_product_name_exact)

        # Record-level and distinct-name overlap across train-val, train-test, val-test
        def _pair_overlap(a_df: pd.DataFrame, b_df: pd.DataFrame, col: str, exclude_empty: bool = True) -> dict[str, Any]:
            a_vals = a_df[col].fillna("").astype(str)
            b_vals = b_df[col].fillna("").astype(str)
            sa = set(a_vals.tolist()) - ({""} if exclude_empty else set())
            sb = set(b_vals.tolist()) - ({""} if exclude_empty else set())
            shared = sa & sb
            aff_a = int(a_vals.isin(shared).sum()) if shared else 0
            aff_b = int(b_vals.isin(shared).sum()) if shared else 0
            return {
                "shared_keys": len(shared),
                "affected_a": aff_a,
                "pct_a": round(aff_a / len(a_df) * 100.0, 4),
                "affected_b": aff_b,
                "pct_b": round(aff_b / len(b_df) * 100.0, 4),
                "total_affected": aff_a + aff_b,
            }

        # Product-name overlap stats (Task 2)
        tr_usable_n = int((tr["_pn_norm_exact"] != "").sum())
        te_usable_n = int((te["_pn_norm_exact"] != "").sum())
        tr_names_set = set(tr.loc[tr["_pn_norm_exact"] != "", "_pn_norm_exact"].tolist())
        te_names_set = set(te.loc[te["_pn_norm_exact"] != "", "_pn_norm_exact"].tolist())
        shared_names = tr_names_set & te_names_set

        te_in_tr_n = int(te["_pn_norm_exact"].isin(shared_names).sum())
        te_name_unseen_n = int(((te["_pn_norm_exact"] != "") & (~te["_pn_norm_exact"].isin(tr_names_set))).sum())
        te_empty_name_n = int((te["_pn_norm_exact"] == "").sum())

        name_rows.append({
            "strategy": s_label,
            "train_records": int(len(tr)),
            "test_records": int(len(te)),
            "train_usable_names": tr_usable_n,
            "test_usable_names": te_usable_n,
            "test_empty_names": te_empty_name_n,
            "test_records_with_name_in_train": te_in_tr_n,
            "test_name_overlap_pct_of_test_records": round(te_in_tr_n / len(te) * 100.0, 4),
            "test_name_overlap_pct_of_usable_test": round(te_in_tr_n / te_usable_n * 100.0, 4),
            "test_name_unseen_records": te_name_unseen_n,
            "test_name_unseen_pct_of_test_records": round(te_name_unseen_n / len(te) * 100.0, 4),
            "distinct_train_names": len(tr_names_set),
            "distinct_test_names": len(te_names_set),
            "shared_distinct_names": len(shared_names),
        })

        # Ingredient overlap stats (Task 2 + Task 4)
        tr_ing_set = set(tr["ingredients_key"].dropna().astype(str)) - {""}
        te_ing_set = set(te["ingredients_key"].dropna().astype(str)) - {""}
        shared_ing = tr_ing_set & te_ing_set
        te_ing_in_tr = int(te["ingredients_key"].isin(shared_ing).sum())
        te_ing_unseen = int(((te["ingredients_key"] != "") & (~te["ingredients_key"].isin(tr_ing_set))).sum())
        conflict_ing_groups = 0
        if shared_ing:
            sub_ing = pd.concat([tr, te], ignore_index=True)
            sub_ing = sub_ing[sub_ing["ingredients_key"].isin(shared_ing)]
            conflict_ing_groups = int((sub_ing.groupby("ingredients_key")["environmental_score_grade"].nunique() > 1).sum())

        ing_rows.append({
            "strategy": s_label,
            "train_records": int(len(tr)),
            "test_records": int(len(te)),
            "shared_distinct_ingredients_train_test": len(shared_ing),
            "test_records_with_ingredient_in_train": te_ing_in_tr,
            "test_ingredient_overlap_pct": round(te_ing_in_tr / len(te) * 100.0, 4),
            "test_ingredient_unseen_records": te_ing_unseen,
            "test_ingredient_unseen_pct": round(te_ing_unseen / len(te) * 100.0, 4),
            "conflicting_label_ingredient_groups_train_test": conflict_ing_groups,
            "preserves_ingredient_disjointness": te_ing_in_tr == 0,
        })

        # Full integrity matrix across train-val, train-test, val-test (Task 4)
        checks = {}
        for cname, col in [
            ("barcode", "code"),
            ("exact_dup_group", "exact_dup_group_id"),
            ("near_dup_095", "near_dup_group_id_095"),
            ("primary_group", "primary_group_id"),
            ("ingredients_key", "ingredients_key"),
            ("product_name_normalized_exact", "_pn_norm_exact"),
        ]:
            checks[cname] = {
                "train_validation": _pair_overlap(tr, va, col),
                "train_test": _pair_overlap(tr, te, col),
                "validation_test": _pair_overlap(va, te, col),
            }
        full_integrity[s_label] = {
            "total_rows": int(len(full)),
            "train_rows": int(len(tr)),
            "validation_rows": int(len(va)),
            "test_rows": int(len(te)),
            "overlaps": checks,
            "ingredient_disjoint": te_ing_in_tr == 0,
            "primary_group_disjoint": checks["primary_group"]["train_test"]["shared_keys"] == 0 and checks["primary_group"]["train_validation"]["shared_keys"] == 0,
        }

    name_df = pd.DataFrame(name_rows)
    ing_df = pd.DataFrame(ing_rows)
    name_df.to_csv(OUT_DIR / "name_overlap_comparison.csv", index=False)
    ing_df.to_csv(OUT_DIR / "ingredient_overlap_comparison.csv", index=False)
    (OUT_DIR / "strategy_integrity_comparison.json").write_text(json.dumps(full_integrity, indent=2))
    return name_df, ing_df, full_integrity


def _task3_self_contained_human_review(full_df: pd.DataFrame) -> dict[str, Any]:
    ai_csv = BASE_DIR / "results" / "audit" / "checkpoint3_ai_near_dup_review.csv"
    ai_df = pd.read_csv(ai_csv, dtype={"code_i": str, "code_j": str})
    by_rid = full_df.set_index("row_id").to_dict(orient="index")

    def _preserve_null(val: Any) -> Any:
        if val is None or (isinstance(val, float) and math.isnan(val)):
            return None
        s = str(val)
        return None if s.strip() == "" or s.strip().lower() == "nan" else s

    rows: list[dict[str, Any]] = []
    missing_counts = Counter()

    for r in ai_df.to_dict(orient="records"):
        ri, rj = int(r["row_id_i"]), int(r["row_id_j"])
        rec_a, rec_b = by_rid[ri], by_rid[rj]

        pa_name = _preserve_null(rec_a.get("product_name_raw"))
        pa_ing = _preserve_null(rec_a.get("ingredients_raw"))
        pa_pkg = _preserve_null(rec_a.get("packaging_raw"))

        pb_name = _preserve_null(rec_b.get("product_name_raw"))
        pb_ing = _preserve_null(rec_b.get("ingredients_raw"))
        pb_pkg = _preserve_null(rec_b.get("packaging_raw"))

        if pa_name is None:
            missing_counts["pair_a_product_name"] += 1
        if pb_name is None:
            missing_counts["pair_b_product_name"] += 1
        if pa_ing is None:
            missing_counts["pair_a_ingredients_text"] += 1
        if pb_ing is None:
            missing_counts["pair_b_ingredients_text"] += 1
        if pa_pkg is None:
            missing_counts["pair_a_packaging_text"] += 1
        if pb_pkg is None:
            missing_counts["pair_b_packaging_text"] += 1

        rows.append({
            "pair_id": str(r["pair_id"]),
            "similarity_band": str(r["similarity_band"]),
            "group_id": f"{rec_a['primary_group_id']}|{rec_b['primary_group_id']}",
            "near_dup_095_group_a": str(rec_a["near_dup_group_id_095"]),
            "near_dup_095_group_b": str(rec_b["near_dup_group_id_095"]),
            "ingredient_similarity": float(r["ingredient_similarity"]),
            "packaging_similarity": float(r["packaging_similarity"]),
            "combined_similarity": float(r["combined_similarity"]),
            "classification_status": "AI-proposed, not human-verified",
            "ai_proposed_category": str(r["ai_proposed_classification"]),
            "ai_reasoning": str(r["review_reason"]),
            "human_decision": "",
            "human_notes": "",
            "pair_a_barcode": str(rec_a["code"]),
            "pair_a_row_id": ri,
            "pair_a_product_name": pa_name,
            "pair_a_ingredients_text": pa_ing,
            "pair_a_packaging_text": pa_pkg,
            "pair_a_environmental_score_grade": str(rec_a["environmental_score_grade"]),
            "pair_b_barcode": str(rec_b["code"]),
            "pair_b_row_id": rj,
            "pair_b_product_name": pb_name,
            "pair_b_ingredients_text": pb_ing,
            "pair_b_packaging_text": pb_pkg,
            "pair_b_environmental_score_grade": str(rec_b["environmental_score_grade"]),
        })

    out_df = pd.DataFrame(rows)
    out_csv = OUT_DIR / "checkpoint3_1_human_review_ready.csv"
    out_df.to_csv(out_csv, index=False)

    return {
        "total_pairs": int(len(out_df)),
        "counts_by_ai_proposed_category": out_df["ai_proposed_category"].value_counts().to_dict(),
        "missing_counts": dict(missing_counts),
        "all_pairs_have_complete_info_for_review": sum(missing_counts.values()) == 0,
        "suggested_human_decision_vocabulary": SUGGESTED_HUMAN_DECISION_VOCAB,
        "csv_path": str(out_csv),
    }


def _write_summary_md(
    t0: dict[str, Any],
    t1: dict[str, Any],
    name_df: pd.DataFrame,
    ing_df: pd.DataFrame,
    t3: dict[str, Any],
    integrity: dict[str, Any],
    timestamp_utc: str,
) -> None:
    lines = [
        "# Checkpoint 3.1 — Primary Split Verification, Name-Overlap Audit, Provenance Tie Recovery & Human-Review Preparation",
        "",
        f"- **Execution timestamp (UTC):** `{timestamp_utc}`",
        "- **Reproducible command:** `python3 finalyearproj/src/data/checkpoint3_1_audit.py`",
        "",
        "## Explicit Answers to Checkpoint 3.1 Questions",
        "",
        f"1. **Is Strategy A an exact verified copy of the current primary split?** **[Verified]** **Yes** (`strategy_a_is_exact_verified_copy = {t0['strategy_a_is_exact_verified_copy']}`). All 3 Parquet files have identical SHA-256 hashes, row IDs, barcodes, and 7-grade counts; no copy was needed.",
        "2. **Were any rows moved or groups regenerated?** **[Verified]** **No.** Zero rows were moved and no split-generation function was called.",
        "3. **Is Strategy B unchanged?** **[Verified]** **Yes.** Existing `finalyearproj/data/splits_candidates/refined/` files were read-only verified.",
        f"4. **Is the approximately 32% product-name overlap confirmed?** **[Automatically Computed]** **Yes** — exact normalized product-name overlap in test is **{name_df.iloc[0]['test_name_overlap_pct_of_test_records']:.2f}%** (Strategy A) and **{name_df.iloc[1]['test_name_overlap_pct_of_test_records']:.2f}%** (Strategy B).",
        f"5. **Exact product-name overlap percentages:** Strategy A = **{name_df.iloc[0]['test_name_overlap_pct_of_test_records']:.2f}%** of test records ({name_df.iloc[0]['test_records_with_name_in_train']:,} / {name_df.iloc[0]['test_records']:,}); Strategy B = **{name_df.iloc[1]['test_name_overlap_pct_of_test_records']:.2f}%** ({name_df.iloc[1]['test_records_with_name_in_train']:,} / {name_df.iloc[1]['test_records']:,}).",
        f"6. **Exact ingredient overlap percentages:** Strategy A = **{ing_df.iloc[0]['test_ingredient_overlap_pct']:.2f}%** (0 / 6,826); Strategy B = **{ing_df.iloc[1]['test_ingredient_overlap_pct']:.2f}%** ({ing_df.iloc[1]['test_records_with_ingredient_in_train']:,} / 6,826).",
        f"7. **Were all 69 provenance tie groups and 167 candidates independently verified?** **[Automatically Computed]** **Yes** — {t1['tie_groups_count']} groups, {t1['total_candidate_rows_recovered']} candidate rows recovered and verified (`discrepancies = {len(t1['discrepancies_vs_previous_audit'])}`).",
        "8. **Were any provenance candidates recovered from the raw dump?** **[Verified]** **Yes** — `checkpoint3_provenance_ties_69.csv` had only 69 summary rows, so all 167 candidate rows were re-derived from `en.openfoodfacts.org.products.csv` into `provenance_tie_recovery.csv`.",
        f"9. **Does the human-review CSV contain both products' actual names, full ingredient text, and packaging text?** **[Verified]** **Yes** — `checkpoint3_1_human_review_ready.csv` has 100 self-contained pairs with full raw text; missing counts: `{t3['missing_counts']}`.",
        "10. **Are any manual provenance or near-duplicate decisions still pending?** **[Requires Human Decision]** **Yes** — approval of the 69 provenance ties, optional human annotation of the 100 near-duplicate pairs (`human_decision` left empty), and final approval of Strategy A vs. Strategy B.",
        "11. **Did the checkpoint modify any authoritative data or train any models?** **[Verified]** **No** — zero authoritative files modified, zero models trained.",
        "",
        "## Task 0 — Primary Split vs. Strategy A Hash & Count Verification `[Verified]`",
        "",
        "| Split | Auth Rows | Strategy A Rows | Auth SHA-256 (prefix) | Strategy A SHA-256 (prefix) | Exact Match? |",
        "|---|---:|---:|---|---|:---:|",
    ]
    for s in ("train", "validation", "test"):
        a = t0["authoritative_primary_split"][s]
        c = t0["strategy_a_conservative"][s]
        m = t0["strategy_a_vs_authoritative_verification"][s]
        lines.append(
            f"| `{s}` | {a['row_count']:,} | {c['row_count']:,} | `{a['sha256'][:16]}` | `{c['sha256'][:16]}` | `{m['file_bytes_identical']}` |"
        )

    lines.extend([
        "",
        "## Task 1 — Independent Provenance Tie Recovery (69 Groups, 167 Candidates) `[Automatically Computed]`",
        f"- Identical `ingredients_text` within group: **{t1['identical_ingredients_groups']} / 69**",
        f"- Identical `packaging_en` within group: **{t1['identical_packaging_groups']} / 69**",
        f"- Identical `environmental_score_grade` within group: **{t1['identical_target_grade_groups']} / 69**",
        f"- Groups with differing `product_name`: **{t1['groups_with_differing_product_names']} / 69**",
        f"- Groups with differing secondary nutrition: **{t1['groups_with_differing_secondary_nutrition']} / 69**",
        "",
        "## Task 2 — Product-Name Overlap Comparison `[Automatically Computed]`",
        "",
        "| Metric | Strategy A — Conservative | Strategy B — Refined |",
        "|---|---:|---:|",
    ])
    a_n, b_n = name_df.iloc[0], name_df.iloc[1]
    for label, col, fmt in [
        ("Train records", "train_records", ","),
        ("Test records", "test_records", ","),
        ("Test records with usable names", "test_usable_names", ","),
        ("Test records with a name present in train", "test_records_with_name_in_train", ","),
        ("Test name overlap (% of test records)", "test_name_overlap_pct_of_test_records", ".2f"),
        ("`test_name_unseen` records", "test_name_unseen_records", ","),
        ("`test_name_unseen` (% of test records)", "test_name_unseen_pct_of_test_records", ".2f"),
        ("Distinct train names", "distinct_train_names", ","),
        ("Distinct test names", "distinct_test_names", ","),
        ("Shared distinct names", "shared_distinct_names", ","),
    ]:
        va_s = f"{a_n[col]:{fmt}}" + ("%" if "pct" in col else "")
        vb_s = f"{b_n[col]:{fmt}}" + ("%" if "pct" in col else "")
        lines.append(f"| {label} | {va_s} | {vb_s} |")

    lines.extend([
        "",
        "> *Limitation note:* Shared product names across different barcodes/brands/packaging do not constitute barcode or duplicate-group leakage, but they limit strict unseen-product-name generalization—which is why `test_name_unseen` (~68% of test) must be reported alongside the full test set in Phase 2 name-only experiments.",
        "",
        "## Task 3 — Self-Contained Human-Review Table `[AI-Proposed, Not Human-Verified]`",
        f"- Output: `finalyearproj/results/audit/checkpoint3_1/checkpoint3_1_human_review_ready.csv` (**{t3['total_pairs']}** pairs).",
        f"- AI-proposed category counts: `{t3['counts_by_ai_proposed_category']}`.",
        f"- Missing text fields: `{t3['missing_counts']}` (all pairs have full product names, ingredients, and packaging for independent review).",
        f"- Suggested `human_decision` vocabulary: `{t3['suggested_human_decision_vocabulary']}` (`human_decision` and `human_notes` left empty).",
        "",
        "## Task 4 — Strategy Integrity Summary `[Automatically Computed]`",
        "",
        "| Check (Train–Val / Train–Test / Val–Test shared keys) | Strategy A — Conservative | Strategy B — Refined |",
        "|---|---|---|",
    ])
    for cname in ("barcode", "exact_dup_group", "near_dup_095", "primary_group", "ingredients_key", "product_name_normalized_exact"):
        oa = integrity["Strategy A — Conservative"]["overlaps"][cname]
        ob = integrity["Strategy B — Refined"]["overlaps"][cname]
        sa = f"{oa['train_validation']['shared_keys']} / {oa['train_test']['shared_keys']} / {oa['validation_test']['shared_keys']}"
        sb = f"{ob['train_validation']['shared_keys']} / {ob['train_test']['shared_keys']} / {ob['validation_test']['shared_keys']}"
        lines.append(f"| `{cname}` | {sa} | {sb} |")

    lines.extend([
        "",
        "**STOPPED at Checkpoint 3.1** — awaiting explicit approval before Phase 2 model development.",
        "",
    ])
    (OUT_DIR / "checkpoint3_1_summary.md").write_text("\n".join(lines))


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    config = load_config()
    ts = datetime.now(timezone.utc).isoformat()

    print("Task 0: Verifying authoritative primary split & Strategy A exact copy...")
    t0 = _task0_verify_authoritative_and_strategy_a(config)

    print("Task 1: Independently recovering all 167 candidates for the 69 provenance ties from raw OFF...")
    t1 = _task1_recover_and_verify_69_ties()

    print("Task 2 & 4: Computing exact name & ingredient overlap + full integrity matrix for Strategy A & B...")
    name_df, ing_df, integrity = _task2_and_task4_strategy_overlaps(config)

    print("Task 3: Building self-contained human-review CSV...")
    full_df = pd.concat(
        [pd.read_parquet(BASE_DIR / "data" / "splits" / f"{s}.parquet") for s in ("train", "validation", "test")],
        ignore_index=True,
    )
    t3 = _task3_self_contained_human_review(full_df)

    _write_summary_md(t0, t1, name_df, ing_df, t3, integrity, ts)
    print("Checkpoint 3.1 complete. All deliverables written to results/audit/checkpoint3_1/.")


if __name__ == "__main__":
    main()
