"""Automated leakage, isolation, allow-list, and split integrity verification."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.data.feature_pipeline import FeatureAllowList, FeatureLeakageError, build_feature_frame, load_master_for_features

BASE_DIR = Path(__file__).resolve().parents[2]


def _status_entry(status: str, details: str, **extra: Any) -> dict[str, Any]:
    return {"status": status, "details": details, **extra}


def run_leakage_verification(
    master_df: pd.DataFrame,
    config: dict[str, Any],
    *,
    brand_manifest: dict[str, Any] | None = None,
    category_manifest: dict[str, Any] | None = None,
    ing_unseen_report: dict[str, Any] | None = None,
    name_unseen_report: dict[str, Any] | None = None,
    strict_exit: bool = True,
) -> dict[str, Any]:
    """Execute all Phase 1 leakage assertions and write results/audit/leakage_verification.json."""
    paths = config["paths"]
    audit_dir = BASE_DIR / paths["audit_dir"]
    splits_dir = BASE_DIR / paths["splits_dir"]
    artifacts_dir = BASE_DIR / paths["artifacts_dir"]
    master_path = BASE_DIR / paths["master_parquet"]

    if brand_manifest is None and (splits_dir / "brand_heldout_manifest.json").exists():
        brand_manifest = json.loads((splits_dir / "brand_heldout_manifest.json").read_text())
    if category_manifest is None and (splits_dir / "category_heldout_manifest.json").exists():
        category_manifest = json.loads((splits_dir / "category_heldout_manifest.json").read_text())
    if ing_unseen_report is None and (audit_dir / "ingredient_unseen_test.json").exists():
        ing_unseen_report = json.loads((audit_dir / "ingredient_unseen_test.json").read_text())
    if name_unseen_report is None and (audit_dir / "name_unseen_test.json").exists():
        name_unseen_report = json.loads((audit_dir / "name_unseen_test.json").read_text())

    checks: dict[str, dict[str, Any]] = {}
    critical_failures: list[str] = []

    def _record(name: str, entry: dict[str, Any], critical: bool = True) -> None:
        checks[name] = entry
        if critical and entry["status"] == "FAIL":
            critical_failures.append(name)

    tr = master_df[master_df["split"] == "train"]
    va = master_df[master_df["split"] == "validation"]
    te = master_df[master_df["split"] == "test"]

    # 1. Primary split overlap checks
    for check_name, col in [
        ("primary_barcode_overlap", "code"),
        ("primary_exact_group_overlap", "exact_dup_group_id"),
        ("primary_near_dup_095_overlap", "near_dup_group_id_095"),
        ("primary_group_overlap", "primary_group_id"),
        ("primary_ingredient_key_overlap", "ingredients_key"),
    ]:
        s_tr = {v for v in tr[col].astype(str).tolist() if v}
        s_va = {v for v in va[col].astype(str).tolist() if v}
        s_te = {v for v in te[col].astype(str).tolist() if v}
        ov_tv = len(s_tr & s_va)
        ov_tt = len(s_tr & s_te)
        ov_vt = len(s_va & s_te)
        total_ov = ov_tv + ov_tt + ov_vt
        _record(
            check_name,
            _status_entry(
                "PASS" if total_ov == 0 else "FAIL",
                f"train-val={ov_tv}, train-test={ov_tt}, val-test={ov_vt}",
                overlaps={"train_val": ov_tv, "train_test": ov_tt, "val_test": ov_vt},
            ),
        )

    # High-confidence conflicts confined to one primary split
    conflicts_csv = audit_dir / "label_conflicts.csv"
    if conflicts_csv.exists():
        cdf = pd.read_csv(conflicts_csv, dtype={"code": str})
        hi_cdf = cdf[cdf["conflict_type"].isin(["same_barcode_conflicting_grade", "identical_name_ingredients_packaging_conflicting_grade"])]
        if len(hi_cdf) > 0:
            row_split_map = master_df.set_index("row_id")["split"].to_dict()
            hi_cdf = hi_cdf.copy()
            hi_cdf["split"] = hi_cdf["row_id"].map(row_split_map)
            cross = int((hi_cdf.groupby(["conflict_type", "group_id"])["split"].nunique() > 1).sum())
            _record(
                "high_confidence_conflicts_single_split",
                _status_entry("PASS" if cross == 0 else "FAIL", f"Cross-split high-confidence conflict groups: {cross}"),
            )
        else:
            _record(
                "high_confidence_conflicts_single_split",
                _status_entry("PASS", "0 high-confidence conflict groups present in dataset."),
            )

    # 2. Feature & provenance isolation checks
    allow = FeatureAllowList(config)
    master_prov_overlap = sorted(set(master_df.columns) & allow.provenance_only)
    _record(
        "master_excludes_provenance_only_columns",
        _status_entry(
            "PASS" if not master_prov_overlap else "FAIL",
            f"Provenance-only columns found in master: {master_prov_overlap}",
        ),
    )

    forbidden_union = (
        allow.excluded_features
        | allow.identifiers_and_grouping
        | allow.provenance_only
        | allow.non_feature_derived
        | {allow.target_col, allow.ordinal_col}
    )
    regime_violations: dict[str, list[str]] = {}
    for regime in allow.regimes:
        cols = allow.resolve_columns(regime)
        bad = sorted(set(cols) & forbidden_union)
        if bad:
            regime_violations[regime] = bad
    _record(
        "all_regimes_allow_list_clean",
        _status_entry(
            "PASS" if not regime_violations else "FAIL",
            "All regimes contain strictly allow-listed columns." if not regime_violations else f"Violations: {regime_violations}",
        ),
    )

    # Deliberate rejection test
    deliberate_reject_ok = True
    rejected_items: dict[str, bool] = {}
    for bad_col in ["environmental_score_grade", "grade_ordinal", "labels_en", "code", "primary_group_id", "nutriscore_grade", "unknown_col"]:
        try:
            build_feature_frame(master_df.head(5), "regime_0_ingredients_only", extra_columns=[bad_col], config=config)
            rejected_items[bad_col] = False
            deliberate_reject_ok = False
        except FeatureLeakageError:
            rejected_items[bad_col] = True

    prov_load_rejected = False
    try:
        load_master_for_features(BASE_DIR / paths["provenance_parquet"], config=config)
    except FeatureLeakageError:
        prov_load_rejected = True

    _record(
        "deliberate_feature_and_provenance_rejection",
        _status_entry(
            "PASS" if (deliberate_reject_ok and prov_load_rejected) else "FAIL",
            f"Rejected bad columns={rejected_items}, rejected provenance parquet={prov_load_rejected}",
        ),
    )

    # 3. Preprocessing artifact & no-cache checks
    meta_path = artifacts_dir / "nutrition_preprocessor_meta.json"
    artifact_files = sorted(p.name for p in artifacts_dir.iterdir() if p.is_file()) if artifacts_dir.exists() else []
    cache_exists = (BASE_DIR / "data" / "cache").exists()
    expected_train_hash = hashlib.sha256(",".join(map(str, sorted(int(x) for x in tr["row_id"].tolist()))).encode("utf-8")).hexdigest()

    prep_ok = False
    prep_detail = "Missing nutrition_preprocessor_meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        prep_ok = (
            meta.get("fit_split") == "train"
            and meta.get("target_used") is False
            and meta.get("train_row_ids_sha256") == expected_train_hash
            and set(artifact_files) == {"nutrition_preprocessor.joblib", "nutrition_preprocessor_meta.json"}
            and not cache_exists
        )
        prep_detail = (
            f"fit_split={meta.get('fit_split')}, target_used={meta.get('target_used')}, "
            f"hash_match={meta.get('train_row_ids_sha256') == expected_train_hash}, "
            f"artifacts={artifact_files}, cache_exists={cache_exists}"
        )
    _record("preprocessing_train_only_and_no_embeddings_cache", _status_entry("PASS" if prep_ok else "FAIL", prep_detail))

    # 4. Seven-class label validation
    expected_counts = {str(k): int(v) for k, v in config["target"]["expected_counts"].items()}
    actual_counts = {str(k): int(v) for k, v in master_df["environmental_score_grade"].value_counts().to_dict().items()}
    ordinal_map = dict(config["target"]["ordinal"])
    ordinal_ok = bool((master_df["grade_ordinal"] == master_df["environmental_score_grade"].map(ordinal_map)).all())
    labels_ok = (actual_counts == expected_counts) and ordinal_ok and (len(master_df) == int(config["target"]["expected_total"]))
    _record(
        "seven_class_label_integrity",
        _status_entry("PASS" if labels_ok else "FAIL", f"counts_match={actual_counts == expected_counts}, ordinal_ok={ordinal_ok}"),
    )

    # 5. Unseen subsets
    for uname, rep, pq_name, kcol in [
        ("ingredient_unseen_subset", ing_unseen_report, "test_ingredient_unseen.parquet", "ingredients_key"),
        ("name_unseen_subset", name_unseen_report, "test_name_unseen.parquet", "product_name_key"),
    ]:
        pq = splits_dir / pq_name
        if pq.exists():
            sub_df = pd.read_parquet(pq)
            tr_k = {k for k in tr[kcol].tolist() if k}
            sub_k = {k for k in sub_df[kcol].tolist() if k}
            ov = len(tr_k & sub_k)
            empty_cnt = int((sub_df[kcol].fillna("") == "").sum())
            ok = (ov == 0) and (empty_cnt == 0)
            _record(uname, _status_entry("PASS" if ok else "FAIL", f"retained={len(sub_df)}, overlap_with_train={ov}, empty={empty_cnt}"))

    # 6. Secondary splits
    if brand_manifest is not None:
        b_ok = (brand_manifest["brand_overlap_count"] == 0) and (brand_manifest["near_dup_095_overlap_count"] == 0)
        _record(
            "brand_heldout_zero_overlap",
            _status_entry(
                "PASS" if b_ok else "FAIL",
                f"brand_overlap={brand_manifest['brand_overlap_count']}, near_dup_095_overlap={brand_manifest['near_dup_095_overlap_count']}",
            ),
        )

    if category_manifest is not None:
        c_ok = (category_manifest["main_category_overlap_count"] == 0) and (category_manifest["near_dup_095_overlap_count"] == 0)
        cat_held_cols = allow.resolve_columns("regime_B_metadata_assisted", evaluation="category_heldout")
        cat_excluded = ("main_category_en" not in cat_held_cols) and ("categories_en" not in cat_held_cols)
        _record(
            "category_heldout_zero_main_overlap_and_excluded_features",
            _status_entry(
                "PASS" if (c_ok and cat_excluded) else "FAIL",
                f"main_cat_overlap={category_manifest['main_category_overlap_count']}, "
                f"near_dup_095_overlap={category_manifest['near_dup_095_overlap_count']}, "
                f"category_fields_excluded={cat_excluded}",
            ),
        )
        exp_cnt = int(category_manifest["hierarchy_exposure"]["heldout_main_categories_exposed_in_train_categories_en_count"])
        _record(
            "category_hierarchy_exposure",
            _status_entry(
                "WARNING" if exp_cnt > 0 else "PASS",
                f"{exp_cnt} held-out main categories appear inside training categories_en hierarchies; "
                f"strict unseen-category claim disallowed.",
            ),
            critical=False,
        )

    # Primary split provisional vs final status notice
    if master_df.groupby("primary_group_id").size().max() > 50:
        _record(
            "primary_split_oversized_group_review",
            _status_entry(
                "PENDING HUMAN REVIEW",
                f"Max primary_group_id size is {int(master_df.groupby('primary_group_id').size().max())} (>50); primary split marked provisional.",
            ),
            critical=False,
        )

    overall_ok = len(critical_failures) == 0
    report = {
        "overall_critical_status": "PASS" if overall_ok else "FAIL",
        "critical_failures": critical_failures,
        "checks": checks,
    }
    (audit_dir / "leakage_verification.json").write_text(json.dumps(report, indent=2))

    if not overall_ok and strict_exit:
        print(json.dumps(report, indent=2))
        raise SystemExit(1)
    return report
