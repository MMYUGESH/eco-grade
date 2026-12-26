"""Leakage-aware primary 70/15/15 split, unseen test subsets, brand/category held-out splits, and train-only artifacts."""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.duplicate_detection import UnionFind
from src.data.nutrition_validation import NutritionPreprocessor


def _grade_counts_dict(series: pd.Series, classes: list[str]) -> dict[str, int]:
    vc = series.value_counts().to_dict()
    return {c: int(vc.get(c, 0)) for c in classes}


def _split_summary_dict(df: pd.DataFrame, split_col: str, classes: list[str]) -> dict[str, Any]:
    total = len(df)
    out: dict[str, Any] = {}
    for s_val, sub in df.groupby(split_col):
        gc = _grade_counts_dict(sub["environmental_score_grade"], classes)
        out[str(s_val)] = {
            "count": int(len(sub)),
            "pct_of_total": round(len(sub) / total * 100.0, 4) if total else 0.0,
            "grade_counts": gc,
            "grade_pcts": {
                c: round(gc[c] / len(sub) * 100.0, 4) if len(sub) else 0.0
                for c in classes
            },
        }
    return out


def assign_primary_split(
    df: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Deterministic greedy stratified group assignment on primary_group_id (70/15/15)."""
    seed = int(config["random_seed"])
    ratios_cfg = config["split"]["ratios"]
    split_names = ["train", "validation", "test"]
    ratios = np.array([float(ratios_cfg[s]) for s in split_names], dtype=np.float64)
    classes = list(config["target"]["classes"])
    k_cls = len(classes)

    work = df.copy().reset_index(drop=True)
    total_vec = np.array([(work["environmental_score_grade"] == c).sum() for c in classes], dtype=np.float64)
    targets = np.outer(ratios, total_vec)  # shape (3, k_cls)
    denom = np.maximum(targets, 1.0)

    # Build group items: (group_id, indices, count_vec, size)
    groups: list[dict[str, Any]] = []
    ord_arr = work["grade_ordinal"].astype(int).values
    for gid, idxs in work.groupby("primary_group_id", sort=True).groups.items():
        idx_arr = np.asarray(list(idxs), dtype=np.int64)
        vec = np.bincount(ord_arr[idx_arr], minlength=k_cls).astype(np.float64)
        groups.append({
            "gid": str(gid),
            "indices": idx_arr,
            "vec": vec,
            "size": int(len(idx_arr)),
        })

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(groups))
    shuffled = [groups[i] for i in perm]
    # Python sort is Timsort (stable), preserving seeded tie-breaking within equal sizes
    ordered = sorted(shuffled, key=lambda g: -g["size"])

    cur = np.zeros((3, k_cls), dtype=np.float64)
    split_idx_for_row = np.empty(len(work), dtype=object)

    for grp in ordered:
        vec = grp["vec"]
        # Vectorized evaluation of the 3 candidate split assignments
        best_s = 0
        best_loss = float("inf")
        for s in range(3):
            trial = cur.copy()
            trial[s] += vec
            loss = float(np.sum(((trial - targets) / denom) ** 2))
            if loss < best_loss:
                best_loss = loss
                best_s = s
        cur[best_s] += vec
        split_idx_for_row[grp["indices"]] = split_names[best_s]

    work["split"] = split_idx_for_row

    max_group_size = max(g["size"] for g in groups)
    oversized_primary = [g["gid"] for g in groups if g["size"] > 50]
    cfg_bytes = json.dumps(config, sort_keys=True).encode("utf-8")
    cfg_hash = hashlib.sha256(cfg_bytes).hexdigest()

    manifest = {
        "random_seed": seed,
        "algorithm": "deterministic_greedy_stratified_group_assignment",
        "group_column": "primary_group_id",
        "target_ratios": {s: float(r) for s, r in zip(split_names, ratios)},
        "config_sha256": cfg_hash,
        "total_rows": int(len(work)),
        "num_primary_groups": len(groups),
        "max_primary_group_size": int(max_group_size),
        "oversized_primary_groups_gt_50": oversized_primary,
        "status": "PROVISIONAL_PENDING_HUMAN_REVIEW" if oversized_primary else "FINAL",
        "status_reason": (
            f"{len(oversized_primary)} primary groups exceed 50 records (max size={max_group_size}); "
            "marked provisional pending human review of oversized groups."
            if oversized_primary
            else "All primary groups <= 50 records."
        ),
        "splits": _split_summary_dict(work, "split", classes),
        "row_id_to_split": {int(r["row_id"]): str(r["split"]) for r in work[["row_id", "split"]].to_dict(orient="records")},
        "row_id_to_primary_group_id": {
            int(r["row_id"]): str(r["primary_group_id"])
            for r in work[["row_id", "primary_group_id"]].to_dict(orient="records")
        },
    }
    return work, manifest


def build_unseen_test_subsets(
    df_with_split: pd.DataFrame,
    config: dict[str, Any],
    splits_dir: Path,
    audit_dir: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build test_ingredient_unseen.parquet and test_name_unseen.parquet from primary test split only."""
    classes = list(config["target"]["classes"])
    train_df = df_with_split[df_with_split["split"] == "train"]
    test_df = df_with_split[df_with_split["split"] == "test"]

    def _build_one(key_col: str, out_parquet: Path, label: str) -> dict[str, Any]:
        train_keys = {k for k in train_df[key_col].tolist() if k}
        test_keys = test_df[key_col].tolist()
        is_empty = np.array([not bool(k) for k in test_keys], dtype=bool)
        in_train = np.array([bool(k) and (k in train_keys) for k in test_keys], dtype=bool)
        keep_mask = (~is_empty) & (~in_train)

        subset_df = test_df.loc[keep_mask].copy().reset_index(drop=True)
        subset_df.to_parquet(out_parquet, index=False)

        overlap_after = int(sum(k in train_keys for k in subset_df[key_col].tolist() if k))
        return {
            "subset_name": label,
            "key_column": key_col,
            "output_parquet": str(out_parquet),
            "primary_test_rows": int(len(test_df)),
            "empty_or_missing_in_test_excluded": int(is_empty.sum()),
            "exact_overlap_with_train_before_filtering": int(in_train.sum()),
            "retained_rows": int(len(subset_df)),
            "excluded_total_rows": int((~keep_mask).sum()),
            "exact_overlap_with_train_after_filtering": overlap_after,
            "retained_grade_counts": _grade_counts_dict(subset_df["environmental_score_grade"], classes),
            "empty_excluded_grade_counts": _grade_counts_dict(test_df.loc[is_empty, "environmental_score_grade"], classes),
            "semantic_limitation_note": (
                "Eliminates exact normalized-string overlap with training only; "
                "does NOT claim elimination of semantic similarity or all forms of leakage."
            ),
        }

    ing_report = _build_one("ingredients_key", splits_dir / "test_ingredient_unseen.parquet", "ingredient_unseen_test")
    name_report = _build_one("product_name_key", splits_dir / "test_name_unseen.parquet", "name_unseen_test")

    (audit_dir / "ingredient_unseen_test.json").write_text(json.dumps(ing_report, indent=2))
    (audit_dir / "name_unseen_test.json").write_text(json.dumps(name_report, indent=2))
    return ing_report, name_report


def build_brand_heldout_split(
    df: pd.DataFrame,
    config: dict[str, Any],
    splits_dir: Path,
) -> tuple[pd.Series, dict[str, Any]]:
    """Hold out whole brands (~15% of eligible records) preserving brand + near_dup_095 integrity."""
    seed = int(config["random_seed"])
    target_ratio = float(config["split"]["heldout_target_ratio"])
    classes = list(config["target"]["classes"])
    k_cls = len(classes)

    work = df.copy().reset_index(drop=True)
    eligible_mask = work["brand_tokens"].fillna("").astype(str).str.len() > 0
    eligible_idx = np.where(eligible_mask.values)[0]
    excluded_idx = np.where(~eligible_mask.values)[0]
    n_elig = len(eligible_idx)

    # Union-find over eligible positions: shared brand token OR shared near_dup_group_id_095
    elig_pos_map = {orig_i: pos for pos, orig_i in enumerate(eligible_idx)}
    uf = UnionFind(n_elig)

    tok_first: dict[str, int] = {}
    nd_first: dict[str, int] = {}
    for pos, orig_i in enumerate(eligible_idx):
        btoks = str(work.iloc[orig_i]["brand_tokens"]).split("|")
        for tok in btoks:
            if not tok:
                continue
            if tok in tok_first:
                uf.union(pos, tok_first[tok])
            else:
                tok_first[tok] = pos
        nd = str(work.iloc[orig_i]["near_dup_group_id_095"])
        if nd in nd_first:
            uf.union(pos, nd_first[nd])
        else:
            nd_first[nd] = pos

    comp_map: dict[int, list[int]] = defaultdict(list)
    for pos in range(n_elig):
        comp_map[uf.find(pos)].append(int(eligible_idx[pos]))

    ord_arr = work["grade_ordinal"].astype(int).values
    elig_class_totals = np.bincount(ord_arr[eligible_idx], minlength=k_cls).astype(np.float64)
    target_heldout_n = target_ratio * n_elig
    target_vec = target_ratio * elig_class_totals
    denom = np.maximum(target_vec, 1.0)
    max_comp_allowed = int(np.floor(target_ratio * n_elig))

    comps = []
    skipped_too_large: list[dict[str, Any]] = []
    for root, orig_indices in comp_map.items():
        idx_arr = np.asarray(orig_indices, dtype=np.int64)
        vec = np.bincount(ord_arr[idx_arr], minlength=k_cls).astype(np.float64)
        if len(idx_arr) > max_comp_allowed:
            brands_in_c = sorted({
                t for i in orig_indices for t in str(work.iloc[i]["brand_tokens"]).split("|") if t
            })
            skipped_too_large.append({"size": int(len(idx_arr)), "sample_brands": brands_in_c[:10]})
            continue
        comps.append({"root": root, "indices": idx_arr, "vec": vec, "size": int(len(idx_arr))})

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(comps))
    ordered = sorted([comps[i] for i in perm], key=lambda c: -c["size"])

    heldout_vec = np.zeros(k_cls, dtype=np.float64)
    heldout_n = 0
    assignments = np.array(["train"] * len(work), dtype=object)
    assignments[excluded_idx] = "excluded"

    for c in ordered:
        if heldout_n >= target_heldout_n:
            break
        cur_loss = float(np.sum(((heldout_vec - target_vec) / denom) ** 2))
        trial_vec = heldout_vec + c["vec"]
        trial_loss = float(np.sum(((trial_vec - target_vec) / denom) ** 2))
        if trial_loss < cur_loss and (heldout_n + c["size"]) <= target_heldout_n * 1.05:
            heldout_vec = trial_vec
            heldout_n += c["size"]
            assignments[c["indices"]] = "heldout"

    work["brand_heldout_assignment"] = assignments

    tr_sub = work[work["brand_heldout_assignment"] == "train"]
    ho_sub = work[work["brand_heldout_assignment"] == "heldout"]

    tr_brands = {t for s in tr_sub["brand_tokens"].tolist() for t in str(s).split("|") if t}
    ho_brands = {t for s in ho_sub["brand_tokens"].tolist() for t in str(s).split("|") if t}
    brand_overlap = tr_brands & ho_brands
    assert not brand_overlap, f"Brand overlap detected: {list(brand_overlap)[:10]}"

    nd_overlap = set(tr_sub["near_dup_group_id_095"]) & set(ho_sub["near_dup_group_id_095"])
    assert not nd_overlap, f"Near-dup 0.95 overlap in brand held-out: {len(nd_overlap)}"

    # Check if any near_dup_095 spans excluded & train/heldout (informational)
    ex_sub = work[work["brand_heldout_assignment"] == "excluded"]
    ex_nd_overlap = (set(ex_sub["near_dup_group_id_095"]) & (set(tr_sub["near_dup_group_id_095"]) | set(ho_sub["near_dup_group_id_095"])))

    tr_ing = {k for k in tr_sub["ingredients_key"].tolist() if k}
    ho_ing = {k for k in ho_sub["ingredients_key"].tolist() if k}
    ing_overlap_rows = int(ho_sub["ingredients_key"].isin(tr_ing).sum())

    manifest = {
        "random_seed": seed,
        "target_ratio": target_ratio,
        "eligible_rows": int(n_elig),
        "excluded_missing_brand_rows": int(len(excluded_idx)),
        "multi_brand_rows_in_eligible": int(sum("|" in str(s) for s in work.loc[eligible_mask, "brand_tokens"])),
        "deterministic_multi_brand_rule": (
            "Union-find over normalized comma-split brand tokens and near_dup_group_id_095: "
            "all brands sharing any co-occurring product or near-duplicate component move together."
        ),
        "unassignable_oversized_brand_components_kept_in_train": skipped_too_large,
        "train_rows": int(len(tr_sub)),
        "heldout_rows": int(len(ho_sub)),
        "heldout_pct_of_eligible": round(len(ho_sub) / n_elig * 100.0, 4) if n_elig else 0.0,
        "train_brand_count": len(tr_brands),
        "heldout_brand_count": len(ho_brands),
        "brand_overlap_count": len(brand_overlap),
        "near_dup_095_overlap_count": len(nd_overlap),
        "excluded_vs_assigned_near_dup_095_overlap_count": len(ex_nd_overlap),
        "ingredient_key_overlap_warning": {
            "heldout_rows_with_train_ingredients_key": ing_overlap_rows,
            "unique_shared_ingredient_keys": len(tr_ing & ho_ing),
            "note": "WARNING-level informational check; brand held-out does not require zero identical recipes across different brands.",
        },
        "heldout_grade_counts": _grade_counts_dict(ho_sub["environmental_score_grade"], classes),
        "train_grade_counts": _grade_counts_dict(tr_sub["environmental_score_grade"], classes),
        "excluded_grade_counts": _grade_counts_dict(ex_sub["environmental_score_grade"], classes),
        "row_id_to_assignment": {
            int(r["row_id"]): str(r["brand_heldout_assignment"])
            for r in work[["row_id", "brand_heldout_assignment"]].to_dict(orient="records")
        },
    }
    (splits_dir / "brand_heldout_manifest.json").write_text(json.dumps(manifest, indent=2))
    return work["brand_heldout_assignment"], manifest


def _parse_category_tokens(raw_cats: Any) -> list[str]:
    if not isinstance(raw_cats, str) or not raw_cats.strip():
        return []
    return [t.strip() for t in raw_cats.split(",") if t.strip()]


def build_category_heldout_split(
    df: pd.DataFrame,
    config: dict[str, Any],
    splits_dir: Path,
    audit_dir: Path,
) -> tuple[pd.Series, dict[str, Any]]:
    """Attempt strict hierarchy-coupled category held-out; fall back to main_category_en + near_dup_095 if infeasible."""
    seed = int(config["random_seed"])
    target_ratio = float(config["split"]["heldout_target_ratio"])
    tol = float(config["split"].get("category_heldout_tolerance", 0.05))
    classes = list(config["target"]["classes"])
    k_cls = len(classes)

    work = df.copy().reset_index(drop=True)
    n = len(work)
    main_cats = work["main_category_en"].fillna("").astype(str).tolist()
    cat_token_lists = [_parse_category_tokens(s) for s in work["categories_en"].tolist()]

    # Strict attempt: union-find over main_category_en + near_dup_095 + hierarchy leaf coupling
    uf_strict = UnionFind(n)
    mc_first: dict[str, int] = {}
    nd_first: dict[str, int] = {}
    for pos in range(n):
        mc = main_cats[pos]
        if mc in mc_first:
            uf_strict.union(pos, mc_first[mc])
        else:
            mc_first[mc] = pos
        nd = str(work.iloc[pos]["near_dup_group_id_095"])
        if nd in nd_first:
            uf_strict.union(pos, nd_first[nd])
        else:
            nd_first[nd] = pos

    # Join any row whose categories_en contains another existing main_category_en
    all_main_set = set(mc_first.keys()) - {""}
    for pos, toks in enumerate(cat_token_lists):
        for t in toks:
            if t in all_main_set:
                uf_strict.union(pos, mc_first[t])

    strict_comp_sizes = Counter(uf_strict.find(i) for i in range(n))
    largest_strict_size = max(strict_comp_sizes.values())
    largest_strict_frac = largest_strict_size / n

    strict_feasible = largest_strict_frac <= 0.50
    strict_reason = (
        f"Largest hierarchy-coupled component contains {largest_strict_size:,} / {n:,} records "
        f"({largest_strict_frac * 100:.2f}% > 50% threshold) because broad parent labels such as "
        f"'Groceries', 'Biscuits', 'Cheeses', and 'Beverages' appear as both main_category_en and parent tokens in categories_en."
        if not strict_feasible
        else "Strict hierarchy-coupled components satisfy <= 50% max component size."
    )

    # Fallback: union main_category_en + near_dup_group_id_095 ONLY (zero main_category_en overlap)
    uf_fb = UnionFind(n)
    mc_first_fb: dict[str, int] = {}
    nd_first_fb: dict[str, int] = {}
    for pos in range(n):
        mc = main_cats[pos]
        if mc in mc_first_fb:
            uf_fb.union(pos, mc_first_fb[mc])
        else:
            mc_first_fb[mc] = pos
        nd = str(work.iloc[pos]["near_dup_group_id_095"])
        if nd in nd_first_fb:
            uf_fb.union(pos, nd_first_fb[nd])
        else:
            nd_first_fb[nd] = pos

    fb_comps: dict[int, list[int]] = defaultdict(list)
    for pos in range(n):
        fb_comps[uf_fb.find(pos)].append(pos)

    ord_arr = work["grade_ordinal"].astype(int).values
    total_vec = np.bincount(ord_arr, minlength=k_cls).astype(np.float64)
    target_heldout_n = target_ratio * n
    target_vec = target_ratio * total_vec
    denom = np.maximum(target_vec, 1.0)
    max_comp_allowed = int(np.floor((target_ratio + tol) * n))

    comp_items = []
    for root, idxs in fb_comps.items():
        idx_arr = np.asarray(idxs, dtype=np.int64)
        if len(idx_arr) > max_comp_allowed:
            continue
        vec = np.bincount(ord_arr[idx_arr], minlength=k_cls).astype(np.float64)
        comp_items.append({"root": root, "indices": idx_arr, "vec": vec, "size": int(len(idx_arr))})

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(comp_items))
    ordered = sorted([comp_items[i] for i in perm], key=lambda c: -c["size"])

    heldout_vec = np.zeros(k_cls, dtype=np.float64)
    heldout_n = 0
    assignments = np.array(["train"] * n, dtype=object)

    for c in ordered:
        if heldout_n >= target_heldout_n:
            break
        cur_loss = float(np.sum(((heldout_vec - target_vec) / denom) ** 2))
        trial_vec = heldout_vec + c["vec"]
        trial_loss = float(np.sum(((trial_vec - target_vec) / denom) ** 2))
        if trial_loss < cur_loss and (heldout_n + c["size"]) <= (target_ratio + tol) * n:
            heldout_vec = trial_vec
            heldout_n += c["size"]
            assignments[c["indices"]] = "heldout"

    work["category_heldout_assignment"] = assignments
    tr_mask = assignments == "train"
    ho_mask = assignments == "heldout"
    tr_sub = work.loc[tr_mask]
    ho_sub = work.loc[ho_mask]

    tr_mc = set(tr_sub["main_category_en"].tolist())
    ho_mc = set(ho_sub["main_category_en"].tolist())
    mc_overlap = tr_mc & ho_mc
    assert not mc_overlap, f"main_category_en overlap in category held-out: {mc_overlap}"

    nd_overlap = set(tr_sub["near_dup_group_id_095"]) & set(ho_sub["near_dup_group_id_095"])
    assert not nd_overlap, f"near_dup_095 overlap in category held-out: {len(nd_overlap)}"

    # Category hierarchy exposure check
    tr_all_tokens: set[str] = set()
    tr_parent_tokens: set[str] = set()
    for pos in np.where(tr_mask)[0]:
        toks = cat_token_lists[pos]
        tr_all_tokens.update(toks)
        if len(toks) > 1:
            tr_parent_tokens.update(toks[:-1])

    ho_all_tokens: set[str] = set()
    for pos in np.where(ho_mask)[0]:
        ho_all_tokens.update(cat_token_lists[pos])

    exposed_ho_cats = sorted(ho_mc & tr_all_tokens)
    exposed_ho_cat_set = set(exposed_ho_cats)
    parent_token_overlap = sorted(tr_parent_tokens & ho_all_tokens)

    # Export flagged records (both heldout rows whose main_category_en appears in train categories_en,
    # and train rows whose categories_en contains a heldout main_category_en)
    exposure_rows: list[dict[str, Any]] = []
    for pos in range(n):
        row = work.iloc[pos]
        asgn = str(row["category_heldout_assignment"])
        mc = str(row["main_category_en"])
        toks = cat_token_lists[pos]
        if asgn == "heldout" and mc in exposed_ho_cat_set:
            exposure_rows.append({
                "exposure_role": "heldout_record_whose_main_category_appears_in_train_categories_en",
                "assignment": asgn,
                "row_id": int(row["row_id"]),
                "code": str(row["code"]),
                "main_category_en": mc,
                "categories_en": str(row["categories_en"]),
                "exposed_categories": mc,
            })
        elif asgn == "train":
            hits = [t for t in toks if t in exposed_ho_cat_set]
            if hits:
                exposure_rows.append({
                    "exposure_role": "train_record_whose_categories_en_exposes_heldout_main_category",
                    "assignment": asgn,
                    "row_id": int(row["row_id"]),
                    "code": str(row["code"]),
                    "main_category_en": mc,
                    "categories_en": str(row["categories_en"]),
                    "exposed_categories": "|".join(sorted(set(hits))),
                })
    pd.DataFrame(exposure_rows).to_csv(audit_dir / "category_hierarchy_exposure.csv", index=False)

    ho_gc = _grade_counts_dict(ho_sub["environmental_score_grade"], classes)
    missing_grades = [c for c, cnt in ho_gc.items() if cnt == 0]

    manifest = {
        "random_seed": seed,
        "target_ratio": target_ratio,
        "strict_hierarchy_coupled_attempt": {
            "status": "FINAL" if strict_feasible else "INFEASIBLE_PENDING_HUMAN_REVIEW",
            "largest_component_rows": int(largest_strict_size),
            "largest_component_pct": round(largest_strict_frac * 100.0, 4),
            "reason": strict_reason,
        },
        "fallback_split_status": "PROVISIONAL_FALLBACK_WITH_HIERARCHY_EXPOSURE" if exposed_ho_cats else "FINAL",
        "fallback_rule": (
            "Union main_category_en + near_dup_group_id_095 only (zero main_category_en overlap), "
            "greedy ~15% stratified selection."
        ),
        "feature_restrictions": {
            "force_excluded_columns": ["main_category_en", "categories_en"],
            "note": "Both category fields are dynamically excluded from all feature matrices in category_heldout evaluation.",
        },
        "train_rows": int(len(tr_sub)),
        "heldout_rows": int(len(ho_sub)),
        "heldout_pct_of_total": round(len(ho_sub) / n * 100.0, 4),
        "train_category_count": len(tr_mc),
        "heldout_category_count": len(ho_mc),
        "heldout_categories": sorted(ho_mc),
        "main_category_overlap_count": len(mc_overlap),
        "near_dup_095_overlap_count": len(nd_overlap),
        "heldout_grade_counts": ho_gc,
        "train_grade_counts": _grade_counts_dict(tr_sub["environmental_score_grade"], classes),
        "missing_grades_in_heldout": missing_grades,
        "hierarchy_exposure": {
            "heldout_main_categories_exposed_in_train_categories_en_count": len(exposed_ho_cats),
            "heldout_main_categories_exposed_sample": exposed_ho_cats[:25],
            "heldout_rows_affected_count": int(sum(1 for r in exposure_rows if r["assignment"] == "heldout")),
            "train_rows_exposing_heldout_cats_count": int(sum(1 for r in exposure_rows if r["assignment"] == "train")),
            "parent_token_overlap_count": len(parent_token_overlap),
            "parent_token_overlap_sample": parent_token_overlap[:25],
            "strict_unseen_category_claim_allowed": len(exposed_ho_cats) == 0,
            "export_csv": str(audit_dir / "category_hierarchy_exposure.csv"),
        },
        "proposed_revision": (
            "To eliminate hierarchy exposure without collapsing the dataset into a single >50% component, "
            "hold out entire level-2 Open Food Facts taxonomy subtrees (after excluding root catch-all tags such as 'Groceries' / 'Plant-based foods and beverages') "
            "with human approval, or evaluate strictly under Regime A (category-free features)."
        ),
        "row_id_to_assignment": {
            int(r["row_id"]): str(r["category_heldout_assignment"])
            for r in work[["row_id", "category_heldout_assignment"]].to_dict(orient="records")
        },
    }
    (splits_dir / "category_heldout_manifest.json").write_text(json.dumps(manifest, indent=2))
    return work["category_heldout_assignment"], manifest


def fit_and_save_train_artifacts(
    train_df: pd.DataFrame,
    artifacts_dir: Path,
) -> dict[str, Any]:
    """Fit ONLY NutritionPreprocessor on the primary train split and persist to data/artifacts/."""
    prep = NutritionPreprocessor()
    nutri_input = train_df[prep.validated_cols + prep.missing_cols].copy()
    prep.fit(nutri_input, split_label="train", row_ids=train_df["row_id"])
    model_path, meta_path = prep.save(artifacts_dir)
    return {
        "model_path": str(model_path),
        "meta_path": str(meta_path),
        "fit_meta": prep.fit_meta,
    }
