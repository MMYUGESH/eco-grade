"""Conflicting-label detection across exact, near-duplicate, and ingredient-only groups."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd


def detect_label_conflicts(df: pd.DataFrame, audit_dir: Path) -> dict[str, Any]:
    """Identify and export conflicting Eco-Grade labels without deleting or modifying any records."""
    audit_dir.mkdir(parents=True, exist_ok=True)
    conflict_rows: list[dict[str, Any]] = []

    def _collect(group_col: str, conflict_type: str, require_distinct_pkg: bool = False) -> tuple[int, int]:
        n_groups = 0
        n_rows = 0
        for gid, grp in df.groupby(group_col):
            if len(grp) <= 1:
                continue
            if grp["environmental_score_grade"].nunique() <= 1:
                continue
            if require_distinct_pkg and grp["packaging_key"].nunique() <= 1:
                continue
            n_groups += 1
            n_rows += len(grp)
            for r in grp.to_dict(orient="records"):
                conflict_rows.append({
                    "conflict_type": conflict_type,
                    "group_id": str(gid),
                    "primary_group_id": str(r.get("primary_group_id", "")),
                    "row_id": int(r["row_id"]),
                    "code": str(r["code"]),
                    "product_name": str(r["product_name_normalized"]),
                    "ingredients": str(r["ingredients_normalized"]),
                    "packaging": str(r["packaging_normalized"]),
                    "grade": str(r["environmental_score_grade"]),
                })
        return n_groups, n_rows

    # 1. Same barcode + conflicting grade (high priority)
    same_code_groups, same_code_rows = _collect("code", "same_barcode_conflicting_grade")

    # 2. Identical normalized (name + ingredients + packaging) + conflicting grade
    work = df.copy()
    work["_nip_key"] = (
        work["product_name_key"].fillna("")
        + "|||"
        + work["ingredients_key"].fillna("")
        + "|||"
        + work["packaging_key"].fillna("")
    )
    nip_groups, nip_rows = 0, 0
    for gid, grp in work.groupby("_nip_key"):
        if len(grp) <= 1 or grp["environmental_score_grade"].nunique() <= 1:
            continue
        nip_groups += 1
        nip_rows += len(grp)
        for r in grp.to_dict(orient="records"):
            conflict_rows.append({
                "conflict_type": "identical_name_ingredients_packaging_conflicting_grade",
                "group_id": str(r["exact_dup_group_id"]),
                "primary_group_id": str(r.get("primary_group_id", "")),
                "row_id": int(r["row_id"]),
                "code": str(r["code"]),
                "product_name": str(r["product_name_normalized"]),
                "ingredients": str(r["ingredients_normalized"]),
                "packaging": str(r["packaging_normalized"]),
                "grade": str(r["environmental_score_grade"]),
            })

    # 3. Identical ingredients + different packaging + conflicting grade (potentially legitimate)
    ing_diff_pkg_groups, ing_diff_pkg_rows = _collect(
        "ingredient_group_id",
        "identical_ingredients_different_packaging_conflicting_grade",
        require_distinct_pkg=True,
    )

    # 4. Near-dup 0.95 group conflicts (count only + assertion check)
    nd95_conflict_groups = int(
        (df.groupby("near_dup_group_id_095")["environmental_score_grade"].nunique() > 1).sum()
    )
    nd95_conflict_rows = int(
        df.groupby("near_dup_group_id_095")
        .filter(lambda g: g["environmental_score_grade"].nunique() > 1)
        .shape[0]
    )

    # Assert high-confidence conflicts each reside inside a single primary_group_id
    for c_type in ("same_barcode_conflicting_grade", "identical_name_ingredients_packaging_conflicting_grade"):
        sub = [r for r in conflict_rows if r["conflict_type"] == c_type]
        if sub:
            sub_df = pd.DataFrame(sub)
            for gid, g in sub_df.groupby("group_id"):
                assert g["primary_group_id"].nunique() == 1, (
                    f"High-confidence conflict {c_type} group {gid} spans multiple primary groups!"
                )

    cols = [
        "conflict_type",
        "group_id",
        "primary_group_id",
        "row_id",
        "code",
        "product_name",
        "ingredients",
        "packaging",
        "grade",
    ]
    out_df = pd.DataFrame(conflict_rows, columns=cols)
    out_df.to_csv(audit_dir / "label_conflicts.csv", index=False)

    return {
        "same_barcode_conflicting_grade": {"groups": same_code_groups, "rows": same_code_rows},
        "identical_name_ingredients_packaging_conflicting_grade": {"groups": nip_groups, "rows": nip_rows},
        "identical_ingredients_different_packaging_conflicting_grade": {
            "groups": ing_diff_pkg_groups,
            "rows": ing_diff_pkg_rows,
        },
        "near_dup_095_conflicting_grade": {"groups": nd95_conflict_groups, "rows": nd95_conflict_rows},
        "total_exported_conflict_rows": int(len(out_df)),
        "all_records_preserved_unchanged": True,
        "output_csv": str(audit_dir / "label_conflicts.csv"),
    }
