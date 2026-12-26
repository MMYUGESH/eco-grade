"""Nutrition validation, audit logging, and train-only preprocessor artifacts."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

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

FORBIDDEN_IN_PREPROCESSOR = {
    "environmental_score_grade",
    "grade_ordinal",
    "environmental_score_score",
    "nutriscore_grade",
    "labels_en",
    "origins_en",
    "manufacturing_places",
    "nova_group",
    "code",
    "brands",
    "primary_group_id",
    "exact_dup_group_id",
    "near_dup_group_id_085",
    "near_dup_group_id_090",
    "near_dup_group_id_095",
    "ingredient_group_id",
}


def validate_nutrition_dataframe(
    df: pd.DataFrame,
    bounds_cfg: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Validate 9 nutrition columns without filling missing values with zero.

    Returns:
        out_df: Copy of df with `<col>_raw`, `<col>_validated`, `<col>_invalid_flag`,
            `<col>_suspicious_flag`, `<col>_missing`, `nutrition_any_invalid`, `nutrition_any_suspicious`.
        corrections_df: Log of invalidations (row_id, code, column, raw_value, action, reason).
        quality_report: Per-column quality counts + cross-column suspicious summary.
    """
    out = df.copy()
    col_bounds = bounds_cfg["columns"]
    cross_cfg = bounds_cfg["cross_column_rules"]

    corrections: list[dict[str, Any]] = []
    per_column_report: dict[str, dict[str, Any]] = {}

    any_invalid = np.zeros(len(out), dtype=bool)
    any_suspicious = np.zeros(len(out), dtype=bool)

    for col in NUTRITION_COLS:
        raw_str_col = out[col] if col in out.columns else pd.Series([np.nan] * len(out), index=out.index)
        raw_str_stripped = raw_str_col.fillna("").astype(str).str.strip()
        non_empty_mask = (raw_str_stripped != "") & (raw_str_stripped.str.lower() != "nan")

        numeric_raw = pd.to_numeric(raw_str_col, errors="coerce").astype(np.float64)
        non_numeric_mask = non_empty_mask & numeric_raw.isna()
        orig_missing_mask = numeric_raw.isna()

        b = col_bounds[col]
        lo = float(b["min"])
        hi = float(b["max"])

        finite_mask = np.isfinite(numeric_raw.values)
        below_min = finite_mask & (numeric_raw.values < lo)
        above_max = finite_mask & (numeric_raw.values > hi)
        invalid_mask = below_min | above_max

        validated = numeric_raw.copy()
        validated[invalid_mask] = np.nan

        suspicious_mask = np.zeros(len(out), dtype=bool)
        if "suspicious_max" in b:
            s_max = float(b["suspicious_max"])
            suspicious_mask |= finite_mask & (~invalid_mask) & (numeric_raw.values > s_max)

        missing_final = validated.isna()

        out[f"{col}_raw"] = numeric_raw
        out[f"{col}_validated"] = validated
        out[f"{col}_invalid_flag"] = invalid_mask
        out[f"{col}_suspicious_flag"] = suspicious_mask
        out[f"{col}_missing"] = missing_final

        any_invalid |= invalid_mask
        any_suspicious |= suspicious_mask

        # Log invalidations
        inv_indices = np.where(invalid_mask)[0]
        for pos in inv_indices:
            val = float(numeric_raw.iloc[pos])
            reason = f"value {val} < min {lo}" if val < lo else f"value {val} > max {hi} ({b['unit']})"
            corrections.append({
                "row_id": int(out["row_id"].iloc[pos]) if "row_id" in out.columns else int(pos),
                "code": str(out["code"].iloc[pos]) if "code" in out.columns else "",
                "column": col,
                "raw_value": val,
                "action": "nullified_to_nan",
                "reason": reason,
            })

        per_column_report[col] = {
            "bounds": {"min": lo, "max": hi, "unit": b["unit"], "justification": b["justification"]},
            "original_missing_count": int(orig_missing_mask.sum()),
            "non_numeric_non_empty_count": int(non_numeric_mask.sum()),
            "invalid_count": int(invalid_mask.sum()),
            "corrected_or_nullified_count": int(invalid_mask.sum()),
            "suspicious_single_col_count": int(suspicious_mask.sum()),
            "retained_count": int((~missing_final).sum()),
            "final_missing_count": int(missing_final.sum()),
        }

    # Cross-column suspicious consistency flags (flag ONLY, never nullify)
    sugars = out["sugars_100g_validated"].values
    carbs = out["carbohydrates_100g_validated"].values
    sat_fat = out["saturated-fat_100g_validated"].values
    fat = out["fat_100g_validated"].values
    proteins = out["proteins_100g_validated"].values
    fiber = out["fiber_100g_validated"].values
    salt = out["salt_100g_validated"].values
    kcal = out["energy-kcal_100g_validated"].values

    sugars_gt_carbs = (~np.isnan(sugars)) & (~np.isnan(carbs)) & (sugars > carbs + float(cross_cfg["sugars_vs_carbs_tol"]))
    sat_gt_fat = (~np.isnan(sat_fat)) & (~np.isnan(fat)) & (sat_fat > fat + float(cross_cfg["sat_fat_vs_fat_tol"]))

    macro_present = (~np.isnan(fat)) & (~np.isnan(proteins)) & (~np.isnan(carbs))
    macro_sum = (
        np.nan_to_num(fat, nan=0.0)
        + np.nan_to_num(proteins, nan=0.0)
        + np.nan_to_num(carbs, nan=0.0)
        + np.nan_to_num(fiber, nan=0.0)
        + np.nan_to_num(salt, nan=0.0)
    )
    macro_sum_gt = macro_present & (macro_sum > float(cross_cfg["macro_sum_max"]))

    all_energy_inputs = (~np.isnan(kcal)) & (~np.isnan(fat)) & (~np.isnan(carbs)) & (~np.isnan(proteins)) & (~np.isnan(fiber))
    computed_kcal = (
        9.0 * np.nan_to_num(fat, nan=0.0)
        + 4.0 * np.nan_to_num(carbs, nan=0.0)
        + 4.0 * np.nan_to_num(proteins, nan=0.0)
        + 2.0 * np.nan_to_num(fiber, nan=0.0)
    )
    energy_tol = np.maximum(float(cross_cfg["energy_abs_tol"]), float(cross_cfg["energy_rel_tol"]) * computed_kcal)
    energy_inconsistent = all_energy_inputs & (np.abs(np.nan_to_num(kcal, nan=0.0) - computed_kcal) > energy_tol)

    out["sugars_100g_suspicious_flag"] = out["sugars_100g_suspicious_flag"].values | sugars_gt_carbs
    out["carbohydrates_100g_suspicious_flag"] = out["carbohydrates_100g_suspicious_flag"].values | sugars_gt_carbs | macro_sum_gt
    out["saturated-fat_100g_suspicious_flag"] = out["saturated-fat_100g_suspicious_flag"].values | sat_gt_fat
    out["fat_100g_suspicious_flag"] = out["fat_100g_suspicious_flag"].values | sat_gt_fat | macro_sum_gt
    out["proteins_100g_suspicious_flag"] = out["proteins_100g_suspicious_flag"].values | macro_sum_gt
    out["fiber_100g_suspicious_flag"] = out["fiber_100g_suspicious_flag"].values | macro_sum_gt
    out["energy-kcal_100g_suspicious_flag"] = out["energy-kcal_100g_suspicious_flag"].values | energy_inconsistent

    for col in NUTRITION_COLS:
        per_column_report[col]["suspicious_total_count"] = int(out[f"{col}_suspicious_flag"].sum())

    any_suspicious |= sugars_gt_carbs | sat_gt_fat | macro_sum_gt | energy_inconsistent
    out["nutrition_any_invalid"] = any_invalid
    out["nutrition_any_suspicious"] = any_suspicious

    quality_report = {
        "total_rows": int(len(out)),
        "rows_with_any_invalid": int(any_invalid.sum()),
        "rows_with_any_suspicious": int(any_suspicious.sum()),
        "cross_column_suspicious_counts": {
            "sugars_gt_carbs_plus_tol": int(sugars_gt_carbs.sum()),
            "sat_fat_gt_fat_plus_tol": int(sat_gt_fat.sum()),
            "macro_sum_gt_105": int(macro_sum_gt.sum()),
            "energy_inconsistency": int(energy_inconsistent.sum()),
        },
        "per_column": per_column_report,
    }

    corrections_df = pd.DataFrame(
        corrections,
        columns=["row_id", "code", "column", "raw_value", "action", "reason"],
    )
    return out, corrections_df, quality_report


class NutritionPreprocessor:
    """Train-only median imputer + StandardScaler for validated nutrition features."""

    def __init__(self, validated_cols: list[str] | None = None, missing_cols: list[str] | None = None) -> None:
        self.validated_cols = validated_cols or [f"{c}_validated" for c in NUTRITION_COLS]
        self.missing_cols = missing_cols or [f"{c}_missing" for c in NUTRITION_COLS]
        self.imputer = SimpleImputer(strategy="median")
        self.scaler = StandardScaler()
        self.fit_meta: dict[str, Any] = {}

    def _validate_input_columns(self, df: pd.DataFrame) -> None:
        forbidden = set(df.columns) & FORBIDDEN_IN_PREPROCESSOR
        if forbidden:
            raise ValueError(
                f"NutritionPreprocessor received forbidden target/identifier/provenance columns: {sorted(forbidden)}"
            )
        missing_req = [c for c in self.validated_cols + self.missing_cols if c not in df.columns]
        if missing_req:
            raise ValueError(f"NutritionPreprocessor missing required columns: {missing_req}")

    def fit(self, df: pd.DataFrame, *, split_label: str, row_ids: pd.Series | np.ndarray | list[int] | None = None) -> "NutritionPreprocessor":
        if split_label != "train":
            raise ValueError(f"NutritionPreprocessor.fit allowed ONLY on split_label='train', got {split_label!r}")
        self._validate_input_columns(df)

        X_num = df[self.validated_cols].astype(np.float64).values
        X_imp = self.imputer.fit_transform(X_num)
        self.scaler.fit(X_imp)

        if row_ids is not None:
            sorted_ids = sorted(int(x) for x in row_ids)
            id_hash = hashlib.sha256(",".join(map(str, sorted_ids)).encode("utf-8")).hexdigest()
        else:
            id_hash = ""

        self.fit_meta = {
            "fit_split": split_label,
            "n_fit_rows": int(len(df)),
            "train_row_ids_sha256": id_hash,
            "validated_columns": list(self.validated_cols),
            "missing_indicator_columns": list(self.missing_cols),
            "medians": {c: float(m) for c, m in zip(self.validated_cols, self.imputer.statistics_)},
            "means": {c: float(m) for c, m in zip(self.validated_cols, self.scaler.mean_)},
            "scales": {c: float(s) for c, s in zip(self.validated_cols, self.scaler.scale_)},
            "target_used": False,
            "fitted_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        if not self.fit_meta:
            raise RuntimeError("NutritionPreprocessor must be fitted before transform().")
        self._validate_input_columns(df)
        X_num = df[self.validated_cols].astype(np.float64).values
        X_imp = self.imputer.transform(X_num)
        X_scaled = self.scaler.transform(X_imp)
        X_miss = df[self.missing_cols].astype(np.float64).values
        return np.hstack([X_scaled, X_miss])

    def save(self, artifacts_dir: Path) -> tuple[Path, Path]:
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        model_path = artifacts_dir / "nutrition_preprocessor.joblib"
        meta_path = artifacts_dir / "nutrition_preprocessor_meta.json"
        joblib.dump(self, model_path)
        meta_path.write_text(json.dumps(self.fit_meta, indent=2))
        return model_path, meta_path

    @classmethod
    def load(cls, artifacts_dir: Path) -> "NutritionPreprocessor":
        return joblib.load(artifacts_dir / "nutrition_preprocessor.joblib")
