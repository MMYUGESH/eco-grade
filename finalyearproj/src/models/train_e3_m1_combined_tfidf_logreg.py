"""Phase 2A — E3 / Model 1: Combined Product Name + Ingredients TF-IDF Logistic Regression.

Runs controlled experiments A (Ingredients-only), B (Product-name-only),
C1 (Primary E3: 4 separate modality-specific TF-IDF blocks), and
C2 (Ablation: single combined string) on the approved Strategy A split,
with strict runtime guard, 4,650 vs 4,652 audit resolution, Holm-adjusted
McNemar comparisons, organic-cue / coefficient shortcut analysis, and
saving all artifacts under `finalyearproj/results/phase2a/e3_m1_combined_tfidf_logreg/`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
import unicodedata
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import joblib
import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd
import scipy
import sklearn
import yaml
from scipy.sparse import csr_matrix, hstack
from scipy.stats import binomtest
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

BASE_DIR = Path(__file__).resolve().parents[2]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.evaluation.metrics import (  # noqa: E402
    CLASSES,
    DISPLAY_CLASSES,
    ORDINAL_TO_LABEL,
    TIER_DISPLAY,
    compute_all_metrics,
    compute_bootstrap_cis,
    labels_to_ordinal,
    ordinal_to_tier,
)
from src.models.train_e2_m1_product_tfidf_logreg import (  # noqa: E402
    APPROVAL_PATH,
    NAME_UNSEEN_AUDIT_PATH,
    NAME_UNSEEN_PARQUET_PATH,
    ORGANIC_CUE_TERMS,
    SPLITS_DIR,
    TARGET_COLUMN,
    has_organic_cue,
    normalize_product_name,
    peak_rss_mb,
    save_calibration_png,
    save_cm_png,
    sha256_file,
    sha256_row_ids,
    sparse_nbytes,
)

OUT_DIR = BASE_DIR / "results" / "phase2a" / "e3_m1_combined_tfidf_logreg"
ALLOWED_INPUT_COLUMNS = ["product_name_normalized", "ingredients_normalized"]
READ_COLUMNS_SAFE = ["row_id", "product_name_normalized", "ingredients_normalized", TARGET_COLUMN]

C_VALUES: list[float] = [0.01, 0.1, 1.0, 10.0]
CLASS_WEIGHTS: list[str | None] = [None]
SOLVER = "saga"
RANDOM_STATE = 42
INITIAL_MAX_ITER = 1000
RERUN_MAX_ITER = 3000
RUNTIME_GUARD_LIMIT_SEC = 6.0 * 3600.0
LBFGS_TIMEOUT_SEC = 15 * 60
BOOTSTRAP_SEED = 42
BOOTSTRAP_RESAMPLES = 1000
SMALL_SUBGROUP_THRESHOLD = 50
MODEL_ID = "E3_M1_Combined_TFIDF_LogReg_C1"

# Exact status of all 16 class_weight="balanced" SAGA configurations observed in task-1114 before the 70-min deadline
BALANCED_CONFIGURATIONS_AUDIT: list[dict[str, Any]] = [
    {"experiment": "A", "C": 0.01, "class_weight": "balanced", "status": "converged", "n_iter": 24, "val_exact_accuracy": 0.3986, "val_macro_f1": 0.3837, "excluded_from_selection_reason": "Balanced grid incomplete across C2 (excluded under approved Option 1)."},
    {"experiment": "A", "C": 0.1, "class_weight": "balanced", "status": "converged", "n_iter": 47, "val_exact_accuracy": 0.4616, "val_macro_f1": 0.4602, "excluded_from_selection_reason": "Balanced grid incomplete across C2 (excluded under approved Option 1)."},
    {"experiment": "A", "C": 1.0, "class_weight": "balanced", "status": "failed to converge after max_iter=3000", "n_iter": 3000, "val_exact_accuracy": 0.4952, "val_macro_f1": 0.4891, "excluded_from_selection_reason": "Failed convergence + balanced grid incomplete."},
    {"experiment": "A", "C": 10.0, "class_weight": "balanced", "status": "failed to converge after max_iter=3000", "n_iter": 3000, "val_exact_accuracy": 0.5035, "val_macro_f1": 0.5108, "excluded_from_selection_reason": "Failed convergence + balanced grid incomplete."},
    {"experiment": "B", "C": 0.01, "class_weight": "balanced", "status": "converged", "n_iter": 22, "val_exact_accuracy": 0.4174, "val_macro_f1": 0.4106, "excluded_from_selection_reason": "Balanced grid incomplete across C2 (excluded under approved Option 1)."},
    {"experiment": "B", "C": 0.1, "class_weight": "balanced", "status": "converged", "n_iter": 50, "val_exact_accuracy": 0.4673, "val_macro_f1": 0.4700, "excluded_from_selection_reason": "Balanced grid incomplete across C2 (excluded under approved Option 1)."},
    {"experiment": "B", "C": 1.0, "class_weight": "balanced", "status": "failed to converge after max_iter=3000", "n_iter": 3000, "val_exact_accuracy": 0.4944, "val_macro_f1": 0.4992, "excluded_from_selection_reason": "Failed convergence + balanced grid incomplete."},
    {"experiment": "B", "C": 10.0, "class_weight": "balanced", "status": "failed to converge after max_iter=3000", "n_iter": 3000, "val_exact_accuracy": 0.4795, "val_macro_f1": 0.4829, "excluded_from_selection_reason": "Failed convergence + balanced grid incomplete."},
    {"experiment": "C1", "C": 0.01, "class_weight": "balanced", "status": "converged", "n_iter": 25, "val_exact_accuracy": 0.4474, "val_macro_f1": 0.4377, "excluded_from_selection_reason": "Balanced grid incomplete across C2 (excluded under approved Option 1)."},
    {"experiment": "C1", "C": 0.1, "class_weight": "balanced", "status": "failed to converge after max_iter=3000", "n_iter": 3000, "val_exact_accuracy": 0.5193, "val_macro_f1": 0.5230, "excluded_from_selection_reason": "Failed convergence + balanced grid incomplete."},
    {"experiment": "C1", "C": 1.0, "class_weight": "balanced", "status": "failed to converge after max_iter=3000", "n_iter": 3000, "val_exact_accuracy": 0.5453, "val_macro_f1": 0.5565, "excluded_from_selection_reason": "Failed convergence + balanced grid incomplete."},
    {"experiment": "C1", "C": 10.0, "class_weight": "balanced", "status": "not run (stopped by the runtime guard)", "n_iter": None, "val_exact_accuracy": None, "val_macro_f1": None, "excluded_from_selection_reason": "Stopped mid-run at 70-minute hard deadline."},
    {"experiment": "C2", "C": 0.01, "class_weight": "balanced", "status": "not run (stopped by the runtime guard)", "n_iter": None, "val_exact_accuracy": None, "val_macro_f1": None, "excluded_from_selection_reason": "Not reached before 70-minute hard deadline."},
    {"experiment": "C2", "C": 0.1, "class_weight": "balanced", "status": "not run (stopped by the runtime guard)", "n_iter": None, "val_exact_accuracy": None, "val_macro_f1": None, "excluded_from_selection_reason": "Not reached before 70-minute hard deadline."},
    {"experiment": "C2", "C": 1.0, "class_weight": "balanced", "status": "not run (stopped by the runtime guard)", "n_iter": None, "val_exact_accuracy": None, "val_macro_f1": None, "excluded_from_selection_reason": "Not reached before 70-minute hard deadline."},
    {"experiment": "C2", "C": 10.0, "class_weight": "balanced", "status": "not run (stopped by the runtime guard)", "n_iter": None, "val_exact_accuracy": None, "val_macro_f1": None, "excluded_from_selection_reason": "Not reached before 70-minute hard deadline."},
]

PRIOR_TASK1114_NONE_LOG: dict[tuple[str, float], dict[str, Any]] = {
    ("A", 0.01): {"n_iter": 23, "val_exact_accuracy": 0.4030, "val_macro_f1": 0.3327},
    ("A", 0.1): {"n_iter": 24, "val_exact_accuracy": 0.4735, "val_macro_f1": 0.4538},
    ("A", 1.0): {"n_iter": 79, "val_exact_accuracy": 0.5117, "val_macro_f1": 0.5234},
    ("A", 10.0): {"n_iter": 219, "val_exact_accuracy": 0.5067, "val_macro_f1": 0.5181},
    ("B", 0.01): {"n_iter": 22, "val_exact_accuracy": 0.3784, "val_macro_f1": 0.2933},
    ("B", 0.1): {"n_iter": 23, "val_exact_accuracy": 0.4637, "val_macro_f1": 0.4420},
    ("B", 1.0): {"n_iter": 27, "val_exact_accuracy": 0.4972, "val_macro_f1": 0.5013},
    ("B", 10.0): {"n_iter": 84, "val_exact_accuracy": 0.4874, "val_macro_f1": 0.4966},
    ("C1", 0.01): {"n_iter": 22, "val_exact_accuracy": 0.4410, "val_macro_f1": 0.3686},
    ("C1", 0.1): {"n_iter": 25, "val_exact_accuracy": 0.5236, "val_macro_f1": 0.5213},
    ("C1", 1.0): {"n_iter": 147, "val_exact_accuracy": 0.5473, "val_macro_f1": 0.5591},
    ("C1", 10.0): {"n_iter": 324, "val_exact_accuracy": 0.5378, "val_macro_f1": 0.5535},
    ("C2", 0.01): {"n_iter": 22, "val_exact_accuracy": None, "val_macro_f1": None},
}

# Comparator artifact paths (for Section 10 verified comparisons)
E1_M1_PRED_PATH = BASE_DIR / "results" / "phase2a" / "e1_m1_ingredients" / "predictions" / "m1_test_predictions.parquet"
E1_M6B_TEST_DIR = BASE_DIR / "results" / "phase2a" / "e1_m6b_ingredient_enhancements" / "predictions" / "test"
E2_M1_PRED_PATH = BASE_DIR / "results" / "phase2a" / "e2_m1_product_tfidf_logreg" / "predictions" / "e2_m1_test_predictions.parquet"
E2_M2_PRED_PATH = BASE_DIR / "results" / "phase2a" / "e2_m2_product_tfidf_xgboost" / "predictions" / "e2_m2_ensemble_test_predictions.parquet"
E2_M3_PRED_PATH = BASE_DIR / "results" / "phase2a" / "e2_m3_product_labse_coral_softmax" / "predictions" / "e2_m3_ensemble_test_predictions.parquet"
E2_M4_PRED_PATH = BASE_DIR / "results" / "phase2a" / "e2_m4_product_labse_tfidf_svd" / "predictions" / "e2_m4_ensemble_test_predictions.parquet"
E2_M5_PRED_PATH = BASE_DIR / "results" / "phase2a" / "e2_m5_product_multilingual_mpnet" / "predictions" / "e2_m5_ensemble_test_predictions.parquet"


def normalize_text_nfc(val: Any) -> str:
    """Normalize whitespace and enforce Unicode NFC while preserving accents and case."""
    return normalize_product_name(val)


def build_c2_combined_string(product_name: str, ingredients: str) -> str:
    """Deterministic single-string combined representation for controlled ablation C2."""
    return f"product_name: {product_name} [SEP] ingredients: {ingredients}"


def prepare_e3_texts(df: pd.DataFrame) -> tuple[list[str], list[str], list[str], dict[str, Any]]:
    """Extract strictly permitted inputs (`product_name_normalized`, `ingredients_normalized`)."""
    expected_cols = set(READ_COLUMNS_SAFE)
    actual_cols = set(df.columns)
    if not actual_cols.issubset(expected_cols) or not set(ALLOWED_INPUT_COLUMNS).issubset(actual_cols):
        raise AssertionError(f"Disallowed or missing columns: actual={list(df.columns)}, allowed={READ_COLUMNS_SAFE}")

    names: list[str] = []
    ings: list[str] = []
    c2_texts: list[str] = []
    name_empty_na = int(df["product_name_normalized"].isna().sum())
    ing_empty_na = int(df["ingredients_normalized"].isna().sum())

    for n_val, i_val in zip(df["product_name_normalized"].tolist(), df["ingredients_normalized"].tolist()):
        n_str = normalize_text_nfc(n_val)
        i_str = normalize_text_nfc(i_val)
        names.append(n_str)
        ings.append(i_str)
        c2_texts.append(build_c2_combined_string(n_str, i_str))

    n_rows = len(df)
    n_empty_name = sum(1 for x in names if x == "")
    n_empty_ing = sum(1 for x in ings if x == "")
    n_empty_both = sum(1 for n_s, i_s in zip(names, ings) if n_s == "" and i_s == "")
    n_non_nfc = sum(
        1 for n_s, i_s in zip(names, ings)
        if n_s != unicodedata.normalize("NFC", n_s) or i_s != unicodedata.normalize("NFC", i_s)
    )
    stats = {
        "n_rows": n_rows,
        "product_name_missing_na": name_empty_na,
        "product_name_empty_total": n_empty_name,
        "product_name_empty_pct": round(100.0 * n_empty_name / n_rows, 4),
        "ingredients_missing_na": ing_empty_na,
        "ingredients_empty_total": n_empty_ing,
        "ingredients_empty_pct": round(100.0 * n_empty_ing / n_rows, 4),
        "both_empty_total": n_empty_both,
        "non_nfc_after_count": n_non_nfc,
    }
    return names, ings, c2_texts, stats


def verify_e3_splits_and_load() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Verify Strategy A hashes, uniqueness, disjointness, and grade distribution before loading allowed cols."""
    approval = json.loads(APPROVAL_PATH.read_text())
    if approval.get("primary_strategy") != "A_conservative":
        raise RuntimeError(f"Unexpected primary strategy: {approval.get('primary_strategy')}")

    expected = approval["split_verification"]
    dfs: dict[str, pd.DataFrame] = {}
    report_splits: dict[str, Any] = {}
    row_id_sets: dict[str, set[int]] = {}

    for sp, exp_rows in [("train", 31850), ("validation", 6826), ("test", 6826)]:
        path = SPLITS_DIR / f"{sp}.parquet"
        actual_hash = sha256_file(path)
        exp_hash = expected[sp]["sha256"]
        if actual_hash != exp_hash:
            raise RuntimeError(f"SHA-256 mismatch on {sp}: {actual_hash} != {exp_hash}")

        df = pd.read_parquet(path, columns=READ_COLUMNS_SAFE)
        if len(df) != exp_rows:
            raise RuntimeError(f"Row count mismatch on {sp}: {len(df)} != {exp_rows}")
        if df["row_id"].nunique() != len(df):
            raise RuntimeError(f"Duplicate row_ids in {sp}")
        vc = df[TARGET_COLUMN].value_counts().to_dict()
        if vc != expected[sp]["grade_counts"]:
            raise RuntimeError(f"Grade distribution mismatch on {sp}: {vc}")

        dfs[sp] = df
        rids = df["row_id"].astype(int).tolist()
        row_id_sets[sp] = set(rids)
        report_splits[sp] = {
            "path": str(path),
            "sha256": actual_hash,
            "expected_sha256": exp_hash,
            "hash_match": True,
            "rows": int(len(df)),
            "unique_row_ids": int(len(row_id_sets[sp])),
            "row_ids_sha256": sha256_row_ids(np.asarray(rids, dtype=np.int64)),
            "grade_counts": {k: int(v) for k, v in vc.items()},
        }

    disjoint = {
        "train_val_overlap": len(row_id_sets["train"] & row_id_sets["validation"]),
        "train_test_overlap": len(row_id_sets["train"] & row_id_sets["test"]),
        "val_test_overlap": len(row_id_sets["validation"] & row_id_sets["test"]),
    }
    if any(v != 0 for v in disjoint.values()):
        raise RuntimeError(f"Split row-ID overlap detected: {disjoint}")

    integrity_report = {
        "primary_strategy": "A_conservative",
        "approval_record": str(APPROVAL_PATH),
        "total_rows": sum(len(dfs[s]) for s in ("train", "validation", "test")),
        "disjointness_checks": disjoint,
        "splits": report_splits,
        "verified_utc": datetime.now(timezone.utc).isoformat(),
    }
    return dfs["train"], dfs["validation"], dfs["test"], integrity_report


def resolve_name_seen_unseen_discrepancy(
    tr_df: pd.DataFrame,
    va_df: pd.DataFrame,
    te_df: pd.DataFrame,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray]:
    """Recompute seen/unseen masks directly from approved train/test and resolve 4,650 vs 4,652."""
    # Recompute exact normalized string overlap AND lowercase normalized AND product_name_key
    tr_norm_full = [normalize_text_nfc(v) for v in tr_df["product_name_normalized"].tolist()]
    te_norm_full = [normalize_text_nfc(v) for v in te_df["product_name_normalized"].tolist()]
    te_ids = te_df["row_id"].to_numpy(dtype=np.int64)

    tr_exact_nonempty = {s for s in tr_norm_full if s != ""}
    tr_lower_nonempty = {s.lower() for s in tr_norm_full if s != ""}

    # Canonical product_name_key audit column (used by audit/name_unseen_test.json)
    tr_keys_df = pd.read_parquet(SPLITS_DIR / "train.parquet", columns=["row_id", "product_name_key"])
    te_keys_df = pd.read_parquet(SPLITS_DIR / "test.parquet", columns=["row_id", "product_name_key"])
    tr_key_nonempty = set(tr_keys_df["product_name_key"].fillna("").astype(str)) - {""}
    te_keys = te_keys_df["product_name_key"].fillna("").astype(str).tolist()

    te_empty_mask = np.array([s == "" for s in te_norm_full], dtype=bool)
    exact_seen_mask = np.array([(s != "" and s in tr_exact_nonempty) for s in te_norm_full], dtype=bool)
    exact_unseen_mask = ~exact_seen_mask  # strict complement including 22 empty rows -> 1638 seen / 5188 unseen

    lower_seen_mask = np.array([(s != "" and s.lower() in tr_lower_nonempty) for s in te_norm_full], dtype=bool)
    key_seen_mask = np.array([(k != "" and k in tr_key_nonempty) for k in te_keys], dtype=bool)
    key_unseen_nonempty_mask = (~key_seen_mask) & (~te_empty_mask)

    existing_unseen_df = pd.read_parquet(NAME_UNSEEN_PARQUET_PATH, columns=["row_id"])
    existing_unseen_ids = set(existing_unseen_df["row_id"].astype(int).tolist())
    recomputed_key_unseen_ids = set(te_ids[key_unseen_nonempty_mask].tolist())

    diff_key_vs_lower_rows = []
    for idx in range(len(te_ids)):
        if key_seen_mask[idx] and not lower_seen_mask[idx]:
            diff_key_vs_lower_rows.append({
                "row_id": int(te_ids[idx]),
                "product_name_normalized": te_norm_full[idx],
                "product_name_key": te_keys[idx],
            })

    approval = json.loads(APPROVAL_PATH.read_text())
    audit_json = json.loads(NAME_UNSEEN_AUDIT_PATH.read_text()) if NAME_UNSEEN_AUDIT_PATH.exists() else {}

    audit = {
        "purpose": "Resolve 4,650 vs 4,652 test_name_unseen discrepancy and establish exact Section 8 complements.",
        "published_counts": {
            "primary_split_approval_json": {
                "overlap_reported": approval["documented_split_limitations"]["strategy_a_exact_product_name_overlap_in_test"],
                "implied_nonempty_unseen_count": 6826 - 2152 - 22,
                "explanation": "primary_split_approval.json matched lowercased `product_name_normalized` (2,152 overlaps), leaving 4,652 non-empty unseen rows (+22 empty).",
            },
            "name_unseen_test_json_and_parquet": {
                "retained_rows": int(audit_json.get("retained_rows", len(existing_unseen_ids))),
                "overlap_before_filtering": int(audit_json.get("exact_overlap_with_train_before_filtering", 0)),
                "empty_excluded": int(audit_json.get("empty_or_missing_in_test_excluded", 0)),
                "key_column": audit_json.get("key_column", "product_name_key"),
                "explanation": "test_name_unseen.parquet matched `product_name_key` (lowercase + punctuation stripped), yielding 2,154 overlaps (+22 empty) -> 4,650 retained rows.",
            },
        },
        "authoritative_recomputation": {
            "total_test_rows": int(len(te_ids)),
            "empty_product_name_rows": int(te_empty_mask.sum()),
            "exact_case_sensitive_nonempty": {
                "definition": "Exact string match on `product_name_normalized` (non-empty) between train and test; empty treated as unseen/unmatched.",
                "name_seen_count": int(exact_seen_mask.sum()),
                "name_unseen_count": int(exact_unseen_mask.sum()),
                "name_unseen_nonempty_count": int((exact_unseen_mask & ~te_empty_mask).sum()),
                "sum_check": int(exact_seen_mask.sum() + exact_unseen_mask.sum()),
            },
            "lowercase_normalized_nonempty": {
                "definition": "Lowercased `product_name_normalized` (non-empty); explains the 4,652 count.",
                "name_seen_count": int(lower_seen_mask.sum()),
                "name_unseen_nonempty_count": int((~lower_seen_mask & ~te_empty_mask).sum()),
                "name_unseen_including_empty_count": int((~lower_seen_mask).sum()),
            },
            "product_name_key_canonical_unseen_parquet": {
                "definition": "Approved `product_name_key` matching in `test_name_unseen.parquet`; explains the 4,650 count.",
                "name_seen_count": int(key_seen_mask.sum()),
                "name_unseen_count": int(key_unseen_nonempty_mask.sum()),
                "matches_saved_test_name_unseen_parquet_exact": bool(recomputed_key_unseen_ids == existing_unseen_ids),
            },
        },
        "exact_two_row_discrepancy_cause": {
            "count_diff": len(diff_key_vs_lower_rows),
            "rows": diff_key_vs_lower_rows,
            "explanation": (
                "The exact difference between 4,650 (`product_name_key`) and 4,652 (`product_name_normalized.str.lower()`) is caused by 2 test rows (`row_id` 34263 and 43221) whose normalized product name has a trailing period (`'Double concentré de tomates.'`), whereas training has `'Double concentré de tomates'` without a period. Stripping punctuation in `product_name_key` matches them (2,154 seen -> 4,650 unseen), whereas exact lowercased string comparison does not (2,152 seen -> 4,652 non-empty unseen)."
            ),
        },
        "primary_e3_complement_choice": (
            "Section 8 defines exact `product_name_normalized` matching (`exact_seen=1,638` vs `exact_unseen=5,188`, summing to `6,826`), while TF-IDF uses `lowercase=True`. We report BOTH the exact `product_name_normalized` complement (`1,638 / 5,188`) AND the `product_name_key` / `test_name_unseen.parquet` complement (`2,154 non-empty seen / 4,650 unseen / 22 empty`; `2,176` vs `4,650`) so every comparison aligns seamlessly."
        ),
    }
    return audit, exact_seen_mask, exact_unseen_mask, key_unseen_nonempty_mask


def _make_tfidf_vec(*, analyzer: str, ngram_range: tuple[int, int]) -> TfidfVectorizer:
    return TfidfVectorizer(
        analyzer=analyzer,
        ngram_range=ngram_range,
        min_df=2,
        max_df=1.0,
        sublinear_tf=True,
        strip_accents=None,
        lowercase=True,
        dtype=np.float64,
    )


def build_all_experiment_features(
    tr_names: list[str],
    tr_ings: list[str],
    tr_c2: list[str],
    va_names: list[str],
    va_ings: list[str],
    va_c2: list[str],
    te_names: list[str],
    te_ings: list[str],
    te_c2: list[str],
) -> tuple[dict[str, dict[str, csr_matrix]], dict[str, Any], dict[str, Any]]:
    """Fit train-only TF-IDF vectorizers for A, B, C1 (4 separate blocks), and C2."""
    t0 = time.perf_counter()

    # Ingredient blocks (shared cleanly in math by A & C1, or fit independently per specification)
    vec_nw = _make_tfidf_vec(analyzer="word", ngram_range=(1, 2))
    vec_nc = _make_tfidf_vec(analyzer="char_wb", ngram_range=(3, 5))
    vec_iw = _make_tfidf_vec(analyzer="word", ngram_range=(1, 2))
    vec_ic = _make_tfidf_vec(analyzer="char_wb", ngram_range=(3, 5))
    vec_c2w = _make_tfidf_vec(analyzer="word", ngram_range=(1, 2))
    vec_c2c = _make_tfidf_vec(analyzer="char_wb", ngram_range=(3, 5))

    X_nw_tr, X_nw_va, X_nw_te = vec_nw.fit_transform(tr_names), vec_nw.transform(va_names), vec_nw.transform(te_names)
    X_nc_tr, X_nc_va, X_nc_te = vec_nc.fit_transform(tr_names), vec_nc.transform(va_names), vec_nc.transform(te_names)
    X_iw_tr, X_iw_va, X_iw_te = vec_iw.fit_transform(tr_ings), vec_iw.transform(va_ings), vec_iw.transform(te_ings)
    X_ic_tr, X_ic_va, X_ic_te = vec_ic.fit_transform(tr_ings), vec_ic.transform(va_ings), vec_ic.transform(te_ings)
    X_c2w_tr, X_c2w_va, X_c2w_te = vec_c2w.fit_transform(tr_c2), vec_c2w.transform(va_c2), vec_c2w.transform(te_c2)
    X_c2c_tr, X_c2c_va, X_c2c_te = vec_c2c.fit_transform(tr_c2), vec_c2c.transform(va_c2), vec_c2c.transform(te_c2)

    mats: dict[str, dict[str, csr_matrix]] = {
        "A": {
            "train": hstack([X_iw_tr, X_ic_tr], format="csr"),
            "validation": hstack([X_iw_va, X_ic_va], format="csr"),
            "test": hstack([X_iw_te, X_ic_te], format="csr"),
        },
        "B": {
            "train": hstack([X_nw_tr, X_nc_tr], format="csr"),
            "validation": hstack([X_nw_va, X_nc_va], format="csr"),
            "test": hstack([X_nw_te, X_nc_te], format="csr"),
        },
        # Exact required block order: [name_word | name_char | ingredient_word | ingredient_char]
        "C1": {
            "train": hstack([X_nw_tr, X_nc_tr, X_iw_tr, X_ic_tr], format="csr"),
            "validation": hstack([X_nw_va, X_nc_va, X_iw_va, X_ic_va], format="csr"),
            "test": hstack([X_nw_te, X_nc_te, X_iw_te, X_ic_te], format="csr"),
        },
        "C2": {
            "train": hstack([X_c2w_tr, X_c2c_tr], format="csr"),
            "validation": hstack([X_c2w_va, X_c2c_va], format="csr"),
            "test": hstack([X_c2w_te, X_c2c_te], format="csr"),
        },
    }
    vec_dur = time.perf_counter() - t0

    def _mat_info(m: csr_matrix) -> dict[str, Any]:
        tot_cells = float(m.shape[0]) * float(m.shape[1])
        return {
            "shape": list(m.shape),
            "nnz": int(m.nnz),
            "density_pct": round(100.0 * float(m.nnz) / tot_cells, 6) if tot_cells else 0.0,
            "memory_mb": round(sparse_nbytes(m) / (1024.0 * 1024.0), 3),
        }

    nw_dim, nc_dim = int(X_nw_tr.shape[1]), int(X_nc_tr.shape[1])
    iw_dim, ic_dim = int(X_iw_tr.shape[1]), int(X_ic_tr.shape[1])
    assert int(mats["C1"]["train"].shape[1]) == nw_dim + nc_dim + iw_dim + ic_dim
    assert int(mats["C1"]["train"].shape[1]) == int(mats["A"]["train"].shape[1]) + int(mats["B"]["train"].shape[1])

    feature_dims = {
        "fit_transform_sec": round(vec_dur, 4),
        "common_tfidf_config": {
            "min_df": 2,
            "max_df": 1.0,
            "sublinear_tf": True,
            "strip_accents": None,
            "lowercase": True,
            "dtype": "float64",
            "max_features": None,
        },
        "experiments": {
            "A": {
                "description": "Ingredients-only (word 1-2 + char_wb 3-5)",
                "word_vocab_size": iw_dim,
                "char_vocab_size": ic_dim,
                "total_features": int(mats["A"]["train"].shape[1]),
                "matrices": {sp: _mat_info(mats["A"][sp]) for sp in ("train", "validation", "test")},
            },
            "B": {
                "description": "Product-name-only (word 1-2 + char_wb 3-5)",
                "word_vocab_size": nw_dim,
                "char_vocab_size": nc_dim,
                "total_features": int(mats["B"]["train"].shape[1]),
                "matrices": {sp: _mat_info(mats["B"][sp]) for sp in ("train", "validation", "test")},
            },
            "C1": {
                "description": "Primary E3 separate blocks [name_word | name_char | ingredient_word | ingredient_char]",
                "block_dimensions": {
                    "name_word": nw_dim,
                    "name_char": nc_dim,
                    "ingredient_word": iw_dim,
                    "ingredient_char": ic_dim,
                },
                "block_offsets": {
                    "name_word": [0, nw_dim],
                    "name_char": [nw_dim, nw_dim + nc_dim],
                    "ingredient_word": [nw_dim + nc_dim, nw_dim + nc_dim + iw_dim],
                    "ingredient_char": [nw_dim + nc_dim + iw_dim, nw_dim + nc_dim + iw_dim + ic_dim],
                },
                "word_vocab_size": nw_dim + iw_dim,
                "char_vocab_size": nc_dim + ic_dim,
                "total_features": int(mats["C1"]["train"].shape[1]),
                "matrices": {sp: _mat_info(mats["C1"][sp]) for sp in ("train", "validation", "test")},
            },
            "C2": {
                "description": "Combined single-string ablation: product_name: ... [SEP] ingredients: ...",
                "word_vocab_size": int(X_c2w_tr.shape[1]),
                "char_vocab_size": int(X_c2c_tr.shape[1]),
                "total_features": int(mats["C2"]["train"].shape[1]),
                "matrices": {sp: _mat_info(mats["C2"][sp]) for sp in ("train", "validation", "test")},
                "boundary_note": "C2 character n-grams include patterns crossing '[SEP]' and 'product_name:'/'ingredients:' prefixes.",
            },
        },
    }
    vectorizers = {
        "name_word": vec_nw,
        "name_char": vec_nc,
        "ing_word": vec_iw,
        "ing_char": vec_ic,
        "c2_word": vec_c2w,
        "c2_char": vec_c2c,
    }
    return mats, feature_dims, vectorizers


def _fit_logreg_once(
    X_tr: csr_matrix,
    y_tr: np.ndarray,
    *,
    c_val: float,
    class_weight: str | None,
    max_iter: int,
) -> tuple[LogisticRegression, dict[str, Any]]:
    clf = LogisticRegression(
        C=c_val,
        solver=SOLVER,
        class_weight=class_weight,
        max_iter=max_iter,
        random_state=RANDOM_STATE,
    )
    t0 = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        clf.fit(X_tr, y_tr)
    dur = time.perf_counter() - t0
    conv_msgs = [str(w.message) for w in caught if issubclass(w.category, ConvergenceWarning)]
    n_iter_list = [int(x) for x in np.atleast_1d(clf.n_iter_).tolist()]
    max_n_iter = int(max(n_iter_list)) if n_iter_list else 0
    converged = (len(conv_msgs) == 0) and (max_n_iter < max_iter)
    return clf, {
        "max_iter": max_iter,
        "n_iter_": n_iter_list,
        "max_n_iter": max_n_iter,
        "converged": bool(converged),
        "convergence_warnings": conv_msgs,
        "training_time_sec": round(dur, 4),
        "peak_rss_mb": round(peak_rss_mb(), 2),
    }


def fit_with_retry(
    X_tr: csr_matrix,
    y_tr: np.ndarray,
    *,
    c_val: float,
    class_weight: str | None,
) -> tuple[LogisticRegression, dict[str, Any]]:
    """Train with max_iter=1000; retry once with max_iter=3000 if unconverged."""
    clf1, info1 = _fit_logreg_once(X_tr, y_tr, c_val=c_val, class_weight=class_weight, max_iter=INITIAL_MAX_ITER)
    diag: dict[str, Any] = {
        "C": c_val,
        "class_weight": class_weight if class_weight is not None else "None",
        "initial_run": info1,
        "rerun_performed": False,
        "rerun": None,
        "final_max_iter": INITIAL_MAX_ITER,
        "final_n_iter": info1["max_n_iter"],
        "final_converged": info1["converged"],
        "total_training_time_sec": info1["training_time_sec"],
        "peak_rss_mb": info1["peak_rss_mb"],
    }
    if info1["converged"]:
        return clf1, diag

    clf2, info2 = _fit_logreg_once(X_tr, y_tr, c_val=c_val, class_weight=class_weight, max_iter=RERUN_MAX_ITER)
    diag.update({
        "rerun_performed": True,
        "rerun": info2,
        "final_max_iter": RERUN_MAX_ITER,
        "final_n_iter": info2["max_n_iter"],
        "final_converged": info2["converged"],
        "total_training_time_sec": round(info1["training_time_sec"] + info2["training_time_sec"], 4),
        "peak_rss_mb": max(info1["peak_rss_mb"], info2["peak_rss_mb"]),
    })
    return clf2, diag


def select_best_config(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Deterministic validation tie-breaking on converged configurations (Section 5)."""
    converged_rows = [r for r in rows if r["final_converged"]]
    if not converged_rows:
        raise RuntimeError("All configurations failed to converge; refusing to select an unconverged model.")
    return sorted(
        converged_rows,
        key=lambda r: (
            -round(float(r["val_macro_f1"]), 8),
            round(float(r["val_ordinal_mae"]), 8),
            float(r["C"]),
            0 if r["class_weight"] == "None" else 1,
        ),
    )[0]


def holm_adjust(p_values: list[float]) -> list[float]:
    """Step-down Holm-Bonferroni p-value adjustment preserving original order."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        factor = m - rank
        val = min(1.0, float(p) * factor)
        running_max = max(running_max, val)
        adjusted[orig_idx] = running_max
    return adjusted


def _paired_compare_raw(
    y_true: np.ndarray,
    pred_new: np.ndarray,
    prob_new: np.ndarray,
    pred_ref: np.ndarray,
    prob_ref: np.ndarray,
) -> dict[str, Any]:
    m_new = compute_all_metrics(y_true, pred_new, prob_new)
    m_ref = compute_all_metrics(y_true, pred_ref, prob_ref)
    c_new = pred_new == y_true
    c_ref = pred_ref == y_true
    both_correct = int(np.sum(c_new & c_ref))
    both_incorrect = int(np.sum((~c_new) & (~c_ref)))
    only_new = int(np.sum(c_new & (~c_ref)))
    only_ref = int(np.sum((~c_new) & c_ref))
    n_disc = only_new + only_ref
    chi2 = float(((abs(only_new - only_ref) - 1) ** 2) / n_disc) if n_disc > 0 else 0.0
    p_raw = float(binomtest(min(only_new, only_ref), n=n_disc, p=0.5).pvalue) if n_disc > 0 else 1.0

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    n = len(y_true)
    acc_diff = c_new.astype(np.float64) - c_ref.astype(np.float64)
    adj_diff = (np.abs(y_true - pred_new) <= 1).astype(np.float64) - (np.abs(y_true - pred_ref) <= 1).astype(np.float64)
    tier_diff = (ordinal_to_tier(y_true) == ordinal_to_tier(pred_new)).astype(np.float64) - (
        ordinal_to_tier(y_true) == ordinal_to_tier(pred_ref)
    ).astype(np.float64)
    mae_diff = np.abs(y_true - pred_new).astype(np.float64) - np.abs(y_true - pred_ref).astype(np.float64)

    b_acc, b_adj, b_tier, b_mae = [], [], [], []
    for _ in range(BOOTSTRAP_RESAMPLES):
        idx = rng.integers(0, n, size=n)
        b_acc.append(float(acc_diff[idx].mean()))
        b_adj.append(float(adj_diff[idx].mean()))
        b_tier.append(float(tier_diff[idx].mean()))
        b_mae.append(float(mae_diff[idx].mean()))

    def _ci(vals: list[float]) -> dict[str, float]:
        a = np.asarray(vals, dtype=np.float64)
        return {
            "mean_diff": round(float(a.mean()), 6),
            "ci_95_low": round(float(np.percentile(a, 2.5)), 6),
            "ci_95_high": round(float(np.percentile(a, 97.5)), 6),
        }

    return {
        "n_rows": int(n),
        "c1_point": {
            "exact_accuracy": m_new["exact_accuracy"],
            "adjacent_accuracy_pm1": m_new["adjacent_accuracy_pm1"],
            "three_tier_accuracy": m_new["three_tier_accuracy"],
            "macro_f1": m_new["macro_f1"],
            "ordinal_mae": m_new["ordinal_mae"],
            "qwk": m_new["qwk"],
        },
        "comparator_point": {
            "exact_accuracy": m_ref["exact_accuracy"],
            "adjacent_accuracy_pm1": m_ref["adjacent_accuracy_pm1"],
            "three_tier_accuracy": m_ref["three_tier_accuracy"],
            "macro_f1": m_ref["macro_f1"],
            "ordinal_mae": m_ref["ordinal_mae"],
            "qwk": m_ref["qwk"],
        },
        "delta_c1_minus_comp": {
            "exact_accuracy_pp": round((m_new["exact_accuracy"] - m_ref["exact_accuracy"]) * 100.0, 4),
            "adjacent_accuracy_pp": round((m_new["adjacent_accuracy_pm1"] - m_ref["adjacent_accuracy_pm1"]) * 100.0, 4),
            "three_tier_accuracy_pp": round((m_new["three_tier_accuracy"] - m_ref["three_tier_accuracy"]) * 100.0, 4),
            "macro_f1": round(m_new["macro_f1"] - m_ref["macro_f1"], 6),
            "ordinal_mae": round(m_new["ordinal_mae"] - m_ref["ordinal_mae"], 6),
            "qwk": round(m_new["qwk"] - m_ref["qwk"], 6),
            "multiclass_log_loss": round(m_new["multiclass_log_loss"] - m_ref["multiclass_log_loss"], 6),
            "multiclass_brier_score": round(m_new["multiclass_brier_score"] - m_ref["multiclass_brier_score"], 6),
        },
        "mcnemar": {
            "both_correct": both_correct,
            "both_incorrect": both_incorrect,
            "c1_correct_comp_wrong": only_new,
            "comp_correct_c1_wrong": only_ref,
            "discordant_total": n_disc,
            "chi2_cc": round(chi2, 4),
            "raw_p_value": p_raw,
        },
        "paired_bootstrap_diff_c1_minus_comp": {
            "exact_accuracy": _ci(b_acc),
            "adjacent_accuracy_pm1": _ci(b_adj),
            "three_tier_accuracy": _ci(b_tier),
            "ordinal_mae": _ci(b_mae),
        },
    }


def _compact_metrics(m: dict[str, Any], *, boot: dict[str, Any] | None = None) -> dict[str, Any]:
    out = {
        "n_samples": m["n_samples"],
        "descriptive_underpowered_lt50": bool(m["n_samples"] < SMALL_SUBGROUP_THRESHOLD),
        "exact_accuracy": m["exact_accuracy"],
        "adjacent_accuracy_pm1": m["adjacent_accuracy_pm1"],
        "three_tier_accuracy": m["three_tier_accuracy"],
        "macro_precision": m["macro_precision"],
        "macro_recall": m["macro_recall"],
        "macro_f1": m["macro_f1"],
        "weighted_precision": m["weighted_precision"],
        "weighted_recall": m["weighted_recall"],
        "weighted_f1": m["weighted_f1"],
        "three_tier_macro_f1": m["three_tier_macro_f1"],
        "ordinal_mae": m["ordinal_mae"],
        "off_by_2_or_more_pct": m["off_by_2_or_more_pct"],
        "qwk": m["qwk"],
        "multiclass_log_loss": m["multiclass_log_loss"],
        "multiclass_brier_score": m["multiclass_brier_score"],
        "ece": m["ece"],
        "per_class": m["per_class"],
        "confusion_matrix_7class_counts": m["confusion_matrix_7class_counts"],
        "confusion_matrix_3tier_counts": m["confusion_matrix_3tier_counts"],
        "true_distribution": {c: int(m["per_class"][c]["support"]) for c in CLASSES},
        "predicted_distribution": {c: int(m["per_class"][c]["predicted_count"]) for c in CLASSES},
    }
    if boot is not None:
        out["bootstrap_95_ci"] = boot
    return out


def _extract_c1_block_coefficients(
    clf_c1: LogisticRegression,
    vectorizers: dict[str, Any],
    feature_dims: dict[str, Any],
    *,
    top_k: int = 10,
) -> dict[str, Any]:
    """Extract top positive & negative coefficients from C1's product-name word/char & ingredient word blocks."""
    coefs = clf_c1.coef_  # shape (7, total_features)
    offsets = feature_dims["experiments"]["C1"]["block_offsets"]
    block_l2 = {}
    for blk, (s_idx, e_idx) in offsets.items():
        sub = coefs[:, s_idx:e_idx]
        block_l2[blk] = {
            "dim": int(e_idx - s_idx),
            "frobenius_norm": round(float(np.linalg.norm(sub)), 4),
            "mean_abs_coef": round(float(np.mean(np.abs(sub))), 6),
        }

    def _top_terms_for_block(vec_key: str, s_idx: int, e_idx: int) -> dict[str, Any]:
        names = np.asarray(vectorizers[vec_key].get_feature_names_out())
        sub = coefs[:, s_idx:e_idx]
        per_grade: dict[str, Any] = {}
        for g_idx, g_disp in enumerate(DISPLAY_CLASSES):
            row = sub[g_idx]
            top_pos_idx = np.argsort(row)[-top_k:][::-1]
            top_neg_idx = np.argsort(row)[:top_k]
            per_grade[g_disp] = {
                "top_positive": [{"term": str(names[i]), "coef": round(float(row[i]), 4)} for i in top_pos_idx],
                "top_negative": [{"term": str(names[i]), "coef": round(float(row[i]), 4)} for i in top_neg_idx],
            }
        return per_grade

    nw_s, nw_e = offsets["name_word"]
    nc_s, nc_e = offsets["name_char"]
    iw_s, iw_e = offsets["ingredient_word"]
    return {
        "block_weight_norms": block_l2,
        "name_word_top_by_grade": _top_terms_for_block("name_word", nw_s, nw_e),
        "name_char_top_by_grade": _top_terms_for_block("name_char", nc_s, nc_e),
        "ingredient_word_top_by_grade": _top_terms_for_block("ing_word", iw_s, iw_e),
    }


def _load_prob_cols(df: pd.DataFrame) -> np.ndarray:
    cols = [f"prob_{c.replace('-', '_')}" for c in CLASSES]
    return df[cols].to_numpy(dtype=np.float64)


def _load_m6b_strongest_e1(test_row_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    probs = []
    for s in range(5):
        df = pd.read_parquet(E1_M6B_TEST_DIR / f"m6b_seed{s}.parquet").set_index("row_id").loc[test_row_ids].reset_index()
        probs.append(_load_prob_cols(df))
    mean_p = np.mean(probs, axis=0)
    return mean_p.argmax(axis=1), mean_p


def _build_report_md(summary: dict[str, Any]) -> str:
    integrity = summary["dataset_integrity"]
    audit = summary["name_seen_unseen_audit"]
    runtime = summary["runtime_report"]
    fdims = summary["feature_dimensions"]
    sel = summary["selected_configurations"]
    t_met = summary["test_metrics"]
    subg = summary["subgroup_metrics"]
    org = summary["organic_cue_audit"]
    pcomp = summary["paired_comparisons"]

    lines = [
        "# Phase 2A — E3 / Model 1: Combined Product Name + Ingredients TF-IDF Logistic Regression Report",
        "",
        "> **Scope & Interpretation Notice:** E3 M1 evaluates four controlled TF-IDF Logistic Regression baselines/combinations (`A`: ingredients-only, `B`: product-name-only, `C1`: primary 4-block combined, `C2`: single combined string) strictly using `product_name_normalized` and `ingredients_normalized` on Strategy A (`31,850` / `6,826` / `6,826`). Models predict existing Open Food Facts Eco-Grade labels rather than measuring lifecycle impacts.",
        "",
        "## 1. Dataset & Split Integrity Verification",
        f"- **Strategy:** `{integrity['primary_strategy']}` | Total verified rows: `{integrity['total_rows']}` | Train/Val/Test overlap: `{integrity['disjointness_checks']}`.",
        f"- **SHA-256 Hashes Verified:** Train `{integrity['splits']['train']['sha256']}`, Val `{integrity['splits']['validation']['sha256']}`, Test `{integrity['splits']['test']['sha256']}`.",
        "",
        "## 2. Resolution of the 4,650 vs. 4,652 Discrepancy",
        f"- **Root Cause:** {audit['exact_two_row_discrepancy_cause']['explanation']}",
        f"- **Canonical Counts (`n=6,826` test):** Exact case-sensitive `product_name_normalized` (empty treated as unseen): `name_seen={audit['authoritative_recomputation']['exact_case_sensitive_nonempty']['name_seen_count']}`, `name_unseen={audit['authoritative_recomputation']['exact_case_sensitive_nonempty']['name_unseen_count']}` (exact complement). Using `product_name_key` (`test_name_unseen.parquet`): `2,154` non-empty seen + `22` empty vs **`4,650`** unseen (`diff vs lowercased 4,652 = 2 rows: row_id 34263 & 43221`).",
        "",
        "## 3. Runtime Guard & Feature Dimensions",
        f"- **Runtime Guard (6h = 21,600s limit):** First-config probe total = `{runtime['first_config_probe_total_sec']}s`; projected worst-case grid+retry runtime = `{runtime['projected_worst_case_sec']}s` ({runtime['projected_worst_case_hours']}h) -> `{runtime['guard_decision']}`.",
        f"- **Feature Counts:** A=`{fdims['experiments']['A']['total_features']:,}` | B=`{fdims['experiments']['B']['total_features']:,}` | C1=`{fdims['experiments']['C1']['total_features']:,}` (`nw={fdims['experiments']['C1']['block_dimensions']['name_word']:,}, nc={fdims['experiments']['C1']['block_dimensions']['name_char']:,}, iw={fdims['experiments']['C1']['block_dimensions']['ingredient_word']:,}, ic={fdims['experiments']['C1']['block_dimensions']['ingredient_char']:,}`) | C2=`{fdims['experiments']['C2']['total_features']:,}`.",
        "",
        "## 4. Validation-Selected Configurations (Macro-F1 Primary Criterion)",
        "| Exp | Best C | class_weight | Final Max Iter | n_iter | Val Exact Acc | Val Macro-F1 | Val MAE | Val QWK |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for exp in ("A", "B", "C1", "C2"):
        s = sel[exp]
        lines.append(
            f"| {exp} | {s['C']} | {s['class_weight']} | {s['final_max_iter']} | {s['final_n_iter']} | "
            f"{s['val_exact_accuracy']*100:.2f}% | {s['val_macro_f1']:.4f} | {s['val_ordinal_mae']:.4f} | {s['val_qwk']:.4f} |"
        )

    lines.extend([
        "",
        "## 5. Full-Test Comparison of A, B, C1, and C2 (`n=6,826`)",
        "| Exp | Exact Acc (95% CI) | Adj ±1 | 3-Tier | Macro-F1 | Weighted-F1 | MAE | QWK | Log Loss | Brier | ECE |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for exp in ("A", "B", "C1", "C2"):
        m = t_met[exp]
        ci = m["bootstrap_95_ci"]["exact_accuracy"]
        lines.append(
            f"| {exp} | {m['exact_accuracy']*100:.2f}% [{ci['ci_95_low']*100:.2f}%, {ci['ci_95_high']*100:.2f}%] | "
            f"{m['adjacent_accuracy_pm1']*100:.2f}% | {m['three_tier_accuracy']*100:.2f}% | {m['macro_f1']:.4f} | "
            f"{m['weighted_f1']:.4f} | {m['ordinal_mae']:.4f} | {m['qwk']:.4f} | {m['multiclass_log_loss']:.4f} | "
            f"{m['multiclass_brier_score']:.4f} | {m['ece']:.4f} |"
        )

    lines.extend([
        "",
        "## 6. Name-Seen vs. Name-Unseen Generalization Gap (Section 8)",
        "### 6a. Exact `product_name_normalized` Complement (`name_seen=1,638` vs `name_unseen=5,188`)",
        "| Exp | Subgroup | n | Exact Acc | Adj ±1 | 3-Tier | Macro-F1 | MAE | QWK | Seen−Unseen Acc Gap |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for exp in ("A", "B", "C1", "C2"):
        s_m = subg["exact_normalized_complement"][exp]["name_seen"]
        u_m = subg["exact_normalized_complement"][exp]["name_unseen"]
        gap = (s_m["exact_accuracy"] - u_m["exact_accuracy"]) * 100.0
        lines.append(f"| {exp} | Name-seen | {s_m['n_samples']} | {s_m['exact_accuracy']*100:.2f}% | {s_m['adjacent_accuracy_pm1']*100:.2f}% | {s_m['three_tier_accuracy']*100:.2f}% | {s_m['macro_f1']:.4f} | {s_m['ordinal_mae']:.4f} | {s_m['qwk']:.4f} | {gap:+.2f} pp |")
        lines.append(f"| {exp} | Name-unseen | {u_m['n_samples']} | {u_m['exact_accuracy']*100:.2f}% | {u_m['adjacent_accuracy_pm1']*100:.2f}% | {u_m['three_tier_accuracy']*100:.2f}% | {u_m['macro_f1']:.4f} | {u_m['ordinal_mae']:.4f} | {u_m['qwk']:.4f} | — |")

    lines.extend([
        "",
        "### 6b. Canonical `product_name_key` Complement (`test_name_unseen=4,650` vs `rest=2,176`)",
        "| Exp | Subgroup | n | Exact Acc | Adj ±1 | 3-Tier | Macro-F1 | MAE | QWK |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for exp in ("A", "B", "C1", "C2"):
        s_m = subg["key_complement"][exp]["name_seen_plus_empty"]
        u_m = subg["key_complement"][exp]["name_unseen_4650"]
        lines.append(f"| {exp} | Seen+Empty | {s_m['n_samples']} | {s_m['exact_accuracy']*100:.2f}% | {s_m['adjacent_accuracy_pm1']*100:.2f}% | {s_m['three_tier_accuracy']*100:.2f}% | {s_m['macro_f1']:.4f} | {s_m['ordinal_mae']:.4f} | {s_m['qwk']:.4f} |")
        lines.append(f"| {exp} | Key-Unseen | {u_m['n_samples']} | {u_m['exact_accuracy']*100:.2f}% | {u_m['adjacent_accuracy_pm1']*100:.2f}% | {u_m['three_tier_accuracy']*100:.2f}% | {u_m['macro_f1']:.4f} | {u_m['ordinal_mae']:.4f} | {u_m['qwk']:.4f} |")

    lines.extend([
        "",
        "## 7. C1 vs. A & C1 vs. C2 Paired Comparisons and Holm Correction",
        f"- **C1 vs. A (Ingredients-Only):** Full Test Δ Acc = `{(t_met['C1']['exact_accuracy']-t_met['A']['exact_accuracy'])*100:+.2f} pp`, Δ Macro-F1 = `{t_met['C1']['macro_f1']-t_met['A']['macro_f1']:+.4f}`, Δ QWK = `{t_met['C1']['qwk']-t_met['A']['qwk']:+.4f}` (`p_raw={pcomp['full_test']['comparisons']['vs_E1_M1_A']['mcnemar']['raw_p_value']:.3e}` vs E1 M1 / internal A: `{pcomp['internal_c1_ablation']['c1_vs_a_full']['mcnemar']['raw_p_value']:.3e}`).",
        f"- **C1 vs. C2 (Separate Blocks vs Combined String):** Full Test Δ Acc = `{(t_met['C1']['exact_accuracy']-t_met['C2']['exact_accuracy'])*100:+.2f} pp`, Δ Macro-F1 = `{t_met['C1']['macro_f1']-t_met['C2']['macro_f1']:+.4f}` (`p_raw={pcomp['internal_c1_ablation']['c1_vs_c2_full']['mcnemar']['raw_p_value']:.3e}`).",
        "",
        "| Slice | Comparator | Comparison Type | Δ Acc (pp) | Δ Macro-F1 | Δ QWK | Raw McNemar p | Holm-Adjusted p |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ])
    for sl_key, sl_lbl in [("full_test", "Full Test"), ("test_name_unseen", "Key-Unseen (4,650)")]:
        for ckey, row in pcomp[sl_key]["comparisons"].items():
            d = row["delta_c1_minus_comp"]
            lines.append(
                f"| {sl_lbl} | {ckey} | {row['comparison_type']} | {d['exact_accuracy_pp']:+.2f} | "
                f"{d['macro_f1']:+.4f} | {d['qwk']:+.4f} | {row['mcnemar']['raw_p_value']:.3e} | {row['mcnemar']['holm_adjusted_p_value']:.3e} |"
            )

    lines.extend([
        "",
        "## 8. Organic-Cue & Missing-Modality Subgroups + Minority Grades",
        f"- **Organic/Bio Cues (`n={org['test_present']['C1']['n_samples']}` present vs `{org['test_absent']['C1']['n_samples']}` absent on Test):** C1 Exact Acc present = `{org['test_present']['C1']['exact_accuracy']*100:.2f}%` vs absent = `{org['test_absent']['C1']['exact_accuracy']*100:.2f}%`.",
        f"- **Empty-Modality Descriptive Subgroups (`<50` rows, underpowered):** Empty product name (`n={subg['missing_modality']['empty_name']['n_samples']}`): C1 Acc `{subg['missing_modality']['empty_name']['C1']['exact_accuracy']*100:.2f}%` vs A Acc `{subg['missing_modality']['empty_name']['A']['exact_accuracy']*100:.2f}%`. Empty ingredients count in test = `{subg['missing_modality']['empty_ingredients']['n_samples']}`.",
        f"- **C1 Minority Grades:** `E` (`support=679`): P=`{t_met['C1']['per_class']['e']['precision']:.4f}`, R=`{t_met['C1']['per_class']['e']['recall']:.4f}`, F1=`{t_met['C1']['per_class']['e']['f1']:.4f}`; `F` (`support=224`): P=`{t_met['C1']['per_class']['f']['precision']:.4f}`, R=`{t_met['C1']['per_class']['f']['recall']:.4f}`, F1=`{t_met['C1']['per_class']['f']['f1']:.4f}`.",
        "",
        "## 9. Approved Grid Deviation, Balanced Configurations Audit & LBFGS Sensitivity",
        "- **Deviation Rationale (Option 1):** Under the original 8-config SAGA grid (`task-1114`), 6 balanced runs (`A 1.0/10.0`, `B 1.0/10.0`, `C1 0.1/1.0`) failed to converge after `max_iter=3000` (`~10–15 min` each), hitting the 70-minute stop at `C1 10.0 balanced`. All 16 balanced runs are excluded from selection and reported below by exact status (`5` converged, `6` failed to converge after `max_iter=3000`, `5` not run).",
        "",
        "| Exp | C | Balanced Status | SAGA n_iter | Val Exact Acc | Val Macro-F1 |",
        "|---|---:|---|---:|---:|---:|",
    ])
    for b in summary["balanced_configurations_audit"]:
        va_s = f"{b['val_exact_accuracy']*100:.2f}%" if b["val_exact_accuracy"] is not None else "—"
        vf_s = f"{b['val_macro_f1']:.4f}" if b["val_macro_f1"] is not None else "—"
        ni_s = str(b["n_iter"]) if b["n_iter"] is not None else "—"
        lines.append(f"| {b['experiment']} | {b['C']} | {b['status']} | {ni_s} | {va_s} | {vf_s} |")

    lines.extend([
        "",
        "### Optional LBFGS Sensitivity Analysis (`class_weight='balanced'`, Validation-Only, 15m Cap)",
        "| Exp | C | LBFGS Status | n_iter | Converged | Val Exact Acc | Val Macro-F1 | Val MAE | Time (s) |",
        "|---|---:|---|---:|---|---:|---:|---:|---:|",
    ])
    for exp in ("A", "B", "C1", "C2"):
        lr = summary["lbfgs_balanced_sensitivity"][exp]
        va_s = f"{lr['val_exact_accuracy']*100:.2f}%" if lr.get("val_exact_accuracy") is not None else "—"
        vf_s = f"{lr['val_macro_f1']:.4f}" if lr.get("val_macro_f1") is not None else "—"
        vm_s = f"{lr['val_ordinal_mae']:.4f}" if lr.get("val_ordinal_mae") is not None else "—"
        lines.append(
            f"| {exp} | {lr['C']} | {lr['status']} | {lr.get('n_iter', '—')} | {lr.get('converged', '—')} | {va_s} | {vf_s} | {vm_s} | {lr.get('duration_sec', '—')} |"
        )
    return "\n".join(lines) + "\n"


def _run_lbfgs_worker(exp: str, c_val: float, mat_path: Path, y_tr_path: Path, va_path: Path, y_va_path: Path, out_json: Path) -> None:
    X_tr = joblib.load(mat_path)
    X_va = joblib.load(va_path)
    y_tr = np.load(y_tr_path)
    y_va = np.load(y_va_path)
    clf = LogisticRegression(C=c_val, solver="lbfgs", class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE)
    t0 = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        clf.fit(X_tr, y_tr)
    dur = time.perf_counter() - t0
    n_it = int(max(np.atleast_1d(clf.n_iter_).tolist()))
    conv = (len([w for w in caught if issubclass(w.category, ConvergenceWarning)]) == 0) and (n_it < 1000)
    p_va = clf.predict_proba(X_va)
    mv = compute_all_metrics(y_va, p_va.argmax(axis=1), p_va)
    out_json.write_text(json.dumps({
        "experiment": exp,
        "C": c_val,
        "solver": "lbfgs",
        "class_weight": "balanced",
        "status": "completed",
        "n_iter": n_it,
        "converged": bool(conv),
        "val_exact_accuracy": mv["exact_accuracy"],
        "val_macro_f1": mv["macro_f1"],
        "val_ordinal_mae": mv["ordinal_mae"],
        "val_qwk": mv["qwk"],
        "duration_sec": round(dur, 2),
    }, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe-only", action="store_true", help="Run first config of A, B, C1, C2 to check 6h runtime guard and exit.")
    parser.add_argument("--lbfgs-worker", action="store_true", help="Internal worker for 15-min capped LBFGS balanced sensitivity check.")
    parser.add_argument("--exp", type=str, default="")
    parser.add_argument("--c-val", type=float, default=1.0)
    parser.add_argument("--mat-tr", type=str, default="")
    parser.add_argument("--mat-va", type=str, default="")
    parser.add_argument("--y-tr", type=str, default="")
    parser.add_argument("--y-va", type=str, default="")
    parser.add_argument("--out-json", type=str, default="")
    args = parser.parse_args()

    if args.lbfgs_worker:
        _run_lbfgs_worker(
            args.exp,
            args.c_val,
            Path(args.mat_tr),
            Path(args.y_tr),
            Path(args.mat_va),
            Path(args.y_va),
            Path(args.out_json),
        )
        return

    t_global = time.perf_counter()
    for sub in ("confusion_matrices", "artifacts", "artifacts/per_config"):
        (OUT_DIR / sub).mkdir(parents=True, exist_ok=True)

    print("1/8 Verifying approved Strategy A splits & loading permitted columns only...")
    tr_df, va_df, te_df, integrity_report = verify_e3_splits_and_load()
    (OUT_DIR / "dataset_integrity_report.json").write_text(json.dumps(integrity_report, indent=2))

    tr_names, tr_ings, tr_c2, tr_txt_stats = prepare_e3_texts(tr_df)
    va_names, va_ings, va_c2, va_txt_stats = prepare_e3_texts(va_df)
    te_names, te_ings, te_c2, te_txt_stats = prepare_e3_texts(te_df)

    y_tr = labels_to_ordinal(tr_df[TARGET_COLUMN].values)
    y_va = labels_to_ordinal(va_df[TARGET_COLUMN].values)
    y_te = labels_to_ordinal(te_df[TARGET_COLUMN].values)
    te_ids = te_df["row_id"].to_numpy(dtype=np.int64)

    print("2/8 Resolving 4,650 vs 4,652 name_unseen discrepancy & saving authoritative row IDs...")
    name_audit, exact_seen_mask, exact_unseen_mask, key_unseen_mask = resolve_name_seen_unseen_discrepancy(tr_df, va_df, te_df)
    (OUT_DIR / "name_seen_unseen_audit.json").write_text(json.dumps(name_audit, indent=2))
    seen_exact_ids = te_ids[exact_seen_mask].tolist()
    unseen_exact_ids = te_ids[exact_unseen_mask].tolist()
    (OUT_DIR / "name_seen_test_row_ids.json").write_text(json.dumps(seen_exact_ids))
    (OUT_DIR / "name_unseen_test_row_ids.json").write_text(json.dumps(unseen_exact_ids))
    pd.DataFrame({"row_id": seen_exact_ids}).to_csv(OUT_DIR / "name_seen_test_row_ids.csv", index=False)
    pd.DataFrame({"row_id": unseen_exact_ids}).to_csv(OUT_DIR / "name_unseen_test_row_ids.csv", index=False)

    print("3/8 Building train-only TF-IDF matrices for A, B, C1 (4 blocks), and C2...")
    mats, feature_dims, vectorizers = build_all_experiment_features(
        tr_names, tr_ings, tr_c2,
        va_names, va_ings, va_c2,
        te_names, te_ings, te_c2,
    )
    feature_dims["text_empty_audit"] = {"train": tr_txt_stats, "validation": va_txt_stats, "test": te_txt_stats}

    # Explicit empty-modality feature checks for C1 (Section 6)
    c1_offsets = feature_dims["experiments"]["C1"]["block_offsets"]
    te_empty_name_idx = np.where([n == "" for n in te_names])[0]
    te_empty_ing_idx = np.where([i == "" for i in te_ings])[0]
    nw_s, nc_e = c1_offsets["name_word"][0], c1_offsets["name_char"][1]
    iw_s, ic_e = c1_offsets["ingredient_word"][0], c1_offsets["ingredient_char"][1]
    empty_name_block_nnz = int(mats["C1"]["test"][te_empty_name_idx, nw_s:nc_e].nnz) if len(te_empty_name_idx) else 0
    empty_ing_block_nnz = int(mats["C1"]["test"][te_empty_ing_idx, iw_s:ic_e].nnz) if len(te_empty_ing_idx) else 0
    if empty_name_block_nnz != 0 or empty_ing_block_nnz != 0:
        raise RuntimeError(f"Non-zero C1 empty block: name={empty_name_block_nnz}, ing={empty_ing_block_nnz}")
    feature_dims["c1_empty_block_verification"] = {
        "empty_name_rows_test": int(len(te_empty_name_idx)),
        "empty_name_blocks_nnz": empty_name_block_nnz,
        "empty_ing_rows_test": int(len(te_empty_ing_idx)),
        "empty_ing_blocks_nnz": empty_ing_block_nnz,
    }
    (OUT_DIR / "feature_dimensions.json").write_text(json.dumps(feature_dims, indent=2))

    print("4/8 Running Section 5b first-config probe across A, B, C1, C2...")
    probe_results: dict[str, Any] = {}
    probe_clfs: dict[tuple[str, float, str | None], tuple[LogisticRegression, dict[str, Any]]] = {}
    probe_total = 0.0
    for exp in ("A", "B", "C1", "C2"):
        c0, cw0 = C_VALUES[0], CLASS_WEIGHTS[0]
        clf0, diag0 = fit_with_retry(mats[exp]["train"], y_tr, c_val=c0, class_weight=cw0)
        probe_clfs[(exp, c0, cw0)] = (clf0, diag0)
        t_exp = diag0["total_training_time_sec"]
        probe_total += t_exp
        # Conservative multiplier: 8 configs with larger C / retries ~ 18x first-config time
        est_exp = round(t_exp * 18.0, 2)
        probe_results[exp] = {
            "first_config": {"C": c0, "class_weight": "None"},
            "first_config_sec": t_exp,
            "first_config_n_iter": diag0["final_n_iter"],
            "first_config_converged": diag0["final_converged"],
            "n_features": feature_dims["experiments"][exp]["total_features"],
            "train_density_pct": feature_dims["experiments"][exp]["matrices"]["train"]["density_pct"],
            "estimated_full_8cfg_with_retries_sec": est_exp,
            "peak_rss_mb": diag0["peak_rss_mb"],
        }
        print(f"    Probe {exp}: {t_exp:.2f}s (iters={diag0['final_n_iter']}, cols={probe_results[exp]['n_features']:,})")

    proj_total = sum(v["estimated_full_8cfg_with_retries_sec"] for v in probe_results.values())
    runtime_report: dict[str, Any] = {
        "runtime_guard_limit_sec": RUNTIME_GUARD_LIMIT_SEC,
        "first_config_probe_total_sec": round(probe_total, 2),
        "projected_worst_case_sec": round(proj_total, 2),
        "projected_worst_case_hours": round(proj_total / 3600.0, 4),
        "guard_decision": "STOP_EXCEEDS_6H" if proj_total > RUNTIME_GUARD_LIMIT_SEC else "PASS_WITHIN_6H",
        "per_experiment_probe": probe_results,
    }
    (OUT_DIR / "runtime_report.json").write_text(json.dumps(runtime_report, indent=2))
    if proj_total > RUNTIME_GUARD_LIMIT_SEC:
        raise RuntimeError(f"Runtime guard triggered: projected {proj_total:.1f}s > 21,600s")
    if args.probe_only:
        print(f"Probe-only complete: total={probe_total:.2f}s, projected={proj_total:.2f}s ({proj_total/3600:.3f}h). Guard passed.")
        return

    print("5/8 Running approved Option 1 class_weight=None grid (C in {0.01, 0.1, 1, 10}) for A, B, C1, C2...", flush=True)
    # Note: Prior task-1114 stopped inside Step 5 before persisting fitted classifiers or validation predictions to artifacts/.
    # Per Section 1 reuse verification rule, missing saved artifacts require rerunning & persisting each None config, then
    # cross-checking all 13 previously logged task-1114 None runs for exact determinism.
    grid_rows: list[dict[str, Any]] = []
    fitted_by_exp_cfg: dict[tuple[str, float, str | None], tuple[LogisticRegression, dict[str, Any], dict[str, Any]]] = {}
    reuse_audit: list[dict[str, Any]] = []

    for exp in ("A", "B", "C1", "C2"):
        X_tr_e, X_va_e = mats[exp]["train"], mats[exp]["validation"]
        for c_val in C_VALUES:
            cw = None
            key = (exp, c_val, cw)
            cfg_tag = f"{exp}_C{c_val}_None"
            ckpt_p = OUT_DIR / "artifacts" / "per_config" / f"{cfg_tag}_clf.joblib"
            val_p = OUT_DIR / "artifacts" / "per_config" / f"{cfg_tag}_val.parquet"

            if key in probe_clfs:
                clf, diag = probe_clfs[key]
                action = "computed_and_verified_in_run"
            else:
                clf, diag = fit_with_retry(X_tr_e, y_tr, c_val=c_val, class_weight=cw)
                action = "executed_missing_saved_artifact"

            p_va = clf.predict_proba(X_va_e)
            mv = compute_all_metrics(y_va, p_va.argmax(axis=1), p_va)
            joblib.dump(clf, ckpt_p)
            pd.DataFrame({"row_id": va_df["row_id"].to_numpy(dtype=np.int64), "predicted_ordinal": p_va.argmax(axis=1)}).to_parquet(val_p, index=False)

            prior = PRIOR_TASK1114_NONE_LOG.get((exp, c_val))
            matches_prior = None
            if prior is not None:
                acc_ok = True if prior["val_exact_accuracy"] is None else abs(round(mv["exact_accuracy"], 4) - prior["val_exact_accuracy"]) <= 1e-4
                f1_ok = True if prior["val_macro_f1"] is None else abs(round(mv["macro_f1"], 4) - prior["val_macro_f1"]) <= 1e-4
                matches_prior = bool(diag["final_n_iter"] == prior["n_iter"] and acc_ok and f1_ok)

            reuse_audit.append({
                "experiment": exp,
                "C": c_val,
                "class_weight": "None",
                "prior_task1114_saved_artifacts_existed": False,
                "action_taken": f"Rerun cleanly (artifacts/per_config missing from interrupted task-1114); {action}",
                "matches_prior_task1114_log": matches_prior,
                "final_n_iter": diag["final_n_iter"],
                "val_exact_accuracy": round(mv["exact_accuracy"], 6),
                "val_macro_f1": round(mv["macro_f1"], 6),
            })

            row = {
                "experiment": exp,
                "C": c_val,
                "class_weight": "None",
                "initial_max_iter": INITIAL_MAX_ITER,
                "initial_n_iter": diag["initial_run"]["max_n_iter"],
                "initial_converged": diag["initial_run"]["converged"],
                "rerun_performed": diag["rerun_performed"],
                "final_max_iter": diag["final_max_iter"],
                "final_n_iter": diag["final_n_iter"],
                "final_converged": diag["final_converged"],
                "training_time_sec": diag["total_training_time_sec"],
                "peak_rss_mb": diag["peak_rss_mb"],
                "val_exact_accuracy": mv["exact_accuracy"],
                "val_adjacent_accuracy_pm1": mv["adjacent_accuracy_pm1"],
                "val_three_tier_accuracy": mv["three_tier_accuracy"],
                "val_macro_f1": mv["macro_f1"],
                "val_weighted_f1": mv["weighted_f1"],
                "val_ordinal_mae": mv["ordinal_mae"],
                "val_qwk": mv["qwk"],
                "val_log_loss": mv["multiclass_log_loss"],
                "val_brier": mv["multiclass_brier_score"],
                "val_ece": mv["ece"],
            }
            grid_rows.append(row)
            fitted_by_exp_cfg[key] = (clf, diag, mv)
            print(
                f"    {exp:2s} | C={c_val:<4} | cw=None | conv={str(row['final_converged']):<5} "
                f"({row['final_n_iter']} it) | val_acc={mv['exact_accuracy']*100:.2f}% | val_f1={mv['macro_f1']:.4f} | prior_match={matches_prior}",
                flush=True,
            )

    pd.DataFrame(grid_rows).to_csv(OUT_DIR / "hyperparameter_grid_results.csv", index=False)
    (OUT_DIR / "balanced_configurations_audit.json").write_text(json.dumps(BALANCED_CONFIGURATIONS_AUDIT, indent=2))
    (OUT_DIR / "config_reuse_audit.json").write_text(json.dumps(reuse_audit, indent=2))

    print("6/8 Fixing validation-selected configurations & evaluating once on untouched test split...")
    selected_configs: dict[str, Any] = {}
    selected_models: dict[str, LogisticRegression] = {}
    val_metrics_out: dict[str, Any] = {}
    test_metrics_out: dict[str, Any] = {}
    confidence_intervals_out: dict[str, Any] = {}
    test_probs_by_exp: dict[str, np.ndarray] = {}
    test_preds_by_exp: dict[str, np.ndarray] = {}

    for exp in ("A", "B", "C1", "C2"):
        exp_rows = [r for r in grid_rows if r["experiment"] == exp]
        best_r = select_best_config(exp_rows)
        selected_configs[exp] = best_r
        cw_obj = None if best_r["class_weight"] == "None" else best_r["class_weight"]
        clf, _, mv_full = fitted_by_exp_cfg[(exp, best_r["C"], cw_obj)]
        selected_models[exp] = clf
        val_metrics_out[exp] = _compact_metrics(mv_full)

        p_te = clf.predict_proba(mats[exp]["test"])
        assert np.all(np.isfinite(p_te))
        assert np.allclose(p_te.sum(axis=1), 1.0, atol=1e-6)
        pred_te = p_te.argmax(axis=1)
        test_probs_by_exp[exp] = p_te
        test_preds_by_exp[exp] = pred_te

        mt_full = compute_all_metrics(y_te, pred_te, p_te)
        boot = compute_bootstrap_cis(y_te, pred_te, p_te, n_resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED)
        confidence_intervals_out[exp] = {"bootstrap_resamples": BOOTSTRAP_RESAMPLES, "seed": BOOTSTRAP_SEED, "full_test": boot}
        test_metrics_out[exp] = _compact_metrics(mt_full, boot=boot)

        save_cm_png(np.array(mt_full["confusion_matrix_7class_counts"]), DISPLAY_CLASSES, f"E3 M1 ({exp}) Full Test — 7-Class CM", OUT_DIR / "confusion_matrices" / f"{exp}_full_test_cm_7class.png", normalize=False)
        save_cm_png(np.array(mt_full["confusion_matrix_7class_counts"]), DISPLAY_CLASSES, f"E3 M1 ({exp}) Full Test — Normalized CM", OUT_DIR / "confusion_matrices" / f"{exp}_full_test_cm_7class_norm.png", normalize=True)
        save_cm_png(np.array(mt_full["confusion_matrix_3tier_counts"]), TIER_DISPLAY, f"E3 M1 ({exp}) Full Test — 3-Tier CM", OUT_DIR / "confusion_matrices" / f"{exp}_full_test_cm_3tier.png", normalize=False)
        pd.DataFrame(mt_full["confusion_matrix_7class_counts"], index=DISPLAY_CLASSES, columns=DISPLAY_CLASSES).to_csv(OUT_DIR / "confusion_matrices" / f"{exp}_full_test_cm_7class.csv")

    save_calibration_png(compute_all_metrics(y_te, test_preds_by_exp["C1"], test_probs_by_exp["C1"])["calibration_spec"]["ece_bins"], test_metrics_out["C1"]["ece"], OUT_DIR / "confusion_matrices" / "C1_full_test_calibration.png")

    (OUT_DIR / "selected_configurations.json").write_text(json.dumps(selected_configs, indent=2))
    (OUT_DIR / "validation_metrics.json").write_text(json.dumps(val_metrics_out, indent=2))
    (OUT_DIR / "test_metrics.json").write_text(json.dumps(test_metrics_out, indent=2))
    (OUT_DIR / "confidence_intervals.json").write_text(json.dumps(confidence_intervals_out, indent=2))

    # Save primary C1 predictions CSV + parquet + vectorizers & classifier
    p_c1 = test_probs_by_exp["C1"]
    pred_c1 = test_preds_by_exp["C1"]
    pred_df = pd.DataFrame({
        "row_id": te_ids,
        "true_grade": [ORDINAL_TO_LABEL[int(i)] for i in y_te],
        "predicted_grade": [ORDINAL_TO_LABEL[int(i)] for i in pred_c1],
        "true_ordinal": y_te.astype(int),
        "predicted_ordinal": pred_c1.astype(int),
    })
    for idx, c in enumerate(CLASSES):
        pred_df[f"prob_{c.replace('-', '_')}"] = p_c1[:, idx]
    pred_df["max_prob"] = p_c1.max(axis=1)
    pred_df["model_id"] = MODEL_ID
    pred_df.to_csv(OUT_DIR / "test_predictions.csv", index=False)
    pred_df.to_parquet(OUT_DIR / "artifacts" / "c1_test_predictions.parquet", index=False)
    joblib.dump(selected_models["C1"], OUT_DIR / "artifacts" / "c1_logreg_model.joblib")
    joblib.dump(vectorizers, OUT_DIR / "artifacts" / "e3_tfidf_vectorizers.joblib")

    print("7/8 Computing name-seen/unseen, missing-modality, organic-cue, and coefficient analyses...")
    def _eval_slice(exp: str, mask: np.ndarray, *, do_boot: bool) -> dict[str, Any]:
        ys = y_te[mask]
        yp = test_preds_by_exp[exp][mask]
        pr = test_probs_by_exp[exp][mask]
        m = compute_all_metrics(ys, yp, pr)
        b = compute_bootstrap_cis(ys, yp, pr, n_resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED) if (do_boot and len(ys) >= SMALL_SUBGROUP_THRESHOLD) else None
        return _compact_metrics(m, boot=b)

    te_empty_name_mask = np.array([n == "" for n in te_names], dtype=bool)
    te_empty_ing_mask = np.array([i == "" for i in te_ings], dtype=bool)
    te_non_key_unseen = ~key_unseen_mask

    subgroup_metrics = {
        "exact_normalized_complement": {
            exp: {
                "name_seen": _eval_slice(exp, exact_seen_mask, do_boot=True),
                "name_unseen": _eval_slice(exp, exact_unseen_mask, do_boot=True),
            }
            for exp in ("A", "B", "C1", "C2")
        },
        "key_complement": {
            exp: {
                "name_seen_plus_empty": _eval_slice(exp, te_non_key_unseen, do_boot=True),
                "name_unseen_4650": _eval_slice(exp, key_unseen_mask, do_boot=True),
            }
            for exp in ("A", "B", "C1", "C2")
        },
        "missing_modality": {
            "empty_name": {
                "n_samples": int(te_empty_name_mask.sum()),
                "complement_n": int((~te_empty_name_mask).sum()),
                "descriptive_underpowered_lt50": bool(te_empty_name_mask.sum() < SMALL_SUBGROUP_THRESHOLD),
                **{exp: _eval_slice(exp, te_empty_name_mask, do_boot=False) for exp in ("A", "B", "C1", "C2")},
            },
            "empty_ingredients": {
                "n_samples": int(te_empty_ing_mask.sum()),
                "complement_n": int((~te_empty_ing_mask).sum()),
                "descriptive_underpowered_lt50": bool(te_empty_ing_mask.sum() < SMALL_SUBGROUP_THRESHOLD),
                **({exp: _eval_slice(exp, te_empty_ing_mask, do_boot=False) for exp in ("A", "B", "C1", "C2")} if te_empty_ing_mask.any() else {"note": "0 empty ingredients rows in test split."}),
            },
        },
    }
    (OUT_DIR / "subgroup_metrics.json").write_text(json.dumps(subgroup_metrics, indent=2))

    # Organic cues (product names across A, B, C1, C2)
    org_tr_n = np.array([has_organic_cue(t) for t in tr_names], dtype=bool)
    org_va_n = np.array([has_organic_cue(t) for t in va_names], dtype=bool)
    org_te_n = np.array([has_organic_cue(t) for t in te_names], dtype=bool)
    org_te_ing = np.array([has_organic_cue(t) for t in te_ings], dtype=bool)
    organic_audit = {
        "cue_terms": ORGANIC_CUE_TERMS,
        "product_name_prevalence": {
            "train": {"count": int(org_tr_n.sum()), "pct": round(100.0 * org_tr_n.mean(), 4)},
            "validation": {"count": int(org_va_n.sum()), "pct": round(100.0 * org_va_n.mean(), 4)},
            "test": {"count": int(org_te_n.sum()), "pct": round(100.0 * org_te_n.mean(), 4)},
        },
        "ingredients_test_prevalence": {"count": int(org_te_ing.sum()), "pct": round(100.0 * org_te_ing.mean(), 4)},
        "test_present": {exp: _eval_slice(exp, org_te_n, do_boot=True) for exp in ("A", "B", "C1", "C2")},
        "test_absent": {exp: _eval_slice(exp, ~org_te_n, do_boot=True) for exp in ("A", "B", "C1", "C2")},
    }
    (OUT_DIR / "organic_cue_audit.json").write_text(json.dumps(organic_audit, indent=2))

    coef_analysis = _extract_c1_block_coefficients(selected_models["C1"], vectorizers, feature_dims)
    (OUT_DIR / "feature_coefficient_analysis.json").write_text(json.dumps(coef_analysis, indent=2))

    print("8/8 Running Holm-corrected paired McNemar & bootstrap comparisons...")
    def _load_p(path: Path) -> tuple[np.ndarray, np.ndarray]:
        p = _load_prob_cols(pd.read_parquet(path).set_index("row_id").loc[te_ids].reset_index())
        return p.argmax(axis=1), p

    comp_defs: list[tuple[str, str, tuple[np.ndarray, np.ndarray] | None, str | None]] = [
        ("vs_E1_M1_A", "same_family_controlled", _load_p(E1_M1_PRED_PATH) if E1_M1_PRED_PATH.exists() else None, str(E1_M1_PRED_PATH)),
        ("vs_E2_M1_B", "same_family_controlled", _load_p(E2_M1_PRED_PATH) if E2_M1_PRED_PATH.exists() else None, str(E2_M1_PRED_PATH)),
        ("vs_E1_M6b_StrongestE1", "exploratory_cross_family", _load_m6b_strongest_e1(te_ids) if E1_M6B_TEST_DIR.exists() else None, str(E1_M6B_TEST_DIR)),
        ("vs_E2_M2_XGB", "exploratory_cross_family", _load_p(E2_M2_PRED_PATH) if E2_M2_PRED_PATH.exists() else None, str(E2_M2_PRED_PATH)),
        ("vs_E2_M3_LaBSE_CORAL", "exploratory_cross_family", _load_p(E2_M3_PRED_PATH) if E2_M3_PRED_PATH.exists() else None, str(E2_M3_PRED_PATH)),
        ("vs_E2_M4_LaBSE_SVD", "exploratory_cross_family", _load_p(E2_M4_PRED_PATH) if E2_M4_PRED_PATH.exists() else None, str(E2_M4_PRED_PATH)),
        ("vs_E2_M5_MPNet", "exploratory_cross_family", _load_p(E2_M5_PRED_PATH) if E2_M5_PRED_PATH.exists() else None, str(E2_M5_PRED_PATH)),
    ]

    unavailable: list[dict[str, str]] = []
    full_comp_dict: dict[str, Any] = {}
    unseen_comp_dict: dict[str, Any] = {}
    raw_full_p: list[tuple[str, float]] = []
    raw_unseen_p: list[tuple[str, float]] = []

    for key, ctype, loaded, path_str in comp_defs:
        if loaded is None:
            unavailable.append({"key": key, "reason": f"Missing {path_str}"})
            continue
        rp, rpr = loaded
        rf = _paired_compare_raw(y_te, pred_c1, p_c1, rp, rpr)
        rf["comparison_type"] = ctype
        full_comp_dict[key] = rf
        raw_full_p.append((key, rf["mcnemar"]["raw_p_value"]))

        ru = _paired_compare_raw(y_te[key_unseen_mask], pred_c1[key_unseen_mask], p_c1[key_unseen_mask], rp[key_unseen_mask], rpr[key_unseen_mask])
        ru["comparison_type"] = ctype
        unseen_comp_dict[key] = ru
        raw_unseen_p.append((key, ru["mcnemar"]["raw_p_value"]))

    adj_full = holm_adjust([p for _, p in raw_full_p])
    for (key, _), ap in zip(raw_full_p, adj_full):
        full_comp_dict[key]["mcnemar"]["holm_adjusted_p_value"] = ap
    adj_unseen = holm_adjust([p for _, p in raw_unseen_p])
    for (key, _), ap in zip(raw_unseen_p, adj_unseen):
        unseen_comp_dict[key]["mcnemar"]["holm_adjusted_p_value"] = ap

    # Also compute internal C1 vs A, C1 vs B, C1 vs C2 paired tests
    internal_c1 = {
        "c1_vs_a_full": _paired_compare_raw(y_te, pred_c1, p_c1, test_preds_by_exp["A"], test_probs_by_exp["A"]),
        "c1_vs_b_full": _paired_compare_raw(y_te, pred_c1, p_c1, test_preds_by_exp["B"], test_probs_by_exp["B"]),
        "c1_vs_c2_full": _paired_compare_raw(y_te, pred_c1, p_c1, test_preds_by_exp["C2"], test_probs_by_exp["C2"]),
        "c1_vs_a_key_unseen": _paired_compare_raw(y_te[key_unseen_mask], pred_c1[key_unseen_mask], p_c1[key_unseen_mask], test_preds_by_exp["A"][key_unseen_mask], test_probs_by_exp["A"][key_unseen_mask]),
        "c1_vs_c2_key_unseen": _paired_compare_raw(y_te[key_unseen_mask], pred_c1[key_unseen_mask], p_c1[key_unseen_mask], test_preds_by_exp["C2"][key_unseen_mask], test_probs_by_exp["C2"][key_unseen_mask]),
    }

    paired_comparisons = {
        "full_test": {"n_comparisons_in_holm_family": len(raw_full_p), "comparisons": full_comp_dict},
        "test_name_unseen": {"n_comparisons_in_holm_family": len(raw_unseen_p), "comparisons": unseen_comp_dict},
        "internal_c1_ablation": internal_c1,
        "unavailable_comparisons": unavailable,
    }
    (OUT_DIR / "paired_comparisons.json").write_text(json.dumps(paired_comparisons, indent=2))

    total_sec = round(time.perf_counter() - t_global, 2)
    rss_mb = round(peak_rss_mb(), 2)
    runtime_report["actual_total_execution_sec"] = total_sec
    runtime_report["actual_peak_rss_mb"] = rss_mb
    (OUT_DIR / "runtime_report.json").write_text(json.dumps(runtime_report, indent=2))

    print("9/9 Running optional validation-only LBFGS class_weight='balanced' sensitivity check (15m cap per exp)...", flush=True)
    tmp_lbfgs_dir = OUT_DIR / "artifacts" / "lbfgs_tmp"
    tmp_lbfgs_dir.mkdir(parents=True, exist_ok=True)
    y_tr_np = tmp_lbfgs_dir / "y_tr.npy"
    y_va_np = tmp_lbfgs_dir / "y_va.npy"
    np.save(y_tr_np, y_tr)
    np.save(y_va_np, y_va)
    lbfgs_results: dict[str, Any] = {}
    for exp in ("A", "B", "C1", "C2"):
        sel_c = float(selected_configs[exp]["C"])
        m_tr_p = tmp_lbfgs_dir / f"{exp}_tr.joblib"
        m_va_p = tmp_lbfgs_dir / f"{exp}_va.joblib"
        out_j = tmp_lbfgs_dir / f"{exp}_lbfgs.json"
        joblib.dump(mats[exp]["train"], m_tr_p)
        joblib.dump(mats[exp]["validation"], m_va_p)
        try:
            proc = subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--lbfgs-worker",
                    "--exp", exp,
                    "--c-val", str(sel_c),
                    "--mat-tr", str(m_tr_p),
                    "--mat-va", str(m_va_p),
                    "--y-tr", str(y_tr_np),
                    "--y-va", str(y_va_np),
                    "--out-json", str(out_j),
                ],
                timeout=LBFGS_TIMEOUT_SEC,
                capture_output=True,
                text=True,
            )
            if proc.returncode == 0 and out_j.exists():
                lbfgs_results[exp] = json.loads(out_j.read_text())
            else:
                lbfgs_results[exp] = {"experiment": exp, "C": sel_c, "solver": "lbfgs", "class_weight": "balanced", "status": f"failed (rc={proc.returncode})", "stderr": proc.stderr[-300:]}
        except subprocess.TimeoutExpired:
            lbfgs_results[exp] = {"experiment": exp, "C": sel_c, "solver": "lbfgs", "class_weight": "balanced", "status": "not completed (exceeded 15m timeout)", "duration_sec": LBFGS_TIMEOUT_SEC}
        finally:
            m_tr_p.unlink(missing_ok=True)
            m_va_p.unlink(missing_ok=True)
        print(f"    LBFGS {exp} (C={sel_c}): status={lbfgs_results[exp]['status']}, f1={lbfgs_results[exp].get('val_macro_f1')}", flush=True)
    y_tr_np.unlink(missing_ok=True)
    y_va_np.unlink(missing_ok=True)
    (OUT_DIR / "lbfgs_balanced_sensitivity.json").write_text(json.dumps(lbfgs_results, indent=2))

    repro_meta = {
        "model_id": MODEL_ID,
        "random_state": RANDOM_STATE,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "solver": SOLVER,
        "c_grid": C_VALUES,
        "class_weights": ["None"],
        "original_grid_deviation": "Approved Option 1: class_weight=None only; 16 balanced configurations audited separately and excluded from selection.",
        "initial_max_iter": INITIAL_MAX_ITER,
        "rerun_max_iter": RERUN_MAX_ITER,
        "total_runtime_sec": total_sec,
        "peak_rss_mb": rss_mb,
        "versions": {
            "python": str(platform.python_version()),
            "numpy": str(np.__version__),
            "pandas": str(pd.__version__),
            "scipy": str(scipy.__version__),
            "sklearn": str(sklearn.__version__),
        },
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    (OUT_DIR / "reproducibility_metadata.json").write_text(json.dumps(repro_meta, indent=2))
    (OUT_DIR / "config_e3_m1.yaml").write_text(yaml.safe_dump(json.loads(json.dumps(repro_meta)), sort_keys=False))

    summary = {
        "model_name": "E3 Model 1 — Combined Product Name + Ingredients TF-IDF Logistic Regression (Primary C1)",
        "experiment_id": "E3 / Model 1",
        "split_strategy": "Strategy A (A_conservative)",
        "dataset_integrity": integrity_report,
        "name_seen_unseen_audit": name_audit,
        "feature_dimensions": feature_dims,
        "runtime_report": runtime_report,
        "config_reuse_audit": reuse_audit,
        "balanced_configurations_audit": BALANCED_CONFIGURATIONS_AUDIT,
        "lbfgs_balanced_sensitivity": lbfgs_results,
        "selected_configurations": selected_configs,
        "validation_metrics": val_metrics_out,
        "test_metrics": test_metrics_out,
        "subgroup_metrics": subgroup_metrics,
        "organic_cue_audit": organic_audit,
        "feature_coefficient_analysis": coef_analysis,
        "paired_comparisons": paired_comparisons,
        "reproducibility_metadata": repro_meta,
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
    (OUT_DIR / "experiment_report.md").write_text(_build_report_md(summary))

    print(
        f"Done E3 M1 in {total_sec:.2f}s (RSS={rss_mb:.1f} MB) | "
        f"A={test_metrics_out['A']['exact_accuracy']*100:.2f}%, "
        f"B={test_metrics_out['B']['exact_accuracy']*100:.2f}%, "
        f"C1={test_metrics_out['C1']['exact_accuracy']*100:.2f}%, "
        f"C2={test_metrics_out['C2']['exact_accuracy']*100:.2f}%"
    )


if __name__ == "__main__":
    main()
