"""Phase 2A — E4-A: Complete Multi-Feature Eco-Grade Prediction Using E3 M4 (Without Stage 1).

Research framing:
  Metadata-assisted Eco-Grade prediction using formula-related inputs (packaging,
  nutrition, and main category added to the frozen E3 M4 product-name + ingredients
  representation). This does NOT independently calculate environmental impact or
  perform lifecycle assessment (LCA).

Feature blocks (total 2,208-d):
  - Block A (768-d): Verified E3 M4 joined-text LaBSE (`e3_m4_joined_v1`)
  - Block B (768-d): Verified M6-F ingredient position-weighted LaBSE pooling (`w_i = 1 / i`)
  - Block C (256-d): Verified E3 M4 four-block TF-IDF + train-only TruncatedSVD(256) + train StandardScaler
  - Block D ( 64-d): Packaging normalized TF-IDF + train-only TruncatedSVD(64) + train StandardScaler
  - Block E ( 18-d): Reused verified Phase 1 NutritionPreprocessor (9 scaled validated + 9 missing flags)
  - Block F (334-d): Train-only `main_category_en` one-hot (freq >= 20 -> 332 cats + other + missing, unscaled)

Architecture & training protocol (unchanged from E3 M4 except input dimension):
  2208 -> 512 -> 256 -> 7, ReLU, Dropout(0.4), CrossEntropyLoss,
  Adam(lr=1e-3, weight_decay=1e-4), batch_size=256, max_epochs=100,
  early stopping on validation macro-F1 (patience=10), seeds 0..4.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import sys
import time
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import joblib
import numpy as np
import pandas as pd
import scipy
import sentence_transformers
import sklearn
import torch
import transformers
import yaml
from scipy.stats import binomtest
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parents[2]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.embeddings.generate_labse_embeddings import (  # noqa: E402
    EMBEDDING_DIM,
    ENCODER_MODEL_ID,
    MAX_SEQ_LENGTH,
    NORMALIZE_EMBEDDINGS,
    PINNED_REVISION,
    sha256_file,
)
from src.evaluation.metrics import (  # noqa: E402
    CLASSES,
    DISPLAY_CLASSES,
    ORDINAL_TO_LABEL,
    compute_all_metrics,
    compute_bootstrap_cis,
    labels_to_ordinal,
)
from src.models.train_e2_m1_product_tfidf_logreg import (  # noqa: E402
    ORGANIC_CUE_TERMS,
    has_organic_cue,
    save_cm_png,
)
from src.models.train_e3_m4_labse_ingredient_pooling_tfidf_svd_mlp import (  # noqa: E402
    APPROVAL_PATH,
    BATCH_SIZE,
    BLOCK_A_CACHE_DIR,
    BLOCK_B_CACHE_DIR,
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    DROPOUT,
    EXPECTED_SPLIT_HASHES,
    EXPECTED_SPLIT_ROWS,
    LR,
    MAX_EPOCHS,
    PATIENCE,
    PREPROCESSING_VERSION,
    PROB_COLS,
    RESERVE_SEC,
    SEEDS,
    SPLITS_DIR,
    SVD_COMPONENTS,
    SVD_RANDOM_STATE,
    TARGET_COLUMN,
    TOTAL_BUDGET_SEC,
    TRAIN_BUDGET_SEC,
    WEIGHT_DECAY,
    E3M4MLP,
    _load_aligned_preds,
    assemble_final_features,
    average_seed_probabilities,
    block_scale_stats,
    build_block_c_tfidf_svd,
    build_canonical_unseen_mask,
    build_error_analysis,
    extract_texts_per_split,
    holm_bonferroni,
    load_and_verify_block_b,
    normalize_text_nfc,
    peak_rss_mb,
    predict_probs,
    select_device,
    sha256_row_ids,
    train_single_seed,
    verify_block_a_cache,
)

# ---------------------------------------------------------------------------
# Constants & Paths
# ---------------------------------------------------------------------------
MODEL_ID = "E4_A_Complete_MultiFeature_E3M4_Without_Stage1"
EXPERIMENT_ID = "E4-A"

OUT_DIR = BASE_DIR / "results" / "phase2a" / "e4_a_complete_without_stage1"
E3_M4_DIR = BASE_DIR / "results" / "phase2a" / "e3_m4_labse_ingredient_pooling_tfidf_svd_mlp"
NUTRITION_PREP_PATH = BASE_DIR / "data" / "artifacts" / "nutrition_preprocessor.joblib"
NUTRITION_META_PATH = BASE_DIR / "data" / "artifacts" / "nutrition_preprocessor_meta.json"
EXPERIMENT_CFG_PATH = BASE_DIR / "configs" / "experiment_config.yaml"

PACKAGING_COL = "packaging_model_text"
CATEGORY_COL = "main_category_en"

NUTRITION_VALIDATED_COLS = [
    "energy-kcal_100g_validated",
    "proteins_100g_validated",
    "fat_100g_validated",
    "saturated-fat_100g_validated",
    "carbohydrates_100g_validated",
    "sugars_100g_validated",
    "fiber_100g_validated",
    "salt_100g_validated",
    "fruits-vegetables-legumes_100g_validated",
]
NUTRITION_MISSING_COLS = [
    "energy-kcal_100g_missing",
    "proteins_100g_missing",
    "fat_100g_missing",
    "saturated-fat_100g_missing",
    "carbohydrates_100g_missing",
    "sugars_100g_missing",
    "fiber_100g_missing",
    "salt_100g_missing",
    "fruits-vegetables-legumes_100g_missing",
]
CORE_NUTRITION_MISSING_COLS = [
    "energy-kcal_100g_missing",
    "fat_100g_missing",
    "proteins_100g_missing",
    "carbohydrates_100g_missing",
]

ALLOWED_INPUT_COLUMNS = [
    "product_name_normalized",
    "ingredients_normalized",
    PACKAGING_COL,
    *NUTRITION_VALIDATED_COLS,
    *NUTRITION_MISSING_COLS,
    CATEGORY_COL,
]
READ_COLUMNS_E4A = ["row_id", *ALLOWED_INPUT_COLUMNS, TARGET_COLUMN]

EXPLICIT_DENY_LIST = [
    "labels_en",
    "origins_en",
    "manufacturing_places",
    "nova_group",
    "brands",
    "brand_tokens",
    "nutriscore_grade",
    "environmental_score_score",
    "environmental_score_grade",
    "grade_ordinal",
    "code",
    "barcode",
    "categories_en",
    "row_id",
    "raw_row_idx",
    "raw_line_no",
    "legacy_split",
    "legacy_split_row_idx",
    "matching_candidate_count",
    "matching_provenance_status",
    "had_multi_candidate_tie_on_old_fields",
    "matching_selection_rule",
    "exact_dup_group_id",
    "near_dup_group_id_085",
    "near_dup_group_id_090",
    "near_dup_group_id_095",
    "ingredient_group_id",
    "primary_group_id",
    "split",
    "brand_heldout_assignment",
    "category_heldout_assignment",
]

PACKAGING_SVD_COMPONENTS = 64
PACKAGING_SVD_RANDOM_STATE = 42
CATEGORY_MIN_TRAIN_FREQ = 20
ABLATION_BUDGET_SEC = 30 * 60

LANG_PREFIX_RE = re.compile(r"\b[a-z]{2}:")


# ---------------------------------------------------------------------------
# Split Verification & Safe Loading
# ---------------------------------------------------------------------------
def verify_splits_and_load_e4a() -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Verify Strategy A split hashes, row counts, grade counts, and read ONLY allowed columns."""
    approval = json.loads(APPROVAL_PATH.read_text())
    if approval.get("primary_strategy") != "A_conservative":
        raise RuntimeError(f"Unexpected primary strategy: {approval.get('primary_strategy')}")

    expected = approval["split_verification"]
    dfs: dict[str, pd.DataFrame] = {}
    split_reports: dict[str, Any] = {}
    row_id_sets: dict[str, set[int]] = {}
    all_parquet_cols: list[str] = []

    for sp in ("train", "validation", "test"):
        path = SPLITS_DIR / f"{sp}.parquet"
        actual_hash = sha256_file(path)
        if actual_hash != EXPECTED_SPLIT_HASHES[sp] or actual_hash != expected[sp]["sha256"]:
            raise RuntimeError(
                f"SHA-256 mismatch on {sp}: actual={actual_hash}, expected={EXPECTED_SPLIT_HASHES[sp]}"
            )

        schema_cols = pd.read_parquet(path, columns=["row_id"]).columns.tolist()
        if not all_parquet_cols:
            import pyarrow.parquet as pq
            all_parquet_cols = pq.read_schema(path).names

        missing_req = [c for c in READ_COLUMNS_E4A if c not in all_parquet_cols]
        if missing_req:
            raise RuntimeError(f"Required approved columns missing from {sp}.parquet: {missing_req}")

        df = pd.read_parquet(path, columns=READ_COLUMNS_E4A)
        if len(df) != EXPECTED_SPLIT_ROWS[sp]:
            raise RuntimeError(f"Row count mismatch on {sp}: {len(df)} != {EXPECTED_SPLIT_ROWS[sp]}")
        if df["row_id"].nunique() != len(df):
            raise RuntimeError(f"Duplicate row_ids detected in {sp}")
        vc = df[TARGET_COLUMN].value_counts().to_dict()
        if vc != expected[sp]["grade_counts"]:
            raise RuntimeError(f"Grade distribution mismatch on {sp}: {vc}")

        dfs[sp] = df
        rids = df["row_id"].to_numpy(dtype=np.int64)
        row_id_sets[sp] = set(rids.tolist())
        split_reports[sp] = {
            "path": str(path),
            "sha256": actual_hash,
            "expected_sha256": EXPECTED_SPLIT_HASHES[sp],
            "hash_match": True,
            "rows": int(len(df)),
            "unique_row_ids": int(len(row_id_sets[sp])),
            "row_ids_sha256": sha256_row_ids(rids),
            "grade_counts": {k: int(v) for k, v in vc.items()},
        }

    disjoint = {
        "train_val_overlap": len(row_id_sets["train"] & row_id_sets["validation"]),
        "train_test_overlap": len(row_id_sets["train"] & row_id_sets["test"]),
        "val_test_overlap": len(row_id_sets["validation"] & row_id_sets["test"]),
    }
    if any(v != 0 for v in disjoint.values()):
        raise RuntimeError(f"Split row-ID overlap detected: {disjoint}")

    # Hard check: no denied column is in ALLOWED_INPUT_COLUMNS
    denied_overlap = sorted(set(ALLOWED_INPUT_COLUMNS) & set(EXPLICIT_DENY_LIST))
    if denied_overlap:
        raise RuntimeError(f"CRITICAL LEAKAGE: denied columns in ALLOWED_INPUT_COLUMNS: {denied_overlap}")

    report = {
        "primary_strategy": "A_conservative",
        "approval_record": str(APPROVAL_PATH),
        "total_rows": sum(len(dfs[s]) for s in ("train", "validation", "test")),
        "disjointness_checks": disjoint,
        "splits": split_reports,
        "all_available_master_columns": all_parquet_cols,
        "verified_utc": datetime.now(timezone.utc).isoformat(),
    }
    return dfs, report


# ---------------------------------------------------------------------------
# Block D: Packaging Normalization + Train-Only TF-IDF + SVD(64) + StandardScaler
# ---------------------------------------------------------------------------
def normalize_packaging_text(val: Any) -> tuple[str, bool]:
    """Normalize packaging string, handling language prefixes (e.g. `fr:`) and missing/unknown values.

    Returns:
      (normalized_text, is_missing)
    """
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "", True
    s = unicodedata.normalize("NFC", str(val)).strip().lower()
    if not s or s == "unknown":
        return "", True

    # Strip 2-letter language/taxonomy prefixes (e.g. fr:, de:, es:, en:, nl:, it:)
    # while preserving meaningful material/type tokens.
    s = LANG_PREFIX_RE.sub("", s)
    # Replace commas, hyphens, underscores, and slashes with spaces for clean tokenization
    s = re.sub(r"[,/_-]+", " ", s)
    s = " ".join(s.split())
    if not s or s == "unknown":
        return "", True
    return s, False


def build_block_d_packaging(
    dfs: dict[str, pd.DataFrame],
    *,
    n_components: int = PACKAGING_SVD_COMPONENTS,
    random_state: int = PACKAGING_SVD_RANDOM_STATE,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]:
    """Build Block D: normalized packaging TF-IDF + train-only SVD(64) + train-only StandardScaler."""
    t0 = time.perf_counter()
    norm_texts: dict[str, list[str]] = {}
    missing_masks: dict[str, np.ndarray] = {}
    split_stats: dict[str, Any] = {}

    for sp in ("train", "validation", "test"):
        raw_vals = dfs[sp][PACKAGING_COL].tolist()
        n_rows = len(raw_vals)
        raw_non_empty = 0
        raw_fr_count = 0
        raw_literal_unknown = 0
        norm_list: list[str] = []
        miss_list: list[bool] = []

        for rv in raw_vals:
            rs = "" if rv is None or (isinstance(rv, float) and np.isnan(rv)) else str(rv).strip()
            if rs:
                raw_non_empty += 1
            if "fr:" in rs.lower():
                raw_fr_count += 1
            if rs.lower() == "unknown":
                raw_literal_unknown += 1
            nt, is_miss = normalize_packaging_text(rv)
            norm_list.append(nt)
            miss_list.append(is_miss)

        norm_texts[sp] = norm_list
        missing_masks[sp] = np.array(miss_list, dtype=bool)
        n_miss = int(missing_masks[sp].sum())
        split_stats[sp] = {
            "n_rows": n_rows,
            "raw_non_empty_count": raw_non_empty,
            "raw_coverage_pct": round(100.0 * raw_non_empty / n_rows, 4),
            "raw_fr_prefix_count": raw_fr_count,
            "raw_fr_prefix_pct": round(100.0 * raw_fr_count / n_rows, 4),
            "raw_literal_unknown_count": raw_literal_unknown,
            "normalized_missing_count": n_miss,
            "normalized_missing_pct": round(100.0 * n_miss / n_rows, 4),
            "normalized_coverage_pct": round(100.0 * (n_rows - n_miss) / n_rows, 4),
            "unique_normalized_strings": len(set(norm_list)),
        }

    all_norm = norm_texts["train"] + norm_texts["validation"] + norm_texts["test"]
    vec = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        min_df=2,
        max_df=1.0,
        sublinear_tf=True,
        strip_accents=None,
        lowercase=True,
        dtype=np.float64,
    )
    X_tr_tfidf = vec.fit_transform(norm_texts["train"])
    X_va_tfidf = vec.transform(norm_texts["validation"])
    X_te_tfidf = vec.transform(norm_texts["test"])

    vocab_size = int(X_tr_tfidf.shape[1])
    if vocab_size <= n_components:
        raise RuntimeError(f"Packaging TF-IDF vocab size ({vocab_size}) too small for SVD({n_components}).")

    svd = TruncatedSVD(n_components=n_components, random_state=random_state)
    X_tr_svd = svd.fit_transform(X_tr_tfidf).astype(np.float32)
    X_va_svd = svd.transform(X_va_tfidf).astype(np.float32)
    X_te_svd = svd.transform(X_te_tfidf).astype(np.float32)

    raw_svd_stats = block_scale_stats(X_tr_svd)

    scaler = StandardScaler()
    X_tr_scaled = scaler.fit_transform(X_tr_svd).astype(np.float32)
    X_va_scaled = scaler.transform(X_va_svd).astype(np.float32)
    X_te_scaled = scaler.transform(X_te_svd).astype(np.float32)

    scaled_stats = block_scale_stats(X_tr_scaled)
    evr = svd.explained_variance_ratio_.astype(np.float64)

    block_d = {"train": X_tr_scaled, "validation": X_va_scaled, "test": X_te_scaled}
    report = {
        "source_column": PACKAGING_COL,
        "normalization_procedure": "Unicode NFC, lowercase, strip 2-letter taxonomy prefixes (e.g., fr:, de:, es:), replace [,/_-]+ with space, map empty or 'unknown' to missing ('')",
        "fit_split": "train",
        "fitted_on_train_only": True,
        "split_stats": split_stats,
        "total_unique_normalized_strings": len(set(all_norm)),
        "tfidf_params": {
            "analyzer": "word",
            "ngram_range": [1, 2],
            "min_df": 2,
            "max_df": 1.0,
            "sublinear_tf": True,
            "strip_accents": None,
            "lowercase": True,
        },
        "tfidf_vocab_size": vocab_size,
        "svd_n_components": n_components,
        "svd_random_state": random_state,
        "explained_variance_ratio_top10": [round(float(x), 6) for x in evr[:10]],
        "cumulative_explained_variance": round(float(np.sum(evr)), 6),
        "train_svd_raw_scale_stats": raw_svd_stats,
        "train_svd_standardized_scale_stats": scaled_stats,
        "build_sec": round(time.perf_counter() - t0, 3),
    }
    return block_d, missing_masks, report


# ---------------------------------------------------------------------------
# Block E: Verified Phase 1 NutritionPreprocessor Reuse (18-d)
# ---------------------------------------------------------------------------
def load_and_verify_block_e_nutrition(
    dfs: dict[str, pd.DataFrame],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]:
    """Verify Phase 1 NutritionPreprocessor provenance and transform train/val/test."""
    t0 = time.perf_counter()
    if not NUTRITION_PREP_PATH.exists() or not NUTRITION_META_PATH.exists():
        raise RuntimeError("Phase 1 nutrition preprocessor artifacts missing.")

    meta = json.loads(NUTRITION_META_PATH.read_text())
    prep = joblib.load(NUTRITION_PREP_PATH)

    # Verification 1: fit_split == "train"
    if meta.get("fit_split") != "train" or prep.fit_meta.get("fit_split") != "train":
        raise RuntimeError(f"NutritionPreprocessor fit_split != 'train': {meta.get('fit_split')}")
    # Verification 2: train row count & train_row_ids_sha256 match approved train split
    tr_rids = sorted(int(x) for x in dfs["train"]["row_id"].tolist())
    expected_rids_sha = hashlib.sha256(",".join(map(str, tr_rids)).encode("utf-8")).hexdigest()
    if meta.get("n_fit_rows") != EXPECTED_SPLIT_ROWS["train"]:
        raise RuntimeError(f"NutritionPreprocessor n_fit_rows mismatch: {meta.get('n_fit_rows')}")
    if meta.get("train_row_ids_sha256") != expected_rids_sha:
        raise RuntimeError(
            f"NutritionPreprocessor train_row_ids_sha256 mismatch: {meta.get('train_row_ids_sha256')} != {expected_rids_sha}"
        )
    # Verification 3: target_used is False
    if meta.get("target_used") is not False:
        raise RuntimeError(f"NutritionPreprocessor target_used is not False: {meta.get('target_used')}")
    # Verification 4: columns match approved master
    if meta.get("validated_columns") != NUTRITION_VALIDATED_COLS:
        raise RuntimeError(f"Validated columns mismatch: {meta.get('validated_columns')}")
    if meta.get("missing_indicator_columns") != NUTRITION_MISSING_COLS:
        raise RuntimeError(f"Missing indicator columns mismatch: {meta.get('missing_indicator_columns')}")

    nut_cols = NUTRITION_VALIDATED_COLS + NUTRITION_MISSING_COLS
    block_e: dict[str, np.ndarray] = {}
    core4_missing_masks: dict[str, np.ndarray] = {}
    fiber_missing_masks: dict[str, np.ndarray] = {}
    missing_stats: dict[str, Any] = {}

    for sp in ("train", "validation", "test"):
        df_sub = dfs[sp][nut_cols]
        arr = prep.transform(df_sub).astype(np.float32)
        if arr.shape != (len(dfs[sp]), 18):
            raise RuntimeError(f"Nutrition block shape mismatch on {sp}: {arr.shape}")
        if not np.isfinite(arr).all():
            raise RuntimeError(f"Non-finite values in nutrition block on {sp}")
        block_e[sp] = arr

        c4_mask = dfs[sp][CORE_NUTRITION_MISSING_COLS].astype(bool).all(axis=1).to_numpy()
        fib_mask = dfs[sp]["fiber_100g_missing"].astype(bool).to_numpy()
        core4_missing_masks[sp] = c4_mask
        fiber_missing_masks[sp] = fib_mask

        per_col_miss = {
            c: {
                "count": int(dfs[sp][c].astype(bool).sum()),
                "pct": round(100.0 * float(dfs[sp][c].astype(bool).mean()), 4),
            }
            for c in NUTRITION_MISSING_COLS
        }
        missing_stats[sp] = {
            "n_rows": len(dfs[sp]),
            "all4_core_missing_count": int(c4_mask.sum()),
            "all4_core_missing_pct": round(100.0 * float(c4_mask.mean()), 4),
            "fiber_missing_count": int(fib_mask.sum()),
            "fiber_missing_pct": round(100.0 * float(fib_mask.mean()), 4),
            "per_column_missing": per_col_miss,
        }

    # Audit train scale stats for numerical sub-block (0:9), flags sub-block (9:18), and combined (0:18)
    tr_num = block_e["train"][:, :9]
    tr_flg = block_e["train"][:, 9:]
    report = {
        "reused_phase1_preprocessor": True,
        "preprocessor_path": str(NUTRITION_PREP_PATH),
        "meta_path": str(NUTRITION_META_PATH),
        "verification": {
            "fit_split": meta["fit_split"],
            "n_fit_rows": meta["n_fit_rows"],
            "train_row_ids_sha256_expected": expected_rids_sha,
            "train_row_ids_sha256_recorded": meta["train_row_ids_sha256"],
            "train_row_ids_hash_match": True,
            "target_used": meta["target_used"],
            "columns_match_approved_master": True,
        },
        "validated_columns": NUTRITION_VALIDATED_COLS,
        "missing_indicator_columns": NUTRITION_MISSING_COLS,
        "n_numerical_features": 9,
        "n_missingness_flags": 9,
        "final_dim": 18,
        "missingness_stats": missing_stats,
        "train_scale_stats_combined_18d": block_scale_stats(block_e["train"]),
        "train_scale_stats_numerical_9d": block_scale_stats(tr_num),
        "train_scale_stats_flags_9d": block_scale_stats(tr_flg),
        "train_per_feature_mean": [round(float(x), 6) for x in block_e["train"].mean(axis=0)],
        "train_per_feature_std": [round(float(x), 6) for x in block_e["train"].std(axis=0)],
        "build_sec": round(time.perf_counter() - t0, 3),
    }
    return block_e, core4_missing_masks, fiber_missing_masks, report


# ---------------------------------------------------------------------------
# Block F: Train-Only `main_category_en` One-Hot Representation (Unscaled)
# ---------------------------------------------------------------------------
def normalize_category_val(val: Any) -> tuple[str, bool]:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "missing", True
    s = unicodedata.normalize("NFC", str(val)).strip()
    if not s:
        return "missing", True
    return s, False


def build_block_f_category(
    dfs: dict[str, pd.DataFrame],
    *,
    min_train_freq: int = CATEGORY_MIN_TRAIN_FREQ,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]:
    """Build deterministic train-only one-hot encoding for `main_category_en`."""
    t0 = time.perf_counter()
    norm_cats: dict[str, list[str]] = {}
    missing_masks: dict[str, np.ndarray] = {}

    for sp in ("train", "validation", "test"):
        vals: list[str] = []
        miss: list[bool] = []
        for raw in dfs[sp][CATEGORY_COL].tolist():
            c, is_m = normalize_category_val(raw)
            vals.append(c)
            miss.append(is_m)
        norm_cats[sp] = vals
        missing_masks[sp] = np.array(miss, dtype=bool)

    # Count non-missing categories using TRAINING rows ONLY
    train_non_missing = [c for c, m in zip(norm_cats["train"], missing_masks["train"]) if not m]
    train_counts = Counter(train_non_missing)
    retained_cats = sorted([c for c, cnt in train_counts.items() if cnt >= min_train_freq])
    other_cats_train = sorted([c for c, cnt in train_counts.items() if cnt < min_train_freq])
    retained_set = set(retained_cats)
    all_train_cat_set = set(train_counts.keys())

    # Deterministic column order: [retained_cats (sorted) | "__OTHER__" | "__MISSING__"]
    vocab = [*retained_cats, "__OTHER__", "__MISSING__"]
    cat_to_idx = {c: i for i, c in enumerate(vocab)}
    other_idx = cat_to_idx["__OTHER__"]
    missing_idx = cat_to_idx["__MISSING__"]
    dim = len(vocab)

    block_f: dict[str, np.ndarray] = {}
    split_stats: dict[str, Any] = {}
    for sp in ("train", "validation", "test"):
        n = len(norm_cats[sp])
        mat = np.zeros((n, dim), dtype=np.float32)
        n_retained_rows = 0
        n_other_rows = 0
        n_missing_rows = 0
        unseen_cat_set: set[str] = set()
        n_unseen_rows = 0

        for i, (c, is_m) in enumerate(zip(norm_cats[sp], missing_masks[sp])):
            if is_m:
                mat[i, missing_idx] = 1.0
                n_missing_rows += 1
            elif c in retained_set:
                mat[i, cat_to_idx[c]] = 1.0
                n_retained_rows += 1
            else:
                mat[i, other_idx] = 1.0
                n_other_rows += 1
                if sp != "train" and c not in all_train_cat_set:
                    unseen_cat_set.add(c)
                    n_unseen_rows += 1

        block_f[sp] = mat
        split_stats[sp] = {
            "n_rows": n,
            "unique_non_missing_categories": len(set(c for c, m in zip(norm_cats[sp], missing_masks[sp]) if not m)),
            "retained_category_rows": n_retained_rows,
            "retained_category_rows_pct": round(100.0 * n_retained_rows / n, 4),
            "mapped_to_other_rows": n_other_rows,
            "mapped_to_other_rows_pct": round(100.0 * n_other_rows / n, 4),
            "missing_category_rows": n_missing_rows,
            "missing_category_rows_pct": round(100.0 * n_missing_rows / n, 4),
            "unseen_category_types_not_in_train": len(unseen_cat_set) if sp != "train" else 0,
            "unseen_category_rows_not_in_train": n_unseen_rows if sp != "train" else 0,
        }

    report = {
        "source_column": CATEGORY_COL,
        "categories_en_excluded": True,
        "fit_split": "train",
        "fitted_on_train_only": True,
        "min_train_freq": min_train_freq,
        "train_categories_before_filtering": len(train_counts),
        "retained_categories_count": len(retained_cats),
        "train_categories_mapped_to_other_count": len(other_cats_train),
        "final_one_hot_dim": dim,
        "column_order_description": f"[{len(retained_cats)} retained categories (sorted) | '__OTHER__' | '__MISSING__']",
        "scaling_approach": "Unscaled binary one-hot (0.0/1.0); no arbitrary rescaling applied. Each row has exact L2 norm = 1.0.",
        "split_stats": split_stats,
        "train_scale_stats": block_scale_stats(block_f["train"]),
        "zero_prevalence_train_pct": round(100.0 * float(np.mean(block_f["train"] == 0.0)), 4),
        "build_sec": round(time.perf_counter() - t0, 3),
    }
    return block_f, missing_masks, report


# ---------------------------------------------------------------------------
# Category-Only Majority Lookup Baseline (Approved Split, Train-Only)
# ---------------------------------------------------------------------------
def run_category_only_baseline(
    dfs: dict[str, pd.DataFrame],
    y_by_sp: dict[str, np.ndarray],
    unseen_mask: np.ndarray,
    out_dir: Path,
) -> dict[str, Any]:
    """Fit deterministic train-only `main_category_en` -> majority Eco-Grade lookup."""
    out_dir.mkdir(parents=True, exist_ok=True)
    y_tr = y_by_sp["train"]
    global_counts = Counter(y_tr.tolist())
    # Deterministic tie-breaking: global train class frequency desc, then ordinal index asc
    tie_break_order = sorted(range(len(CLASSES)), key=lambda c: (-global_counts[c], c))
    global_majority = tie_break_order[0]

    # Build category -> class counts strictly on training rows
    cat_grade_counts: dict[str, Counter] = {}
    for raw_cat, y_val in zip(dfs["train"][CATEGORY_COL].tolist(), y_tr.tolist()):
        cat, is_m = normalize_category_val(raw_cat)
        if not is_m:
            if cat not in cat_grade_counts:
                cat_grade_counts[cat] = Counter()
            cat_grade_counts[cat][y_val] += 1

    # Assign majority class with deterministic tie-breaking + empirical class distribution for probs
    cat_to_pred: dict[str, int] = {}
    cat_to_probs: dict[str, np.ndarray] = {}
    n_ties_broken = 0
    for cat, cnts in cat_grade_counts.items():
        max_cnt = max(cnts.values())
        tied = [c for c, v in cnts.items() if v == max_cnt]
        if len(tied) > 1:
            n_ties_broken += 1
        chosen = sorted(tied, key=lambda c: (-global_counts[c], c))[0]
        cat_to_pred[cat] = chosen
        p = np.zeros(len(CLASSES), dtype=np.float64)
        tot = float(sum(cnts.values()))
        for c, v in cnts.items():
            p[c] = v / tot
        p = np.clip(p, 1e-12, 1.0)
        p /= p.sum()
        cat_to_probs[cat] = p

    global_probs = np.array([global_counts[c] / len(y_tr) for c in range(len(CLASSES))], dtype=np.float64)
    global_probs = np.clip(global_probs, 1e-12, 1.0)
    global_probs /= global_probs.sum()

    def _predict_split(df_sp: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, int, int]:
        preds = np.empty(len(df_sp), dtype=np.int64)
        probs = np.empty((len(df_sp), len(CLASSES)), dtype=np.float64)
        n_seen_cat = 0
        n_fallback = 0
        for i, raw_cat in enumerate(df_sp[CATEGORY_COL].tolist()):
            cat, is_m = normalize_category_val(raw_cat)
            if (not is_m) and (cat in cat_to_pred):
                preds[i] = cat_to_pred[cat]
                probs[i] = cat_to_probs[cat]
                n_seen_cat += 1
            else:
                preds[i] = global_majority
                probs[i] = global_probs
                n_fallback += 1
        return preds, probs, n_seen_cat, n_fallback

    va_preds, va_probs, va_seen, va_fb = _predict_split(dfs["validation"])
    te_preds, te_probs, te_seen, te_fb = _predict_split(dfs["test"])

    y_va = y_by_sp["validation"]
    y_te = y_by_sp["test"]
    va_metrics = compute_all_metrics(y_va, va_preds, va_probs)
    te_metrics = compute_all_metrics(y_te, te_preds, te_probs)
    te_unseen_metrics = compute_all_metrics(y_te[unseen_mask], te_preds[unseen_mask], te_probs[unseen_mask])
    te_seen_metrics = compute_all_metrics(y_te[~unseen_mask], te_preds[~unseen_mask], te_probs[~unseen_mask])

    # Save test predictions parquet
    pred_df = pd.DataFrame({
        "row_id": dfs["test"]["row_id"].astype(np.int64).to_numpy(),
        "true_grade": [ORDINAL_TO_LABEL[int(y)] for y in y_te],
        "predicted_grade": [ORDINAL_TO_LABEL[int(p)] for p in te_preds],
        "true_ordinal": y_te.astype(np.int64),
        "predicted_ordinal": te_preds.astype(np.int64),
        **{col: te_probs[:, j] for j, col in enumerate(PROB_COLS)},
        "model_id": "Category_Only_Majority_Lookup_Approved_Split",
    })
    pred_df.to_parquet(out_dir / "category_only_test_predictions.parquet", index=False)

    result = {
        "model_id": "Category_Only_Majority_Lookup_Approved_Split",
        "source_column": CATEGORY_COL,
        "fit_split": "train",
        "historical_legacy_reference_note": "Phase 1 legacy split reference was ~48.6% accuracy; NOT directly comparable to approved Strategy A split.",
        "tie_breaking_rule": "Global training class frequency descending, then ordinal class index ascending (a-plus -> f).",
        "fallback_grade": ORDINAL_TO_LABEL[global_majority],
        "fallback_ordinal": int(global_majority),
        "train_categories_mapped": len(cat_to_pred),
        "train_ties_broken": n_ties_broken,
        "validation_coverage": {"seen_category_rows": va_seen, "fallback_rows": va_fb, "n_rows": len(y_va)},
        "test_coverage": {"seen_category_rows": te_seen, "fallback_rows": te_fb, "n_rows": len(y_te)},
        "validation_metrics": va_metrics,
        "full_test_metrics": te_metrics,
        "canonical_unseen_test_metrics": te_unseen_metrics,
        "seen_plus_empty_test_metrics": te_seen_metrics,
        "test_preds": te_preds,
        "test_probs": te_probs,
    }
    json_safe = {k: v for k, v in result.items() if k not in ("test_preds", "test_probs")}
    (out_dir / "category_only_baseline_metrics.json").write_text(json.dumps(json_safe, indent=2))
    return result


# ---------------------------------------------------------------------------
# Data-Quality, Allow-List, Deny-List & Leakage Audit (Pre-Training)
# ---------------------------------------------------------------------------
def build_feature_and_leakage_audit(
    dfs: dict[str, pd.DataFrame],
    split_report: dict[str, Any],
    block_c_report: dict[str, Any],
    block_d_report: dict[str, Any],
    block_e_report: dict[str, Any],
    block_f_report: dict[str, Any],
    X_train_final: np.ndarray,
    block_slices: dict[str, tuple[int, int]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build explicit allow/deny-list and per-column feature provenance audit before training."""
    all_cols = split_report["all_available_master_columns"]
    allowed_set = set(ALLOWED_INPUT_COLUMNS)
    denied_present = sorted([c for c in all_cols if c in set(EXPLICIT_DENY_LIST)])
    other_excluded = sorted([c for c in all_cols if c not in allowed_set and c not in set(EXPLICIT_DENY_LIST)])

    allow_deny = {
        "experiment_id": EXPERIMENT_ID,
        "model_id": MODEL_ID,
        "allowed_input_columns": list(ALLOWED_INPUT_COLUMNS),
        "allowed_input_count": len(ALLOWED_INPUT_COLUMNS),
        "explicit_deny_list": list(EXPLICIT_DENY_LIST),
        "denied_columns_present_in_master_and_excluded": denied_present,
        "other_non_selected_master_columns_excluded": other_excluded,
        "target_column_supervised_only": TARGET_COLUMN,
        "categories_en_excluded": "categories_en" not in allowed_set,
        "labels_en_excluded": "labels_en" not in allowed_set,
        "audit_passed_zero_denied_in_inputs": len(allowed_set & set(EXPLICIT_DENY_LIST)) == 0,
        "final_feature_matrix_shape_train": list(X_train_final.shape),
        "block_slices": {k: [int(v[0]), int(v[1])] for k, v in block_slices.items()},
    }

    df_tr = dfs["train"]
    n_tr = len(df_tr)
    entries: list[dict[str, Any]] = [
        {
            "source_column": "product_name_normalized",
            "feature_group": "A_product_name",
            "dtype": str(df_tr["product_name_normalized"].dtype),
            "missing_pct_train": round(100.0 * float((df_tr["product_name_normalized"].fillna("").astype(str).str.strip() == "").mean()), 4),
            "unique_count_train": int(df_tr["product_name_normalized"].nunique()),
            "transformation": "Joined-text LaBSE (Block A, 768-d, frozen) + 4-block TF-IDF word/char -> train TruncatedSVD(256) + train StandardScaler (Block C)",
            "is_learned": True,
            "fit_split": "train",
            "evidence_of_train_only_fit": "TF-IDF, TruncatedSVD(256), and StandardScaler fitted on train split only; LaBSE encoder frozen.",
            "final_dim_contribution": "Shared in Block A (768) and Block C (256)",
        },
        {
            "source_column": "ingredients_normalized",
            "feature_group": "B_ingredients",
            "dtype": str(df_tr["ingredients_normalized"].dtype),
            "missing_pct_train": round(100.0 * float((df_tr["ingredients_normalized"].fillna("").astype(str).str.strip() == "").mean()), 4),
            "unique_count_train": int(df_tr["ingredients_normalized"].nunique()),
            "transformation": "Joined-text LaBSE (Block A) + M6-F 1/i position-weighted ingredient LaBSE pooling (Block B, 768-d) + 4-block TF-IDF/SVD (Block C)",
            "is_learned": True,
            "fit_split": "train",
            "evidence_of_train_only_fit": "TF-IDF, TruncatedSVD(256), and StandardScaler fitted on train split only; LaBSE encoder frozen.",
            "final_dim_contribution": "Shared in Block A (768), Block B (768), and Block C (256)",
        },
        {
            "source_column": PACKAGING_COL,
            "feature_group": "C_packaging",
            "dtype": str(df_tr[PACKAGING_COL].dtype),
            "missing_pct_train": block_d_report["split_stats"]["train"]["normalized_missing_pct"],
            "unique_count_train": block_d_report["split_stats"]["train"]["unique_normalized_strings"],
            "transformation": "Prefix-cleaned normalization -> train TfidfVectorizer(1,2) -> train TruncatedSVD(64) -> train StandardScaler (Block D)",
            "is_learned": True,
            "fit_split": "train",
            "evidence_of_train_only_fit": "Vectorizer, SVD(64), and StandardScaler fit_transform called strictly on train; transform only on val/test.",
            "final_dim_contribution": PACKAGING_SVD_COMPONENTS,
        },
        {
            "source_column": CATEGORY_COL,
            "feature_group": "E_category",
            "dtype": str(df_tr[CATEGORY_COL].dtype),
            "missing_pct_train": block_f_report["split_stats"]["train"]["missing_category_rows_pct"],
            "unique_count_train": block_f_report["train_categories_before_filtering"],
            "transformation": f"Train-only freq >= {CATEGORY_MIN_TRAIN_FREQ} one-hot + __OTHER__ + __MISSING__ (Block F, unscaled)",
            "is_learned": True,
            "fit_split": "train",
            "evidence_of_train_only_fit": "Category vocabulary counted exclusively on train split; unseen val/test categories mapped to __OTHER__.",
            "final_dim_contribution": block_f_report["final_one_hot_dim"],
        },
    ]

    for vcol, mcol in zip(NUTRITION_VALIDATED_COLS, NUTRITION_MISSING_COLS):
        entries.append({
            "source_column": f"{vcol} + {mcol}",
            "feature_group": "D_nutrition",
            "dtype": f"{df_tr[vcol].dtype} / {df_tr[mcol].dtype}",
            "missing_pct_train": block_e_report["missingness_stats"]["train"]["per_column_missing"][mcol]["pct"],
            "unique_count_train": int(df_tr[vcol].nunique(dropna=True)),
            "transformation": "Reused Phase 1 NutritionPreprocessor: train median imputer + train StandardScaler + binary missing flag (Block E)",
            "is_learned": True,
            "fit_split": "train",
            "evidence_of_train_only_fit": (
                f"Verified nutrition_preprocessor_meta.json fit_split='train', n_fit_rows={n_tr}, "
                f"train_row_ids_sha256={block_e_report['verification']['train_row_ids_sha256_recorded']} (exact match), target_used=False."
            ),
            "final_dim_contribution": 2,
        })

    feature_audit = {
        "experiment_id": EXPERIMENT_ID,
        "research_framing": "Metadata-assisted Eco-Grade prediction using formula-related inputs (packaging, nutrition, category).",
        "formula_shortcut_disclosure": [
            "main_category_en maps closely to Agribalyse product categories, which drive the base Eco-Score.",
            "packaging_model_text relates directly to the official Eco-Score packaging malus component.",
            "High accuracy gains from these blocks reflect formula-related metadata predictive signal, not independent LCA discovery.",
        ],
        "leakage_checks": {
            "nutrition_preprocessor_fit_split_train": True,
            "nutrition_preprocessor_train_hash_verified": True,
            "category_vocab_train_only": True,
            "packaging_tfidf_svd_scaler_train_only": True,
            "text_tfidf_svd_scaler_train_only": True,
            "zero_prohibited_columns_entered_model": True,
            "categories_en_excluded": True,
            "labels_en_excluded": True,
        },
        "columns": entries,
    }
    return allow_deny, feature_audit


# ---------------------------------------------------------------------------
# Subgroups & Paired Statistical Comparisons
# ---------------------------------------------------------------------------
def paired_mcnemar_e4a(
    y_true: np.ndarray,
    preds_a: np.ndarray,
    preds_b: np.ndarray,
    probs_a: np.ndarray,
    probs_b: np.ndarray,
) -> dict[str, Any]:
    """Compute paired McNemar exact test and metric deltas (model A minus comparator B)."""
    corr_a = preds_a == y_true
    corr_b = preds_b == y_true
    n01 = int(np.sum((~corr_a) & corr_b))  # A wrong, B right
    n10 = int(np.sum(corr_a & (~corr_b)))  # A right, B wrong
    n_disc = n01 + n10
    p_val = float(binomtest(min(n01, n10), n_disc, 0.5).pvalue) if n_disc > 0 else 1.0
    m_a = compute_all_metrics(y_true, preds_a, probs_a)
    m_b = compute_all_metrics(y_true, preds_b, probs_b)
    return {
        "n_samples": int(len(y_true)),
        "e4_a_exact_accuracy": round(m_a["exact_accuracy"], 6),
        "comparator_exact_accuracy": round(m_b["exact_accuracy"], 6),
        "delta_exact_accuracy_pp": round(100.0 * (m_a["exact_accuracy"] - m_b["exact_accuracy"]), 4),
        "n_e4a_right_comp_wrong": n10,
        "n_e4a_wrong_comp_right": n01,
        "n_discordant": n_disc,
        "mcnemar_raw_p": p_val,
        "delta_adjacent_pp": round(100.0 * (m_a["adjacent_accuracy_pm1"] - m_b["adjacent_accuracy_pm1"]), 4),
        "delta_three_tier_pp": round(100.0 * (m_a["three_tier_accuracy"] - m_b["three_tier_accuracy"]), 4),
        "delta_macro_f1": round(m_a["macro_f1"] - m_b["macro_f1"], 6),
        "delta_mae": round(m_a["ordinal_mae"] - m_b["ordinal_mae"], 6),
        "delta_qwk": round(m_a["qwk"] - m_b["qwk"], 6),
        "comparator_metrics": {
            "exact_accuracy": m_b["exact_accuracy"],
            "adjacent_accuracy_pm1": m_b["adjacent_accuracy_pm1"],
            "three_tier_accuracy": m_b["three_tier_accuracy"],
            "macro_f1": m_b["macro_f1"],
            "ordinal_mae": m_b["ordinal_mae"],
            "qwk": m_b["qwk"],
            "multiclass_log_loss": m_b["multiclass_log_loss"],
            "multiclass_brier_score": m_b["multiclass_brier_score"],
            "ece": m_b["ece"],
        },
    }


def compute_subgroup_metrics_pair(
    name: str,
    mask: np.ndarray,
    y_test: np.ndarray,
    e4a_preds: np.ndarray,
    e4a_probs: np.ndarray,
    e3m4_preds: np.ndarray,
    e3m4_probs: np.ndarray,
    definition: str,
) -> dict[str, Any]:
    n = int(mask.sum())
    descriptive_only = n < 50
    if n == 0:
        return {
            "subgroup": name,
            "definition": definition,
            "n_samples": 0,
            "descriptive_only": True,
            "e4_a": None,
            "e3_m4": None,
            "delta_exact_accuracy_pp": None,
        }
    m_e4a = compute_all_metrics(y_test[mask], e4a_preds[mask], e4a_probs[mask])
    m_e3m4 = compute_all_metrics(y_test[mask], e3m4_preds[mask], e3m4_probs[mask])
    return {
        "subgroup": name,
        "definition": definition,
        "n_samples": n,
        "descriptive_only": descriptive_only,
        "e4_a": {
            "exact_accuracy": m_e4a["exact_accuracy"],
            "adjacent_accuracy_pm1": m_e4a["adjacent_accuracy_pm1"],
            "three_tier_accuracy": m_e4a["three_tier_accuracy"],
            "macro_f1": m_e4a["macro_f1"],
            "ordinal_mae": m_e4a["ordinal_mae"],
            "qwk": m_e4a["qwk"],
            "multiclass_log_loss": m_e4a["multiclass_log_loss"],
            "ece": m_e4a["ece"],
        },
        "e3_m4": {
            "exact_accuracy": m_e3m4["exact_accuracy"],
            "adjacent_accuracy_pm1": m_e3m4["adjacent_accuracy_pm1"],
            "three_tier_accuracy": m_e3m4["three_tier_accuracy"],
            "macro_f1": m_e3m4["macro_f1"],
            "ordinal_mae": m_e3m4["ordinal_mae"],
            "qwk": m_e3m4["qwk"],
            "multiclass_log_loss": m_e3m4["multiclass_log_loss"],
            "ece": m_e3m4["ece"],
        },
        "delta_exact_accuracy_pp": round(100.0 * (m_e4a["exact_accuracy"] - m_e3m4["exact_accuracy"]), 4),
        "delta_macro_f1": round(m_e4a["macro_f1"] - m_e3m4["macro_f1"], 6),
    }


def save_predictions_e4a(
    df_split: pd.DataFrame,
    y_true: np.ndarray,
    probs: np.ndarray,
    *,
    split_name: str,
    seed_label: str,
    out_parquet: Path,
    out_csv: Path | None = None,
) -> None:
    preds = np.argmax(probs, axis=1)
    data: dict[str, Any] = {
        "row_id": df_split["row_id"].astype(np.int64).to_numpy(),
        "true_grade": [ORDINAL_TO_LABEL[int(y)] for y in y_true],
        "predicted_grade": [ORDINAL_TO_LABEL[int(p)] for p in preds],
        "true_ordinal": y_true.astype(np.int64),
        "predicted_ordinal": preds.astype(np.int64),
    }
    for j, col in enumerate(PROB_COLS):
        data[col] = probs[:, j].astype(np.float64)
    data["max_prob"] = np.max(probs, axis=1).astype(np.float64)
    data["seed"] = seed_label
    data["split"] = split_name
    data["model_id"] = MODEL_ID
    out_df = pd.DataFrame(data)
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(out_parquet, index=False)
    if out_csv is not None:
        out_df.to_csv(out_csv, index=False)


# ---------------------------------------------------------------------------
# Seed-0 Validation-Only Feature-Group Ablation (Separate 30-Min Budget)
# ---------------------------------------------------------------------------
def run_seed0_validation_ablation(
    blocks: dict[str, dict[str, np.ndarray]],
    y_tr: np.ndarray,
    y_va: np.ndarray,
    device: str,
    budget_sec: float = ABLATION_BUDGET_SEC,
) -> dict[str, Any]:
    """Run all 8 required seed-0 validation-only feature-group ablation configs."""
    t_start = time.perf_counter()
    configs = [
        ("1_e3_m4_baseline", "E3 M4 baseline", ["A", "B", "C"]),
        ("2_e3_m4_plus_packaging", "E3 M4 + packaging", ["A", "B", "C", "D"]),
        ("3_e3_m4_plus_nutrition", "E3 M4 + nutrition", ["A", "B", "C", "E"]),
        ("4_e3_m4_plus_category", "E3 M4 + category", ["A", "B", "C", "F"]),
        ("5_e4a_minus_packaging", "Full E4-A minus packaging", ["A", "B", "C", "E", "F"]),
        ("6_e4a_minus_nutrition", "Full E4-A minus nutrition", ["A", "B", "C", "D", "F"]),
        ("7_e4a_minus_category", "Full E4-A minus category", ["A", "B", "C", "D", "E"]),
        ("8_full_e4a", "Full E4-A", ["A", "B", "C", "D", "E", "F"]),
    ]

    completed_rows: list[dict[str, Any]] = []
    incomplete_configs: list[str] = []

    for cid, label, blist in configs:
        elapsed = time.perf_counter() - t_start
        if elapsed >= budget_sec:
            incomplete_configs.append(label)
            continue

        X_tr = np.concatenate([blocks[b]["train"] for b in blist], axis=1).astype(np.float32)
        X_va = np.concatenate([blocks[b]["validation"] for b in blist], axis=1).astype(np.float32)

        model, tr_info = train_single_seed(X_tr, y_tr, X_va, y_va, seed=0, device=device)
        val_probs = predict_probs(model, X_va, device=device)
        val_preds = np.argmax(val_probs, axis=1)
        vm = compute_all_metrics(y_va, val_preds, val_probs)

        row = {
            "config_id": cid,
            "name": label,
            "blocks": blist,
            "in_dim": int(X_tr.shape[1]),
            "best_epoch": tr_info["best_epoch"],
            "stopped_epoch": tr_info["stopped_epoch"],
            "val_exact_accuracy": vm["exact_accuracy"],
            "val_adjacent_accuracy_pm1": vm["adjacent_accuracy_pm1"],
            "val_three_tier_accuracy": vm["three_tier_accuracy"],
            "val_macro_f1": vm["macro_f1"],
            "val_ordinal_mae": vm["ordinal_mae"],
            "val_qwk": vm["qwk"],
            "val_multiclass_log_loss": vm["multiclass_log_loss"],
            "fit_sec": tr_info["fit_sec"],
        }
        completed_rows.append(row)
        print(
            f"  [Ablation] {label} ({X_tr.shape[1]}-d): "
            f"val_acc={vm['exact_accuracy']*100:.2f}%, val_macro_f1={vm['macro_f1']:.4f}, "
            f"val_qwk={vm['qwk']:.4f}, fit={tr_info['fit_sec']:.2f}s."
        )

    total_sec = time.perf_counter() - t_start
    return {
        "evaluation_split": "validation_only",
        "test_set_used": False,
        "seed": 0,
        "budget_sec": budget_sec,
        "elapsed_sec": round(total_sec, 3),
        "all_8_completed": len(incomplete_configs) == 0,
        "completed_count": len(completed_rows),
        "incomplete_configs": incomplete_configs,
        "results": completed_rows,
    }


# ---------------------------------------------------------------------------
# Markdown Report Generator
# ---------------------------------------------------------------------------
def write_e4a_report(summary: dict[str, Any], out_path: Path) -> None:
    k = summary["k_completed_of_5"]
    ens_label = f"{k}-of-5 Seed Probability Ensemble" if k < 5 else "5-Seed Probability Ensemble"
    ens_m = summary["ensemble_test_metrics"]
    cis = summary["ensemble_bootstrap_cis"]
    cat_base = summary["category_only_baseline"]
    comps = summary["comparisons"]
    subgroups = summary["subgroups"]
    abl = summary["seed0_validation_ablation"]
    scale = summary["feature_scale_audit"]
    rt = summary["runtime_report"]

    def _ci(key: str, pct: bool = False) -> str:
        pt = ens_m[key]
        c = cis[key]
        if pct:
            return f"{pt*100:.2f}% [{c['ci_95_low']*100:.2f}%, {c['ci_95_high']*100:.2f}%]"
        return f"{pt:.4f} [{c['ci_95_low']:.4f}, {c['ci_95_high']:.4f}]"

    lines: list[str] = [
        "# Phase 2A — E4-A: Complete Multi-Feature Eco-Grade Prediction Using E3 M4 (Without Stage 1)",
        "",
        "> **Research Framing:** E4-A is **metadata-assisted Eco-Grade prediction using formula-related inputs**. Packaging and category are directly related to inputs used in the official Open Food Facts Eco-Score calculation (Agribalyse base category score and packaging malus). High predictive accuracy does **not** constitute independent estimation of environmental impact or lifecycle assessment (LCA).",
        "",
        "## 1. Executive Summary",
        f"- **Model:** `{MODEL_ID}` (`{summary['config']['architecture']['in_dim']}-d -> 512 -> 256 -> 7`, ReLU, Dropout `0.4`, CrossEntropyLoss, unchanged E3 M4 architecture & training protocol).",
        f"- **Completed Seeds:** `{k}/5` (`{summary['completed_seeds']}`), reported as **{ens_label}**.",
        f"- **Full Test (`n=6,826`) Ensemble:** Exact Acc **{_ci('exact_accuracy', True)}**, Adj ±1 **{_ci('adjacent_accuracy_pm1', True)}**, 3-Tier **{_ci('three_tier_accuracy', True)}**, Macro-F1 **{_ci('macro_f1')}**, Weighted-F1 **`{ens_m['weighted_f1']:.4f}`**, MAE **{_ci('ordinal_mae')}**, QWK **`{ens_m['qwk']:.4f}`**, Off-by-≥2 **`{ens_m['off_by_2_or_more_pct']:.2f}%`**, Log Loss **{_ci('multiclass_log_loss')}**, Brier **{_ci('multiclass_brier_score')}**, ECE **{_ci('ece')}**.",
        f"- **Side-by-Side Full Test (`n=6,826`):** Category-Only Lookup `{cat_base['full_test_metrics']['exact_accuracy']*100:.2f}%` | E3 M4 (5-Seed) `{comps['full_test_family'][0]['comparator_exact_accuracy']*100:.2f}%` | **E4-A ({k}-Seed) `{ens_m['exact_accuracy']*100:.2f}%`** (Δ vs E3 M4: `{comps['full_test_family'][0]['delta_exact_accuracy_pp']:+.2f} pp`, Holm p = `{comps['full_test_family'][0]['mcnemar_holm_p']:.3e}`).",
        f"- **Side-by-Side Canonical Unseen (`n=4,650`):** Category-Only Lookup `{cat_base['canonical_unseen_test_metrics']['exact_accuracy']*100:.2f}%` | E3 M4 (5-Seed) `{comps['canonical_unseen_family'][0]['comparator_exact_accuracy']*100:.2f}%` | **E4-A ({k}-Seed) `{subgroups[1]['e4_a']['exact_accuracy']*100:.2f}%`** (Δ vs E3 M4: `{comps['canonical_unseen_family'][0]['delta_exact_accuracy_pp']:+.2f} pp`, Holm p = `{comps['canonical_unseen_family'][0]['mcnemar_holm_p']:.3e}`).",
        "",
        "## 2. Split Protection, Allow-List, Deny-List & Leakage Audit",
        f"- Approved Strategy A (`A_conservative`: `31,850` / `6,826` / `6,826` = `45,502`) SHA-256 hashes verified identically against `{APPROVAL_PATH}`.",
        f"- Permitted input columns ({len(ALLOWED_INPUT_COLUMNS)}): `{', '.join(ALLOWED_INPUT_COLUMNS)}`.",
        f"- Explicitly excluded / denied columns verified absent from model inputs: `labels_en`, `origins_en`, `manufacturing_places`, `nova_group`, `brands`, `nutriscore_grade`, `environmental_score_score`, `environmental_score_grade`, `categories_en`, `code`/barcode, and all provenance/grouping IDs.",
        f"- Phase 1 `NutritionPreprocessor` verified: `fit_split='train'`, `n_fit_rows=31850`, `train_row_ids_sha256={summary['block_e_nutrition']['verification']['train_row_ids_sha256_recorded']}` (exact match), `target_used=False`.",
        "",
        "## 3. Feature Blocks, Concatenation Order & Scale Audit (Train Split)",
        f"- **Concatenation Order:** `{scale['concat_order']}` -> **Total `{scale['final_dimension']}-d`**.",
        "",
        "| Block | Raw Dim | Final Dim | Mean | Std | Min | Max | L2 Norm Mean ± Std | Scaling / Notes |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for b in scale["blocks"]:
        st = b["final_stats"]
        lines.append(
            f"| {b['name']} | {b['raw_dim']} | {b['final_dim']} | {st['mean']:.5f} | {st['std']:.5f} | "
            f"{st['min']:.4f} | {st['max']:.4f} | {st['l2_norm_mean']:.4f} ± {st['l2_norm_std']:.4f} | {b['scaling_note']} |"
        )

    lines += [
        "",
        "## 4. Per-Seed Validation & Post-Freeze Test Results",
        "| Seed | Best Ep | Val Acc | Val Macro-F1 | Val QWK | Test Acc | Test Adj ±1 | Test 3-Tier | Test Macro-F1 | Test MAE | Test QWK | Test LogLoss | Fit (s) |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in summary["completed_seeds"]:
        tr_i = summary["per_seed_training"][str(s)]
        vm = summary["per_seed_validation_metrics"][str(s)]
        tm = summary["per_seed_test_metrics"][str(s)]
        lines.append(
            f"| {s} | {tr_i['best_epoch']} | {vm['exact_accuracy']*100:.2f}% | {vm['macro_f1']:.4f} | {vm['qwk']:.4f} | "
            f"{tm['exact_accuracy']*100:.2f}% | {tm['adjacent_accuracy_pm1']*100:.2f}% | {tm['three_tier_accuracy']*100:.2f}% | "
            f"{tm['macro_f1']:.4f} | {tm['ordinal_mae']:.4f} | {tm['qwk']:.4f} | {tm['multiclass_log_loss']:.4f} | {tr_i['fit_sec']:.2f} |"
        )

    lines += [
        "",
        f"## 5. Final Ensemble Per-Class Test Metrics ({ens_label})",
        "| Grade | Support | Precision | Recall | F1 |",
        "|---|---:|---:|---:|---:|",
    ]
    for cls in CLASSES:
        pc = ens_m["per_class"][cls]
        lines.append(f"| {pc['display']} | {pc['support']} | {pc['precision']:.4f} | {pc['recall']:.4f} | {pc['f1']:.4f} |")

    lines += [
        "",
        "## 6. Primary Statistical Comparisons (Paired McNemar + Separate Holm Corrections)",
        "### Full Test Family (`n=6,826`)",
        "| Comparison | Type | E4-A Acc | Comp Acc | Δ Acc (pp) | Δ Macro-F1 | Δ MAE | Δ QWK | Discordant (E4A✓ / Comp✓) | Raw p | Holm p | Sig (α=0.05) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---|",
    ]
    for r in comps["full_test_family"]:
        lines.append(
            f"| {r['label']} | `{r['comparison_type']}` | {r['e4_a_exact_accuracy']*100:.2f}% | {r['comparator_exact_accuracy']*100:.2f}% | "
            f"{r['delta_exact_accuracy_pp']:+.2f} | {r['delta_macro_f1']:+.4f} | {r['delta_mae']:+.4f} | {r['delta_qwk']:+.4f} | "
            f"{r['n_e4a_right_comp_wrong']} / {r['n_e4a_wrong_comp_right']} | {r['mcnemar_raw_p']:.3e} | {r['mcnemar_holm_p']:.3e} | {r['significant_holm_005']} |"
        )

    lines += [
        "",
        "### Canonical Unseen Product-Name Family (`n=4,650`)",
        "| Comparison | Type | E4-A Acc | Comp Acc | Δ Acc (pp) | Δ Macro-F1 | Δ MAE | Δ QWK | Discordant (E4A✓ / Comp✓) | Raw p | Holm p | Sig (α=0.05) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---|",
    ]
    for r in comps["canonical_unseen_family"]:
        lines.append(
            f"| {r['label']} | `{r['comparison_type']}` | {r['e4_a_exact_accuracy']*100:.2f}% | {r['comparator_exact_accuracy']*100:.2f}% | "
            f"{r['delta_exact_accuracy_pp']:+.2f} | {r['delta_macro_f1']:+.4f} | {r['delta_mae']:+.4f} | {r['delta_qwk']:+.4f} | "
            f"{r['n_e4a_right_comp_wrong']} / {r['n_e4a_wrong_comp_right']} | {r['mcnemar_raw_p']:.3e} | {r['mcnemar_holm_p']:.3e} | {r['significant_holm_005']} |"
        )

    lines += [
        "",
        "## 7. Required Test Subgroup Evaluation (E4-A vs E3 M4 Ensemble)",
        "| Subgroup | n | Descriptive Only (<50) | E4-A Acc | E3 M4 Acc | Δ Acc (pp) | E4-A Macro-F1 | E3 M4 Macro-F1 | E4-A QWK |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for sg in subgroups:
        if sg["n_samples"] == 0:
            lines.append(f"| {sg['subgroup']} | 0 | Yes | N/A | N/A | N/A | N/A | N/A | N/A |")
        else:
            lines.append(
                f"| {sg['subgroup']} | {sg['n_samples']:,} | {'Yes' if sg['descriptive_only'] else 'No'} | "
                f"{sg['e4_a']['exact_accuracy']*100:.2f}% | {sg['e3_m4']['exact_accuracy']*100:.2f}% | "
                f"{sg['delta_exact_accuracy_pp']:+.2f} | {sg['e4_a']['macro_f1']:.4f} | {sg['e3_m4']['macro_f1']:.4f} | {sg['e4_a']['qwk']:.4f} |"
            )

    lines += [
        "",
        "## 8. Seed-0 Validation-Only Feature-Group Ablation (Separate 30-Min Budget)",
        f"- Completed `{abl['completed_count']}/8` configurations (`all_8_completed={abl['all_8_completed']}`) in `{abl['elapsed_sec']:.2f}s` (validation only; test set never touched).",
        "",
        "| Configuration | Dim | Best Ep | Val Exact Acc | Val Adj ±1 | Val 3-Tier | Val Macro-F1 | Val MAE | Val QWK | Fit (s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in abl["results"]:
        lines.append(
            f"| {r['name']} | {r['in_dim']} | {r['best_epoch']} | {r['val_exact_accuracy']*100:.2f}% | "
            f"{r['val_adjacent_accuracy_pm1']*100:.2f}% | {r['val_three_tier_accuracy']*100:.2f}% | "
            f"{r['val_macro_f1']:.4f} | {r['val_ordinal_mae']:.4f} | {r['val_qwk']:.4f} | {r['fit_sec']:.2f} |"
        )

    lines += [
        "",
        "## 9. Bootstrap & Runtime Provenance",
        f"- **Bootstrap Protocol Reused:** `n_resamples={BOOTSTRAP_RESAMPLES}`, `seed={BOOTSTRAP_SEED}`, 95% percentile CI (source: `src/models/train_e3_m4_labse_ingredient_pooling_tfidf_svd_mlp.py` and `results/phase2a/e3_m4_labse_ingredient_pooling_tfidf_svd_mlp/metrics/bootstrap_cis.json`).",
        f"- **Main Run Runtime:** `{rt['total_main_elapsed_sec']:.2f}s` on `{rt['mlp_device']}` (feature prep `{rt['feature_prep_sec']:.2f}s`, 5-seed training `{rt['seed_training_sum_sec']:.2f}s`, post-freeze eval `{rt['post_freeze_eval_sec']:.2f}s`, category baseline `{rt['category_baseline_sec']:.2f}s`), Peak RSS `{rt['peak_rss_mb']:.1f} MB`.",
        f"- **Separate Ablation Runtime:** `{abl['elapsed_sec']:.2f}s` (within `{abl['budget_sec']}s` budget).",
    ]
    out_path.write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# Main Execution Pipeline
# ---------------------------------------------------------------------------
def main() -> None:
    t_main_start = time.perf_counter()

    # Create structured output subdirectories
    for sub in (
        "checkpoints",
        "predictions/per_seed",
        "metrics",
        "audits",
        "preprocessing",
        "comparisons",
        "ablation",
        "category_only_baseline",
    ):
        (OUT_DIR / sub).mkdir(parents=True, exist_ok=True)

    print("[E4-A] Step 1 — Verifying Strategy A splits and loading approved columns only...")
    dfs, split_report = verify_splits_and_load_e4a()
    names_by_sp, ings_by_sp, joined_by_sp, missing_text_audit = extract_texts_per_split(dfs)
    y_by_sp = {sp: labels_to_ordinal(dfs[sp][TARGET_COLUMN].tolist()) for sp in ("train", "validation", "test")}

    print("[E4-A] Step 2 — Building/verifying all 6 feature blocks (A..F) with train-only preprocessing...")
    t_feat = time.perf_counter()

    # Blocks A, B, C (exact E3 M4 representation unchanged)
    ok_a, block_a, block_a_audit = verify_block_a_cache(dfs, joined_by_sp, BLOCK_A_CACHE_DIR)
    if not ok_a or block_a is None:
        raise RuntimeError("Block A joined-text LaBSE cache missing or failed verification.")
    block_b, block_b_audit = load_and_verify_block_b(dfs, BLOCK_B_CACHE_DIR)
    block_c_raw, block_c_report = build_block_c_tfidf_svd(names_by_sp, ings_by_sp)
    e3_m4_concat, e3_m4_scale_audit = assemble_final_features(block_a, block_b, block_c_raw)
    # Extract exact standardized Block C from E3 M4 assembly (cols 1536:1792)
    block_c_final = {sp: e3_m4_concat[sp][:, 1536:1792] for sp in ("train", "validation", "test")}
    print(f"[E4-A] E3 M4 base blocks (A+B+C, 1,792-d) ready. SVD standardized={e3_m4_scale_audit['svd_standardized']}.")

    # Block D: Packaging (64-d)
    block_d, pkg_missing_masks, block_d_report = build_block_d_packaging(dfs)
    print(
        f"[E4-A] Block D (Packaging, 64-d) ready: vocab={block_d_report['tfidf_vocab_size']:,}, "
        f"cum EVR={block_d_report['cumulative_explained_variance']*100:.2f}%."
    )

    # Block E: Verified Phase 1 NutritionPreprocessor (18-d)
    block_e, core4_nut_missing_masks, fiber_missing_masks, block_e_report = load_and_verify_block_e_nutrition(dfs)
    print("[E4-A] Block E (Phase 1 Nutrition, 18-d) verified and transformed.")

    # Block F: Train-only Category One-Hot (334-d)
    block_f, cat_missing_masks, block_f_report = build_block_f_category(dfs)
    cat_dim = block_f_report["final_one_hot_dim"]
    print(
        f"[E4-A] Block F (Category, {cat_dim}-d) ready: retained={block_f_report['retained_categories_count']} "
        f"from {block_f_report['train_categories_before_filtering']} train categories."
    )

    blocks = {
        "A": block_a,
        "B": block_b,
        "C": block_c_final,
        "D": block_d,
        "E": block_e,
        "F": block_f,
    }
    block_order = ["A", "B", "C", "D", "E", "F"]
    final_x: dict[str, np.ndarray] = {}
    for sp in ("train", "validation", "test"):
        X = np.concatenate([blocks[b][sp] for b in block_order], axis=1).astype(np.float32)
        if not np.isfinite(X).all():
            raise RuntimeError(f"Non-finite values in concatenated E4-A matrix on {sp}")
        final_x[sp] = X

    final_dim = int(final_x["train"].shape[1])
    block_slices: dict[str, tuple[int, int]] = {}
    cursor = 0
    for b in block_order:
        d = int(blocks[b]["train"].shape[1])
        block_slices[b] = (cursor, cursor + d)
        cursor += d

    # Comprehensive per-block scale audit
    feature_scale_audit = {
        "concat_order": (
            f"[Block A: Joined LaBSE (768) | Block B: M6-F Ing Pooling LaBSE (768) | "
            f"Block C: 4-Block Text TF-IDF SVD Std (256) | Block D: Packaging TF-IDF SVD Std (64) | "
            f"Block E: Phase 1 Nutrition (18) | Block F: Category One-Hot ({cat_dim})]"
        ),
        "final_dimension": final_dim,
        "blocks": [
            {
                "name": "Block A — Joined LaBSE",
                "raw_dim": 768,
                "final_dim": 768,
                "raw_stats": e3_m4_scale_audit["train_raw_block_stats"]["block_a_joined_labse"],
                "final_stats": block_scale_stats(block_a["train"]),
                "scaling_note": "L2-normalized frozen LaBSE (unchanged from E3 M4)",
            },
            {
                "name": "Block B — M6-F Ingredient Pooling LaBSE",
                "raw_dim": 768,
                "final_dim": 768,
                "raw_stats": e3_m4_scale_audit["train_raw_block_stats"]["block_b_ing_pos_weighted_labse"],
                "final_stats": block_scale_stats(block_b["train"]),
                "scaling_note": "1/i position-weighted pooling (unchanged from E3 M4)",
            },
            {
                "name": "Block C — 4-Block Text TF-IDF SVD",
                "raw_dim": block_c_report["total_tfidf_dimension"],
                "final_dim": 256,
                "raw_stats": e3_m4_scale_audit["train_raw_block_stats"]["block_c_tfidf_svd_raw"],
                "final_stats": block_scale_stats(block_c_final["train"]),
                "scaling_note": "Train-only StandardScaler (unchanged from E3 M4)",
            },
            {
                "name": "Block D — Packaging TF-IDF SVD",
                "raw_dim": block_d_report["tfidf_vocab_size"],
                "final_dim": PACKAGING_SVD_COMPONENTS,
                "raw_stats": block_d_report["train_svd_raw_scale_stats"],
                "final_stats": block_d_report["train_svd_standardized_scale_stats"],
                "scaling_note": "Train-only StandardScaler on 64-d SVD",
            },
            {
                "name": "Block E — Phase 1 Nutrition",
                "raw_dim": 18,
                "final_dim": 18,
                "raw_stats": block_e_report["train_scale_stats_combined_18d"],
                "final_stats": block_e_report["train_scale_stats_combined_18d"],
                "scaling_note": "Reused Phase 1 NutritionPreprocessor (9 train-StandardScaled + 9 binary flags)",
            },
            {
                "name": "Block F — Category One-Hot",
                "raw_dim": block_f_report["train_categories_before_filtering"],
                "final_dim": cat_dim,
                "raw_stats": block_f_report["train_scale_stats"],
                "final_stats": block_f_report["train_scale_stats"],
                "scaling_note": "Unscaled binary one-hot (exact row L2 norm = 1.0)",
            },
        ],
        "final_concat_train_stats": block_scale_stats(final_x["train"]),
    }

    # Pre-training allow/deny-list and leakage audit
    allow_deny, feature_audit = build_feature_and_leakage_audit(
        dfs, split_report, block_c_report, block_d_report, block_e_report, block_f_report, final_x["train"], block_slices
    )
    (OUT_DIR / "audits" / "allow_deny_list.json").write_text(json.dumps(allow_deny, indent=2))
    (OUT_DIR / "audits" / "feature_leakage_audit.json").write_text(json.dumps(feature_audit, indent=2))
    (OUT_DIR / "preprocessing" / "feature_scale_audit.json").write_text(json.dumps(feature_scale_audit, indent=2))
    (OUT_DIR / "preprocessing" / "block_c_text_svd_report.json").write_text(json.dumps(block_c_report, indent=2))
    (OUT_DIR / "preprocessing" / "block_d_packaging_report.json").write_text(json.dumps(block_d_report, indent=2))
    (OUT_DIR / "preprocessing" / "block_e_nutrition_report.json").write_text(json.dumps(block_e_report, indent=2))
    (OUT_DIR / "preprocessing" / "block_f_category_report.json").write_text(json.dumps(block_f_report, indent=2))

    feat_prep_sec = time.perf_counter() - t_feat
    print(f"[E4-A] All {final_dim}-d features & pre-training audits saved in {feat_prep_sec:.2f}s.")

    # =========================================================================
    # Main 5-Seed E4-A Training (60-min budget, 10-min reserve)
    # =========================================================================
    mlp_device = select_device(prefer_cpu_for_mlp=True)
    print(f"[E4-A] Step 3 — Starting 5-seed MLP training ({final_dim} -> 512 -> 256 -> 7) on device={mlp_device}...")
    completed_seeds: list[int] = []
    per_seed_training: dict[str, Any] = {}
    per_seed_val_metrics: dict[str, Any] = {}
    per_seed_val_probs: dict[int, np.ndarray] = {}
    per_seed_test_probs: dict[int, np.ndarray] = {}
    seed_train_sum_sec = 0.0

    for seed in SEEDS:
        elapsed = time.perf_counter() - t_main_start
        est_next = (seed_train_sum_sec / len(completed_seeds)) if completed_seeds else 60.0
        if elapsed + est_next > TRAIN_BUDGET_SEC:
            print(f"[E4-A] Stopping before seed {seed} to protect 10-minute reserve.")
            break

        model, tr_info = train_single_seed(
            final_x["train"],
            y_by_sp["train"],
            final_x["validation"],
            y_by_sp["validation"],
            seed=seed,
            device=mlp_device,
        )
        seed_train_sum_sec += tr_info["fit_sec"]

        torch.save(
            {
                "seed": seed,
                "model_state_dict": model.state_dict(),
                "in_dim": final_dim,
                "dropout": DROPOUT,
                "best_epoch": tr_info["best_epoch"],
                "best_val_macro_f1": tr_info["best_val_macro_f1"],
            },
            OUT_DIR / "checkpoints" / f"e4_a_seed{seed}_best.pt",
        )

        val_probs = predict_probs(model, final_x["validation"], device=mlp_device)
        val_preds = np.argmax(val_probs, axis=1)
        val_metrics = compute_all_metrics(y_by_sp["validation"], val_preds, val_probs)
        save_predictions_e4a(
            dfs["validation"],
            y_by_sp["validation"],
            val_probs,
            split_name="validation",
            seed_label=str(seed),
            out_parquet=OUT_DIR / "predictions" / "per_seed" / f"e4_a_seed{seed}_val.parquet",
        )

        # Save per-seed test probabilities BEFORE freezing (do NOT compute test metrics yet)
        test_probs = predict_probs(model, final_x["test"], device=mlp_device)
        save_predictions_e4a(
            dfs["test"],
            y_by_sp["test"],
            test_probs,
            split_name="test",
            seed_label=str(seed),
            out_parquet=OUT_DIR / "predictions" / "per_seed" / f"e4_a_seed{seed}_test.parquet",
        )

        completed_seeds.append(seed)
        per_seed_training[str(seed)] = tr_info
        per_seed_val_metrics[str(seed)] = val_metrics
        per_seed_val_probs[seed] = val_probs
        per_seed_test_probs[seed] = test_probs
        print(
            f"[E4-A] Seed {seed} done: best_ep={tr_info['best_epoch']}/{tr_info['stopped_epoch']}, "
            f"val_macro_f1={val_metrics['macro_f1']:.4f}, val_acc={val_metrics['exact_accuracy']*100:.2f}%, "
            f"fit={tr_info['fit_sec']:.2f}s."
        )

    # Freeze completed seed set BEFORE computing ANY test metrics
    k_completed = len(completed_seeds)
    if k_completed < 1:
        raise RuntimeError("No E4-A seeds completed within runtime budget.")

    frozen_selection = {
        "selection_frozen_before_test_evaluation": True,
        "completed_seeds": completed_seeds,
        "k_completed_of_5": k_completed,
        "ensemble_allowed": k_completed >= 2,
        "ensemble_label": f"{k_completed}-of-5" if k_completed < 5 else "5-of-5",
        "early_stopping_metric": "validation_macro_f1",
        "patience": PATIENCE,
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (OUT_DIR / "frozen_model_selection.json").write_text(json.dumps(frozen_selection, indent=2))
    print(f"[E4-A] Frozen completed seed set: {completed_seeds} ({k_completed}/5). Proceeding to post-freeze evaluation.")

    # =========================================================================
    # Post-Freeze Evaluation, Category Baseline & Primary Comparisons
    # =========================================================================
    t_eval = time.perf_counter()
    y_val = y_by_sp["validation"]
    y_test = y_by_sp["test"]
    test_row_ids = dfs["test"]["row_id"].astype(int).to_numpy()

    ens_val_probs = average_seed_probabilities([per_seed_val_probs[s] for s in completed_seeds])
    ens_val_metrics = compute_all_metrics(y_val, np.argmax(ens_val_probs, axis=1), ens_val_probs)
    save_predictions_e4a(
        dfs["validation"],
        y_val,
        ens_val_probs,
        split_name="validation",
        seed_label=f"ensemble_{k_completed}of5",
        out_parquet=OUT_DIR / "predictions" / "e4_a_ensemble_validation_predictions.parquet",
    )

    per_seed_test_metrics: dict[str, Any] = {}
    for s in completed_seeds:
        p = per_seed_test_probs[s]
        per_seed_test_metrics[str(s)] = compute_all_metrics(y_test, np.argmax(p, axis=1), p)

    ens_test_probs = average_seed_probabilities([per_seed_test_probs[s] for s in completed_seeds])
    ens_test_preds = np.argmax(ens_test_probs, axis=1)
    ens_test_metrics = compute_all_metrics(y_test, ens_test_preds, ens_test_probs)
    save_predictions_e4a(
        dfs["test"],
        y_test,
        ens_test_probs,
        split_name="test",
        seed_label=f"ensemble_{k_completed}of5",
        out_parquet=OUT_DIR / "predictions" / "e4_a_ensemble_test_predictions.parquet",
        out_csv=OUT_DIR / "predictions" / "e4_a_ensemble_test_predictions.csv",
    )

    # 95% Bootstrap CIs reusing exact E3 M4 settings (1,000 resamples, seed 42, percentile CI)
    ens_cis = compute_bootstrap_cis(
        y_test, ens_test_preds, ens_test_probs, n_resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED
    )

    unseen_mask, partition_meta = build_canonical_unseen_mask(dfs["test"])
    seen_mask = ~unseen_mask

    # Load E3 M4 ensemble & seed-0 predictions aligned strictly by row_id
    e3m4_ens_preds, e3m4_ens_probs = _load_aligned_preds(
        E3_M4_DIR / "predictions" / "e3_m4_ensemble_test_predictions.parquet", test_row_ids
    )
    e3m4_s0_preds, e3m4_s0_probs = _load_aligned_preds(
        E3_M4_DIR / "predictions" / "per_seed" / "e3_m4_seed0_test.parquet", test_row_ids
    )
    e4a_s0_probs = per_seed_test_probs[completed_seeds[0]]
    e4a_s0_preds = np.argmax(e4a_s0_probs, axis=1)

    post_freeze_eval_sec = time.perf_counter() - t_eval
    print(
        f"[E4-A] Post-freeze eval complete ({post_freeze_eval_sec:.2f}s): "
        f"Full Test Acc={ens_test_metrics['exact_accuracy']*100:.2f}%, "
        f"Macro-F1={ens_test_metrics['macro_f1']:.4f}, QWK={ens_test_metrics['qwk']:.4f}."
    )

    # Category-only lookup baseline on approved split
    t_cat = time.perf_counter()
    cat_base = run_category_only_baseline(
        dfs, y_by_sp, unseen_mask, OUT_DIR / "category_only_baseline"
    )
    cat_base_sec = time.perf_counter() - t_cat
    print(
        f"[E4-A] Category-only lookup baseline: Full Test Acc={cat_base['full_test_metrics']['exact_accuracy']*100:.2f}%, "
        f"Canonical Unseen Acc={cat_base['canonical_unseen_test_metrics']['exact_accuracy']*100:.2f}%."
    )

    # Primary & secondary statistical comparisons with separate Holm corrections
    cat_preds = cat_base["test_preds"]
    cat_probs = cat_base["test_probs"]

    full_family = [
        {
            "id": "e4a_ens_vs_e3m4_ens",
            "label": f"E4-A ({k_completed}-Seed Ens) vs E3 M4 (5-Seed Ens)",
            "comparison_type": "primary_ensemble_vs_ensemble",
            **paired_mcnemar_e4a(y_test, ens_test_preds, e3m4_ens_preds, ens_test_probs, e3m4_ens_probs),
        },
        {
            "id": "e4a_s0_vs_e3m4_s0",
            "label": "E4-A (Seed 0) vs E3 M4 (Seed 0)",
            "comparison_type": "primary_seed0_vs_seed0",
            **paired_mcnemar_e4a(y_test, e4a_s0_preds, e3m4_s0_preds, e4a_s0_probs, e3m4_s0_probs),
        },
        {
            "id": "e4a_ens_vs_cat_only",
            "label": f"E4-A ({k_completed}-Seed Ens) vs Category-Only Lookup (Deterministic)",
            "comparison_type": "secondary_ensemble_vs_deterministic_not_seed_matched",
            **paired_mcnemar_e4a(y_test, ens_test_preds, cat_preds, ens_test_probs, cat_probs),
        },
    ]
    unseen_family = [
        {
            "id": "e4a_ens_vs_e3m4_ens_unseen",
            "label": f"E4-A ({k_completed}-Seed Ens) vs E3 M4 (5-Seed Ens)",
            "comparison_type": "primary_ensemble_vs_ensemble",
            **paired_mcnemar_e4a(
                y_test[unseen_mask], ens_test_preds[unseen_mask], e3m4_ens_preds[unseen_mask],
                ens_test_probs[unseen_mask], e3m4_ens_probs[unseen_mask],
            ),
        },
        {
            "id": "e4a_s0_vs_e3m4_s0_unseen",
            "label": "E4-A (Seed 0) vs E3 M4 (Seed 0)",
            "comparison_type": "primary_seed0_vs_seed0",
            **paired_mcnemar_e4a(
                y_test[unseen_mask], e4a_s0_preds[unseen_mask], e3m4_s0_preds[unseen_mask],
                e4a_s0_probs[unseen_mask], e3m4_s0_probs[unseen_mask],
            ),
        },
        {
            "id": "e4a_ens_vs_cat_only_unseen",
            "label": f"E4-A ({k_completed}-Seed Ens) vs Category-Only Lookup (Deterministic)",
            "comparison_type": "secondary_ensemble_vs_deterministic_not_seed_matched",
            **paired_mcnemar_e4a(
                y_test[unseen_mask], ens_test_preds[unseen_mask], cat_preds[unseen_mask],
                ens_test_probs[unseen_mask], cat_probs[unseen_mask],
            ),
        },
    ]

    for fam in (full_family, unseen_family):
        adj = holm_bonferroni([r["mcnemar_raw_p"] for r in fam])
        for r, p_adj in zip(fam, adj):
            r["mcnemar_holm_p"] = p_adj
            r["significant_holm_005"] = bool(p_adj < 0.05)

    comparisons_report = {
        "full_test_family": full_family,
        "canonical_unseen_family": unseen_family,
    }

    # All 10 required subgroups + separate fibre-missing subgroup
    org_mask = np.array([has_organic_cue(n) for n in names_by_sp["test"]], dtype=bool)
    empty_name_mask = np.array([n == "" for n in names_by_sp["test"]], dtype=bool)
    empty_ing_mask = np.array([i == "" for i in ings_by_sp["test"]], dtype=bool)

    subgroup_specs = [
        ("1. Full test set", np.ones(len(y_test), dtype=bool), "All Strategy A test rows"),
        ("2. Canonical unseen product-name", unseen_mask, "Canonical product_name_key unseen partition (test_name_unseen.parquet)"),
        ("3. Seen + empty product-name", seen_mask, "Complement of canonical unseen partition"),
        ("4. Organic-cue-present", org_mask, "Reused has_organic_cue on product_name_normalized"),
        ("5. Organic-cue-absent", ~org_mask, "Complement of organic-cue-present"),
        ("6. Empty-name", empty_name_mask, "product_name_normalized empty after NFC strip"),
        ("7. Empty-ingredient", empty_ing_mask, "ingredients_normalized empty after NFC strip"),
        ("8. Missing-packaging", pkg_missing_masks["test"], "packaging_model_text empty or 'unknown' after normalization"),
        ("9. Missing-nutrition (all 4 core)", core4_nut_missing_masks["test"], "All 4 core values missing (energy, fat, proteins, carbs)"),
        ("9b. Missing-fiber (reported separately)", fiber_missing_masks["test"], "fiber_100g_missing == True"),
        ("10. Missing-category", cat_missing_masks["test"], "main_category_en empty or missing"),
    ]
    subgroups_report = [
        compute_subgroup_metrics_pair(
            sg_name, sg_mask, y_test, ens_test_preds, ens_test_probs, e3m4_ens_preds, e3m4_ens_probs, sg_def
        )
        for sg_name, sg_mask, sg_def in subgroup_specs
    ]

    error_report = build_error_analysis(dfs["test"], y_test, ens_test_preds, ens_test_probs)
    cm_arr = np.array(ens_test_metrics["confusion_matrix_7class_counts"], dtype=np.int64)
    save_cm_png(
        cm_arr,
        DISPLAY_CLASSES,
        f"E4-A ({k_completed}/5 Ensemble) — 7-Class Test Confusion Matrix",
        OUT_DIR / "confusion_matrix_7class.png",
    )

    total_main_sec = time.perf_counter() - t_main_start

    # =========================================================================
    # Separate 30-Minute Budget: Seed-0 Validation-Only Feature-Group Ablation
    # =========================================================================
    print("[E4-A] Step 4 — Running Seed-0 validation-only 8-config feature-group ablation (separate 30-min budget)...")
    ablation_report = run_seed0_validation_ablation(
        blocks, y_by_sp["train"], y_val, device=mlp_device, budget_sec=ABLATION_BUDGET_SEC
    )

    runtime_report = {
        "execution_status": "completed",
        "k_completed_of_5": k_completed,
        "completed_seeds": completed_seeds,
        "mlp_device": mlp_device,
        "total_main_elapsed_sec": round(total_main_sec, 3),
        "feature_prep_sec": round(feat_prep_sec, 3),
        "seed_training_sum_sec": round(seed_train_sum_sec, 3),
        "post_freeze_eval_sec": round(post_freeze_eval_sec, 3),
        "category_baseline_sec": round(cat_base_sec, 3),
        "separate_ablation_elapsed_sec": ablation_report["elapsed_sec"],
        "peak_rss_mb": round(peak_rss_mb(), 2),
        "main_budget_cap_sec": TOTAL_BUDGET_SEC,
        "main_reserve_sec": RESERVE_SEC,
        "ablation_budget_cap_sec": ABLATION_BUDGET_SEC,
    }

    config_payload = {
        "model_id": MODEL_ID,
        "experiment_id": EXPERIMENT_ID,
        "research_framing": "Metadata-assisted Eco-Grade prediction using formula-related inputs",
        "split_strategy": "A_conservative",
        "input_columns": ALLOWED_INPUT_COLUMNS,
        "blocks": {
            "block_a_joined_labse_dim": EMBEDDING_DIM,
            "block_b_ing_pooling_labse_dim": EMBEDDING_DIM,
            "block_c_text_tfidf_svd_dim": SVD_COMPONENTS,
            "block_d_packaging_tfidf_svd_dim": PACKAGING_SVD_COMPONENTS,
            "block_e_phase1_nutrition_dim": 18,
            "block_f_category_onehot_dim": cat_dim,
        },
        "architecture": {
            "in_dim": final_dim,
            "hidden": [512, 256],
            "num_classes": 7,
            "activation": "ReLU",
            "dropout": DROPOUT,
            "loss": "CrossEntropyLoss",
        },
        "training": {
            "optimizer": "Adam",
            "lr": LR,
            "weight_decay": WEIGHT_DECAY,
            "batch_size": BATCH_SIZE,
            "max_epochs": MAX_EPOCHS,
            "early_stopping_metric": "validation_macro_f1",
            "patience": PATIENCE,
            "seeds": SEEDS,
        },
        "bootstrap_protocol": {
            "source_artifact": "results/phase2a/e3_m4_labse_ingredient_pooling_tfidf_svd_mlp/metrics/bootstrap_cis.json",
            "source_script": "src/models/train_e3_m4_labse_ingredient_pooling_tfidf_svd_mlp.py",
            "n_resamples": BOOTSTRAP_RESAMPLES,
            "seed": BOOTSTRAP_SEED,
            "ci_method": "95% percentile bootstrap",
        },
        "environment": {
            "python": str(platform.python_version()),
            "platform": str(platform.platform()),
            "torch": str(torch.__version__),
            "numpy": str(np.__version__),
            "pandas": str(pd.__version__),
            "scipy": str(scipy.__version__),
            "scikit_learn": str(sklearn.__version__),
            "transformers": str(transformers.__version__),
            "sentence_transformers": str(sentence_transformers.__version__),
        },
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }

    # Save all structured artifacts cleanly
    (OUT_DIR / "config_e4_a.yaml").write_text(yaml.safe_dump(config_payload, sort_keys=False))
    (OUT_DIR / "metrics" / "ensemble_validation_metrics.json").write_text(json.dumps(ens_val_metrics, indent=2))
    (OUT_DIR / "metrics" / "ensemble_full_test_metrics.json").write_text(json.dumps(ens_test_metrics, indent=2))
    (OUT_DIR / "metrics" / "per_seed_validation_metrics.json").write_text(json.dumps(per_seed_val_metrics, indent=2))
    (OUT_DIR / "metrics" / "per_seed_test_metrics.json").write_text(json.dumps(per_seed_test_metrics, indent=2))
    (OUT_DIR / "metrics" / "bootstrap_cis.json").write_text(json.dumps(ens_cis, indent=2))
    (OUT_DIR / "metrics" / "subgroups_e4a_vs_e3m4.json").write_text(json.dumps(subgroups_report, indent=2))
    (OUT_DIR / "metrics" / "error_analysis.json").write_text(json.dumps(error_report, indent=2))
    (OUT_DIR / "comparisons" / "paired_comparisons.json").write_text(json.dumps(comparisons_report, indent=2))
    (OUT_DIR / "ablation" / "seed0_validation_ablation.json").write_text(json.dumps(ablation_report, indent=2))
    (OUT_DIR / "training_log.json").write_text(json.dumps(per_seed_training, indent=2))
    (OUT_DIR / "runtime_report.json").write_text(json.dumps(runtime_report, indent=2))

    pc_rows = [{"grade": ens_test_metrics["per_class"][cls]["display"], **ens_test_metrics["per_class"][cls]} for cls in CLASSES]
    pd.DataFrame(pc_rows).to_csv(OUT_DIR / "metrics" / "per_class_metrics.csv", index=False)

    cat_base_json = {k: v for k, v in cat_base.items() if k not in ("test_preds", "test_probs")}
    summary = {
        "model_id": MODEL_ID,
        "experiment_id": EXPERIMENT_ID,
        "execution_status": "completed",
        "k_completed_of_5": k_completed,
        "completed_seeds": completed_seeds,
        "split_verification": split_report,
        "allow_deny_list": allow_deny,
        "feature_leakage_audit": feature_audit,
        "missing_text_audit": missing_text_audit,
        "block_a_cache_audit": block_a_audit,
        "block_b_cache_audit": block_b_audit,
        "block_c_text_svd": block_c_report,
        "block_d_packaging": block_d_report,
        "block_e_nutrition": block_e_report,
        "block_f_category": block_f_report,
        "feature_scale_audit": feature_scale_audit,
        "config": config_payload,
        "frozen_selection": frozen_selection,
        "per_seed_training": per_seed_training,
        "per_seed_validation_metrics": per_seed_val_metrics,
        "ensemble_validation_metrics": ens_val_metrics,
        "per_seed_test_metrics": per_seed_test_metrics,
        "ensemble_test_metrics": ens_test_metrics,
        "ensemble_bootstrap_cis": ens_cis,
        "category_only_baseline": cat_base_json,
        "comparisons": comparisons_report,
        "subgroups": subgroups_report,
        "error_analysis": error_report,
        "seed0_validation_ablation": ablation_report,
        "runtime_report": runtime_report,
    }
    (OUT_DIR / "e4_a_summary.json").write_text(json.dumps(summary, indent=2))
    write_e4a_report(summary, OUT_DIR / "experiment_report.md")
    print(f"[E4-A] Complete! All artifacts and report saved to {OUT_DIR}.")


if __name__ == "__main__":
    main()
