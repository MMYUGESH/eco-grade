"""Phase 2A — E3 / Model 4: Combined LaBSE + Ingredient Position-Weighted Pooling + TF-IDF/SVD MLP.

Three-representation 1,792-d model strictly using `product_name_normalized` and
`ingredients_normalized` on the approved Strategy A (`A_conservative`) split:
- Block A (768-d): Joined-text frozen LaBSE embedding (`e3_m4_joined_v1`, max_seq=256, L2-normalized)
- Block B (768-d): Verified M6-F ingredient position-weighted LaBSE pooling (`w_i = 1 / i`)
- Block C (256-d): Four-block TF-IDF (`[name_word | name_char | ingredient_word | ingredient_char]`)
                   reduced via one train-fitted TruncatedSVD(n_components=256)

Architecture: 1792 -> 512 -> 256 -> 7, ReLU, Dropout(0.4), CrossEntropyLoss only,
Adam(lr=1e-3, weight_decay=1e-4), batch_size=256, max_epochs=100, early stopping on
validation macro-F1 (patience=10), seeds 0..4.

Usage:
  1. Separate approved embedding preparation step (outside 60-min training budget):
     python3 src/models/train_e3_m4_labse_ingredient_pooling_tfidf_svd_mlp.py --prepare-embeddings-only
  2. Full training, evaluation, comparisons, optional ablations, and reporting:
     python3 src/models/train_e3_m4_labse_ingredient_pooling_tfidf_svd_mlp.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import resource
import sys
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import sentence_transformers
import sklearn
import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers
import yaml
from scipy.sparse import csr_matrix, hstack
from scipy.stats import binomtest
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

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
    TIER_DISPLAY,
    compute_all_metrics,
    compute_bootstrap_cis,
    labels_to_ordinal,
)
from src.models.m6a_ingredient_features import (  # noqa: E402
    parse_ingredients,
    pool_position_weighted,
)
from src.models.train_e2_m1_product_tfidf_logreg import (  # noqa: E402
    ORGANIC_CUE_TERMS,
    has_organic_cue,
    save_cm_png,
)

# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------
SPLITS_DIR = BASE_DIR / "data" / "splits"
APPROVAL_PATH = BASE_DIR / "results" / "audit" / "checkpoint3_2" / "primary_split_approval.json"
NAME_UNSEEN_PARQUET_PATH = SPLITS_DIR / "test_name_unseen.parquet"

BLOCK_A_CACHE_DIR = BASE_DIR / "data" / "cache" / "embeddings" / "LaBSE" / "e3_m4_joined_text"
BLOCK_B_CACHE_DIR = BASE_DIR / "data" / "cache" / "m6a_individual_ingredients_labse"

OUT_DIR = BASE_DIR / "results" / "phase2a" / "e3_m4_labse_ingredient_pooling_tfidf_svd_mlp"

# Comparator artifact directories
E1_M4_DIR = BASE_DIR / "results" / "phase2a" / "e1_m4_labse_softmax"
E2_M4_DIR = BASE_DIR / "results" / "phase2a" / "e2_m4_product_labse_tfidf_svd"
E3_M1_DIR = BASE_DIR / "results" / "phase2a" / "e3_m1_combined_tfidf_logreg"
E3_M2_DIR = BASE_DIR / "results" / "phase2a" / "e3_m2_combined_tfidf_xgboost"
E3_M3_DIR = BASE_DIR / "results" / "phase2a" / "e3_m3_combined_labse_dual_mlp"
M6F_DIR = BASE_DIR / "results" / "phase2a" / "e1_m6a_ingredient_aware_labse"

MODEL_ID = "E3_M4_LaBSE_IngredientPooling_TFIDF_SVD_MLP"
PREPROCESSING_VERSION = "e3_m4_joined_v1"
ALLOWED_INPUT_COLUMNS = ["product_name_normalized", "ingredients_normalized"]
READ_COLUMNS_SAFE = ["row_id", "product_name_normalized", "ingredients_normalized", "environmental_score_grade"]
TARGET_COLUMN = "environmental_score_grade"

EXPECTED_SPLIT_HASHES = {
    "train": "15620bffae661d6111a437415bd311dd9d88128e540466fd43878810c7e6b36a",
    "validation": "1228a54c17fd1404dbd9d6dc58183c3a7a81c9b313096417d2a6bc0325bc6eda",
    "test": "a9801f1f33f28cdac17f82b22af0b503ee98a18aefd2ccbc9fa19b950bb8ff6b",
}
EXPECTED_SPLIT_ROWS = {"train": 31850, "validation": 6826, "test": 6826}

SVD_COMPONENTS = 256
SVD_RANDOM_STATE = 42
FINAL_DIM = EMBEDDING_DIM + EMBEDDING_DIM + SVD_COMPONENTS  # 1792

SEEDS = [0, 1, 2, 3, 4]
DROPOUT = 0.4
LR = 1e-3
WEIGHT_DECAY = 1e-4
BATCH_SIZE = 256
MAX_EPOCHS = 100
PATIENCE = 10
BOOTSTRAP_RESAMPLES = 1000
BOOTSTRAP_SEED = 42
EMB_BATCH_SIZE = 64

TOTAL_BUDGET_SEC = 60 * 60
RESERVE_SEC = 10 * 60
TRAIN_BUDGET_SEC = TOTAL_BUDGET_SEC - RESERVE_SEC

PROB_COLS = ["prob_a_plus", "prob_a", "prob_b", "prob_c", "prob_d", "prob_e", "prob_f"]

# Primary E3 M1 C1 TF-IDF settings (uncapped)
E3_M1_TFIDF_WORD_PARAMS: dict[str, Any] = {
    "analyzer": "word",
    "ngram_range": (1, 2),
    "min_df": 2,
    "max_df": 1.0,
    "sublinear_tf": True,
    "strip_accents": None,
    "lowercase": True,
    "dtype": np.float64,
}
E3_M1_TFIDF_CHAR_PARAMS: dict[str, Any] = {
    "analyzer": "char_wb",
    "ngram_range": (3, 5),
    "min_df": 2,
    "max_df": 1.0,
    "sublinear_tf": True,
    "strip_accents": None,
    "lowercase": True,
    "dtype": np.float64,
}
# Fallback E3 M2 TF-IDF caps (only used if uncapped SVD fails / is impractical)
E3_M2_MAX_FEATURES = 15000


# ---------------------------------------------------------------------------
# Utility Helpers
# ---------------------------------------------------------------------------
def peak_rss_mb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return float(rss) / (1024.0 * 1024.0)
    return float(rss) / 1024.0


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device(prefer_cpu_for_mlp: bool = False) -> str:
    if prefer_cpu_for_mlp:
        return "cpu"
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def normalize_text_nfc(val: Any) -> str:
    """Normalize whitespace and enforce Unicode NFC while preserving accents and case."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return ""
    s = unicodedata.normalize("NFC", str(val)).strip()
    if not s:
        return ""
    return " ".join(s.split())


def build_joined_text(product_name: str, ingredients: str) -> str:
    """Deterministic joined-text construction (`e3_m4_joined_v1`).

    Uses product name first, followed by ingredients. When product name is empty,
    omits the `product name:` prefix to avoid introducing misleading empty text.
    """
    n = normalize_text_nfc(product_name)
    i = normalize_text_nfc(ingredients)
    if n:
        return f"product name: {n} ingredients: {i}"
    return f"ingredients: {i}"


def sha256_row_ids(row_ids: np.ndarray) -> str:
    h = hashlib.sha256()
    for rid in row_ids.astype(np.int64).tolist():
        h.update(f"{rid}\n".encode("utf-8"))
    return h.hexdigest()


def sha256_texts(texts: list[str]) -> str:
    h = hashlib.sha256()
    for t in texts:
        h.update(t.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def compute_joined_cache_key(
    texts_sha256: str,
    *,
    encoder_model_id: str = ENCODER_MODEL_ID,
    pinned_revision: str = PINNED_REVISION,
    max_seq_length: int = MAX_SEQ_LENGTH,
    preprocessing_version: str = PREPROCESSING_VERSION,
) -> str:
    payload = f"{texts_sha256}|{encoder_model_id}|{pinned_revision}|{max_seq_length}|{preprocessing_version}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def sparse_nbytes(m: csr_matrix) -> int:
    return int(m.data.nbytes + m.indices.nbytes + m.indptr.nbytes)


def block_scale_stats(arr: np.ndarray) -> dict[str, float]:
    """Compute mean, std, min, max, and L2 norm statistics for a 2D feature matrix."""
    arr64 = arr.astype(np.float64, copy=False)
    norms = np.linalg.norm(arr64, axis=1)
    return {
        "mean": round(float(np.mean(arr64)), 6),
        "std": round(float(np.std(arr64)), 6),
        "min": round(float(np.min(arr64)), 6),
        "max": round(float(np.max(arr64)), 6),
        "l2_norm_mean": round(float(np.mean(norms)), 6),
        "l2_norm_std": round(float(np.std(norms)), 6),
        "l2_norm_min": round(float(np.min(norms)), 6),
        "l2_norm_max": round(float(np.max(norms)), 6),
    }


def holm_bonferroni(p_values: list[float]) -> list[float]:
    """Holm-Bonferroni step-down adjusted p-values preserving original order."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, p * float(m - rank))
        running_max = max(running_max, val)
        adjusted[orig_idx] = running_max
    return adjusted


# ---------------------------------------------------------------------------
# Split Verification & Loading
# ---------------------------------------------------------------------------
def verify_splits_and_load() -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Verify approved Strategy A split hashes, row counts, disjointness, and grade counts."""
    approval = json.loads(APPROVAL_PATH.read_text())
    if approval.get("primary_strategy") != "A_conservative":
        raise RuntimeError(f"Unexpected primary strategy: {approval.get('primary_strategy')}")

    expected = approval["split_verification"]
    dfs: dict[str, pd.DataFrame] = {}
    split_reports: dict[str, Any] = {}
    row_id_sets: dict[str, set[int]] = {}

    for sp in ("train", "validation", "test"):
        path = SPLITS_DIR / f"{sp}.parquet"
        actual_hash = sha256_file(path)
        if actual_hash != EXPECTED_SPLIT_HASHES[sp] or actual_hash != expected[sp]["sha256"]:
            raise RuntimeError(
                f"SHA-256 mismatch on {sp}: actual={actual_hash}, expected={EXPECTED_SPLIT_HASHES[sp]}"
            )

        df = pd.read_parquet(path, columns=READ_COLUMNS_SAFE)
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

    report = {
        "primary_strategy": "A_conservative",
        "approval_record": str(APPROVAL_PATH),
        "total_rows": sum(len(dfs[s]) for s in ("train", "validation", "test")),
        "disjointness_checks": disjoint,
        "splits": split_reports,
        "verified_utc": datetime.now(timezone.utc).isoformat(),
    }
    return dfs, report


def extract_texts_per_split(
    dfs: dict[str, pd.DataFrame],
) -> tuple[dict[str, list[str]], dict[str, list[str]], dict[str, list[str]], dict[str, Any]]:
    """Extract normalized product names, normalized ingredients, and joined texts."""
    names_by_sp: dict[str, list[str]] = {}
    ings_by_sp: dict[str, list[str]] = {}
    joined_by_sp: dict[str, list[str]] = {}
    missing_audit: dict[str, Any] = {}

    for sp in ("train", "validation", "test"):
        df = dfs[sp]
        names = [normalize_text_nfc(v) for v in df["product_name_normalized"].tolist()]
        ings = [normalize_text_nfc(v) for v in df["ingredients_normalized"].tolist()]
        joined = [build_joined_text(n, i) for n, i in zip(names, ings)]
        names_by_sp[sp] = names
        ings_by_sp[sp] = ings
        joined_by_sp[sp] = joined
        n_rows = len(df)
        n_empty_name = sum(1 for x in names if x == "")
        n_empty_ing = sum(1 for x in ings if x == "")
        missing_audit[sp] = {
            "total_rows": n_rows,
            "empty_product_name_count": n_empty_name,
            "empty_product_name_pct": round(100.0 * n_empty_name / n_rows, 4),
            "empty_ingredients_count": n_empty_ing,
            "empty_ingredients_pct": round(100.0 * n_empty_ing / n_rows, 4),
            "both_empty_count": sum(1 for n, i in zip(names, ings) if n == "" and i == ""),
            "unique_joined_texts": len(set(joined)),
        }

    all_joined = joined_by_sp["train"] + joined_by_sp["validation"] + joined_by_sp["test"]
    missing_audit["total_unique_joined_texts"] = len(set(all_joined))
    return names_by_sp, ings_by_sp, joined_by_sp, missing_audit


# ---------------------------------------------------------------------------
# Block A: Joined-Text LaBSE Cache Preparation, Truncation Audit & Verification
# ---------------------------------------------------------------------------
def run_truncation_audit(
    joined_by_sp: dict[str, list[str]],
    ings_by_sp: dict[str, list[str]],
    tokenizer: Any,
) -> dict[str, Any]:
    """Compute exact LaBSE token lengths and truncation statistics per split."""
    audit: dict[str, Any] = {
        "encoder_model_id": ENCODER_MODEL_ID,
        "pinned_revision": PINNED_REVISION,
        "max_seq_length": MAX_SEQ_LENGTH,
        "preprocessing_version": PREPROCESSING_VERSION,
        "splits": {},
    }
    total_rows = 0
    total_trunc = 0

    for sp in ("train", "validation", "test"):
        texts = joined_by_sp[sp]
        ings = ings_by_sp[sp]
        enc = tokenizer(
            texts,
            add_special_tokens=True,
            truncation=False,
            return_attention_mask=False,
            return_token_type_ids=False,
        )
        tok_lens = np.array([len(ids) for ids in enc["input_ids"]], dtype=np.int32)
        trunc_mask = tok_lens > MAX_SEQ_LENGTH
        n_rows = len(texts)
        n_trunc = int(trunc_mask.sum())
        total_rows += n_rows
        total_trunc += n_trunc

        # Compare ingredient length for truncated vs non-truncated rows
        ing_char_lens = np.array([len(x) for x in ings], dtype=np.float64)
        ing_item_counts = np.array([len(parse_ingredients(x)[0]) for x in ings], dtype=np.float64)

        trunc_ing_chars = float(ing_char_lens[trunc_mask].mean()) if n_trunc > 0 else 0.0
        nontrunc_ing_chars = float(ing_char_lens[~trunc_mask].mean()) if n_trunc < n_rows else 0.0
        trunc_ing_items = float(ing_item_counts[trunc_mask].mean()) if n_trunc > 0 else 0.0
        nontrunc_ing_items = float(ing_item_counts[~trunc_mask].mean()) if n_trunc < n_rows else 0.0

        audit["splits"][sp] = {
            "n_rows": n_rows,
            "truncated_count": n_trunc,
            "truncated_pct": round(100.0 * n_trunc / n_rows, 4),
            "token_len_min": int(tok_lens.min()),
            "token_len_p50": float(np.percentile(tok_lens, 50)),
            "token_len_mean": round(float(tok_lens.mean()), 2),
            "token_len_p90": float(np.percentile(tok_lens, 90)),
            "token_len_p95": float(np.percentile(tok_lens, 95)),
            "token_len_p99": float(np.percentile(tok_lens, 99)),
            "token_len_max": int(tok_lens.max()),
            "mean_tokens_dropped_among_truncated": round(
                float((tok_lens[trunc_mask] - MAX_SEQ_LENGTH).mean()), 2
            ) if n_trunc > 0 else 0.0,
            "truncated_mean_ing_char_len": round(trunc_ing_chars, 1),
            "nontruncated_mean_ing_char_len": round(nontrunc_ing_chars, 1),
            "truncated_mean_parsed_ing_count": round(trunc_ing_items, 2),
            "nontruncated_mean_parsed_ing_count": round(nontrunc_ing_items, 2),
        }

    audit["total_rows"] = total_rows
    audit["total_truncated_count"] = total_trunc
    audit["total_truncated_pct"] = round(100.0 * total_trunc / total_rows, 4)
    return audit


def verify_block_a_cache(
    dfs: dict[str, pd.DataFrame],
    joined_by_sp: dict[str, list[str]],
    cache_dir: Path = BLOCK_A_CACHE_DIR,
) -> tuple[bool, dict[str, np.ndarray] | None, dict[str, Any]]:
    """Strictly verify Block A joined-text LaBSE cache integrity and provenance."""
    details: dict[str, Any] = {"cache_dir": str(cache_dir), "splits": {}}
    embs: dict[str, np.ndarray] = {}

    for sp in ("train", "validation", "test"):
        npy_path = cache_dir / f"{sp}.npy"
        man_path = cache_dir / f"{sp}_manifest.json"
        if not npy_path.exists() or not man_path.exists():
            details["splits"][sp] = {"exists": False}
            return False, None, details

        man = json.loads(man_path.read_text())
        exp_rids_sha = sha256_row_ids(dfs[sp]["row_id"].to_numpy(dtype=np.int64))
        exp_texts_sha = sha256_texts(joined_by_sp[sp])
        exp_cache_key = compute_joined_cache_key(exp_texts_sha)
        actual_file_sha = sha256_file(npy_path)

        arr = np.load(npy_path)
        norms = np.linalg.norm(arr.astype(np.float64), axis=1)
        checks = {
            "encoder_match": man.get("encoder_model_id") == ENCODER_MODEL_ID,
            "revision_match": man.get("pinned_revision") == PINNED_REVISION,
            "max_seq_256": man.get("max_seq_length") == MAX_SEQ_LENGTH,
            "dim_768": man.get("embedding_dim") == EMBEDDING_DIM and arr.shape == (len(dfs[sp]), EMBEDDING_DIM),
            "dtype_float32": arr.dtype == np.float32,
            "normalized_flag": man.get("normalize_embeddings") is True,
            "unit_norm_check": bool(np.allclose(norms, 1.0, atol=1e-4)),
            "finite_check": bool(np.isfinite(arr).all()),
            "preprocessing_version_match": man.get("preprocessing_version") == PREPROCESSING_VERSION,
            "row_ids_hash_match": man.get("row_ids_sha256") == exp_rids_sha,
            "texts_hash_match": man.get("texts_sha256") == exp_texts_sha,
            "cache_key_match": man.get("cache_key_sha256") == exp_cache_key,
            "file_sha_match": man.get("embedding_file_sha256") == actual_file_sha,
        }
        details["splits"][sp] = {
            "exists": True,
            "shape": list(arr.shape),
            "dtype": str(arr.dtype),
            "norm_min": round(float(norms.min()), 6),
            "norm_max": round(float(norms.max()), 6),
            "checks": checks,
            "all_passed": all(checks.values()),
            "manifest": man,
        }
        if not all(checks.values()):
            return False, None, details
        embs[sp] = arr

    return True, embs, details


def prepare_block_a_embeddings(
    dfs: dict[str, pd.DataFrame],
    joined_by_sp: dict[str, list[str]],
    ings_by_sp: dict[str, list[str]],
    cache_dir: Path = BLOCK_A_CACHE_DIR,
) -> dict[str, Any]:
    """Generate and verify Block A joined-text LaBSE cache + truncation audit."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    from sentence_transformers import SentenceTransformer
    from transformers import AutoTokenizer

    cache_dir.mkdir(parents=True, exist_ok=True)
    device = select_device(prefer_cpu_for_mlp=False)
    print(f"[Block A Prep] Loading local LaBSE tokenizer & encoder (device={device}, offline=True)...")

    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(
        ENCODER_MODEL_ID, revision=PINNED_REVISION, local_files_only=True
    )
    trunc_audit = run_truncation_audit(joined_by_sp, ings_by_sp, tokenizer)
    trunc_path = cache_dir / "truncation_audit.json"
    trunc_path.write_text(json.dumps(trunc_audit, indent=2))
    print(
        f"[Block A Prep] Truncation audit: {trunc_audit['total_truncated_count']:,} / "
        f"{trunc_audit['total_rows']:,} ({trunc_audit['total_truncated_pct']:.2f}%) exceed 256 tokens."
    )

    valid, _, existing_details = verify_block_a_cache(dfs, joined_by_sp, cache_dir)
    if valid:
        print("[Block A Prep] Compatible verified Block A cache already exists. Reusing without regeneration.")
        return {"reused_cache": True, "truncation_audit": trunc_audit, "verification": existing_details}

    encoder = SentenceTransformer(
        ENCODER_MODEL_ID,
        revision=PINNED_REVISION,
        device=device,
        local_files_only=True,
    )
    encoder.max_seq_length = MAX_SEQ_LENGTH
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad = False

    gen_summary: dict[str, Any] = {}
    with torch.inference_mode():
        for sp in ("train", "validation", "test"):
            texts = joined_by_sp[sp]
            t_sp = time.perf_counter()
            print(f"[Block A Prep] Encoding {sp} ({len(texts):,} rows, max_seq={MAX_SEQ_LENGTH})...")
            arr = encoder.encode(
                texts,
                batch_size=EMB_BATCH_SIZE,
                normalize_embeddings=NORMALIZE_EMBEDDINGS,
                convert_to_numpy=True,
                show_progress_bar=False,
            ).astype(np.float32)
            dur = time.perf_counter() - t_sp

            npy_path = cache_dir / f"{sp}.npy"
            np.save(npy_path, arr)
            file_sha = sha256_file(npy_path)
            rids_sha = sha256_row_ids(dfs[sp]["row_id"].to_numpy(dtype=np.int64))
            texts_sha = sha256_texts(texts)
            cache_key = compute_joined_cache_key(texts_sha)

            man = {
                "split_name": sp,
                "encoder_model_id": ENCODER_MODEL_ID,
                "pinned_revision": PINNED_REVISION,
                "preprocessing_version": PREPROCESSING_VERSION,
                "joined_text_format": "product name: {product_name_normalized} ingredients: {ingredients_normalized} (or ingredients: {ingredients_normalized} when product_name_normalized is empty)",
                "embedding_dim": EMBEDDING_DIM,
                "max_seq_length": MAX_SEQ_LENGTH,
                "normalize_embeddings": NORMALIZE_EMBEDDINGS,
                "dtype": "float32",
                "row_count": len(texts),
                "unique_text_count": len(set(texts)),
                "row_ids_sha256": rids_sha,
                "texts_sha256": texts_sha,
                "cache_key_sha256": cache_key,
                "split_parquet_sha256": EXPECTED_SPLIT_HASHES[sp],
                "embedding_file_sha256": file_sha,
                "device_used": device,
                "generation_sec": round(dur, 3),
                "created_utc": datetime.now(timezone.utc).isoformat(),
            }
            (cache_dir / f"{sp}_manifest.json").write_text(json.dumps(man, indent=2))
            gen_summary[sp] = {"generation_sec": round(dur, 3), "file_mb": round(npy_path.stat().st_size / (1024 * 1024), 2)}
            print(f"[Block A Prep] Saved {sp}.npy ({gen_summary[sp]['file_mb']} MB) in {dur:.2f}s.")

    ok, _, ver_details = verify_block_a_cache(dfs, joined_by_sp, cache_dir)
    if not ok:
        raise RuntimeError("Newly generated Block A cache failed strict verification!")
    total_sec = round(time.perf_counter() - t0, 3)
    print(f"[Block A Prep] All 3 splits verified OK in {total_sec:.2f}s total (peak RSS {peak_rss_mb():.1f} MB).")
    return {
        "reused_cache": False,
        "total_prep_sec": total_sec,
        "device_used": device,
        "per_split_generation": gen_summary,
        "truncation_audit": trunc_audit,
        "verification": ver_details,
    }


# ---------------------------------------------------------------------------
# Block B: Verified M6-F Ingredient Position-Weighted LaBSE Pooling
# ---------------------------------------------------------------------------
def load_and_verify_block_b(
    dfs: dict[str, pd.DataFrame],
    cache_dir: Path = BLOCK_B_CACHE_DIR,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Load and verify M6-F position-weighted ingredient pooling cache (`w_i = 1 / i`)."""
    t0 = time.perf_counter()
    man_path = cache_dir / "manifest.json"
    if not man_path.exists():
        raise RuntimeError(f"M6-F manifest missing: {man_path}")
    man = json.loads(man_path.read_text())

    if man.get("encoder_model_id") != ENCODER_MODEL_ID:
        raise RuntimeError(f"M6-F encoder mismatch: {man.get('encoder_model_id')}")
    if man.get("pinned_revision") != PINNED_REVISION:
        raise RuntimeError(f"M6-F revision mismatch: {man.get('pinned_revision')}")
    if man.get("max_seq_length") != MAX_SEQ_LENGTH or man.get("embedding_dim") != EMBEDDING_DIM:
        raise RuntimeError(f"M6-F config mismatch: {man}")

    # Re-parse ingredients deterministically to verify exact vocabulary & spot-check pooling
    uniq_set: set[str] = set()
    parsed_by_sp: dict[str, list[list[str]]] = {}
    parse_stats: dict[str, Any] = {}
    total_occ = 0
    for sp in ("train", "validation", "test"):
        rows: list[list[str]] = []
        empty_cnt = 0
        lengths: list[int] = []
        for raw_ing in dfs[sp]["ingredients_normalized"].tolist():
            items, ok = parse_ingredients(raw_ing if isinstance(raw_ing, str) else "")
            if not ok or not items:
                empty_cnt += 1
            rows.append(items)
            lengths.append(len(items))
            total_occ += len(items)
            uniq_set.update(items)
        parsed_by_sp[sp] = rows
        parse_stats[sp] = {
            "n_rows": len(rows),
            "empty_or_invalid_parse_count": empty_cnt,
            "mean_parsed_ingredients": round(float(np.mean(lengths)), 2),
            "median_parsed_ingredients": float(np.median(lengths)),
            "max_parsed_ingredients": int(np.max(lengths)),
        }

    if len(uniq_set) != man.get("unique_ingredient_count") or total_occ != man.get("total_ingredient_occurrences"):
        raise RuntimeError(
            f"M6-F parse count mismatch: got unique={len(uniq_set)}, occ={total_occ} vs manifest {man}"
        )

    uniq_list = sorted(uniq_set)
    str_to_idx = {s: i for i, s in enumerate(uniq_list)}
    uniq_embs = np.load(cache_dir / "unique_embeddings.npy", mmap_mode="r")

    block_b: dict[str, np.ndarray] = {}
    split_checks: dict[str, Any] = {}
    for sp in ("train", "validation", "test"):
        p_path = cache_dir / "pooled" / f"{sp}_pos_weighted.npy"
        arr = np.load(p_path).astype(np.float32)
        if arr.shape != (len(dfs[sp]), EMBEDDING_DIM):
            raise RuntimeError(f"Block B {sp} shape mismatch: {arr.shape}")
        if not np.isfinite(arr).all():
            raise RuntimeError(f"Block B {sp} contains non-finite values")

        # Spot-check 250 rows (first 200 + last 50) against fresh pool_position_weighted
        idxs = list(range(min(200, len(arr)))) + list(range(max(0, len(arr) - 50), len(arr)))
        max_diff = 0.0
        for r in idxs:
            items = parsed_by_sp[sp][r]
            embs = np.asarray(uniq_embs[[str_to_idx[it] for it in items]])
            recomp = pool_position_weighted(embs)
            max_diff = max(max_diff, float(np.max(np.abs(arr[r] - recomp))))
        if max_diff > 1e-5:
            raise RuntimeError(f"Block B {sp} pooling verification failed: max_diff={max_diff}")

        block_b[sp] = arr
        split_checks[sp] = {
            "path": str(p_path),
            "shape": list(arr.shape),
            "dtype": str(arr.dtype),
            "finite": True,
            "spot_check_rows": len(idxs),
            "spot_check_max_abs_diff": max_diff,
        }

    audit = {
        "reused_m6f_cache": True,
        "cache_dir": str(cache_dir),
        "manifest": man,
        "weighting_formula": "w_i = 1 / i for i = 1..n (normalized by sum(w_i))",
        "unique_ingredient_count": len(uniq_set),
        "total_ingredient_occurrences": total_occ,
        "parse_stats": parse_stats,
        "split_checks": split_checks,
        "load_and_verify_sec": round(time.perf_counter() - t0, 3),
    }
    return block_b, audit


# ---------------------------------------------------------------------------
# Block C: Four-Block TF-IDF + One Train-Fitted TruncatedSVD(256)
# ---------------------------------------------------------------------------
def build_block_c_tfidf_svd(
    names_by_sp: dict[str, list[str]],
    ings_by_sp: dict[str, list[str]],
    *,
    n_components: int = SVD_COMPONENTS,
    random_state: int = SVD_RANDOM_STATE,
    force_fallback: bool = False,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Build 4 independent TF-IDF blocks and fit one train-only TruncatedSVD."""
    t_vec_start = time.perf_counter()
    used_fallback = False
    fallback_reason: str | None = None

    def _fit_transform_blocks(max_features: int | None) -> tuple[dict[str, csr_matrix], dict[str, int]]:
        wp = dict(E3_M1_TFIDF_WORD_PARAMS)
        cp = dict(E3_M1_TFIDF_CHAR_PARAMS)
        if max_features is not None:
            wp["max_features"] = max_features
            cp["max_features"] = max_features

        vec_nw = TfidfVectorizer(**wp)
        vec_nc = TfidfVectorizer(**cp)
        vec_iw = TfidfVectorizer(**wp)
        vec_ic = TfidfVectorizer(**cp)

        nw_tr = vec_nw.fit_transform(names_by_sp["train"])
        nw_va = vec_nw.transform(names_by_sp["validation"])
        nw_te = vec_nw.transform(names_by_sp["test"])

        nc_tr = vec_nc.fit_transform(names_by_sp["train"])
        nc_va = vec_nc.transform(names_by_sp["validation"])
        nc_te = vec_nc.transform(names_by_sp["test"])

        iw_tr = vec_iw.fit_transform(ings_by_sp["train"])
        iw_va = vec_iw.transform(ings_by_sp["validation"])
        iw_te = vec_iw.transform(ings_by_sp["test"])

        ic_tr = vec_ic.fit_transform(ings_by_sp["train"])
        ic_va = vec_ic.transform(ings_by_sp["validation"])
        ic_te = vec_ic.transform(ings_by_sp["test"])

        dims = {
            "name_word": int(nw_tr.shape[1]),
            "name_char": int(nc_tr.shape[1]),
            "ingredient_word": int(iw_tr.shape[1]),
            "ingredient_char": int(ic_tr.shape[1]),
        }
        # Exact required horizontal concatenation order:
        # [name_word | name_char | ingredient_word | ingredient_char]
        mats = {
            "train": hstack([nw_tr, nc_tr, iw_tr, ic_tr], format="csr"),
            "validation": hstack([nw_va, nc_va, iw_va, ic_va], format="csr"),
            "test": hstack([nw_te, nc_te, iw_te, ic_te], format="csr"),
        }
        return mats, dims

    max_feat_arg = E3_M2_MAX_FEATURES if force_fallback else None
    mats, block_dims = _fit_transform_blocks(max_feat_arg)
    vec_sec = time.perf_counter() - t_vec_start

    # Fit one TruncatedSVD on training matrix only
    try:
        t_svd_fit = time.perf_counter()
        svd = TruncatedSVD(n_components=n_components, random_state=random_state)
        X_tr_svd = svd.fit_transform(mats["train"]).astype(np.float32)
        svd_fit_sec = time.perf_counter() - t_svd_fit
    except MemoryError as exc:
        if force_fallback:
            raise
        used_fallback = True
        fallback_reason = f"Uncapped E3 M1 C1 SVD raised MemoryError: {exc}; switched to E3 M2 max_features={E3_M2_MAX_FEATURES}."
        t_vec_start = time.perf_counter()
        mats, block_dims = _fit_transform_blocks(E3_M2_MAX_FEATURES)
        vec_sec = time.perf_counter() - t_vec_start
        t_svd_fit = time.perf_counter()
        svd = TruncatedSVD(n_components=n_components, random_state=random_state)
        X_tr_svd = svd.fit_transform(mats["train"]).astype(np.float32)
        svd_fit_sec = time.perf_counter() - t_svd_fit

    t_va = time.perf_counter()
    X_va_svd = svd.transform(mats["validation"]).astype(np.float32)
    va_sec = time.perf_counter() - t_va

    t_te = time.perf_counter()
    X_te_svd = svd.transform(mats["test"]).astype(np.float32)
    te_sec = time.perf_counter() - t_te

    evr = svd.explained_variance_ratio_.astype(np.float64)
    cum_evr = float(np.sum(evr))

    block_c = {"train": X_tr_svd, "validation": X_va_svd, "test": X_te_svd}
    report = {
        "tfidf_config_source": "E3_M2_capped_fallback" if (used_fallback or force_fallback) else "E3_M1_C1_uncapped_primary",
        "used_fallback": bool(used_fallback or force_fallback),
        "fallback_reason": fallback_reason,
        "concat_order": "[name_word | name_char | ingredient_word | ingredient_char]",
        "block_dimensions": block_dims,
        "total_tfidf_dimension": int(mats["train"].shape[1]),
        "train_sparse_nnz": int(mats["train"].nnz),
        "train_sparse_memory_mb": round(sparse_nbytes(mats["train"]) / (1024.0 * 1024.0), 3),
        "svd_n_components": n_components,
        "svd_random_state": random_state,
        "svd_fitted_on_train_only": True,
        "explained_variance_ratio_top10": [round(float(x), 6) for x in evr[:10]],
        "explained_variance_ratio_min": round(float(evr.min()), 6),
        "explained_variance_ratio_max": round(float(evr.max()), 6),
        "cumulative_explained_variance": round(cum_evr, 6),
        "tfidf_vectorization_sec": round(vec_sec, 3),
        "svd_fit_transform_train_sec": round(svd_fit_sec, 3),
        "svd_transform_validation_sec": round(va_sec, 3),
        "svd_transform_test_sec": round(te_sec, 3),
        "peak_rss_mb_after_svd": round(peak_rss_mb(), 2),
    }
    return block_c, report


# ---------------------------------------------------------------------------
# Final Feature Concatenation & Scale Audit
# ---------------------------------------------------------------------------
def assemble_final_features(
    block_a: dict[str, np.ndarray],
    block_b: dict[str, np.ndarray],
    block_c: dict[str, np.ndarray],
    *,
    scale_ratio_threshold: float = 2.0,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Audit feature scales, conditionally standardize SVD on train only, and concatenate [A | B | C]."""
    raw_stats = {
        "block_a_joined_labse": block_scale_stats(block_a["train"]),
        "block_b_ing_pos_weighted_labse": block_scale_stats(block_b["train"]),
        "block_c_tfidf_svd_raw": block_scale_stats(block_c["train"]),
    }

    ref_std = 0.5 * (raw_stats["block_a_joined_labse"]["std"] + raw_stats["block_b_ing_pos_weighted_labse"]["std"])
    ref_norm = 0.5 * (raw_stats["block_a_joined_labse"]["l2_norm_mean"] + raw_stats["block_b_ing_pos_weighted_labse"]["l2_norm_mean"])
    svd_std = raw_stats["block_c_tfidf_svd_raw"]["std"]
    svd_norm = raw_stats["block_c_tfidf_svd_raw"]["l2_norm_mean"]

    std_ratio = svd_std / max(ref_std, 1e-12)
    norm_ratio = svd_norm / max(ref_norm, 1e-12)
    needs_scaling = (
        std_ratio > scale_ratio_threshold
        or std_ratio < (1.0 / scale_ratio_threshold)
        or norm_ratio > scale_ratio_threshold
        or norm_ratio < (1.0 / scale_ratio_threshold)
    )

    if needs_scaling:
        scaler = StandardScaler()
        c_tr = scaler.fit_transform(block_c["train"]).astype(np.float32)
        c_va = scaler.transform(block_c["validation"]).astype(np.float32)
        c_te = scaler.transform(block_c["test"]).astype(np.float32)
        block_c_final = {"train": c_tr, "validation": c_va, "test": c_te}
        scaling_reason = (
            f"Raw SVD scale differed substantially from LaBSE blocks (std_ratio={std_ratio:.3f}, "
            f"norm_ratio={norm_ratio:.3f}, threshold={scale_ratio_threshold}); applied train-only StandardScaler to Block C."
        )
    else:
        block_c_final = block_c
        scaling_reason = (
            f"Raw SVD scale was already well-aligned with LaBSE blocks (std_ratio={std_ratio:.3f}, "
            f"norm_ratio={norm_ratio:.3f}, within [{1.0/scale_ratio_threshold:.2f}, {scale_ratio_threshold:.2f}]); "
            f"no SVD standardization required (avoids inflating 256-d SVD L2 norm to ~16.0 vs LaBSE ~0.74-1.0)."
        )

    final_x: dict[str, np.ndarray] = {}
    for sp in ("train", "validation", "test"):
        if not (len(block_a[sp]) == len(block_b[sp]) == len(block_c_final[sp])):
            raise RuntimeError(f"Row count mismatch across blocks on {sp}")
        X = np.concatenate([block_a[sp], block_b[sp], block_c_final[sp]], axis=1).astype(np.float32)
        if X.shape[1] != FINAL_DIM:
            raise RuntimeError(f"Expected {FINAL_DIM}-d final matrix on {sp}, got {X.shape}")
        if not np.isfinite(X).all():
            raise RuntimeError(f"Non-finite values detected in final feature matrix on {sp}")
        final_x[sp] = X

    scale_audit = {
        "concat_order": "[joined_text_LaBSE (768) | ingredient_pooling_LaBSE (768) | TF-IDF_SVD (256)]",
        "final_dimension": FINAL_DIM,
        "train_raw_block_stats": raw_stats,
        "svd_vs_labse_std_ratio": round(float(std_ratio), 4),
        "svd_vs_labse_l2_norm_ratio": round(float(norm_ratio), 4),
        "svd_standardized": bool(needs_scaling),
        "svd_scaling_explanation": scaling_reason,
        "train_final_block_c_stats": block_scale_stats(block_c_final["train"]),
        "train_final_concat_stats": block_scale_stats(final_x["train"]),
    }
    return final_x, scale_audit


# ---------------------------------------------------------------------------
# Model Architecture & Training
# ---------------------------------------------------------------------------
class E3M4MLP(nn.Module):
    """Straightforward Softmax-only MLP (in_dim -> 512 -> 256 -> 7, ReLU, Dropout=0.4)."""

    def __init__(self, in_dim: int = FINAL_DIM, dropout: float = DROPOUT, num_classes: int = 7) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def predict_probs(model: nn.Module, X: np.ndarray, device: str, batch_size: int = 512) -> np.ndarray:
    model.eval()
    loader = DataLoader(TensorDataset(torch.from_numpy(X)), batch_size=batch_size, shuffle=False)
    chunks: list[np.ndarray] = []
    with torch.no_grad():
        for (xb,) in loader:
            logits = model(xb.to(device))
            probs = F.softmax(logits, dim=-1).cpu().numpy()
            chunks.append(probs)
    out = np.vstack(chunks).astype(np.float64)
    # Renormalize strictly to sum to 1.0 in float64
    out = np.clip(out, 1e-12, 1.0)
    out /= out.sum(axis=1, keepdims=True)
    return out


def train_single_seed(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    *,
    seed: int,
    device: str,
    dropout: float = DROPOUT,
    lr: float = LR,
    weight_decay: float = WEIGHT_DECAY,
    batch_size: int = BATCH_SIZE,
    max_epochs: int = MAX_EPOCHS,
    patience: int = PATIENCE,
) -> tuple[E3M4MLP, dict[str, Any]]:
    """Train one seed of E3M4MLP with early stopping on validation macro-F1."""
    seed_everything(seed)
    gen = torch.Generator()
    gen.manual_seed(seed)

    tr_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr).long()),
        batch_size=batch_size,
        shuffle=True,
        generator=gen,
    )

    model = E3M4MLP(in_dim=X_tr.shape[1], dropout=dropout, num_classes=7).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_val_f1 = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    stale = 0
    history: list[dict[str, float]] = []

    t0 = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        model.train()
        tr_loss_sum = 0.0
        n_tr = 0
        for xb, yb in tr_loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            loss = F.cross_entropy(logits, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            tr_loss_sum += float(loss.item()) * len(yb)
            n_tr += len(yb)

        val_probs = predict_probs(model, X_va, device=device)
        val_preds = np.argmax(val_probs, axis=1)
        val_macro_f1 = float(f1_score(y_va, val_preds, average="macro", zero_division=0))
        val_loss = float(-np.mean(np.log(np.clip(val_probs[np.arange(len(y_va)), y_va], 1e-12, 1.0))))
        tr_loss = tr_loss_sum / n_tr

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(tr_loss, 6),
                "val_loss": round(val_loss, 6),
                "val_macro_f1": round(val_macro_f1, 6),
            }
        )

        if val_macro_f1 > best_val_f1 + 1e-6:
            best_val_f1 = val_macro_f1
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break

    fit_sec = time.perf_counter() - t0
    assert best_state is not None
    model.load_state_dict(best_state)
    return model, {
        "seed": seed,
        "best_epoch": best_epoch,
        "stopped_epoch": epoch,
        "best_val_macro_f1": round(best_val_f1, 6),
        "best_val_loss": round(best_val_loss, 6),
        "fit_sec": round(fit_sec, 3),
        "history": history,
    }


def average_seed_probabilities(prob_list: list[np.ndarray]) -> np.ndarray:
    """Average class probability vectors across completed seeds."""
    if not prob_list:
        raise ValueError("Cannot average empty probability list")
    avg = np.mean(np.stack(prob_list, axis=0), axis=0).astype(np.float64)
    avg = np.clip(avg, 1e-12, 1.0)
    avg /= avg.sum(axis=1, keepdims=True)
    return avg


# ---------------------------------------------------------------------------
# Subgroups, Comparisons & Error Analysis
# ---------------------------------------------------------------------------
def build_canonical_unseen_mask(df_test: pd.DataFrame) -> tuple[np.ndarray, dict[str, Any]]:
    """Load canonical `product_name_key` unseen test row IDs (4,650 unseen / 2,176 seen+empty)."""
    unseen_df = pd.read_parquet(NAME_UNSEEN_PARQUET_PATH, columns=["row_id"])
    unseen_ids = set(unseen_df["row_id"].astype(int).tolist())
    test_ids = df_test["row_id"].astype(int).to_numpy()
    unseen_mask = np.array([rid in unseen_ids for rid in test_ids], dtype=bool)
    n_unseen = int(unseen_mask.sum())
    n_seen_empty = int((~unseen_mask).sum())
    if n_unseen != 4650 or n_seen_empty != 2176:
        raise RuntimeError(f"Canonical partition count mismatch: unseen={n_unseen}, seen+empty={n_seen_empty}")
    return unseen_mask, {
        "definition": "canonical product_name_key partition from data/splits/test_name_unseen.parquet",
        "unseen_count": n_unseen,
        "seen_plus_empty_count": n_seen_empty,
        "total_count": len(df_test),
    }


def paired_mcnemar_summary(
    y_true: np.ndarray,
    preds_a: np.ndarray,
    preds_b: np.ndarray,
    probs_a: np.ndarray | None = None,
    probs_b: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute paired McNemar exact test and metric deltas (model A minus comparator B)."""
    corr_a = preds_a == y_true
    corr_b = preds_b == y_true
    n01 = int(np.sum((~corr_a) & corr_b))  # A wrong, B right
    n10 = int(np.sum(corr_a & (~corr_b)))  # A right, B wrong
    n_disc = n01 + n10
    p_val = float(binomtest(min(n01, n10), n_disc, 0.5).pvalue) if n_disc > 0 else 1.0

    acc_a = float(np.mean(corr_a))
    acc_b = float(np.mean(corr_b))
    out: dict[str, Any] = {
        "n_samples": int(len(y_true)),
        "e3_m4_exact_accuracy": round(acc_a, 6),
        "comparator_exact_accuracy": round(acc_b, 6),
        "delta_exact_accuracy_pp": round(100.0 * (acc_a - acc_b), 4),
        "n_e3_m4_right_comp_wrong": n10,
        "n_e3_m4_wrong_comp_right": n01,
        "mcnemar_raw_p": p_val,
    }
    if probs_a is not None and probs_b is not None:
        m_a = compute_all_metrics(y_true, preds_a, probs_a)
        m_b = compute_all_metrics(y_true, preds_b, probs_b)
        out["comparator_metrics"] = {
            "exact_accuracy": m_b["exact_accuracy"],
            "adjacent_accuracy_pm1": m_b["adjacent_accuracy_pm1"],
            "three_tier_accuracy": m_b["three_tier_accuracy"],
            "macro_f1": m_b["macro_f1"],
            "ordinal_mae": m_b["ordinal_mae"],
            "qwk": m_b["qwk"],
            "multiclass_log_loss": m_b["multiclass_log_loss"],
            "multiclass_brier_score": m_b["multiclass_brier_score"],
            "ece": m_b["ece"],
        }
        out["delta_adjacent_pp"] = round(100.0 * (m_a["adjacent_accuracy_pm1"] - m_b["adjacent_accuracy_pm1"]), 4)
        out["delta_three_tier_pp"] = round(100.0 * (m_a["three_tier_accuracy"] - m_b["three_tier_accuracy"]), 4)
        out["delta_macro_f1"] = round(m_a["macro_f1"] - m_b["macro_f1"], 6)
        out["delta_mae"] = round(m_a["ordinal_mae"] - m_b["ordinal_mae"], 6)
        out["delta_qwk"] = round(m_a["qwk"] - m_b["qwk"], 6)
    return out


def _load_aligned_preds(
    path: Path, test_row_ids: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Load comparator test prediction parquet aligned strictly by test row_id order."""
    df = pd.read_parquet(path)
    df = df.set_index("row_id").loc[test_row_ids].reset_index()
    probs = df[PROB_COLS].to_numpy(dtype=np.float64)
    probs = np.clip(probs, 1e-12, 1.0)
    probs /= probs.sum(axis=1, keepdims=True)
    if "predicted_ordinal" in df.columns:
        preds = df["predicted_ordinal"].to_numpy(dtype=np.int64)
    elif "predicted_ordinal_class" in df.columns:
        preds = df["predicted_ordinal_class"].to_numpy(dtype=np.int64)
    else:
        preds = labels_to_ordinal(df["predicted_grade"].tolist())
    return preds, probs


def _load_5seed_ensemble_from_dir(
    pred_dir: Path, pattern: str, test_row_ids: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Average probabilities across 5 saved seed parquet files."""
    prob_list: list[np.ndarray] = []
    for s in range(5):
        _, probs = _load_aligned_preds(pred_dir / pattern.format(seed=s), test_row_ids)
        prob_list.append(probs)
    ens_probs = average_seed_probabilities(prob_list)
    ens_preds = np.argmax(ens_probs, axis=1)
    return ens_preds, ens_probs


def run_all_comparisons(
    df_test: pd.DataFrame,
    y_test: np.ndarray,
    ens_preds: np.ndarray,
    ens_probs: np.ndarray,
    seed0_preds: np.ndarray,
    seed0_probs: np.ndarray,
    unseen_mask: np.ndarray,
    k_completed: int,
) -> dict[str, Any]:
    """Run paired comparisons against E1 M4, E2 M4, E3 M1 C1, E3 M2 C1, E3 M3, and M6-F."""
    test_row_ids = df_test["row_id"].astype(int).to_numpy()

    comparators: list[dict[str, Any]] = []

    # 1. E1 M4 — LaBSE Softmax-only (5-seed ensemble from test/m4_seed{0..4} + seed-0)
    e1_m4_ens_p, e1_m4_ens_pr = _load_5seed_ensemble_from_dir(E1_M4_DIR / "predictions" / "test", "m4_seed{seed}.parquet", test_row_ids)
    e1_m4_s0_p, e1_m4_s0_pr = _load_aligned_preds(E1_M4_DIR / "predictions" / "test" / "m4_seed0.parquet", test_row_ids)
    comparators.append({
        "id": "E1_M4",
        "name": "E1 M4 — Ingredients LaBSE Softmax (5-Seed)",
        "comparison_type": "exploratory_different_input_representation",
        "comparator_seeds": 5,
        "ens": (e1_m4_ens_p, e1_m4_ens_pr),
        "seed0": (e1_m4_s0_p, e1_m4_s0_pr),
    })

    # 2. E2 M4 — Product-name LaBSE + TF-IDF/SVD Softmax (5-seed ensemble + seed-0)
    e2_m4_ens_p, e2_m4_ens_pr = _load_aligned_preds(E2_M4_DIR / "predictions" / "e2_m4_ensemble_test_predictions.parquet", test_row_ids)
    e2_m4_s0_p, e2_m4_s0_pr = _load_aligned_preds(E2_M4_DIR / "predictions" / "per_seed" / "e2_m4_seed0_test.parquet", test_row_ids)
    comparators.append({
        "id": "E2_M4",
        "name": "E2 M4 — Product-Name LaBSE + TF-IDF/SVD (5-Seed)",
        "comparison_type": "exploratory_different_input_representation",
        "comparator_seeds": 5,
        "ens": (e2_m4_ens_p, e2_m4_ens_pr),
        "seed0": (e2_m4_s0_p, e2_m4_s0_pr),
    })

    # 3. E3 M1 C1 — Combined four-block TF-IDF Logistic Regression (deterministic 1-model)
    e3_m1_p, e3_m1_pr = _load_aligned_preds(E3_M1_DIR / "artifacts" / "c1_test_predictions.parquet", test_row_ids)
    comparators.append({
        "id": "E3_M1_C1",
        "name": "E3 M1 C1 — Combined 4-Block TF-IDF LogReg (Deterministic)",
        "comparison_type": "controlled_same_input_columns_different_model_family",
        "comparator_seeds": 1,
        "ens": (e3_m1_p, e3_m1_pr),
        "seed0": None,
    })

    # 4. E3 M2 C1 — Combined four-block TF-IDF XGBoost (5-seed ensemble + seed-0)
    e3_m2_ens_p, e3_m2_ens_pr = _load_aligned_preds(E3_M2_DIR / "predictions" / "e3_m2_test_predictions.parquet", test_row_ids)
    e3_m2_s0_p, e3_m2_s0_pr = _load_aligned_preds(E3_M2_DIR / "predictions" / "per_seed" / "e3_m2_seed0_test.parquet", test_row_ids)
    comparators.append({
        "id": "E3_M2_C1",
        "name": "E3 M2 C1 — Combined 4-Block TF-IDF XGBoost (5-Seed)",
        "comparison_type": "controlled_same_input_columns_different_model_family",
        "comparator_seeds": 5,
        "ens": (e3_m2_ens_p, e3_m2_ens_pr),
        "seed0": (e3_m2_s0_p, e3_m2_s0_pr),
    })

    # 5. E3 M3 — Combined LaBSE Dual CORAL/Softmax MLP (5-seed ensemble + seed-0)
    e3_m3_ens_p, e3_m3_ens_pr = _load_aligned_preds(E3_M3_DIR / "predictions" / "e3_m3_ensemble_blend_test_predictions.parquet", test_row_ids)
    e3_m3_s0_p, e3_m3_s0_pr = _load_aligned_preds(E3_M3_DIR / "predictions" / "per_seed" / "e3_m3_seed0_blend_test.parquet", test_row_ids)
    comparators.append({
        "id": "E3_M3",
        "name": "E3 M3 — Combined LaBSE Dual CORAL/Softmax MLP (5-Seed)",
        "comparison_type": "controlled_same_input_columns_same_mlp_family",
        "comparator_seeds": 5,
        "ens": (e3_m3_ens_p, e3_m3_ens_pr),
        "seed0": (e3_m3_s0_p, e3_m3_s0_pr),
    })

    # 6. M6-F — Ingredient position-weighted pooling reference (exploratory, ingredients-only)
    m6f_ens_p, m6f_ens_pr = _load_5seed_ensemble_from_dir(M6F_DIR / "predictions" / "test", "m6a_seed{seed}.parquet", test_row_ids)
    m6f_s0_p, m6f_s0_pr = _load_aligned_preds(M6F_DIR / "predictions" / "test" / "m6a_seed0.parquet", test_row_ids)
    comparators.append({
        "id": "M6_F",
        "name": "M6-F — Full-List + Position-Weighted Ingredient LaBSE (5-Seed, Exploratory)",
        "comparison_type": "exploratory_different_input_representation",
        "comparator_seeds": 5,
        "ens": (m6f_ens_p, m6f_ens_pr),
        "seed0": (m6f_s0_p, m6f_s0_pr),
    })

    full_results: list[dict[str, Any]] = []
    unseen_results: list[dict[str, Any]] = []
    seed0_full_results: list[dict[str, Any]] = []

    for comp in comparators:
        cp_ens, cpr_ens = comp["ens"]
        seed_diff_note = (
            "matched_seed_count"
            if comp["comparator_seeds"] == k_completed
            else f"seed_count_differs (E3_M4={k_completed} vs comparator={comp['comparator_seeds']})"
        )
        full_entry = {
            "comparator_id": comp["id"],
            "comparator_name": comp["name"],
            "comparison_type": comp["comparison_type"],
            "seed_match_note": seed_diff_note,
            **paired_mcnemar_summary(y_test, ens_preds, cp_ens, ens_probs, cpr_ens),
        }
        unseen_entry = {
            "comparator_id": comp["id"],
            "comparator_name": comp["name"],
            "comparison_type": comp["comparison_type"],
            "seed_match_note": seed_diff_note,
            **paired_mcnemar_summary(
                y_test[unseen_mask],
                ens_preds[unseen_mask],
                cp_ens[unseen_mask],
                ens_probs[unseen_mask],
                cpr_ens[unseen_mask],
            ),
        }
        full_results.append(full_entry)
        unseen_results.append(unseen_entry)

        if comp["seed0"] is not None:
            cp_s0, cpr_s0 = comp["seed0"]
            seed0_full_results.append({
                "comparator_id": comp["id"],
                "comparator_name": comp["name"],
                "comparison_type": comp["comparison_type"],
                **paired_mcnemar_summary(y_test, seed0_preds, cp_s0, seed0_probs, cpr_s0),
            })

    # Apply Holm-Bonferroni separately to Full Test and Canonical Unseen
    full_adj = holm_bonferroni([r["mcnemar_raw_p"] for r in full_results])
    for r, adj in zip(full_results, full_adj):
        r["mcnemar_holm_p"] = adj
        r["significant_holm_005"] = bool(adj < 0.05)

    unseen_adj = holm_bonferroni([r["mcnemar_raw_p"] for r in unseen_results])
    for r, adj in zip(unseen_results, unseen_adj):
        r["mcnemar_holm_p"] = adj
        r["significant_holm_005"] = bool(adj < 0.05)

    s0_adj = holm_bonferroni([r["mcnemar_raw_p"] for r in seed0_full_results])
    for r, adj in zip(seed0_full_results, s0_adj):
        r["mcnemar_holm_p"] = adj
        r["significant_holm_005"] = bool(adj < 0.05)

    return {
        "ensemble_full_test": full_results,
        "ensemble_canonical_unseen": unseen_results,
        "seed0_vs_seed0_full_test": seed0_full_results,
    }


def build_error_analysis(
    df_test: pd.DataFrame,
    y_test: np.ndarray,
    ens_preds: np.ndarray,
    ens_probs: np.ndarray,
) -> dict[str, Any]:
    """Compute error severity breakdown and representative correct/incorrect examples."""
    abs_err = np.abs(ens_preds - y_test)
    n_total = len(y_test)
    n_incorrect = int(np.sum(abs_err >= 1))
    n_err_1 = int(np.sum(abs_err == 1))
    n_err_ge2 = int(np.sum(abs_err >= 2))
    n_err_ge3 = int(np.sum(abs_err >= 3))

    def _row_example(idx: int) -> dict[str, Any]:
        pn = normalize_text_nfc(df_test.iloc[idx]["product_name_normalized"])
        ing = normalize_text_nfc(df_test.iloc[idx]["ingredients_normalized"])
        return {
            "row_id": int(df_test.iloc[idx]["row_id"]),
            "product_name": pn[:100],
            "ingredients_preview": ing[:140] + ("..." if len(ing) > 140 else ""),
            "true_grade": DISPLAY_CLASSES[int(y_test[idx])],
            "predicted_grade": DISPLAY_CLASSES[int(ens_preds[idx])],
            "abs_grade_error": int(abs_err[idx]),
            "predicted_prob": round(float(ens_probs[idx, ens_preds[idx]]), 4),
            "true_grade_prob": round(float(ens_probs[idx, y_test[idx]]), 4),
        }

    # Deterministic representative examples: 5 confident correct, 5 adjacent errors, 5 large errors (>=3)
    correct_idxs = np.where(abs_err == 0)[0]
    err1_idxs = np.where(abs_err == 1)[0]
    err3_idxs = np.where(abs_err >= 3)[0]

    max_probs = np.max(ens_probs, axis=1)
    top_correct = correct_idxs[np.argsort(-max_probs[correct_idxs])[:5]].tolist() if len(correct_idxs) else []
    top_err1 = err1_idxs[np.argsort(-max_probs[err1_idxs])[:5]].tolist() if len(err1_idxs) else []
    top_err3 = err3_idxs[np.argsort(-max_probs[err3_idxs])[:5]].tolist() if len(err3_idxs) else []

    return {
        "n_total": n_total,
        "n_correct": n_total - n_incorrect,
        "n_incorrect": n_incorrect,
        "incorrect_pct": round(100.0 * n_incorrect / n_total, 4),
        "errors_within_1_grade_count": n_err_1,
        "errors_within_1_grade_pct_of_all": round(100.0 * n_err_1 / n_total, 4),
        "errors_within_1_grade_pct_of_errors": round(100.0 * n_err_1 / max(n_incorrect, 1), 4),
        "errors_ge_2_grades_count": n_err_ge2,
        "errors_ge_2_grades_pct_of_all": round(100.0 * n_err_ge2 / n_total, 4),
        "errors_ge_2_grades_pct_of_errors": round(100.0 * n_err_ge2 / max(n_incorrect, 1), 4),
        "errors_ge_3_grades_count": n_err_ge3,
        "errors_ge_3_grades_pct_of_all": round(100.0 * n_err_ge3 / n_total, 4),
        "errors_ge_3_grades_pct_of_errors": round(100.0 * n_err_ge3 / max(n_incorrect, 1), 4),
        "representative_examples": {
            "confident_correct": [_row_example(i) for i in top_correct],
            "adjacent_1_grade_errors": [_row_example(i) for i in top_err1],
            "large_ge3_grade_errors": [_row_example(i) for i in top_err3],
        },
    }


def save_predictions_table(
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
# Report Generator (All 23 Required Sections)
# ---------------------------------------------------------------------------
def write_markdown_report(summary: dict[str, Any], out_path: Path) -> None:
    k = summary["k_completed_of_5"]
    ens_label = f"{k}-of-5 Seed Probability Ensemble" if k < 5 else "5-Seed Probability Ensemble"
    ens_m = summary["ensemble_test_metrics"]
    cis = summary["ensemble_bootstrap_cis"]
    su = summary["seen_unseen_metrics"]
    org = summary["organic_cue_metrics"]
    trunc = summary["truncation_audit"]
    svd = summary["block_c_tfidf_svd"]
    scale = summary["feature_scale_audit"]
    err = summary["error_analysis"]
    comps = summary["comparisons"]
    abl = summary["optional_validation_ablations"]
    rt = summary["runtime_report"]

    def _ci(key: str, pct: bool = False) -> str:
        pt = ens_m[key]
        c = cis[key]
        if pct:
            return f"{pt*100:.2f}% [{c['ci_95_low']*100:.2f}%, {c['ci_95_high']*100:.2f}%]"
        return f"{pt:.4f} [{c['ci_95_low']:.4f}, {c['ci_95_high']:.4f}]"

    lines: list[str] = [
        f"# Phase 2A — E3 / Model 4: Combined LaBSE + Ingredient Position-Weighted Pooling + TF-IDF/SVD MLP",
        "",
        "> **Scope & Interpretation Notice:** E3 M4 predicts existing Open Food Facts 7-class Eco-Grade labels (`A+..F`) strictly from `product_name_normalized` and `ingredients_normalized` on the approved Strategy A (`A_conservative`: `31,850` / `6,826` / `6,826`) split. Text-based predictions do not independently calculate environmental impact or perform lifecycle assessment (LCA).",
        "",
        "## 1. Executive Summary",
        f"- **Model:** `{MODEL_ID}` (`[Block A: 768-d joined LaBSE | Block B: 768-d M6-F position-weighted ingredient LaBSE | Block C: 256-d 4-block TF-IDF TruncatedSVD]` = `1,792-d`, Softmax-only MLP `1792 -> 512 -> 256 -> 7`).",
        f"- **Completed Seeds:** `{k}/5` (`{summary['completed_seeds']}`), reported as **{ens_label}**.",
        f"- **Full Test (`n=6,826`) Ensemble:** Exact Acc **{_ci('exact_accuracy', True)}**, Adj ±1 **{_ci('adjacent_accuracy_pm1', True)}**, 3-Tier **{_ci('three_tier_accuracy', True)}**, Macro-F1 **{_ci('macro_f1')}**, MAE **{_ci('ordinal_mae')}**, QWK **{ens_m['qwk']:.4f}**, Log Loss **{_ci('multiclass_log_loss')}**, Brier **{_ci('multiclass_brier_score')}**, ECE **{_ci('ece')}**.",
        f"- **Canonical Seen/Unseen (`product_name_key`):** Unseen (`4,650`) Exact Acc `{su['canonical_unseen']['exact_accuracy']*100:.2f}%` vs Seen+Empty (`2,176`) `{su['canonical_seen_plus_empty']['exact_accuracy']*100:.2f}%` (exact partition identity verified: `{su['weighted_partition_check']['verified']}`).",
        f"- **Main Run Runtime (excluding separate embedding prep):** `{rt['total_main_elapsed_sec']:.2f}s` on `{rt['mlp_device']}` (Peak RSS `{rt['peak_rss_mb']:.1f} MB`).",
        "",
        "## 2. Dataset & Split Verification",
        f"- Strategy: `A_conservative` verified against `{summary['split_verification']['approval_record']}`.",
        "- All three SHA-256 hashes, row counts (`31,850` / `6,826` / `6,826`), row-ID uniqueness/disjointness (`0` overlap), and 7-class grade counts matched exactly.",
        "- Input columns strictly limited to `product_name_normalized` and `ingredients_normalized`.",
        "",
        "## 3. Cache Provenance & Embedding Preparation",
        f"- **Block A (Joined-Text LaBSE):** Dedicated cache at `{summary['block_a_cache_audit']['cache_dir']}`, encoder `{ENCODER_MODEL_ID}` (rev `{PINNED_REVISION}`), `max_seq_length=256`, `768-d`, `normalize_embeddings=True`, `float32`, `preprocessing_version={PREPROCESSING_VERSION}`. All 13 integrity checks (text SHA-256, row-ID SHA-256, cache key, file SHA-256, unit norms, finiteness) passed on all 3 splits.",
        f"- **Block B (M6-F Position-Weighted Ingredient Pooling):** Reused verified cache at `{summary['block_b_cache_audit']['cache_dir']}` without modification. Spot-check recomputation against `unique_embeddings.npy` matched with max abs diff `<= {max(v['spot_check_max_abs_diff'] for v in summary['block_b_cache_audit']['split_checks'].values()):.2e}`.",
        "",
        "## 4. Block A Joined-Text Construction & Truncation Audit",
        "- Format (`e3_m4_joined_v1`): `product name: {product_name_normalized} ingredients: {ingredients_normalized}` when product name is non-empty; `ingredients: {ingredients_normalized}` when product name is empty.",
        "",
        "| Split | Rows | Truncated (>256 tok) | % Truncated | Median Tok | Mean Tok | P95 Tok | Max Tok | Mean Ing Chars (Trunc vs Non-Trunc) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for sp in ("train", "validation", "test"):
        ts = trunc["splits"][sp]
        lines.append(
            f"| {sp} | {ts['n_rows']:,} | {ts['truncated_count']:,} | {ts['truncated_pct']:.2f}% | "
            f"{ts['token_len_p50']:.0f} | {ts['token_len_mean']:.1f} | {ts['token_len_p95']:.0f} | {ts['token_len_max']} | "
            f"{ts['truncated_mean_ing_char_len']:.0f} vs {ts['nontruncated_mean_ing_char_len']:.0f} |"
        )
    lines += [
        f"- **Total Truncated:** `{trunc['total_truncated_count']:,} / {trunc['total_rows']:,}` (`{trunc['total_truncated_pct']:.2f}%`). Truncation disproportionately affects products with long ingredient lists, cutting off tail ingredients (often minor additives, preservatives, or sub-ingredients), which Block B (individual-ingredient pooling) and Block C (full-list TF-IDF) remain able to see.",
        "",
        "## 5. Block B Ingredient Parsing & Position-Weighted Pooling",
        f"- Reused `parse_ingredients` and `pool_position_weighted` from `src/models/m6a_ingredient_features.py`: `{summary['block_b_cache_audit']['unique_ingredient_count']:,}` unique ingredient strings across `{summary['block_b_cache_audit']['total_ingredient_occurrences']:,}` occurrences, `0` empty/invalid parses across all 45,502 rows.",
        "- Original ingredient order strictly preserved (no alphabetical sorting); weights `w_i = 1 / i` for `i = 1..n`, normalized by `sum(w_i)`. Ingredient rank is a listing-order proxy, not measured physical quantity.",
        "",
        "## 6. Block C TF-IDF Dimensions & SVD Results",
        f"- **Configuration:** `{svd['tfidf_config_source']}` (`used_fallback={svd['used_fallback']}`).",
        f"- **Block Dimensions (`[name_word | name_char | ingredient_word | ingredient_char]`):** `name_word={svd['block_dimensions']['name_word']:,}`, `name_char={svd['block_dimensions']['name_char']:,}`, `ingredient_word={svd['block_dimensions']['ingredient_word']:,}`, `ingredient_char={svd['block_dimensions']['ingredient_char']:,}` -> **Total `{svd['total_tfidf_dimension']:,}`** sparse features (`nnz={svd['train_sparse_nnz']:,}`, `{svd['train_sparse_memory_mb']:.2f} MB`).",
        f"- **TruncatedSVD (train-fitted only):** `n_components={svd['svd_n_components']}`, **Cumulative Explained Variance = `{svd['cumulative_explained_variance']*100:.2f}%`** (top-10 EVR: `{svd['explained_variance_ratio_top10'][:5]}`).",
        f"- **Timing:** Vectorization `{svd['tfidf_vectorization_sec']:.2f}s` | SVD train fit+transform `{svd['svd_fit_transform_train_sec']:.2f}s` | Val transform `{svd['svd_transform_validation_sec']:.2f}s` | Test transform `{svd['svd_transform_test_sec']:.2f}s`.",
        "",
        "## 7. Feature-Scale Statistics (Train Split)",
        "| Block | Mean | Std | Min | Max | L2 Norm Mean ± Std |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for bname, bkey in [
        ("Block A (Joined LaBSE, 768)", "block_a_joined_labse"),
        ("Block B (Ing Pos-Weighted LaBSE, 768)", "block_b_ing_pos_weighted_labse"),
        ("Block C Raw (TF-IDF SVD, 256)", "block_c_tfidf_svd_raw"),
    ]:
        st = scale["train_raw_block_stats"][bkey]
        lines.append(
            f"| {bname} | {st['mean']:.5f} | {st['std']:.5f} | {st['min']:.4f} | {st['max']:.4f} | "
            f"{st['l2_norm_mean']:.4f} ± {st['l2_norm_std']:.4f} |"
        )
    lines += [
        f"- **SVD Standardization Decision (`svd_standardized={scale['svd_standardized']}`):** {scale['svd_scaling_explanation']}",
        "",
        "## 8. Architecture & Training Configuration",
        "- MLP: `1792 -> 512 -> 256 -> 7`, ReLU, Dropout `0.4`, CrossEntropyLoss only (no CORAL / ordinal auxiliary loss).",
        "- Optimizer: `Adam(lr=1e-3, weight_decay=1e-4)`, `batch_size=256`, `max_epochs=100`, early stopping on **validation macro-F1** (`patience=10`), best validation macro-F1 checkpoint saved per seed.",
        "",
        "## 9. Per-Seed Validation Results",
        "| Seed | Best Epoch | Stopped Epoch | Val Exact Acc | Val Macro-F1 | Val MAE | Val QWK | Val Log Loss | Fit (s) |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in summary["completed_seeds"]:
        vm = summary["per_seed_validation_metrics"][str(s)]
        tr_info = summary["per_seed_training"][str(s)]
        lines.append(
            f"| {s} | {tr_info['best_epoch']} | {tr_info['stopped_epoch']} | {vm['exact_accuracy']*100:.2f}% | "
            f"{vm['macro_f1']:.4f} | {vm['ordinal_mae']:.4f} | {vm['qwk']:.4f} | {vm['multiclass_log_loss']:.4f} | {tr_info['fit_sec']:.2f} |"
        )
    lines += [
        "",
        "## 10. Per-Seed Test Results (Evaluated Strictly Post-Freeze)",
        "| Seed | Test Exact Acc | Adj ±1 | 3-Tier | Macro-F1 | Weighted-F1 | MAE | QWK | Off-by-≥2 | Log Loss | Brier | ECE |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in summary["completed_seeds"]:
        tm = summary["per_seed_test_metrics"][str(s)]
        lines.append(
            f"| {s} | {tm['exact_accuracy']*100:.2f}% | {tm['adjacent_accuracy_pm1']*100:.2f}% | "
            f"{tm['three_tier_accuracy']*100:.2f}% | {tm['macro_f1']:.4f} | {tm['weighted_f1']:.4f} | "
            f"{tm['ordinal_mae']:.4f} | {tm['qwk']:.4f} | {tm['off_by_2_or_more_pct']:.2f}% | "
            f"{tm['multiclass_log_loss']:.4f} | {tm['multiclass_brier_score']:.4f} | {tm['ece']:.4f} |"
        )
    lines += [
        "",
        f"## 11. Final Ensemble Test Results ({ens_label}) with 95% Bootstrap CIs",
        f"- **Exact Accuracy:** {_ci('exact_accuracy', True)}",
        f"- **Adjacent Accuracy (±1):** {_ci('adjacent_accuracy_pm1', True)}",
        f"- **Three-Tier Accuracy:** {_ci('three_tier_accuracy', True)}",
        f"- **Macro-F1:** {_ci('macro_f1')} | **Weighted-F1:** `{ens_m['weighted_f1']:.4f}`",
        f"- **Ordinal MAE:** {_ci('ordinal_mae')} | **QWK:** `{ens_m['qwk']:.4f}` | **Off-by-≥2:** `{ens_m['off_by_2_or_more_pct']:.2f}%`",
        f"- **Log Loss:** {_ci('multiclass_log_loss')} | **Brier Score:** {_ci('multiclass_brier_score')} | **ECE:** {_ci('ece')}",
        "",
        "| Grade | Support | Precision | Recall | F1 |",
        "|---|---:|---:|---:|---:|",
    ]
    for cls in CLASSES:
        pc = ens_m["per_class"][cls]
        lines.append(f"| {pc['display']} | {pc['support']} | {pc['precision']:.4f} | {pc['recall']:.4f} | {pc['f1']:.4f} |")

    lines += [
        "",
        "## 12. Canonical Seen / Unseen Product-Name Results (`product_name_key`)",
        "| Partition | Rows | Exact Acc | Adj ±1 | 3-Tier | Macro-F1 | MAE | QWK | Log Loss | ECE |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| Full Test | 6,826 | {ens_m['exact_accuracy']*100:.2f}% | {ens_m['adjacent_accuracy_pm1']*100:.2f}% | {ens_m['three_tier_accuracy']*100:.2f}% | {ens_m['macro_f1']:.4f} | {ens_m['ordinal_mae']:.4f} | {ens_m['qwk']:.4f} | {ens_m['multiclass_log_loss']:.4f} | {ens_m['ece']:.4f} |",
        f"| Canonical Unseen | 4,650 | {su['canonical_unseen']['exact_accuracy']*100:.2f}% | {su['canonical_unseen']['adjacent_accuracy_pm1']*100:.2f}% | {su['canonical_unseen']['three_tier_accuracy']*100:.2f}% | {su['canonical_unseen']['macro_f1']:.4f} | {su['canonical_unseen']['ordinal_mae']:.4f} | {su['canonical_unseen']['qwk']:.4f} | {su['canonical_unseen']['multiclass_log_loss']:.4f} | {su['canonical_unseen']['ece']:.4f} |",
        f"| Seen + Empty | 2,176 | {su['canonical_seen_plus_empty']['exact_accuracy']*100:.2f}% | {su['canonical_seen_plus_empty']['adjacent_accuracy_pm1']*100:.2f}% | {su['canonical_seen_plus_empty']['three_tier_accuracy']*100:.2f}% | {su['canonical_seen_plus_empty']['macro_f1']:.4f} | {su['canonical_seen_plus_empty']['ordinal_mae']:.4f} | {su['canonical_seen_plus_empty']['qwk']:.4f} | {su['canonical_seen_plus_empty']['multiclass_log_loss']:.4f} | {su['canonical_seen_plus_empty']['ece']:.4f} |",
        f"- **Exact Partition Check:** `({su['weighted_partition_check']['correct_seen']} + {su['weighted_partition_check']['correct_unseen']}) / 6826 = {su['weighted_partition_check']['full_test_correct']} / 6826` (`verified={su['weighted_partition_check']['verified']}`).",
        "",
        "## 13. Organic-Cue Subgroup Results",
        f"- Reused `ORGANIC_CUE_TERMS` / `has_organic_cue` from E3 M1/M3 (descriptive subgroup analysis only).",
        f"- **Cue-Present (`n={org['present']['n_samples']}`):** Exact Acc `{org['present']['exact_accuracy']*100:.2f}%`, Macro-F1 `{org['present']['macro_f1']:.4f}`, QWK `{org['present']['qwk']:.4f}`.",
        f"- **Cue-Absent (`n={org['absent']['n_samples']}`):** Exact Acc `{org['absent']['exact_accuracy']*100:.2f}%`, Macro-F1 `{org['absent']['macro_f1']:.4f}`, QWK `{org['absent']['qwk']:.4f}`.",
        "",
        "## 14. Missing-Modality Analysis",
        f"- Empty `product_name_normalized`: Train `{summary['missing_modality_audit']['train']['empty_product_name_count']}`, Validation `{summary['missing_modality_audit']['validation']['empty_product_name_count']}`, Test `{summary['missing_modality_audit']['test']['empty_product_name_count']}` (represented in Block A as `ingredients: {{ingredients_normalized}}`; all rows retained).",
        f"- Empty `ingredients_normalized`: `0` across all three splits; `0` invalid parses in Block B; `0` rows excluded.",
        "",
        "## 15 & 16. Comparisons & Statistical Significance (Paired McNemar + Holm)",
        "### Full Test Set (`n=6,826`, Ensemble vs Comparator)",
        "| Comparator | Type | Comp Acc | Δ Acc (pp) | Comp Adj ±1 | Comp 3-Tier | Comp Macro-F1 | Comp MAE | Comp QWK | Raw p | Holm p | Sig (α=0.05) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in comps["ensemble_full_test"]:
        cm = r["comparator_metrics"]
        lines.append(
            f"| {r['comparator_name']} | `{r['comparison_type']}` | {cm['exact_accuracy']*100:.2f}% | "
            f"{r['delta_exact_accuracy_pp']:+.2f} | {cm['adjacent_accuracy_pm1']*100:.2f}% | {cm['three_tier_accuracy']*100:.2f}% | "
            f"{cm['macro_f1']:.4f} | {cm['ordinal_mae']:.4f} | {cm['qwk']:.4f} | {r['mcnemar_raw_p']:.3e} | {r['mcnemar_holm_p']:.3e} | {r['significant_holm_005']} |"
        )
    lines += [
        "",
        "### Canonical Unseen Product Names (`n=4,650`, Ensemble vs Comparator)",
        "| Comparator | Comp Unseen Acc | Δ Acc (pp) | Comp Macro-F1 | Comp QWK | Raw p | Holm p | Sig (α=0.05) |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in comps["ensemble_canonical_unseen"]:
        cm = r["comparator_metrics"]
        lines.append(
            f"| {r['comparator_name']} | {cm['exact_accuracy']*100:.2f}% | {r['delta_exact_accuracy_pp']:+.2f} | "
            f"{cm['macro_f1']:.4f} | {cm['qwk']:.4f} | {r['mcnemar_raw_p']:.3e} | {r['mcnemar_holm_p']:.3e} | {r['significant_holm_005']} |"
        )
    lines += [
        "",
        "### Matched Seed-0 vs Seed-0 Full Test (`n=6,826`)",
        "| Comparator | E3 M4 Seed-0 Acc | Comp Seed-0 Acc | Δ Acc (pp) | Raw p | Holm p |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in comps["seed0_vs_seed0_full_test"]:
        lines.append(
            f"| {r['comparator_name']} | {r['e3_m4_exact_accuracy']*100:.2f}% | {r['comparator_exact_accuracy']*100:.2f}% | "
            f"{r['delta_exact_accuracy_pp']:+.2f} | {r['mcnemar_raw_p']:.3e} | {r['mcnemar_holm_p']:.3e} |"
        )

    lines += [
        "",
        "## 17. Error Analysis (Final Ensemble, `n=6,826`)",
        f"- **Total Incorrect:** `{err['n_incorrect']:,}` (`{err['incorrect_pct']:.2f}%` of test set).",
        f"- **Within 1 grade (adjacent errors):** `{err['errors_within_1_grade_count']:,}` (`{err['errors_within_1_grade_pct_of_all']:.2f}%` of all test, `{err['errors_within_1_grade_pct_of_errors']:.2f}%` of all errors).",
        f"- **Off by ≥2 grades:** `{err['errors_ge_2_grades_count']:,}` (`{err['errors_ge_2_grades_pct_of_all']:.2f}%` of all test, `{err['errors_ge_2_grades_pct_of_errors']:.2f}%` of all errors).",
        f"- **Off by ≥3 grades:** `{err['errors_ge_3_grades_count']:,}` (`{err['errors_ge_3_grades_pct_of_all']:.2f}%` of all test).",
        "- Confusion matrix saved in `confusion_matrix_7class.png` and `e3_m4_summary.json`.",
        "",
        "## 18. Optional Validation-Only Drop-One-Block Ablations (Seed 0)",
    ]
    if abl.get("executed"):
        lines += [
            "| Variant | Retained Blocks | Dim | Best Epoch | Val Exact Acc | Val Macro-F1 | Fit (s) |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
        for v in abl["variants"]:
            lines.append(
                f"| {v['name']} | {v['retained_blocks']} | {v['in_dim']} | {v['best_epoch']} | "
                f"{v['val_exact_accuracy']*100:.2f}% | {v['val_macro_f1']:.4f} | {v['fit_sec']:.2f} |"
            )
    else:
        lines.append(f"- Skipped: {abl.get('reason', 'Insufficient remaining time.')}")

    lines += [
        "",
        "## 19. Limitations & Interpretation",
        "- E3 M4 predicts Open Food Facts Eco-Grade labels from normalized text only; it does not verify lifecycle assessment, ingredient mass fractions, origin, packaging, or certification.",
        "- Truncation in Block A affects long ingredient lists (>256 tokens), partially mitigated by Block B (per-ingredient pooling) and Block C (full-list TF-IDF/SVD).",
        "- Seen vs unseen product-name accuracy gaps reflect product-name memorization/lexical cues present in repeated product titles across barcodes.",
        "",
        "## 20. Runtime & Resource Usage",
        f"- Main pipeline elapsed: `{rt['total_main_elapsed_sec']:.2f}s` (within 3,600s cap; reserve 600s preserved).",
        f"- Feature prep: `{rt['feature_prep_sec']:.2f}s` | Seed training sum: `{rt['seed_training_sum_sec']:.2f}s` | Post-freeze eval & save: `{rt['post_freeze_eval_sec']:.2f}s` | Ablations: `{rt['ablation_sec']:.2f}s` | Peak RSS: `{rt['peak_rss_mb']:.1f} MB`.",
    ]
    out_path.write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="E3 M4 training and evaluation pipeline.")
    parser.add_argument(
        "--prepare-embeddings-only",
        action="store_true",
        help="Run only the approved Block A joined-text LaBSE embedding preparation & truncation audit.",
    )
    args = parser.parse_args()

    dfs, split_report = verify_splits_and_load()
    names_by_sp, ings_by_sp, joined_by_sp, missing_audit = extract_texts_per_split(dfs)

    if args.prepare_embeddings_only:
        prepare_block_a_embeddings(dfs, joined_by_sp, ings_by_sp, BLOCK_A_CACHE_DIR)
        return

    # =========================================================================
    # Main 60-minute Training & Analysis Run (separate from embedding prep)
    # =========================================================================
    t_main_start = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "checkpoints").mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "predictions" / "per_seed").mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "metrics").mkdir(parents=True, exist_ok=True)

    print("[E3 M4] Starting Phase 3 — Feature preparation & cache verification...")
    t_feat = time.perf_counter()

    ok_a, block_a, block_a_audit = verify_block_a_cache(dfs, joined_by_sp, BLOCK_A_CACHE_DIR)
    if not ok_a or block_a is None:
        raise RuntimeError(
            "Block A joined-text LaBSE cache is missing or failed verification. "
            "Run with --prepare-embeddings-only after explicit approval."
        )
    trunc_path = BLOCK_A_CACHE_DIR / "truncation_audit.json"
    if not trunc_path.exists():
        raise RuntimeError(f"Missing truncation_audit.json in {BLOCK_A_CACHE_DIR}")
    trunc_audit = json.loads(trunc_path.read_text())

    block_b, block_b_audit = load_and_verify_block_b(dfs, BLOCK_B_CACHE_DIR)
    print(f"[E3 M4] Block A & Block B verified ({time.perf_counter() - t_feat:.2f}s).")

    print("[E3 M4] Building Block C (4-block E3 M1 C1 TF-IDF + train-only TruncatedSVD-256)...")
    block_c, block_c_report = build_block_c_tfidf_svd(names_by_sp, ings_by_sp)
    print(
        f"[E3 M4] Block C ready: {block_c_report['total_tfidf_dimension']:,} -> {SVD_COMPONENTS} dims, "
        f"cum EVR={block_c_report['cumulative_explained_variance']*100:.2f}%, "
        f"fit={block_c_report['svd_fit_transform_train_sec']:.2f}s."
    )

    final_x, scale_audit = assemble_final_features(block_a, block_b, block_c)
    y_by_sp = {sp: labels_to_ordinal(dfs[sp][TARGET_COLUMN].tolist()) for sp in ("train", "validation", "test")}
    feat_prep_sec = time.perf_counter() - t_feat
    print(f"[E3 M4] Final 1,792-d features ready in {feat_prep_sec:.2f}s. SVD standardized={scale_audit['svd_standardized']}.")

    # =========================================================================
    # Phase 4 — Training (Seeds 0..4 with 60-min budget & 10-min reserve)
    # =========================================================================
    mlp_device = select_device(prefer_cpu_for_mlp=False)
    print(f"[E3 M4] Starting Phase 4 — 5-seed MLP training on device={mlp_device}...")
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
            print(
                f"[E3 M4] Stopping before seed {seed} to protect 10-minute reserve "
                f"(elapsed={elapsed:.1f}s, est_next={est_next:.1f}s, budget={TRAIN_BUDGET_SEC}s)."
            )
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

        # Save best checkpoint
        ckpt_path = OUT_DIR / "checkpoints" / f"e3_m4_seed{seed}_best.pt"
        torch.save(
            {
                "seed": seed,
                "model_state_dict": model.state_dict(),
                "in_dim": FINAL_DIM,
                "dropout": DROPOUT,
                "best_epoch": tr_info["best_epoch"],
                "best_val_macro_f1": tr_info["best_val_macro_f1"],
            },
            ckpt_path,
        )

        # Validation evaluation (permitted during training)
        val_probs = predict_probs(model, final_x["validation"], device=mlp_device)
        val_preds = np.argmax(val_probs, axis=1)
        val_metrics = compute_all_metrics(y_by_sp["validation"], val_preds, val_probs)
        save_predictions_table(
            dfs["validation"],
            y_by_sp["validation"],
            val_probs,
            split_name="validation",
            seed_label=str(seed),
            out_parquet=OUT_DIR / "predictions" / "per_seed" / f"e3_m4_seed{seed}_val.parquet",
        )

        # Generate & save test probabilities WITHOUT calculating, printing, or inspecting test metrics
        test_probs = predict_probs(model, final_x["test"], device=mlp_device)
        save_predictions_table(
            dfs["test"],
            y_by_sp["test"],
            test_probs,
            split_name="test",
            seed_label=str(seed),
            out_parquet=OUT_DIR / "predictions" / "per_seed" / f"e3_m4_seed{seed}_test.parquet",
        )

        completed_seeds.append(seed)
        per_seed_training[str(seed)] = tr_info
        per_seed_val_metrics[str(seed)] = val_metrics
        per_seed_val_probs[seed] = val_probs
        per_seed_test_probs[seed] = test_probs
        print(
            f"[E3 M4] Seed {seed} done: best_ep={tr_info['best_epoch']}/{tr_info['stopped_epoch']}, "
            f"val_macro_f1={val_metrics['macro_f1']:.4f}, val_acc={val_metrics['exact_accuracy']*100:.2f}%, "
            f"fit={tr_info['fit_sec']:.2f}s."
        )

    # Freeze completed seed set BEFORE any test-set metric computation
    k_completed = len(completed_seeds)
    if k_completed < 1:
        raise RuntimeError("No seeds completed within runtime budget.")

    frozen_selection = {
        "selection_frozen_before_test_evaluation": True,
        "completed_seeds": completed_seeds,
        "k_completed_of_5": k_completed,
        "ensemble_label": f"{k_completed}-of-5" if k_completed < 5 else "5-of-5",
        "early_stopping_metric": "validation_macro_f1",
        "patience": PATIENCE,
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (OUT_DIR / "frozen_model_selection.json").write_text(json.dumps(frozen_selection, indent=2))
    print(f"[E3 M4] Frozen completed seed set: {completed_seeds} ({k_completed}/5). Proceeding to Phase 5 test evaluation.")

    # =========================================================================
    # Phase 5 — Post-Freeze Test Evaluation
    # =========================================================================
    t_eval = time.perf_counter()
    y_val = y_by_sp["validation"]
    y_test = y_by_sp["test"]

    # Validation ensemble metrics
    ens_val_probs = average_seed_probabilities([per_seed_val_probs[s] for s in completed_seeds])
    ens_val_preds = np.argmax(ens_val_probs, axis=1)
    ens_val_metrics = compute_all_metrics(y_val, ens_val_preds, ens_val_probs)
    save_predictions_table(
        dfs["validation"],
        y_val,
        ens_val_probs,
        split_name="validation",
        seed_label=f"ensemble_{k_completed}of5",
        out_parquet=OUT_DIR / "predictions" / "e3_m4_ensemble_validation_predictions.parquet",
    )

    # Individual-seed test metrics
    per_seed_test_metrics: dict[str, Any] = {}
    for s in completed_seeds:
        p = per_seed_test_probs[s]
        per_seed_test_metrics[str(s)] = compute_all_metrics(y_test, np.argmax(p, axis=1), p)

    # Ensemble test metrics
    ens_test_probs = average_seed_probabilities([per_seed_test_probs[s] for s in completed_seeds])
    ens_test_preds = np.argmax(ens_test_probs, axis=1)
    ens_test_metrics = compute_all_metrics(y_test, ens_test_preds, ens_test_probs)
    save_predictions_table(
        dfs["test"],
        y_test,
        ens_test_probs,
        split_name="test",
        seed_label=f"ensemble_{k_completed}of5",
        out_parquet=OUT_DIR / "predictions" / "e3_m4_ensemble_test_predictions.parquet",
        out_csv=OUT_DIR / "predictions" / "e3_m4_ensemble_test_predictions.csv",
    )

    # 95% Bootstrap CIs (1,000 resamples, seed 42)
    ens_cis = compute_bootstrap_cis(
        y_test, ens_test_preds, ens_test_probs, n_resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED
    )

    # Canonical seen / unseen product-name analysis
    unseen_mask, partition_meta = build_canonical_unseen_mask(dfs["test"])
    seen_mask = ~unseen_mask
    unseen_metrics = compute_all_metrics(y_test[unseen_mask], ens_test_preds[unseen_mask], ens_test_probs[unseen_mask])
    seen_metrics = compute_all_metrics(y_test[seen_mask], ens_test_preds[seen_mask], ens_test_probs[seen_mask])
    correct_unseen = int(np.sum(ens_test_preds[unseen_mask] == y_test[unseen_mask]))
    correct_seen = int(np.sum(ens_test_preds[seen_mask] == y_test[seen_mask]))
    correct_full = int(np.sum(ens_test_preds == y_test))
    seen_unseen_report = {
        "partition_meta": partition_meta,
        "canonical_unseen": unseen_metrics,
        "canonical_seen_plus_empty": seen_metrics,
        "weighted_partition_check": {
            "correct_unseen": correct_unseen,
            "correct_seen": correct_seen,
            "full_test_correct": correct_full,
            "verified": bool(correct_unseen + correct_seen == correct_full),
        },
    }

    # Organic-cue subgroup analysis (reusing E3 M1/M3 definition on product_name_normalized)
    org_mask = np.array([has_organic_cue(n) for n in names_by_sp["test"]], dtype=bool)
    org_present = compute_all_metrics(y_test[org_mask], ens_test_preds[org_mask], ens_test_probs[org_mask])
    org_absent = compute_all_metrics(y_test[~org_mask], ens_test_preds[~org_mask], ens_test_probs[~org_mask])
    organic_report = {
        "definition": "Reused has_organic_cue / ORGANIC_CUE_TERMS from train_e2_m1_product_tfidf_logreg.py on product_name_normalized",
        "present": org_present,
        "absent": org_absent,
    }

    # Paired comparisons against E1 M4, E2 M4, E3 M1 C1, E3 M2 C1, E3 M3, M6-F
    seed0_probs = per_seed_test_probs[completed_seeds[0]]
    seed0_preds = np.argmax(seed0_probs, axis=1)
    comparisons_report = run_all_comparisons(
        dfs["test"],
        y_test,
        ens_test_preds,
        ens_test_probs,
        seed0_preds,
        seed0_probs,
        unseen_mask,
        k_completed,
    )

    # Error analysis & confusion matrix plot
    error_report = build_error_analysis(dfs["test"], y_test, ens_test_preds, ens_test_probs)
    cm_arr = np.array(ens_test_metrics["confusion_matrix_7class_counts"], dtype=np.int64)
    save_cm_png(
        cm_arr,
        DISPLAY_CLASSES,
        f"E3 M4 ({k_completed}/5 Ensemble) — 7-Class Test Confusion Matrix",
        OUT_DIR / "confusion_matrix_7class.png",
    )
    post_freeze_eval_sec = time.perf_counter() - t_eval
    print(
        f"[E3 M4] Post-freeze eval complete ({post_freeze_eval_sec:.2f}s): "
        f"Full Test Acc={ens_test_metrics['exact_accuracy']*100:.2f}%, "
        f"Macro-F1={ens_test_metrics['macro_f1']:.4f}, QWK={ens_test_metrics['qwk']:.4f}."
    )

    # =========================================================================
    # Phase 6 — Optional Validation-Only Drop-One-Block Ablations (Seed 0)
    # =========================================================================
    t_abl = time.perf_counter()
    elapsed_before_abl = time.perf_counter() - t_main_start
    ablation_report: dict[str, Any] = {"executed": False, "variants": []}
    if elapsed_before_abl + 180.0 < TRAIN_BUDGET_SEC:
        print("[E3 M4] Starting Phase 6 — Optional validation-only drop-one-block ablations (seed 0)...")
        ablation_specs = [
            ("Drop Block A (Keep B + C)", "Block B (768) + Block C (256)", slice(768, 1792)),
            ("Drop Block B (Keep A + C)", "Block A (768) + Block C (256)", [slice(0, 768), slice(1536, 1792)]),
            ("Drop Block C (Keep A + B)", "Block A (768) + Block B (768)", slice(0, 1536)),
        ]
        variants_out: list[dict[str, Any]] = []
        for vname, retained, sel in ablation_specs:
            if isinstance(sel, list):
                Xa_tr = np.concatenate([final_x["train"][:, s] for s in sel], axis=1)
                Xa_va = np.concatenate([final_x["validation"][:, s] for s in sel], axis=1)
            else:
                Xa_tr = final_x["train"][:, sel]
                Xa_va = final_x["validation"][:, sel]
            abl_model, abl_tr = train_single_seed(
                Xa_tr, y_by_sp["train"], Xa_va, y_val, seed=0, device=mlp_device
            )
            abl_vp = predict_probs(abl_model, Xa_va, device=mlp_device)
            abl_vm = compute_all_metrics(y_val, np.argmax(abl_vp, axis=1), abl_vp)
            variants_out.append({
                "name": vname,
                "retained_blocks": retained,
                "in_dim": int(Xa_tr.shape[1]),
                "best_epoch": abl_tr["best_epoch"],
                "val_exact_accuracy": abl_vm["exact_accuracy"],
                "val_macro_f1": abl_vm["macro_f1"],
                "val_ordinal_mae": abl_vm["ordinal_mae"],
                "val_qwk": abl_vm["qwk"],
                "fit_sec": abl_tr["fit_sec"],
            })
            print(
                f"  [Ablation] {vname} ({Xa_tr.shape[1]}-d): "
                f"val_acc={abl_vm['exact_accuracy']*100:.2f}%, val_macro_f1={abl_vm['macro_f1']:.4f}."
            )
        ablation_report = {
            "executed": True,
            "evaluation_split": "validation_only",
            "seed": 0,
            "full_model_seed0_val_exact_accuracy": per_seed_val_metrics["0"]["exact_accuracy"],
            "full_model_seed0_val_macro_f1": per_seed_val_metrics["0"]["macro_f1"],
            "variants": variants_out,
        }
    else:
        ablation_report = {
            "executed": False,
            "reason": f"Skipped to preserve runtime reserve (elapsed={elapsed_before_abl:.1f}s).",
            "variants": [],
        }
    ablation_sec = time.perf_counter() - t_abl

    # =========================================================================
    # Phase 7 — Save Artifacts & Complete Report
    # =========================================================================
    total_main_sec = time.perf_counter() - t_main_start
    runtime_report = {
        "execution_status": "completed",
        "k_completed_of_5": k_completed,
        "completed_seeds": completed_seeds,
        "mlp_device": mlp_device,
        "total_main_elapsed_sec": round(total_main_sec, 3),
        "feature_prep_sec": round(feat_prep_sec, 3),
        "seed_training_sum_sec": round(seed_train_sum_sec, 3),
        "post_freeze_eval_sec": round(post_freeze_eval_sec, 3),
        "ablation_sec": round(ablation_sec, 3),
        "peak_rss_mb": round(peak_rss_mb(), 2),
        "budget_cap_sec": TOTAL_BUDGET_SEC,
        "reserve_sec": RESERVE_SEC,
    }

    config_payload = {
        "model_id": MODEL_ID,
        "experiment_id": "E3 / Model 4",
        "split_strategy": "A_conservative",
        "input_columns": ALLOWED_INPUT_COLUMNS,
        "block_a": {
            "encoder_model_id": ENCODER_MODEL_ID,
            "pinned_revision": PINNED_REVISION,
            "preprocessing_version": PREPROCESSING_VERSION,
            "max_seq_length": MAX_SEQ_LENGTH,
            "dim": EMBEDDING_DIM,
            "normalize_embeddings": NORMALIZE_EMBEDDINGS,
        },
        "block_b": {
            "source": "M6-F verified position-weighted ingredient LaBSE pooling (w_i = 1 / i)",
            "dim": EMBEDDING_DIM,
        },
        "block_c": {
            "tfidf_config_source": block_c_report["tfidf_config_source"],
            "svd_n_components": SVD_COMPONENTS,
            "svd_random_state": SVD_RANDOM_STATE,
            "svd_standardized": scale_audit["svd_standardized"],
        },
        "architecture": {
            "in_dim": FINAL_DIM,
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
    (OUT_DIR / "config_e3_m4.yaml").write_text(yaml.safe_dump(config_payload, sort_keys=False))

    # Write individual structured JSON artifacts
    (OUT_DIR / "metrics" / "ensemble_validation_metrics.json").write_text(json.dumps(ens_val_metrics, indent=2))
    (OUT_DIR / "metrics" / "ensemble_full_test_metrics.json").write_text(json.dumps(ens_test_metrics, indent=2))
    (OUT_DIR / "metrics" / "per_seed_validation_metrics.json").write_text(json.dumps(per_seed_val_metrics, indent=2))
    (OUT_DIR / "metrics" / "per_seed_test_metrics.json").write_text(json.dumps(per_seed_test_metrics, indent=2))
    (OUT_DIR / "metrics" / "bootstrap_cis.json").write_text(json.dumps(ens_cis, indent=2))
    (OUT_DIR / "metrics" / "seen_unseen_metrics.json").write_text(json.dumps(seen_unseen_report, indent=2))
    (OUT_DIR / "metrics" / "organic_cue_metrics.json").write_text(json.dumps(organic_report, indent=2))
    (OUT_DIR / "metrics" / "paired_comparisons.json").write_text(json.dumps(comparisons_report, indent=2))
    (OUT_DIR / "metrics" / "error_analysis.json").write_text(json.dumps(error_report, indent=2))
    (OUT_DIR / "metrics" / "optional_validation_ablations.json").write_text(json.dumps(ablation_report, indent=2))
    (OUT_DIR / "feature_scale_audit.json").write_text(json.dumps(scale_audit, indent=2))
    (OUT_DIR / "svd_report.json").write_text(json.dumps(block_c_report, indent=2))
    (OUT_DIR / "truncation_audit.json").write_text(json.dumps(trunc_audit, indent=2))
    (OUT_DIR / "runtime_report.json").write_text(json.dumps(runtime_report, indent=2))
    (OUT_DIR / "training_log.json").write_text(json.dumps(per_seed_training, indent=2))

    # Per-class CSV
    pc_rows = []
    for cls in CLASSES:
        pc = ens_test_metrics["per_class"][cls]
        pc_rows.append({"grade": pc["display"], **pc})
    pd.DataFrame(pc_rows).to_csv(OUT_DIR / "metrics" / "per_class_metrics.csv", index=False)

    summary = {
        "model_id": MODEL_ID,
        "experiment_id": "E3 / Model 4",
        "execution_status": "completed",
        "k_completed_of_5": k_completed,
        "completed_seeds": completed_seeds,
        "split_verification": split_report,
        "missing_modality_audit": missing_audit,
        "block_a_cache_audit": block_a_audit,
        "truncation_audit": trunc_audit,
        "block_b_cache_audit": block_b_audit,
        "block_c_tfidf_svd": block_c_report,
        "feature_scale_audit": scale_audit,
        "config": config_payload,
        "frozen_selection": frozen_selection,
        "per_seed_training": per_seed_training,
        "per_seed_validation_metrics": per_seed_val_metrics,
        "ensemble_validation_metrics": ens_val_metrics,
        "per_seed_test_metrics": per_seed_test_metrics,
        "ensemble_test_metrics": ens_test_metrics,
        "ensemble_bootstrap_cis": ens_cis,
        "seen_unseen_metrics": seen_unseen_report,
        "organic_cue_metrics": organic_report,
        "comparisons": comparisons_report,
        "error_analysis": error_report,
        "optional_validation_ablations": ablation_report,
        "runtime_report": runtime_report,
    }
    (OUT_DIR / "e3_m4_summary.json").write_text(json.dumps(summary, indent=2))
    write_markdown_report(summary, OUT_DIR / "experiment_report.md")
    print(f"[E3 M4] Saved all artifacts and experiment_report.md to {OUT_DIR} in {total_main_sec:.2f}s.")


if __name__ == "__main__":
    main()
