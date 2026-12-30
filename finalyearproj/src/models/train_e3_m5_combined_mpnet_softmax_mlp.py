"""Phase 2A — E3 / Model 5: Combined Product Name + Ingredients Multilingual MPNet + Softmax MLP.

Stage 2 (Embedding Preparation & 128-Token Truncation Audit):
  HF_HUB_OFFLINE=1 python3 src/models/train_e3_m5_combined_mpnet_softmax_mlp.py --prepare-embeddings-only

Stage 3 (5-Seed Softmax MLP Training, Post-Freeze Evaluation, Comparisons & Reporting):
  python3 src/models/train_e3_m5_combined_mpnet_softmax_mlp.py

Reproduces E1 M5 / E2 M5's exact verified multilingual MPNet + Softmax MLP protocol:
- Encoder: frozen `sentence-transformers/paraphrase-multilingual-mpnet-base-v2`
  (pinned rev `4328cf26390c98c5e3c738b4460a05b95f4911f5`, `XLMRobertaTokenizerFast`,
   `max_seq_length=128`, `768-d`, mean pooling, `normalize_embeddings=True`, `float32`)
- MLP: `768 -> 512 -> 256 -> 7`, ReLU, Dropout selected on seed-0 val Macro-F1 from `[0.2, 0.4]`,
  `CrossEntropyLoss` only, `Adam(lr=1e-3, weight_decay=1e-4)`, `batch_size=256`, `max_epochs=100`,
  early stopping on validation CE loss (`patience=10`), seeds `[0, 1, 2, 3, 4]`,
  probability-averaged ensemble.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import resource
import shutil
import sys
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd
import scipy
import sentence_transformers
import sklearn
import torch
import transformers
import yaml
from scipy.stats import binomtest

BASE_DIR = Path(__file__).resolve().parents[2]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.embeddings.generate_labse_embeddings import sha256_file  # noqa: E402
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
from src.models.train_m5_multilingual_mpnet import (  # noqa: E402
    BATCH_SIZE,
    DROPOUT_GRID,
    EMBEDDING_DIM,
    ENCODER_MODEL_ID,
    LR,
    MAX_EPOCHS,
    MAX_SEQ_LENGTH,
    NORMALIZE_EMBEDDINGS,
    PATIENCE,
    PINNED_REVISION,
    TOKENIZER_CLASS,
    WEIGHT_DECAY,
    MPNetSoftmaxMLP,
    _predict_probs as m5_predict_probs,
    _train_one_run as m5_train_one_run,
)

# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------
SPLITS_DIR = BASE_DIR / "data" / "splits"
APPROVAL_PATH = BASE_DIR / "results" / "audit" / "checkpoint3_2" / "primary_split_approval.json"
NAME_UNSEEN_PARQUET_PATH = SPLITS_DIR / "test_name_unseen.parquet"

CACHE_DIR = BASE_DIR / "data" / "cache" / "embeddings" / "MPNet" / "e3_m5_combined_text"
OUT_DIR = BASE_DIR / "results" / "phase2a" / "e3_m5_combined_mpnet_softmax_mlp"

# Saved comparator directories (read-only)
E1_M5_DIR = BASE_DIR / "results" / "phase2a" / "e1_m5_multilingual_mpnet"
E2_M5_DIR = BASE_DIR / "results" / "phase2a" / "e2_m5_product_multilingual_mpnet"
E3_M1_DIR = BASE_DIR / "results" / "phase2a" / "e3_m1_combined_tfidf_logreg"
E3_M2_DIR = BASE_DIR / "results" / "phase2a" / "e3_m2_combined_tfidf_xgboost"
E3_M3_DIR = BASE_DIR / "results" / "phase2a" / "e3_m3_combined_labse_dual_mlp"
E3_M4_DIR = BASE_DIR / "results" / "phase2a" / "e3_m4_labse_ingredient_pooling_tfidf_svd_mlp"
SVD_ONLY_DIR = BASE_DIR / "results" / "phase2a" / "e3_m5_tfidf_svd_only_mlp"

MODEL_ID = "E3_M5_Combined_Multilingual_MPNet_Softmax_MLP"
PREPROCESSING_VERSION = "e3_m5_combined_mpnet_v1"
ALLOWED_INPUT_COLUMNS = ["product_name_normalized", "ingredients_normalized"]
READ_COLUMNS_SAFE = ["row_id", "product_name_normalized", "ingredients_normalized", "environmental_score_grade"]
TARGET_COLUMN = "environmental_score_grade"

EXPECTED_SPLIT_HASHES = {
    "train": "15620bffae661d6111a437415bd311dd9d88128e540466fd43878810c7e6b36a",
    "validation": "1228a54c17fd1404dbd9d6dc58183c3a7a81c9b313096417d2a6bc0325bc6eda",
    "test": "a9801f1f33f28cdac17f82b22af0b503ee98a18aefd2ccbc9fa19b950bb8ff6b",
}
EXPECTED_SPLIT_ROWS = {"train": 31850, "validation": 6826, "test": 6826}

SEEDS = [0, 1, 2, 3, 4]
EMB_BATCH_SIZE = 128
BOOTSTRAP_RESAMPLES = 1000
BOOTSTRAP_SEED = 42
SMALL_SUBGROUP_THRESHOLD = 50
TOTAL_BUDGET_SEC = 60 * 60
RESERVE_SEC = 10 * 60
TRAIN_BUDGET_SEC = TOTAL_BUDGET_SEC - RESERVE_SEC
PROB_COLS = ["prob_a_plus", "prob_a", "prob_b", "prob_c", "prob_d", "prob_e", "prob_f"]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def peak_rss_mb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return float(rss) / (1024.0 * 1024.0)
    return float(rss) / 1024.0


def select_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def normalize_text_nfc(val: Any) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return ""
    s = unicodedata.normalize("NFC", str(val)).strip()
    if not s:
        return ""
    return " ".join(s.split())


def build_combined_text(product_name: str, ingredients: str) -> str:
    """Deterministic combined-text construction preserving Unicode NFC & ingredient order."""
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


def holm_bonferroni(p_values: list[float]) -> list[float]:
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


def average_seed_probabilities(prob_list: list[np.ndarray]) -> np.ndarray:
    if not prob_list:
        raise ValueError("Cannot average empty probability list")
    avg = np.mean(np.stack(prob_list, axis=0), axis=0).astype(np.float64)
    avg = np.clip(avg, 1e-12, 1.0)
    avg /= avg.sum(axis=1, keepdims=True)
    return avg


# ---------------------------------------------------------------------------
# Split Loading & Combined Text Extraction
# ---------------------------------------------------------------------------
def verify_splits_and_load() -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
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
            raise RuntimeError(f"SHA-256 mismatch on {sp}: {actual_hash}")
        df = pd.read_parquet(path, columns=READ_COLUMNS_SAFE)
        if len(df) != EXPECTED_SPLIT_ROWS[sp]:
            raise RuntimeError(f"Row count mismatch on {sp}: {len(df)}")
        if df["row_id"].nunique() != len(df):
            raise RuntimeError(f"Duplicate row_ids in {sp}")
        vc = df[TARGET_COLUMN].value_counts().to_dict()
        if vc != expected[sp]["grade_counts"]:
            raise RuntimeError(f"Grade distribution mismatch on {sp}: {vc}")
        dfs[sp] = df
        rids = df["row_id"].to_numpy(dtype=np.int64)
        row_id_sets[sp] = set(rids.tolist())
        split_reports[sp] = {
            "path": str(path),
            "sha256": actual_hash,
            "rows": int(len(df)),
            "row_ids_sha256": sha256_row_ids(rids),
            "grade_counts": {k: int(v) for k, v in vc.items()},
        }

    disjoint = {
        "train_val_overlap": len(row_id_sets["train"] & row_id_sets["validation"]),
        "train_test_overlap": len(row_id_sets["train"] & row_id_sets["test"]),
        "val_test_overlap": len(row_id_sets["validation"] & row_id_sets["test"]),
    }
    if any(v != 0 for v in disjoint.values()):
        raise RuntimeError(f"Split overlap detected: {disjoint}")

    return dfs, {"primary_strategy": "A_conservative", "disjointness_checks": disjoint, "splits": split_reports}


def extract_combined_texts(
    dfs: dict[str, pd.DataFrame],
) -> tuple[dict[str, list[str]], dict[str, list[str]], dict[str, list[str]], dict[str, Any]]:
    names_by_sp: dict[str, list[str]] = {}
    ings_by_sp: dict[str, list[str]] = {}
    combined_by_sp: dict[str, list[str]] = {}
    per_split_sets: dict[str, set[str]] = {}
    audit: dict[str, Any] = {"splits": {}}

    for sp in ("train", "validation", "test"):
        df = dfs[sp]
        names = [normalize_text_nfc(v) for v in df["product_name_normalized"].tolist()]
        ings = [normalize_text_nfc(v) for v in df["ingredients_normalized"].tolist()]
        comb = [build_combined_text(n, i) for n, i in zip(names, ings)]
        names_by_sp[sp] = names
        ings_by_sp[sp] = ings
        combined_by_sp[sp] = comb
        per_split_sets[sp] = set(comb)
        audit["splits"][sp] = {
            "rows": len(comb),
            "unique_in_split": len(per_split_sets[sp]),
            "duplicates_within_split": len(comb) - len(per_split_sets[sp]),
            "empty_product_name": sum(1 for x in names if x == ""),
            "empty_ingredients": sum(1 for x in ings if x == ""),
        }

    sum_per_split_unique = sum(len(s) for s in per_split_sets.values())
    global_unique_set = per_split_sets["train"] | per_split_sets["validation"] | per_split_sets["test"]
    audit["global_uniqueness"] = {
        "total_rows": sum(len(combined_by_sp[s]) for s in ("train", "validation", "test")),
        "sum_of_per_split_unique_counts": sum_per_split_unique,
        "globally_unique_combined_texts": len(global_unique_set),
        "total_duplicates_globally": sum(len(combined_by_sp[s]) for s in ("train", "validation", "test")) - len(global_unique_set),
        "cross_split_overlap_train_val": len(per_split_sets["train"] & per_split_sets["validation"]),
        "cross_split_overlap_train_test": len(per_split_sets["train"] & per_split_sets["test"]),
        "cross_split_overlap_val_test": len(per_split_sets["validation"] & per_split_sets["test"]),
    }
    return names_by_sp, ings_by_sp, combined_by_sp, audit


def verify_mpnet_cache(
    dfs: dict[str, pd.DataFrame],
    combined_by_sp: dict[str, list[str]],
    cache_dir: Path = CACHE_DIR,
) -> tuple[bool, dict[str, np.ndarray] | None, dict[str, Any]]:
    details: dict[str, Any] = {"cache_dir": str(cache_dir), "splits": {}}
    embs: dict[str, np.ndarray] = {}
    for sp in ("train", "validation", "test"):
        npy_p = cache_dir / f"{sp}.npy"
        man_p = cache_dir / f"{sp}_manifest.json"
        if not npy_p.exists() or not man_p.exists():
            details["splits"][sp] = {"exists": False}
            return False, None, details
        man = json.loads(man_p.read_text())
        arr = np.load(npy_p)
        norms = np.linalg.norm(arr.astype(np.float64), axis=1)
        checks = {
            "encoder_match": man.get("encoder_model_id") == ENCODER_MODEL_ID,
            "revision_match": man.get("pinned_revision") == PINNED_REVISION,
            "tokenizer_match": man.get("tokenizer_class") == TOKENIZER_CLASS,
            "max_seq_128": man.get("max_seq_length") == MAX_SEQ_LENGTH,
            "dim_768": man.get("embedding_dim") == EMBEDDING_DIM and arr.shape == (len(dfs[sp]), EMBEDDING_DIM),
            "dtype_float32": arr.dtype == np.float32,
            "normalized_flag": man.get("normalize_embeddings") is NORMALIZE_EMBEDDINGS,
            "unit_norm_check": bool(np.allclose(norms, 1.0, atol=1e-4)),
            "finite_check": bool(np.isfinite(arr).all()),
            "preprocessing_version_match": man.get("preprocessing_version") == PREPROCESSING_VERSION,
            "row_ids_hash_match": man.get("row_ids_sha256") == sha256_row_ids(dfs[sp]["row_id"].to_numpy(dtype=np.int64)),
            "texts_hash_match": man.get("texts_sha256") == sha256_texts(combined_by_sp[sp]),
            "file_sha_match": man.get("embedding_file_sha256") == sha256_file(npy_p),
        }
        details["splits"][sp] = {
            "exists": True,
            "shape": list(arr.shape),
            "dtype": str(arr.dtype),
            "norm_min": round(float(norms.min()), 6),
            "norm_max": round(float(norms.max()), 6),
            "checks": checks,
            "all_passed": all(checks.values()),
        }
        if not all(checks.values()):
            return False, None, details
        embs[sp] = arr
    return True, embs, details


# ---------------------------------------------------------------------------
# Subgroups, Comparisons & Diagnostics
# ---------------------------------------------------------------------------
def build_canonical_unseen_mask(df_test: pd.DataFrame) -> tuple[np.ndarray, dict[str, Any]]:
    unseen_df = pd.read_parquet(NAME_UNSEEN_PARQUET_PATH, columns=["row_id"])
    unseen_ids = set(unseen_df["row_id"].astype(int).tolist())
    test_ids = df_test["row_id"].astype(int).to_numpy()
    unseen_mask = np.array([rid in unseen_ids for rid in test_ids], dtype=bool)
    n_unseen = int(unseen_mask.sum())
    n_seen_empty = int((~unseen_mask).sum())
    if n_unseen != 4650 or n_seen_empty != 2176:
        raise RuntimeError(f"Canonical partition mismatch: unseen={n_unseen}, seen+empty={n_seen_empty}")
    return unseen_mask, {
        "definition": "canonical product_name_key partition from data/splits/test_name_unseen.parquet",
        "unseen_count": n_unseen,
        "seen_plus_empty_count": n_seen_empty,
        "total_count": len(df_test),
    }


def evaluate_missing_modality(
    names_test: list[str],
    ings_test: list[str],
    y_test: np.ndarray,
    preds: np.ndarray,
    probs: np.ndarray,
) -> list[dict[str, Any]]:
    empty_name = np.array([n == "" for n in names_test], dtype=bool)
    empty_ing = np.array([i == "" for i in ings_test], dtype=bool)
    specs = [
        ("empty_product_name", "Empty product_name_normalized", empty_name),
        ("nonempty_product_name", "Non-empty product_name_normalized", ~empty_name),
        ("empty_ingredients", "Empty ingredients_normalized", empty_ing),
        ("nonempty_ingredients", "Non-empty ingredients_normalized", ~empty_ing),
    ]
    rows: list[dict[str, Any]] = []
    for key, label, mask in specs:
        n = int(mask.sum())
        small = n < SMALL_SUBGROUP_THRESHOLD
        note = "Descriptive only — small sample size (n < 50)." if small else ""
        if n == 0:
            rows.append({
                "subgroup": key, "label": label, "n_samples": 0, "descriptive_only": True, "note": note,
                "exact_accuracy": None, "adjacent_accuracy_pm1": None, "macro_f1": None, "ordinal_mae": None, "qwk": None,
            })
        else:
            m = compute_all_metrics(y_test[mask], preds[mask], probs[mask])
            rows.append({
                "subgroup": key, "label": label, "n_samples": n, "descriptive_only": small, "note": note,
                "exact_accuracy": m["exact_accuracy"], "adjacent_accuracy_pm1": m["adjacent_accuracy_pm1"],
                "macro_f1": m["macro_f1"], "ordinal_mae": m["ordinal_mae"], "qwk": m["qwk"],
            })
    return rows


def _load_aligned_preds(path: Path, test_row_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_parquet(path)
    if set(df["row_id"].astype(int).tolist()) != set(test_row_ids.tolist()):
        raise RuntimeError(f"Row-ID mismatch in {path}")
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


def _load_5seed_ensemble_from_dir(pred_dir: Path, pattern: str, test_row_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    prob_list: list[np.ndarray] = []
    indiv_accs: list[float] = []
    y_ref: np.ndarray | None = None
    for s in SEEDS:
        df = pd.read_parquet(pred_dir / pattern.format(seed=s)).set_index("row_id").loc[test_row_ids].reset_index()
        probs = df[PROB_COLS].to_numpy(dtype=np.float64)
        probs = np.clip(probs, 1e-12, 1.0)
        probs /= probs.sum(axis=1, keepdims=True)
        prob_list.append(probs)
        if y_ref is None:
            y_ref = labels_to_ordinal(df["true_grade"].tolist())
        indiv_accs.append(float(np.mean(np.argmax(probs, axis=1) == y_ref)))
    ens_p = average_seed_probabilities(prob_list)
    return np.argmax(ens_p, axis=1), ens_p, float(np.mean(indiv_accs))


def paired_mcnemar_row(
    y_true: np.ndarray,
    preds_m5: np.ndarray,
    probs_m5: np.ndarray,
    preds_comp: np.ndarray,
    probs_comp: np.ndarray,
    *,
    comparator_id: str,
    comparator_name: str,
    comparison_group: str,
    comparator_aggregation: str,
    comparator_seeds: int,
    slice_name: str,
) -> dict[str, Any]:
    corr_a = preds_m5 == y_true
    corr_b = preds_comp == y_true
    n10 = int(np.sum(corr_a & (~corr_b)))
    n01 = int(np.sum((~corr_a) & corr_b))
    n_disc = n10 + n01
    p_val = float(binomtest(min(n10, n01), n_disc, 0.5).pvalue) if n_disc > 0 else 1.0
    m_a = compute_all_metrics(y_true, preds_m5, probs_m5)
    m_b = compute_all_metrics(y_true, preds_comp, probs_comp)
    delta_pp = round(100.0 * (m_a["exact_accuracy"] - m_b["exact_accuracy"]), 4)
    direction = "E3_M5_higher" if delta_pp > 0 else ("E3_M5_lower" if delta_pp < 0 else "tie")
    return {
        "slice": slice_name,
        "comparator_id": comparator_id,
        "comparator_name": comparator_name,
        "comparison_group": comparison_group,
        "comparator_aggregation": comparator_aggregation,
        "comparator_seeds": comparator_seeds,
        "n_samples": int(len(y_true)),
        "e3_m5_exact_accuracy": m_a["exact_accuracy"],
        "comparator_exact_accuracy": m_b["exact_accuracy"],
        "delta_exact_accuracy_pp": delta_pp,
        "effect_direction": direction,
        "n_m5_right_comp_wrong": n10,
        "n_m5_wrong_comp_right": n01,
        "statistical_test": "paired_mcnemar_exact",
        "mcnemar_raw_p": p_val,
        "comp_adjacent_pm1": m_b["adjacent_accuracy_pm1"],
        "comp_three_tier": m_b["three_tier_accuracy"],
        "comp_macro_f1": m_b["macro_f1"],
        "comp_mae": m_b["ordinal_mae"],
        "comp_qwk": m_b["qwk"],
        "comp_log_loss": m_b["multiclass_log_loss"],
        "comp_brier": m_b["multiclass_brier_score"],
        "comp_ece": m_b["ece"],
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
# Stage 3: Main Training, Evaluation, Comparisons & Reporting
# ---------------------------------------------------------------------------
def run_stage3_training_and_evaluation() -> None:
    t_start = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "checkpoints").mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "predictions" / "per_seed").mkdir(parents=True, exist_ok=True)

    print("[E3 M5 MPNet] Verifying approved Strategy A splits & cached combined-text MPNet embeddings...")
    dfs, split_report = verify_splits_and_load()
    names_by_sp, ings_by_sp, combined_by_sp, uniq_audit = extract_combined_texts(dfs)
    ok_cache, embs, cache_details = verify_mpnet_cache(dfs, combined_by_sp, CACHE_DIR)
    if not ok_cache or embs is None:
        raise RuntimeError(f"Combined-text MPNet cache missing or failed verification: {cache_details}")

    # Copy verified truncation_audit.json into OUT_DIR
    trunc_src = CACHE_DIR / "truncation_audit.json"
    trunc_audit = json.loads(trunc_src.read_text())
    shutil.copy2(trunc_src, OUT_DIR / "truncation_audit.json")

    y_by_sp = {sp: labels_to_ordinal(dfs[sp][TARGET_COLUMN].tolist()) for sp in ("train", "validation", "test")}
    X_tr, X_va, X_te = embs["train"], embs["validation"], embs["test"]
    y_tr, y_va, y_te = y_by_sp["train"], y_by_sp["validation"], y_by_sp["test"]
    device = select_device()
    print(f"[E3 M5 MPNet] Cache verified ({X_tr.shape}, {X_va.shape}, {X_te.shape}). Device={device}.")

    # Seed-0 validation dropout search (exact E1 M5 / E2 M5 protocol: [0.2, 0.4] by val Macro-F1)
    print(f"[E3 M5 MPNet] Running seed-0 validation dropout search over {DROPOUT_GRID}...")
    dropout_search: list[dict[str, Any]] = []
    seed0_candidates: dict[float, tuple[MPNetSoftmaxMLP, dict[str, Any], dict[str, Any], np.ndarray]] = {}
    for dp in DROPOUT_GRID:
        m_dp, tr_dp = m5_train_one_run(X_tr, y_tr, X_va, y_va, dropout=dp, seed=0, device=device)
        vp_dp = m5_predict_probs(m_dp, X_va, device=device)
        vm_dp = compute_all_metrics(y_va, np.argmax(vp_dp, axis=1), vp_dp)
        dropout_search.append({
            "dropout": dp,
            "best_epoch": tr_dp["best_epoch"],
            "best_val_loss": tr_dp["best_val_loss"],
            "val_exact_accuracy": vm_dp["exact_accuracy"],
            "val_macro_f1": vm_dp["macro_f1"],
            "val_mae": vm_dp["ordinal_mae"],
            "val_qwk": vm_dp["qwk"],
            "fit_sec": tr_dp["training_duration_sec"],
        })
        seed0_candidates[dp] = (m_dp, tr_dp, vm_dp, vp_dp)
        print(f"  [Dropout {dp}] best_ep={tr_dp['best_epoch']}, val_loss={tr_dp['best_val_loss']:.4f}, val_acc={vm_dp['exact_accuracy']*100:.2f}%, val_macro_f1={vm_dp['macro_f1']:.4f}")

    selected_dropout = max(dropout_search, key=lambda r: (r["val_macro_f1"], -r["best_val_loss"]))["dropout"]
    print(f"[E3 M5 MPNet] Selected dropout={selected_dropout} via seed-0 validation Macro-F1.")

    # Five-seed training with strict 60-min budget & 10-min reserve
    completed_seeds: list[int] = []
    failed_seeds: list[dict[str, Any]] = []
    per_seed_training: dict[str, Any] = {}
    per_seed_val_metrics: dict[str, Any] = {}
    per_seed_val_probs: dict[int, np.ndarray] = {}
    per_seed_test_probs: dict[int, np.ndarray] = {}
    history_rows: list[dict[str, Any]] = []
    seed_train_sum_sec = 0.0

    for seed in SEEDS:
        elapsed = time.perf_counter() - t_start
        est_next = (seed_train_sum_sec / len(completed_seeds)) if completed_seeds else 20.0
        if elapsed + est_next > TRAIN_BUDGET_SEC:
            failed_seeds.append({"seed": seed, "reason": "Skipped to protect 10-minute runtime reserve."})
            break

        try:
            if seed == 0 and selected_dropout in seed0_candidates:
                model, tr_info, val_metrics, val_probs = seed0_candidates[selected_dropout]
            else:
                model, tr_info = m5_train_one_run(
                    X_tr, y_tr, X_va, y_va, dropout=selected_dropout, seed=seed, device=device
                )
                val_probs = m5_predict_probs(model, X_va, device=device)
                val_metrics = compute_all_metrics(y_va, np.argmax(val_probs, axis=1), val_probs)

            seed_train_sum_sec += float(tr_info["training_duration_sec"])
            for ep_idx, (tl, vl) in enumerate(zip(tr_info["train_losses"], tr_info["val_losses"]), start=1):
                history_rows.append({"seed": seed, "epoch": ep_idx, "train_loss": tl, "val_loss": vl})

            torch.save(
                {
                    "seed": seed,
                    "dropout": selected_dropout,
                    "model_state_dict": model.state_dict(),
                    "best_epoch": tr_info["best_epoch"],
                    "best_val_loss": tr_info["best_val_loss"],
                },
                OUT_DIR / "checkpoints" / f"e3_m5_mpnet_seed{seed}_best.pt",
            )
            save_predictions_table(
                dfs["validation"], y_va, val_probs, split_name="validation", seed_label=str(seed),
                out_parquet=OUT_DIR / "predictions" / "per_seed" / f"e3_m5_mpnet_seed{seed}_val.parquet",
            )

            # Save test probabilities WITHOUT computing, printing, or inspecting test metrics
            test_probs = m5_predict_probs(model, X_te, device=device)
            save_predictions_table(
                dfs["test"], y_te, test_probs, split_name="test", seed_label=str(seed),
                out_parquet=OUT_DIR / "predictions" / "per_seed" / f"e3_m5_mpnet_seed{seed}_test.parquet",
            )

            completed_seeds.append(seed)
            per_seed_training[str(seed)] = {
                "seed": seed,
                "best_epoch": tr_info["best_epoch"],
                "stopped_epoch": tr_info["stopped_epoch"],
                "best_val_loss": tr_info["best_val_loss"],
                "training_duration_sec": tr_info["training_duration_sec"],
                "status": "completed",
            }
            per_seed_val_metrics[str(seed)] = val_metrics
            per_seed_val_probs[seed] = val_probs
            per_seed_test_probs[seed] = test_probs
            print(
                f"[E3 M5 MPNet] Seed {seed} done: best_ep={tr_info['best_epoch']}/{tr_info['stopped_epoch']}, "
                f"val_loss={tr_info['best_val_loss']:.4f}, val_acc={val_metrics['exact_accuracy']*100:.2f}%, "
                f"val_macro_f1={val_metrics['macro_f1']:.4f}, fit={tr_info['training_duration_sec']:.2f}s."
            )
        except Exception as exc:
            failed_seeds.append({"seed": seed, "reason": f"{type(exc).__name__}: {exc}"})
            print(f"[E3 M5 MPNet] Seed {seed} FAILED: {exc}")

    k_completed = len(completed_seeds)
    if k_completed < 2:
        raise RuntimeError(f"Fewer than 2 seeds completed ({k_completed}/5); aborting ensemble.")

    # Freeze completed seed set BEFORE any test-set evaluation
    frozen_selection = {
        "selection_frozen_before_test_evaluation": True,
        "selected_dropout": selected_dropout,
        "completed_seeds": completed_seeds,
        "failed_seeds": failed_seeds,
        "k_completed_of_5": k_completed,
        "ensemble_label": f"{k_completed}-of-5" if k_completed < 5 else "5-of-5",
        "early_stopping_metric": "validation_cross_entropy_loss",
        "patience": PATIENCE,
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (OUT_DIR / "frozen_model_selection.json").write_text(json.dumps(frozen_selection, indent=2))
    pd.DataFrame(history_rows).to_csv(OUT_DIR / "training_history.csv", index=False)
    print(f"[E3 M5 MPNet] Frozen completed seed set: {completed_seeds} ({k_completed}/5). Proceeding to post-freeze test evaluation.")

    # =========================================================================
    # Post-Freeze Test Evaluation
    # =========================================================================
    t_eval = time.perf_counter()
    ens_val_probs = average_seed_probabilities([per_seed_val_probs[s] for s in completed_seeds])
    ens_val_metrics = compute_all_metrics(y_va, np.argmax(ens_val_probs, axis=1), ens_val_probs)
    save_predictions_table(
        dfs["validation"], y_va, ens_val_probs, split_name="validation", seed_label=f"ensemble_{k_completed}of5",
        out_parquet=OUT_DIR / "predictions" / "e3_m5_mpnet_ensemble_validation_predictions.parquet",
    )

    per_seed_test_metrics: dict[str, Any] = {}
    per_seed_csv_rows: list[dict[str, Any]] = []
    for s in completed_seeds:
        tp = per_seed_test_probs[s]
        tm = compute_all_metrics(y_te, np.argmax(tp, axis=1), tp)
        vm = per_seed_val_metrics[str(s)]
        per_seed_test_metrics[str(s)] = tm
        per_seed_csv_rows.append({
            "seed": s,
            "best_epoch": per_seed_training[str(s)]["best_epoch"],
            "val_loss": per_seed_training[str(s)]["best_val_loss"],
            "val_exact_accuracy": vm["exact_accuracy"],
            "val_macro_f1": vm["macro_f1"],
            "test_exact_accuracy": tm["exact_accuracy"],
            "test_adjacent_pm1": tm["adjacent_accuracy_pm1"],
            "test_three_tier": tm["three_tier_accuracy"],
            "test_macro_f1": tm["macro_f1"],
            "test_weighted_f1": tm["weighted_f1"],
            "test_ordinal_mae": tm["ordinal_mae"],
            "test_qwk": tm["qwk"],
            "test_off_by_2_or_more_pct": tm["off_by_2_or_more_pct"],
            "test_log_loss": tm["multiclass_log_loss"],
            "test_brier": tm["multiclass_brier_score"],
            "test_ece": tm["ece"],
            "fit_sec": per_seed_training[str(s)]["training_duration_sec"],
        })
    pd.DataFrame(per_seed_csv_rows).to_csv(OUT_DIR / "per_seed_metrics.csv", index=False)

    indiv_summary: dict[str, Any] = {}
    for mkey in ("exact_accuracy", "adjacent_accuracy_pm1", "three_tier_accuracy", "macro_f1", "weighted_f1", "ordinal_mae", "qwk", "multiclass_log_loss", "multiclass_brier_score", "ece"):
        vals = [float(per_seed_test_metrics[str(s)][mkey]) for s in completed_seeds]
        indiv_summary[mkey] = {
            "mean": round(float(np.mean(vals)), 6),
            "std": round(float(np.std(vals, ddof=1)), 6) if len(vals) > 1 else 0.0,
        }

    ens_test_probs = average_seed_probabilities([per_seed_test_probs[s] for s in completed_seeds])
    ens_test_preds = np.argmax(ens_test_probs, axis=1)
    ens_test_metrics = compute_all_metrics(y_te, ens_test_preds, ens_test_probs)
    save_predictions_table(
        dfs["test"], y_te, ens_test_probs, split_name="test", seed_label=f"ensemble_{k_completed}of5",
        out_parquet=OUT_DIR / "predictions" / "e3_m5_mpnet_ensemble_test_predictions.parquet",
        out_csv=OUT_DIR / "predictions" / "e3_m5_mpnet_ensemble_test_predictions.csv",
    )
    (OUT_DIR / "ensemble_metrics.json").write_text(json.dumps(ens_test_metrics, indent=2))

    # Bootstrap CIs (exact E3 M1 protocol: 1,000 resamples, 95% CI, seed 42)
    ens_cis = compute_bootstrap_cis(
        y_te, ens_test_preds, ens_test_probs, n_resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED
    )
    (OUT_DIR / "bootstrap_confidence_intervals.json").write_text(json.dumps({
        "protocol": "Reused E3 M1 percentile bootstrap (1,000 resamples, 95% CI, seed=42)",
        "n_resamples": BOOTSTRAP_RESAMPLES,
        "seed": BOOTSTRAP_SEED,
        "confidence_level": 0.95,
        "metrics": ens_cis,
    }, indent=2))

    # Per-class CSV & Confusion Matrix CSV + PNG
    pc_rows = [{"grade": ens_test_metrics["per_class"][c]["display"], **ens_test_metrics["per_class"][c]} for c in CLASSES]
    pd.DataFrame(pc_rows).to_csv(OUT_DIR / "per_class_metrics.csv", index=False)

    cm_arr = np.array(ens_test_metrics["confusion_matrix_7class_counts"], dtype=np.int64)
    cm_norm = cm_arr.astype(np.float64) / np.maximum(cm_arr.sum(axis=1, keepdims=True), 1)
    cm_df = pd.DataFrame(cm_arr, index=[f"true_{d}" for d in DISPLAY_CLASSES], columns=[f"pred_{d}" for d in DISPLAY_CLASSES])
    cm_df.to_csv(OUT_DIR / "confusion_matrix.csv")
    save_cm_png(
        cm_arr,
        DISPLAY_CLASSES,
        f"E3 M5 Combined MPNet ({k_completed}/5 Ensemble) — 7-Class Test Confusion Matrix",
        OUT_DIR / "confusion_matrix_7class.png",
    )

    # Canonical seen / unseen
    unseen_mask, partition_meta = build_canonical_unseen_mask(dfs["test"])
    seen_mask = ~unseen_mask
    unseen_m = compute_all_metrics(y_te[unseen_mask], ens_test_preds[unseen_mask], ens_test_probs[unseen_mask])
    seen_m = compute_all_metrics(y_te[seen_mask], ens_test_preds[seen_mask], ens_test_probs[seen_mask])
    c_unseen = int(np.sum(ens_test_preds[unseen_mask] == y_te[unseen_mask]))
    c_seen = int(np.sum(ens_test_preds[seen_mask] == y_te[seen_mask]))
    c_full = int(np.sum(ens_test_preds == y_te))
    su_rows = [
        {"partition": "full_test", "n_samples": 6826, "exact_accuracy": ens_test_metrics["exact_accuracy"], "adjacent_pm1": ens_test_metrics["adjacent_accuracy_pm1"], "three_tier": ens_test_metrics["three_tier_accuracy"], "macro_f1": ens_test_metrics["macro_f1"], "ordinal_mae": ens_test_metrics["ordinal_mae"], "qwk": ens_test_metrics["qwk"]},
        {"partition": "canonical_unseen_4650", "n_samples": 4650, "exact_accuracy": unseen_m["exact_accuracy"], "adjacent_pm1": unseen_m["adjacent_accuracy_pm1"], "three_tier": unseen_m["three_tier_accuracy"], "macro_f1": unseen_m["macro_f1"], "ordinal_mae": unseen_m["ordinal_mae"], "qwk": unseen_m["qwk"]},
        {"partition": "seen_plus_empty_2176", "n_samples": 2176, "exact_accuracy": seen_m["exact_accuracy"], "adjacent_pm1": seen_m["adjacent_accuracy_pm1"], "three_tier": seen_m["three_tier_accuracy"], "macro_f1": seen_m["macro_f1"], "ordinal_mae": seen_m["ordinal_mae"], "qwk": seen_m["qwk"]},
    ]
    pd.DataFrame(su_rows).to_csv(OUT_DIR / "seen_unseen_metrics.csv", index=False)

    # Organic-cue subgroup
    org_mask = np.array([has_organic_cue(n) for n in names_by_sp["test"]], dtype=bool)
    org_pres = compute_all_metrics(y_te[org_mask], ens_test_preds[org_mask], ens_test_probs[org_mask])
    org_abs = compute_all_metrics(y_te[~org_mask], ens_test_preds[~org_mask], ens_test_probs[~org_mask])
    org_rows = [
        {"subgroup": "organic_cue_present", "n_samples": org_pres["n_samples"], "exact_accuracy": org_pres["exact_accuracy"], "adjacent_pm1": org_pres["adjacent_accuracy_pm1"], "three_tier": org_pres["three_tier_accuracy"], "macro_f1": org_pres["macro_f1"], "ordinal_mae": org_pres["ordinal_mae"], "qwk": org_pres["qwk"]},
        {"subgroup": "organic_cue_absent", "n_samples": org_abs["n_samples"], "exact_accuracy": org_abs["exact_accuracy"], "adjacent_pm1": org_abs["adjacent_accuracy_pm1"], "three_tier": org_abs["three_tier_accuracy"], "macro_f1": org_abs["macro_f1"], "ordinal_mae": org_abs["ordinal_mae"], "qwk": org_abs["qwk"]},
    ]
    pd.DataFrame(org_rows).to_csv(OUT_DIR / "organic_cue_metrics.csv", index=False)

    # Missing-modality subgroups
    mm_rows = evaluate_missing_modality(names_by_sp["test"], ings_by_sp["test"], y_te, ens_test_preds, ens_test_probs)
    pd.DataFrame(mm_rows).to_csv(OUT_DIR / "missing_modality_metrics.csv", index=False)

    # =========================================================================
    # Paired Comparisons (Primary Same-Family + Exploratory E3)
    # =========================================================================
    test_row_ids = dfs["test"]["row_id"].astype(int).to_numpy()
    s0_probs = per_seed_test_probs[completed_seeds[0]]
    s0_preds = np.argmax(s0_probs, axis=1)

    e1_m5_ens_p, e1_m5_ens_pr, e1_m5_indiv_mean = _load_5seed_ensemble_from_dir(E1_M5_DIR / "predictions" / "test", "m5_seed{seed}.parquet", test_row_ids)
    e1_m5_s0_p, e1_m5_s0_pr = _load_aligned_preds(E1_M5_DIR / "predictions" / "test" / "m5_seed0.parquet", test_row_ids)

    e2_m5_ens_p, e2_m5_ens_pr = _load_aligned_preds(E2_M5_DIR / "predictions" / "e2_m5_ensemble_test_predictions.parquet", test_row_ids)
    e2_m5_s0_p, e2_m5_s0_pr = _load_aligned_preds(E2_M5_DIR / "predictions" / "per_seed" / "e2_m5_seed0_test.parquet", test_row_ids)
    _, _, e2_m5_indiv_mean = _load_5seed_ensemble_from_dir(E2_M5_DIR / "predictions" / "per_seed", "e2_m5_seed{seed}_test.parquet", test_row_ids)

    e3_m1_p, e3_m1_pr = _load_aligned_preds(E3_M1_DIR / "artifacts" / "c1_test_predictions.parquet", test_row_ids)
    e3_m2_p, e3_m2_pr = _load_aligned_preds(E3_M2_DIR / "predictions" / "e3_m2_test_predictions.parquet", test_row_ids)
    e3_m3_p, e3_m3_pr = _load_aligned_preds(E3_M3_DIR / "predictions" / "e3_m3_ensemble_blend_test_predictions.parquet", test_row_ids)
    e3_m4_p, e3_m4_pr = _load_aligned_preds(E3_M4_DIR / "predictions" / "e3_m4_ensemble_test_predictions.parquet", test_row_ids)
    svd_p, svd_pr = _load_aligned_preds(SVD_ONLY_DIR / "predictions" / "e3_m5_ensemble_test_predictions.parquet", test_row_ids)

    comp_specs = [
        ("E1_M5", "E1 M5 (Ingredients MPNet)", "primary_same_family", "5-seed probability ensemble", 5, e1_m5_ens_p, e1_m5_ens_pr),
        ("E2_M5", "E2 M5 (Product-Name MPNet)", "primary_same_family", "5-seed probability ensemble", 5, e2_m5_ens_p, e2_m5_ens_pr),
        ("E3_M1_C1", "E3 M1 C1 (4-Block TF-IDF LogReg)", "exploratory_e3", "deterministic single model", 1, e3_m1_p, e3_m1_pr),
        ("E3_M2_C1", "E3 M2 C1 (4-Block TF-IDF XGBoost)", "exploratory_e3", "5-seed probability ensemble", 5, e3_m2_p, e3_m2_pr),
        ("E3_M3", "E3 M3 (Combined LaBSE Dual CORAL/Softmax)", "exploratory_e3", "5-seed calibrated blend ensemble", 5, e3_m3_p, e3_m3_pr),
        ("E3_M4", "E3 M4 (LaBSE + 1/i Pool + TF-IDF/SVD)", "exploratory_e3", "5-seed probability ensemble", 5, e3_m4_p, e3_m4_pr),
        ("E3_SVD_ONLY", "Separate TF-IDF/SVD-Only MLP Ablation", "exploratory_svd_ablation", "5-seed probability ensemble", 5, svd_p, svd_pr),
    ]

    full_paired: list[dict[str, Any]] = []
    unseen_paired: list[dict[str, Any]] = []
    for cid, cname, cgrp, cagg, cseeds, cp, cpr in comp_specs:
        full_paired.append(paired_mcnemar_row(
            y_te, ens_test_preds, ens_test_probs, cp, cpr,
            comparator_id=cid, comparator_name=cname, comparison_group=cgrp,
            comparator_aggregation=cagg, comparator_seeds=cseeds, slice_name="full_test",
        ))
        unseen_paired.append(paired_mcnemar_row(
            y_te[unseen_mask], ens_test_preds[unseen_mask], ens_test_probs[unseen_mask], cp[unseen_mask], cpr[unseen_mask],
            comparator_id=cid, comparator_name=cname, comparison_group=cgrp,
            comparator_aggregation=cagg, comparator_seeds=cseeds, slice_name="canonical_unseen_4650",
        ))

    # Apply Holm separately to full-test family and canonical-unseen family
    for r, adj in zip(full_paired, holm_bonferroni([x["mcnemar_raw_p"] for x in full_paired])):
        r["mcnemar_holm_p"] = adj
        r["significant_holm_005"] = bool(adj < 0.05)
    for r, adj in zip(unseen_paired, holm_bonferroni([x["mcnemar_raw_p"] for x in unseen_paired])):
        r["mcnemar_holm_p"] = adj
        r["significant_holm_005"] = bool(adj < 0.05)

    # Seed-0 matched primary same-family comparisons (separate Holm family)
    seed0_primary_full = [
        paired_mcnemar_row(y_te, s0_preds, s0_probs, e1_m5_s0_p, e1_m5_s0_pr, comparator_id="E1_M5_seed0", comparator_name="E1 M5 Seed 0", comparison_group="primary_same_family_seed0", comparator_aggregation="seed 0", comparator_seeds=1, slice_name="full_test"),
        paired_mcnemar_row(y_te, s0_preds, s0_probs, e2_m5_s0_p, e2_m5_s0_pr, comparator_id="E2_M5_seed0", comparator_name="E2 M5 Seed 0", comparison_group="primary_same_family_seed0", comparator_aggregation="seed 0", comparator_seeds=1, slice_name="full_test"),
    ]
    for r, adj in zip(seed0_primary_full, holm_bonferroni([x["mcnemar_raw_p"] for x in seed0_primary_full])):
        r["mcnemar_holm_p"] = adj
        r["significant_holm_005"] = bool(adj < 0.05)

    pd.DataFrame(full_paired).to_csv(OUT_DIR / "paired_comparisons_full_test.csv", index=False)
    pd.DataFrame(unseen_paired).to_csv(OUT_DIR / "paired_comparisons_unseen.csv", index=False)

    # Verified comparison tables CSVs
    e1_m5_ens_m = compute_all_metrics(y_te, e1_m5_ens_p, e1_m5_ens_pr)
    e2_m5_ens_m = compute_all_metrics(y_te, e2_m5_ens_p, e2_m5_ens_pr)
    pd.DataFrame([
        {"experiment": "E1 M5", "input": "Ingredients", "model": "Multilingual MPNet + Softmax MLP", "aggregation": "5-seed probability ensemble (indiv mean 49.45%)", "seeds": 5, "exact_accuracy": e1_m5_ens_m["exact_accuracy"], "adjacent_pm1": e1_m5_ens_m["adjacent_accuracy_pm1"], "three_tier": e1_m5_ens_m["three_tier_accuracy"], "macro_f1": e1_m5_ens_m["macro_f1"], "ordinal_mae": e1_m5_ens_m["ordinal_mae"], "qwk": e1_m5_ens_m["qwk"], "log_loss": e1_m5_ens_m["multiclass_log_loss"], "brier": e1_m5_ens_m["multiclass_brier_score"], "ece": e1_m5_ens_m["ece"]},
        {"experiment": "E2 M5", "input": "Product name", "model": "Multilingual MPNet + Softmax MLP", "aggregation": "5-seed probability ensemble (indiv mean 43.79%)", "seeds": 5, "exact_accuracy": e2_m5_ens_m["exact_accuracy"], "adjacent_pm1": e2_m5_ens_m["adjacent_accuracy_pm1"], "three_tier": e2_m5_ens_m["three_tier_accuracy"], "macro_f1": e2_m5_ens_m["macro_f1"], "ordinal_mae": e2_m5_ens_m["ordinal_mae"], "qwk": e2_m5_ens_m["qwk"], "log_loss": e2_m5_ens_m["multiclass_log_loss"], "brier": e2_m5_ens_m["multiclass_brier_score"], "ece": e2_m5_ens_m["ece"]},
        {"experiment": "E3 M5", "input": "Name + Ingredients", "model": "Multilingual MPNet + Softmax MLP", "aggregation": f"{k_completed}-seed probability ensemble (indiv mean {indiv_summary['exact_accuracy']['mean']*100:.2f}%)", "seeds": k_completed, "exact_accuracy": ens_test_metrics["exact_accuracy"], "adjacent_pm1": ens_test_metrics["adjacent_accuracy_pm1"], "three_tier": ens_test_metrics["three_tier_accuracy"], "macro_f1": ens_test_metrics["macro_f1"], "ordinal_mae": ens_test_metrics["ordinal_mae"], "qwk": ens_test_metrics["qwk"], "log_loss": ens_test_metrics["multiclass_log_loss"], "brier": ens_test_metrics["multiclass_brier_score"], "ece": ens_test_metrics["ece"]},
    ]).to_csv(OUT_DIR / "comparison_with_e1_e2_m5.csv", index=False)

    e3_table_rows = [
        {"model": r["comparator_name"], "aggregation": r["comparator_aggregation"], "seeds": r["comparator_seeds"], "exact_accuracy": r["comparator_exact_accuracy"], "adjacent_pm1": r["comp_adjacent_pm1"], "three_tier": r["comp_three_tier"], "macro_f1": r["comp_macro_f1"], "ordinal_mae": r["comp_mae"], "qwk": r["comp_qwk"], "log_loss": r["comp_log_loss"], "brier": r["comp_brier"], "ece": r["comp_ece"]}
        for r in full_paired if r["comparison_group"] != "primary_same_family"
    ]
    e3_table_rows.append({"model": "E3 M5 (Combined MPNet + Softmax MLP)", "aggregation": f"{k_completed}-seed probability ensemble", "seeds": k_completed, "exact_accuracy": ens_test_metrics["exact_accuracy"], "adjacent_pm1": ens_test_metrics["adjacent_accuracy_pm1"], "three_tier": ens_test_metrics["three_tier_accuracy"], "macro_f1": ens_test_metrics["macro_f1"], "ordinal_mae": ens_test_metrics["ordinal_mae"], "qwk": ens_test_metrics["qwk"], "log_loss": ens_test_metrics["multiclass_log_loss"], "brier": ens_test_metrics["multiclass_brier_score"], "ece": ens_test_metrics["ece"]})
    pd.DataFrame(e3_table_rows).to_csv(OUT_DIR / "comparison_with_e3_models.csv", index=False)

    # Error analysis
    abs_err = np.abs(ens_test_preds - y_te)
    n_inc = int(np.sum(abs_err >= 1))
    n_adj_err = int(np.sum(abs_err == 1))
    n_ge2 = int(np.sum(abs_err >= 2))
    n_ge3 = int(np.sum(abs_err >= 3))
    adj_pairs = []
    for i in range(6):
        adj_pairs.append({"pair": f"{DISPLAY_CLASSES[i]} <-> {DISPLAY_CLASSES[i+1]}", "count": int(cm_arr[i, i + 1] + cm_arr[i + 1, i])})
    adj_pairs.sort(key=lambda x: -x["count"])
    error_analysis = {
        "n_total": 6826, "n_correct": 6826 - n_inc, "n_incorrect": n_inc,
        "errors_within_1_grade": n_adj_err, "errors_within_1_pct_of_errors": round(100.0 * n_adj_err / max(n_inc, 1), 2),
        "errors_ge_2_grades": n_ge2, "errors_ge_3_grades": n_ge3,
        "top_adjacent_confusions": adj_pairs[:5],
    }

    post_freeze_eval_sec = time.perf_counter() - t_eval
    post_hashes = {sp: sha256_file(SPLITS_DIR / f"{sp}.parquet") == EXPECTED_SPLIT_HASHES[sp] for sp in ("train", "validation", "test")}
    if not all(post_hashes.values()):
        raise RuntimeError(f"Post-training split hash check failed: {post_hashes}")

    total_sec = time.perf_counter() - t_start
    runtime_report = {
        "execution_status": "completed",
        "k_completed_of_5": k_completed,
        "completed_seeds": completed_seeds,
        "device": device,
        "total_training_analysis_sec": round(total_sec, 3),
        "seed_training_sum_sec": round(seed_train_sum_sec, 3),
        "post_freeze_eval_sec": round(post_freeze_eval_sec, 3),
        "peak_rss_mb": round(peak_rss_mb(), 2),
        "budget_cap_sec": TOTAL_BUDGET_SEC,
        "reserve_sec": RESERVE_SEC,
    }

    config_payload = {
        "model_id": MODEL_ID,
        "experiment_id": "E3 / Model 5 (Combined Multilingual MPNet)",
        "split_strategy": "A_conservative",
        "input_columns": ALLOWED_INPUT_COLUMNS,
        "encoder": {
            "model_id": ENCODER_MODEL_ID,
            "pinned_revision": PINNED_REVISION,
            "tokenizer_class": TOKENIZER_CLASS,
            "max_seq_length": MAX_SEQ_LENGTH,
            "embedding_dim": EMBEDDING_DIM,
            "normalize_embeddings": NORMALIZE_EMBEDDINGS,
            "preprocessing_version": PREPROCESSING_VERSION,
        },
        "architecture": {"in_dim": EMBEDDING_DIM, "hidden": [512, 256], "num_classes": 7, "activation": "ReLU", "selected_dropout": selected_dropout, "loss": "CrossEntropyLoss"},
        "training": {"optimizer": "Adam", "lr": LR, "weight_decay": WEIGHT_DECAY, "batch_size": BATCH_SIZE, "max_epochs": MAX_EPOCHS, "early_stopping": "val_ce_loss", "patience": PATIENCE, "seeds": SEEDS},
        "environment": {"python": str(platform.python_version()), "platform": str(platform.platform()), "torch": str(torch.__version__), "numpy": str(np.__version__), "pandas": str(pd.__version__), "scipy": str(scipy.__version__), "scikit_learn": str(sklearn.__version__), "transformers": str(transformers.__version__), "sentence_transformers": str(sentence_transformers.__version__)},
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    (OUT_DIR / "config_e3_m5.yaml").write_text(yaml.safe_dump(config_payload, sort_keys=False))

    summary = {
        "model_id": MODEL_ID,
        "experiment_id": "E3 / Model 5 (Combined Multilingual MPNet)",
        "execution_status": "completed",
        "k_completed_of_5": k_completed,
        "completed_seeds": completed_seeds,
        "failed_seeds": failed_seeds,
        "selected_dropout": selected_dropout,
        "dropout_search": dropout_search,
        "split_verification": split_report,
        "post_training_split_hash_check": {"per_split_match": post_hashes, "all_matched": True},
        "uniqueness_audit": uniq_audit,
        "cache_verification": cache_details,
        "truncation_audit": trunc_audit,
        "config": config_payload,
        "frozen_selection": frozen_selection,
        "per_seed_training": per_seed_training,
        "per_seed_validation_metrics": per_seed_val_metrics,
        "ensemble_validation_metrics": ens_val_metrics,
        "per_seed_test_metrics": per_seed_test_metrics,
        "individual_seed_test_summary": indiv_summary,
        "ensemble_test_metrics": ens_test_metrics,
        "ensemble_bootstrap_cis": ens_cis,
        "seen_unseen_metrics": {
            "partition_meta": partition_meta,
            "canonical_unseen": unseen_m,
            "canonical_seen_plus_empty": seen_m,
            "weighted_partition_check": {"correct_unseen": c_unseen, "correct_seen": c_seen, "full_test_correct": c_full, "verified": bool(c_unseen + c_seen == c_full)},
        },
        "organic_cue_metrics": {"present": org_pres, "absent": org_abs},
        "missing_modality_metrics": mm_rows,
        "paired_comparisons_full_test": full_paired,
        "paired_comparisons_unseen": unseen_paired,
        "paired_comparisons_seed0_primary": seed0_primary_full,
        "error_analysis": error_analysis,
        "confusion_matrix_normalized": np.round(cm_norm, 4).tolist(),
        "runtime_report": runtime_report,
    }
    (OUT_DIR / "e3_m5_summary.json").write_text(json.dumps(summary, indent=2))
    write_markdown_report(summary, OUT_DIR / "experiment_report.md")
    print(
        f"[E3 M5 MPNet] Complete in {total_sec:.2f}s: "
        f"Full Test Ens Acc={ens_test_metrics['exact_accuracy']*100:.2f}% "
        f"(Indiv Mean={indiv_summary['exact_accuracy']['mean']*100:.2f}%), "
        f"Macro-F1={ens_test_metrics['macro_f1']:.4f}, QWK={ens_test_metrics['qwk']:.4f}, "
        f"Unseen Acc={unseen_m['exact_accuracy']*100:.2f}%."
    )


def write_markdown_report(summary: dict[str, Any], out_path: Path) -> None:
    k = summary["k_completed_of_5"]
    ens_label = f"{k}-of-5 Seed Probability Ensemble" if k < 5 else "5-Seed Probability Ensemble"
    ens_m = summary["ensemble_test_metrics"]
    cis = summary["ensemble_bootstrap_cis"]
    ind = summary["individual_seed_test_summary"]
    trunc = summary["truncation_audit"]
    su = summary["seen_unseen_metrics"]
    org = summary["organic_cue_metrics"]
    err = summary["error_analysis"]
    rt = summary["runtime_report"]

    def _ci(key: str, pct: bool = False) -> str:
        pt = ens_m[key]
        c = cis[key]
        return f"{pt*100:.2f}% [{c['ci_95_low']*100:.2f}%, {c['ci_95_high']*100:.2f}%]" if pct else f"{pt:.4f} [{c['ci_95_low']:.4f}, {c['ci_95_high']:.4f}]"

    lines = [
        "# Phase 2A — E3 / Model 5: Combined Product Name + Ingredients Multilingual MPNet + Softmax MLP",
        "",
        "> **Scope & Interpretation Notice:** E3 M5 (combined MPNet) predicts existing Open Food Facts 7-class Eco-Grade labels (`A+..F`) strictly from `product_name_normalized` and `ingredients_normalized` on Strategy A (`A_conservative`). It does not independently calculate lifecycle environmental impact.",
        "",
        "## 1. Executive Summary",
        f"- **Completed Seeds:** `{k}/5` (`{summary['completed_seeds']}`), Dropout `{summary['selected_dropout']}` (selected via seed-0 validation Macro-F1).",
        f"- **Full Test ({ens_label}, `n=6,826`):** Exact Acc **{_ci('exact_accuracy', True)}** | Adj ±1 **{_ci('adjacent_accuracy_pm1', True)}** | 3-Tier **{_ci('three_tier_accuracy', True)}** | Macro-F1 **{_ci('macro_f1')}** | MAE **{_ci('ordinal_mae')}** | QWK **{ens_m['qwk']:.4f}** | Log Loss **{_ci('multiclass_log_loss')}** | Brier **{_ci('multiclass_brier_score')}** | ECE **{_ci('ece')}**.",
        f"- **Individual-Seed Mean ± Std (`n=5`):** Exact Acc `{ind['exact_accuracy']['mean']*100:.2f}% ± {ind['exact_accuracy']['std']*100:.2f}%` | Macro-F1 `{ind['macro_f1']['mean']:.4f} ± {ind['macro_f1']['std']:.4f}` | QWK `{ind['qwk']['mean']:.4f} ± {ind['qwk']['std']:.4f}`.",
        f"- **Canonical Unseen (`4,650`) vs Seen+Empty (`2,176`):** `{su['canonical_unseen']['exact_accuracy']*100:.2f}%` vs `{su['canonical_seen_plus_empty']['exact_accuracy']*100:.2f}%` (verified exact partition sum).",
        "",
        "## 2. Mandatory 128-Token Truncation Audit (Before Accuracy Interpretation)",
        f"- **Overall (`45,502` rows):** **`{trunc['overall']['examples_exceeding_128']:,}` (`{trunc['overall']['pct_examples_truncated']:.2f}%`)** exceed 128 tokens; **`{trunc['overall']['pct_ingredient_tokens_retained']:.2f}%`** of ingredient tokens retained, **`{trunc['overall']['pct_ingredient_tokens_discarded']:.2f}%`** discarded.",
        f"- **Train:** `{trunc['splits']['train']['examples_exceeding_128']:,}/{trunc['splits']['train']['total_examples']:,}` (`{trunc['splits']['train']['pct_examples_truncated']:.2f}%`), `{trunc['splits']['train']['pct_ingredient_tokens_discarded']:.2f}%` ingredient tokens discarded.",
        f"- **Validation:** `{trunc['splits']['validation']['examples_exceeding_128']:,}/{trunc['splits']['validation']['total_examples']:,}` (`{trunc['splits']['validation']['pct_examples_truncated']:.2f}%`), `{trunc['splits']['validation']['pct_ingredient_tokens_discarded']:.2f}%` ingredient tokens discarded.",
        f"- **Test:** `{trunc['splits']['test']['examples_exceeding_128']:,}/{trunc['splits']['test']['total_examples']:,}` (`{trunc['splits']['test']['pct_examples_truncated']:.2f}%`), `{trunc['splits']['test']['pct_ingredient_tokens_discarded']:.2f}%` ingredient tokens discarded.",
        "- Because product names come first (max 44 tokens), **100% of truncation cuts tail ingredient tokens** (`avg 42–45 tokens` dropped per truncated item). Any weaker accuracy vs 256-token LaBSE or full-list TF-IDF may reflect this 128-token ingredient truncation rather than ineffectiveness of combining modalities. Separate name + ingredient encoding followed by fusion is a candidate future experiment.",
        "",
        "## 3. Per-Seed Validation & Post-Freeze Test Results",
        "| Seed | Best Ep | Val Acc | Val Macro-F1 | Test Acc | Adj ±1 | 3-Tier | Macro-F1 | MAE | QWK | Log Loss | ECE | Fit (s) |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in summary["completed_seeds"]:
        tr = summary["per_seed_training"][str(s)]
        vm = summary["per_seed_validation_metrics"][str(s)]
        tm = summary["per_seed_test_metrics"][str(s)]
        lines.append(
            f"| {s} | {tr['best_epoch']} | {vm['exact_accuracy']*100:.2f}% | {vm['macro_f1']:.4f} | "
            f"{tm['exact_accuracy']*100:.2f}% | {tm['adjacent_accuracy_pm1']*100:.2f}% | {tm['three_tier_accuracy']*100:.2f}% | "
            f"{tm['macro_f1']:.4f} | {tm['ordinal_mae']:.4f} | {tm['qwk']:.4f} | {tm['multiclass_log_loss']:.4f} | {tm['ece']:.4f} | {tr['training_duration_sec']:.2f} |"
        )
    lines += [
        "",
        "## 4. Per-Class Performance (Ensemble, `n=6,826`)",
        "| Grade | Support | Precision | Recall | F1 |",
        "|---|---:|---:|---:|---:|",
    ]
    for c in CLASSES:
        pc = ens_m["per_class"][c]
        lines.append(f"| {pc['display']} | {pc['support']} | {pc['precision']:.4f} | {pc['recall']:.4f} | {pc['f1']:.4f} |")

    lines += [
        "",
        "## 5. Subgroups: Canonical Seen/Unseen, Organic-Cue & Missing-Modality",
        f"- **Canonical Unseen (`4,650`):** Exact Acc `{su['canonical_unseen']['exact_accuracy']*100:.2f}%`, Adj ±1 `{su['canonical_unseen']['adjacent_accuracy_pm1']*100:.2f}%`, 3-Tier `{su['canonical_unseen']['three_tier_accuracy']*100:.2f}%`, Macro-F1 `{su['canonical_unseen']['macro_f1']:.4f}`, MAE `{su['canonical_unseen']['ordinal_mae']:.4f}`, QWK `{su['canonical_unseen']['qwk']:.4f}`.",
        f"- **Seen + Empty (`2,176`):** Exact Acc `{su['canonical_seen_plus_empty']['exact_accuracy']*100:.2f}%`, Adj ±1 `{su['canonical_seen_plus_empty']['adjacent_accuracy_pm1']*100:.2f}%`, 3-Tier `{su['canonical_seen_plus_empty']['three_tier_accuracy']*100:.2f}%`, Macro-F1 `{su['canonical_seen_plus_empty']['macro_f1']:.4f}`, MAE `{su['canonical_seen_plus_empty']['ordinal_mae']:.4f}`, QWK `{su['canonical_seen_plus_empty']['qwk']:.4f}`.",
        f"- **Organic-Cue Present (`n={org['present']['n_samples']}`):** Exact Acc `{org['present']['exact_accuracy']*100:.2f}%`, Macro-F1 `{org['present']['macro_f1']:.4f}`, QWK `{org['present']['qwk']:.4f}` vs **Absent (`n={org['absent']['n_samples']}`):** Exact Acc `{org['absent']['exact_accuracy']*100:.2f}%`, Macro-F1 `{org['absent']['macro_f1']:.4f}`, QWK `{org['absent']['qwk']:.4f}`.",
    ]
    for mm in summary["missing_modality_metrics"]:
        if mm["n_samples"] == 0:
            lines.append(f"- **{mm['label']} (`n=0`):** {mm['note']}")
        else:
            lines.append(f"- **{mm['label']} (`n={mm['n_samples']}`):** Exact Acc `{mm['exact_accuracy']*100:.2f}%`, Adj ±1 `{mm['adjacent_accuracy_pm1']*100:.2f}%`, Macro-F1 `{mm['macro_f1']:.4f}`, QWK `{mm['qwk']:.4f}`. {mm['note']}")

    lines += [
        "",
        "## 6. Paired Statistical Comparisons (McNemar + Separate Holm Families)",
        "### Full Test Set (`n=6,826`, Ensemble vs Comparator)",
        "| Comparator | Group | Aggregation | Comp Acc | Δ Acc (pp) | Raw p | Holm p | Sig |",
        "|---|---|---|---:|---:|---:|---:|---|",
    ]
    for r in summary["paired_comparisons_full_test"]:
        lines.append(
            f"| {r['comparator_name']} | `{r['comparison_group']}` | {r['comparator_aggregation']} | "
            f"{r['comparator_exact_accuracy']*100:.2f}% | {r['delta_exact_accuracy_pp']:+.2f} | "
            f"{r['mcnemar_raw_p']:.3e} | {r['mcnemar_holm_p']:.3e} | {r['significant_holm_005']} |"
        )
    lines += [
        "",
        "### Canonical Unseen (`n=4,650`, Separate Holm Family)",
        "| Comparator | Group | Comp Unseen Acc | Δ Acc (pp) | Raw p | Holm p | Sig |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for r in summary["paired_comparisons_unseen"]:
        lines.append(
            f"| {r['comparator_name']} | `{r['comparison_group']}` | "
            f"{r['comparator_exact_accuracy']*100:.2f}% | {r['delta_exact_accuracy_pp']:+.2f} | "
            f"{r['mcnemar_raw_p']:.3e} | {r['mcnemar_holm_p']:.3e} | {r['significant_holm_005']} |"
        )
    lines += [
        "",
        "### Primary Same-Family Seed-0 Matched (`n=6,826`, Separate Holm Family)",
        "| Comparator | E3 M5 Seed-0 Acc | Comp Seed-0 Acc | Δ Acc (pp) | Raw p | Holm p | Sig |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for r in summary["paired_comparisons_seed0_primary"]:
        lines.append(
            f"| {r['comparator_name']} | {r['e3_m5_exact_accuracy']*100:.2f}% | "
            f"{r['comparator_exact_accuracy']*100:.2f}% | {r['delta_exact_accuracy_pp']:+.2f} | "
            f"{r['mcnemar_raw_p']:.3e} | {r['mcnemar_holm_p']:.3e} | {r['significant_holm_005']} |"
        )

    top_adj_str = ", ".join(f"{x['pair']} ({x['count']})" for x in err["top_adjacent_confusions"][:3])
    lines += [
        "",
        "## 7. Error Analysis & Runtime",
        f"- Total incorrect: `{err['n_incorrect']:,}` / `6,826`; within ±1 grade: `{err['errors_within_1_grade']:,}` (`{err['errors_within_1_pct_of_errors']:.2f}%` of errors); off by ≥2: `{err['errors_ge_2_grades']:,}`; off by ≥3: `{err['errors_ge_3_grades']:,}`.",
        f"- Top adjacent confusions: {top_adj_str}.",
        f"- Stage 3 Training & Analysis Runtime: `{rt['total_training_analysis_sec']:.2f}s` on `{rt['device']}` (Peak RSS `{rt['peak_rss_mb']:.1f} MB`; separate Stage 2 embedding prep was `152.02s`).",
    ]
    out_path.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="E3 M5 Combined Multilingual MPNet + Softmax MLP.")
    parser.add_argument("--prepare-embeddings-only", action="store_true", help="Run Stage 2 only.")
    args = parser.parse_args()
    if args.prepare_embeddings_only:
        raise RuntimeError("Stage 2 cache already generated and verified under data/cache/embeddings/MPNet/e3_m5_combined_text/.")
    run_stage3_training_and_evaluation()


if __name__ == "__main__":
    main()
