"""Phase 2A — E3 / Model 3: Combined Product Name + Ingredients Frozen LaBSE + Dual CORAL/Softmax MLP.

Reuses verified frozen LaBSE embedding caches for `product_name_normalized` (768-d, max_seq=256)
and `ingredients_normalized` (768-d, max_seq=256), concatenates them in fixed order
[name_embedding | ingredient_embedding] (1,536-d), trains LaBSEDualCoralMLP across seeds 0..4
with per-seed validation-only (w, T) tuning, and evaluates test predictions only after model
selection is frozen. Saves all outputs under:
`finalyearproj/results/phase2a/e3_m3_combined_labse_dual_mlp/`.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import resource
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import sentence_transformers
import sklearn
import torch
import torch.nn.functional as F
import transformers
import yaml
from scipy.stats import binomtest
from torch.utils.data import DataLoader, TensorDataset

BASE_DIR = Path(__file__).resolve().parents[2]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.embeddings.generate_labse_embeddings import (  # noqa: E402
    CACHE_DIR as ING_CACHE_DIR,
    EMBEDDING_DIM,
    ENCODER_MODEL_ID,
    MAX_SEQ_LENGTH as ING_MAX_SEQ_LENGTH,
    NORMALIZE_EMBEDDINGS,
    PINNED_REVISION,
    is_valid_cache as is_valid_ing_cache,
    sha256_file,
    sha256_row_ids as ing_sha256_row_ids,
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
from src.models.m2_labse_coral_model import (  # noqa: E402
    LaBSEDualCoralMLP,
    blend_and_scale_probs,
    coral_loss_fn,
    coral_probs_to_class_probs,
    tune_blend_and_temperature,
)
from src.models.train_e2_m1_product_tfidf_logreg import (  # noqa: E402
    ORGANIC_CUE_TERMS,
    has_organic_cue,
    prepare_product_name_texts,
    save_cm_png,
    sha256_row_ids as pn_sha256_row_ids,
)

SPLITS_DIR = BASE_DIR / "data" / "splits"
APPROVAL_PATH = BASE_DIR / "results" / "audit" / "checkpoint3_2" / "primary_split_approval.json"
NAME_UNSEEN_PARQUET_PATH = SPLITS_DIR / "test_name_unseen.parquet"
PN_CACHE_DIR = BASE_DIR / "data" / "cache" / "embeddings" / "LaBSE" / "product_name_normalized"
PN_MAX_SEQ_LENGTH = 256

E1_M2_TEST_DIR = BASE_DIR / "results" / "phase2a" / "e1_m2_labse_coral" / "predictions" / "test"
E2_M3_DIR = BASE_DIR / "results" / "phase2a" / "e2_m3_product_labse_coral_softmax" / "predictions"
E3_M1_C1_PRED_PATH = BASE_DIR / "results" / "phase2a" / "e3_m1_combined_tfidf_logreg" / "artifacts" / "c1_test_predictions.parquet"
E3_M2_DIR = BASE_DIR / "results" / "phase2a" / "e3_m2_combined_tfidf_xgboost" / "predictions"

OUT_DIR = BASE_DIR / "results" / "phase2a" / "e3_m3_combined_labse_dual_mlp"

MODEL_ID = "E3_M3_Combined_LaBSE_DualCoral_Softmax"
CONCAT_DIM = EMBEDDING_DIM * 2  # 1536 = [name_768 | ingredient_768]
DROPOUT_GRID = [0.2, 0.4]
SEEDS = [0, 1, 2, 3, 4]
LR = 1e-3
WEIGHT_DECAY = 1e-4
BATCH_SIZE = 256
MAX_EPOCHS = 100
PATIENCE = 10
LAMBDA_CORAL = 1.0
BOOTSTRAP_RESAMPLES = 1000
BOOTSTRAP_SEED = 42
SMALL_SUBGROUP_THRESHOLD = 50

TOTAL_BUDGET_SEC = 60 * 60
RESERVE_SEC = 10 * 60
TRAIN_BUDGET_SEC = TOTAL_BUDGET_SEC - RESERVE_SEC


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


def select_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def sha256_texts_trailing_nl(texts: list[str]) -> str:
    h = hashlib.sha256()
    for t in texts:
        h.update(t.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def verify_splits_and_load_all() -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Verify immutable Strategy A splits and load allow-listed fields only."""
    approval = json.loads(APPROVAL_PATH.read_text())
    if approval.get("primary_strategy") != "A_conservative":
        raise RuntimeError(f"Unexpected primary_strategy: {approval.get('primary_strategy')}")

    expected_ver = approval["split_verification"]
    hashes: dict[str, str] = {}
    dfs: dict[str, pd.DataFrame] = {}
    empty_audit: dict[str, dict[str, int]] = {}
    read_cols = ["row_id", "product_name_normalized", "ingredients_normalized", "environmental_score_grade"]

    for sp, exp_rows in [("train", 31850), ("validation", 6826), ("test", 6826)]:
        p = SPLITS_DIR / f"{sp}.parquet"
        actual_hash = sha256_file(p)
        exp_hash = expected_ver[sp]["sha256"]
        if actual_hash != exp_hash:
            raise RuntimeError(f"SHA-256 mismatch on {p}: {actual_hash} != {exp_hash}")
        hashes[sp] = actual_hash

        df = pd.read_parquet(p, columns=read_cols)
        if len(df) != exp_rows:
            raise RuntimeError(f"{sp} row count {len(df)} != {exp_rows}")
        if df["row_id"].nunique() != len(df):
            raise RuntimeError(f"Duplicate row_id values in {sp}")

        _ = labels_to_ordinal(df["environmental_score_grade"].tolist())
        counts = df["environmental_score_grade"].value_counts().to_dict()
        for g, c in expected_ver[sp]["grade_counts"].items():
            if int(counts.get(g, 0)) != int(c):
                raise RuntimeError(f"{sp} grade {g} count {counts.get(g, 0)} != {c}")

        pn_texts, pn_prep = prepare_product_name_texts(df[["row_id", "product_name_normalized", "environmental_score_grade"]])
        ing_raw = df["ingredients_normalized"].fillna("").astype(str)
        ing_empty = int((ing_raw.str.strip() == "").sum())
        empty_audit[sp] = {
            "total_rows": int(len(df)),
            "empty_product_name": int(pn_prep["total_empty_count"]),
            "empty_ingredients": ing_empty,
            "both_empty": int(sum(1 for n, i in zip(pn_texts, ing_raw.tolist()) if n == "" and i.strip() == "")),
        }
        df = df.copy()
        df["_prepared_name"] = pn_texts
        df["_prepared_ing"] = ing_raw.tolist()
        dfs[sp] = df

    tr_ids = set(dfs["train"]["row_id"].tolist())
    va_ids = set(dfs["validation"]["row_id"].tolist())
    te_ids = set(dfs["test"]["row_id"].tolist())
    if (tr_ids & va_ids) or (tr_ids & te_ids) or (va_ids & te_ids):
        raise RuntimeError("Overlapping row_id detected across splits.")

    return dfs, {
        "strategy": approval["primary_strategy"],
        "hashes": hashes,
        "empty_field_audit": empty_audit,
    }


def verify_and_load_cached_labse(
    dfs: dict[str, pd.DataFrame],
    *,
    pn_cache_dir: Path = PN_CACHE_DIR,
    ing_cache_dir: Path = ING_CACHE_DIR,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Audit both LaBSE caches separately, verify compatibility & empty-string consistency, and concatenate [name | ing]."""
    t0 = time.perf_counter()
    audit: dict[str, Any] = {
        "name_cache_dir": str(pn_cache_dir),
        "ingredient_cache_dir": str(ing_cache_dir),
        "reused_without_regeneration": True,
        "concat_order": "[name_embedding (768) | ingredient_embedding (768)]",
        "splits": {},
    }
    X_concat: dict[str, np.ndarray] = {}

    for sp in ("train", "validation", "test"):
        df = dfs[sp]
        row_ids = df["row_id"].to_numpy(dtype=np.int64)
        pn_texts = df["_prepared_name"].tolist()
        ing_texts = df["_prepared_ing"].tolist()

        # Verify ingredient cache
        ing_split_info = {
            "row_count": len(df),
            "row_ids_sha256": ing_sha256_row_ids(row_ids),
        }
        ing_ok, ing_man = is_valid_ing_cache(sp, ing_split_info, ing_cache_dir)
        if not ing_ok or ing_man is None:
            raise RuntimeError(f"Ingredient LaBSE cache invalid/incomplete for split={sp} in {ing_cache_dir}")
        X_ing = np.load(ing_cache_dir / f"{sp}.npy").astype(np.float32)

        # Verify product_name cache
        pn_npy = pn_cache_dir / f"{sp}.npy"
        pn_man_path = pn_cache_dir / f"{sp}_manifest.json"
        if not (pn_npy.exists() and pn_man_path.exists()):
            raise RuntimeError(f"Product-name LaBSE cache missing for split={sp} in {pn_cache_dir}")
        pn_man = json.loads(pn_man_path.read_text())
        pn_checks = {
            "encoder_match": pn_man.get("encoder_model_id") == ENCODER_MODEL_ID,
            "revision_match": pn_man.get("pinned_revision") == PINNED_REVISION,
            "field_match": pn_man.get("text_field") == "product_name_normalized",
            "dim_match": pn_man.get("embedding_dim") == EMBEDDING_DIM,
            "seq_len_256": pn_man.get("max_seq_length") == PN_MAX_SEQ_LENGTH,
            "normalized_match": pn_man.get("normalize_embeddings") is NORMALIZE_EMBEDDINGS,
            "row_count_match": pn_man.get("row_count") == len(df),
            "row_ids_hash_match": pn_man.get("row_ids_sha256") == pn_sha256_row_ids(row_ids),
            "texts_hash_match": pn_man.get("texts_sha256") == sha256_texts_trailing_nl(pn_texts),
            "file_sha_match": pn_man.get("embedding_file_sha256") == sha256_file(pn_npy),
        }
        if not all(pn_checks.values()):
            raise RuntimeError(f"Product-name LaBSE cache failed compatibility checks for {sp}: {pn_checks}")
        X_pn = np.load(pn_npy).astype(np.float32)

        if X_pn.shape != (len(df), EMBEDDING_DIM) or X_ing.shape != (len(df), EMBEDDING_DIM):
            raise RuntimeError(f"Unexpected embedding shapes for {sp}: pn={X_pn.shape}, ing={X_ing.shape}")
        if not (np.all(np.isfinite(X_pn)) and np.all(np.isfinite(X_ing))):
            raise RuntimeError(f"Non-finite values in cached embeddings for {sp}")

        pn_norms = np.linalg.norm(X_pn, axis=1)
        ing_norms = np.linalg.norm(X_ing, axis=1)

        pn_empty_mask = np.array([t == "" for t in pn_texts], dtype=bool)
        pn_empty_max_diff = (
            float(np.max(np.abs(X_pn[pn_empty_mask] - X_pn[pn_empty_mask][0:1])))
            if int(pn_empty_mask.sum()) > 1
            else 0.0
        )
        ing_empty_mask = np.array([t.strip() == "" for t in ing_texts], dtype=bool)
        ing_empty_max_diff = (
            float(np.max(np.abs(X_ing[ing_empty_mask] - X_ing[ing_empty_mask][0:1])))
            if int(ing_empty_mask.sum()) > 1
            else 0.0
        )

        # Concatenate strictly as [name_embedding | ingredient_embedding]
        X_c = np.concatenate([X_pn, X_ing], axis=1).astype(np.float32)
        if X_c.shape != (len(df), CONCAT_DIM):
            raise RuntimeError(f"Combined embedding shape mismatch: {X_c.shape}")
        X_concat[sp] = X_c

        audit["splits"][sp] = {
            "rows": int(len(df)),
            "combined_shape": list(X_c.shape),
            "name_cache": {
                "max_seq_length": int(pn_man["max_seq_length"]),
                "embedding_dim": int(pn_man["embedding_dim"]),
                "norm_min": round(float(pn_norms.min()), 6),
                "norm_max": round(float(pn_norms.max()), 6),
                "empty_count": int(pn_empty_mask.sum()),
                "empty_vectors_max_abs_diff": pn_empty_max_diff,
                "checks": pn_checks,
            },
            "ingredient_cache": {
                "max_seq_length": int(ing_man["max_seq_length"]),
                "embedding_dim": int(ing_man["embedding_dim"]),
                "norm_min": round(float(ing_norms.min()), 6),
                "norm_max": round(float(ing_norms.max()), 6),
                "empty_count": int(ing_empty_mask.sum()),
                "empty_vectors_max_abs_diff": ing_empty_max_diff,
            },
        }

    audit["load_and_verify_sec"] = round(time.perf_counter() - t0, 3)
    return X_concat, audit


@torch.no_grad()
def predict_dual_heads(
    model: LaBSEDualCoralMLP,
    X: np.ndarray,
    device: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    loader = DataLoader(TensorDataset(torch.from_numpy(X)), batch_size=512, shuffle=False)
    q_list, coral_list, soft_list = [], [], []
    for (xb,) in loader:
        xb = xb.to(device)
        out = model(xb)
        q = torch.sigmoid(out["coral_logits"]).cpu().numpy()
        p_c = coral_probs_to_class_probs(q)
        p_s = F.softmax(out["softmax_logits"], dim=-1).cpu().numpy()
        q_list.append(q)
        coral_list.append(p_c)
        soft_list.append(p_s)
    return np.vstack(q_list), np.vstack(coral_list), np.vstack(soft_list)


def validate_probs(probs: np.ndarray, expected_rows: int) -> None:
    if probs.shape != (expected_rows, 7):
        raise RuntimeError(f"Expected ({expected_rows}, 7), got {probs.shape}")
    if not np.all(np.isfinite(probs)):
        raise RuntimeError("Non-finite probability detected.")
    if np.any(probs < 0.0) or np.any(probs > 1.0):
        raise RuntimeError("Probability outside [0, 1].")
    if not np.allclose(probs.sum(axis=1), 1.0, atol=1e-5):
        raise RuntimeError("Probability row sums deviate from 1.0.")


def train_one_run(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    *,
    dropout: float,
    seed: int,
    device: str,
) -> tuple[LaBSEDualCoralMLP, dict[str, Any], list[dict[str, Any]]]:
    seed_everything(seed)
    gen = torch.Generator()
    gen.manual_seed(seed)

    tr_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr).long()),
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=gen,
    )
    va_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_va), torch.from_numpy(y_va).long()),
        batch_size=512,
        shuffle=False,
    )

    model = LaBSEDualCoralMLP(in_dim=X_tr.shape[1], hidden=(512, 256), dropout=dropout, num_classes=7).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    best_val_loss = float("inf")
    best_epoch = 0
    best_train_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    stale = 0
    history: list[dict[str, Any]] = []

    t0 = time.perf_counter()
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        tr_sum = 0.0
        n_tr = 0
        for xb, yb in tr_loader:
            xb, yb = xb.to(device), yb.to(device)
            out = model(xb)
            ce = F.cross_entropy(out["softmax_logits"], yb)
            cl = coral_loss_fn(out["coral_logits"], yb)
            loss = ce + LAMBDA_CORAL * cl
            opt.zero_grad()
            loss.backward()
            opt.step()
            tr_sum += float(loss.item()) * len(yb)
            n_tr += len(yb)
        tr_loss = tr_sum / n_tr

        model.eval()
        va_sum = 0.0
        n_va = 0
        with torch.no_grad():
            for xb, yb in va_loader:
                xb, yb = xb.to(device), yb.to(device)
                out = model(xb)
                ce = F.cross_entropy(out["softmax_logits"], yb)
                cl = coral_loss_fn(out["coral_logits"], yb)
                loss = ce + LAMBDA_CORAL * cl
                va_sum += float(loss.item()) * len(yb)
                n_va += len(yb)
        va_loss = va_sum / n_va
        history.append({"epoch": epoch, "train_loss": round(tr_loss, 6), "val_loss": round(va_loss, 6)})

        if va_loss < best_val_loss - 1e-6:
            best_val_loss = va_loss
            best_train_loss = tr_loss
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= PATIENCE:
                break

    dur = time.perf_counter() - t0
    if best_state is None:
        raise RuntimeError("No best checkpoint captured during training.")
    model.load_state_dict(best_state)
    return model, {
        "seed": seed,
        "dropout": dropout,
        "best_epoch": best_epoch,
        "stopped_epoch": epoch,
        "best_train_loss": round(best_train_loss, 6),
        "best_val_loss": round(best_val_loss, 6),
        "training_duration_sec": round(dur, 3),
    }, history


def build_prob_df(
    row_ids: np.ndarray,
    y_true: np.ndarray,
    probs: np.ndarray,
    *,
    variant: str,
    seed_label: Any,
    split_name: str,
) -> pd.DataFrame:
    validate_probs(probs, len(y_true))
    preds = probs.argmax(axis=1)
    d: dict[str, Any] = {
        "row_id": row_ids.astype(np.int64),
        "true_grade": [ORDINAL_TO_LABEL[int(y)] for y in y_true],
        "predicted_grade": [ORDINAL_TO_LABEL[int(p)] for p in preds],
        "true_ordinal": y_true.astype(int),
        "predicted_ordinal": preds.astype(int),
    }
    for i, c in enumerate(CLASSES):
        d[f"prob_{c.replace('-', '_')}"] = probs[:, i].astype(np.float64)
    d["max_prob"] = probs.max(axis=1).astype(np.float64)
    d["variant"] = variant
    d["seed"] = seed_label
    d["split"] = split_name
    d["model_id"] = MODEL_ID
    return pd.DataFrame(d)


def load_canonical_seen_unseen_masks(te_df: pd.DataFrame) -> dict[str, np.ndarray]:
    te_ids = te_df["row_id"].to_numpy(dtype=np.int64)
    unseen_df = pd.read_parquet(NAME_UNSEEN_PARQUET_PATH, columns=["row_id"])
    unseen_ids = set(unseen_df["row_id"].astype(int).tolist())
    if len(unseen_ids) != 4650:
        raise RuntimeError(f"Expected 4650 canonical unseen rows, got {len(unseen_ids)}")
    unseen_mask = np.array([int(r) in unseen_ids for r in te_ids], dtype=bool)
    if int(unseen_mask.sum()) != 4650:
        raise RuntimeError(f"Canonical unseen alignment count {int(unseen_mask.sum())} != 4650")

    tr_keys = pd.read_parquet(SPLITS_DIR / "train.parquet", columns=["product_name_key"])
    te_keys_df = pd.read_parquet(SPLITS_DIR / "test.parquet", columns=["row_id", "product_name_key"])
    if not np.array_equal(te_keys_df["row_id"].to_numpy(dtype=np.int64), te_ids):
        raise RuntimeError("Row ID order mismatch against test.parquet.")
    tr_key_set = set(tr_keys["product_name_key"].fillna("").astype(str)) - {""}
    te_keys = te_keys_df["product_name_key"].fillna("").astype(str).tolist()
    empty_name = np.array([t == "" for t in te_df["_prepared_name"].tolist()], dtype=bool)
    seen_nonempty = np.array([(k != "" and k in tr_key_set) for k in te_keys], dtype=bool) & (~empty_name)
    return {
        "key_unseen_4650": unseen_mask,
        "key_seen_plus_empty_2176": ~unseen_mask,
        "key_seen_nonempty_2154": seen_nonempty,
        "empty_name_22": empty_name,
    }


def holm_adjust(p_values: list[float]) -> list[float]:
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, float(p) * (m - rank))
        running_max = max(running_max, val)
        adjusted[orig_idx] = running_max
    return adjusted


def paired_mcnemar_compare(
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
    both_c = int(np.sum(c_new & c_ref))
    both_i = int(np.sum((~c_new) & (~c_ref)))
    only_new = int(np.sum(c_new & (~c_ref)))
    only_ref = int(np.sum((~c_new) & c_ref))
    n_disc = only_new + only_ref
    chi2 = float(((abs(only_new - only_ref) - 1) ** 2) / n_disc) if n_disc > 0 else 0.0
    p_raw = float(binomtest(min(only_new, only_ref), n=n_disc, p=0.5).pvalue) if n_disc > 0 else 1.0
    return {
        "n_rows": int(len(y_true)),
        "new_exact_accuracy": m_new["exact_accuracy"],
        "comp_exact_accuracy": m_ref["exact_accuracy"],
        "delta_exact_accuracy_pp": round((m_new["exact_accuracy"] - m_ref["exact_accuracy"]) * 100.0, 4),
        "delta_macro_f1": round(m_new["macro_f1"] - m_ref["macro_f1"], 6),
        "delta_qwk": round(m_new["qwk"] - m_ref["qwk"], 6),
        "delta_ordinal_mae": round(m_new["ordinal_mae"] - m_ref["ordinal_mae"], 6),
        "mcnemar": {
            "both_correct": both_c,
            "both_incorrect": both_i,
            "new_correct_comp_wrong": only_new,
            "comp_correct_new_wrong": only_ref,
            "discordant_total": n_disc,
            "chi2_cc": round(chi2, 4),
            "raw_p_value": p_raw,
        },
    }


def _compact_metrics(m: dict[str, Any]) -> dict[str, Any]:
    return {
        "n_samples": m["n_samples"],
        "exact_accuracy": m["exact_accuracy"],
        "adjacent_accuracy_pm1": m["adjacent_accuracy_pm1"],
        "three_tier_accuracy": m["three_tier_accuracy"],
        "macro_precision": m["macro_precision"],
        "macro_recall": m["macro_recall"],
        "macro_f1": m["macro_f1"],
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
    }


def _save_calibration_png(ece_bins: list[dict[str, Any]], ece_val: float, title: str, out_path: Path) -> None:
    xs = [b["mean_confidence"] for b in ece_bins if b["count"] > 0]
    ys = [b["accuracy"] for b in ece_bins if b["count"] > 0]
    fig, ax = plt.subplots(figsize=(5.6, 5.0))
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Perfect calibration")
    ax.plot(xs, ys, "o-", color="#059669", linewidth=2, label=f"E3 M3 Blend (ECE={ece_val:.4f})")
    ax.set_xlabel("Mean Predicted Confidence")
    ax.set_ylabel("Empirical Accuracy")
    ax.set_title(title)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _save_loss_curves(histories: dict[int, list[dict[str, Any]]], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for s, hist in histories.items():
        ep = [r["epoch"] for r in hist]
        va_l = [r["val_loss"] for r in hist]
        if s == 0:
            ax.plot(ep, [r["train_loss"] for r in hist], "--", alpha=0.7, label="Seed 0 train")
            ax.plot(ep, va_l, "-", linewidth=2, label="Seed 0 val")
        else:
            ax.plot(ep, va_l, alpha=0.45, linewidth=1.1, label=f"Seed {s} val")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Combined Loss (CE + CORAL)")
    ax.set_title("E3 M3 Combined LaBSE Training & Validation Loss")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    t_wall0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for sub in (
        "embeddings",
        "hyperparameter_search",
        "checkpoints",
        "metrics",
        "predictions/per_seed",
        "confusion_matrices",
        "subgroups",
        "comparisons",
    ):
        (OUT_DIR / sub).mkdir(parents=True, exist_ok=True)

    device = select_device()
    print(f"=== {MODEL_ID} starting | device={device} | budget={TOTAL_BUDGET_SEC}s (train cutoff={TRAIN_BUDGET_SEC}s) ===")

    # 1. Verify immutable Strategy A splits & both cached LaBSE fields
    dfs, split_info = verify_splits_and_load_all()
    X_by_split, cache_audit = verify_and_load_cached_labse(dfs)
    (OUT_DIR / "embeddings" / "cache_compatibility_audit.json").write_text(json.dumps(cache_audit, indent=2))

    tr_df, va_df, te_df = dfs["train"], dfs["validation"], dfs["test"]
    X_tr, X_va, X_te = X_by_split["train"], X_by_split["validation"], X_by_split["test"]
    y_tr = labels_to_ordinal(tr_df["environmental_score_grade"].tolist())
    y_va = labels_to_ordinal(va_df["environmental_score_grade"].tolist())
    y_te = labels_to_ordinal(te_df["environmental_score_grade"].tolist())
    va_ids = va_df["row_id"].to_numpy(dtype=np.int64)
    te_ids = te_df["row_id"].to_numpy(dtype=np.int64)
    seen_unseen_masks = load_canonical_seen_unseen_masks(te_df)

    # 2. Seed-0 dropout selection on validation set ONLY (no test evaluation)
    print(f"2/6 Selecting dropout on Seed 0 validation from {DROPOUT_GRID}...")
    dropout_rows: list[dict[str, Any]] = []
    seed0_dropout_candidates: dict[float, dict[str, Any]] = {}
    for dp in DROPOUT_GRID:
        model, fit_info, hist = train_one_run(X_tr, y_tr, X_va, y_va, dropout=dp, seed=0, device=device)
        _, p_c_va, p_s_va = predict_dual_heads(model, X_va, device)
        best_w, best_t, b_rows = tune_blend_and_temperature(y_va, p_c_va, p_s_va)
        p_b_va = blend_and_scale_probs(p_c_va, p_s_va, best_w, best_t)
        m_c = compute_all_metrics(y_va, p_c_va.argmax(axis=1), p_c_va)
        m_s = compute_all_metrics(y_va, p_s_va.argmax(axis=1), p_s_va)
        m_b = compute_all_metrics(y_va, p_b_va.argmax(axis=1), p_b_va)

        dropout_rows.append({
            "dropout": dp,
            "best_epoch": fit_info["best_epoch"],
            "best_val_loss": fit_info["best_val_loss"],
            "val_coral_macro_f1": m_c["macro_f1"],
            "val_softmax_macro_f1": m_s["macro_f1"],
            "seed0_w_coral": best_w,
            "seed0_temperature": best_t,
            "val_blend_exact_acc": m_b["exact_accuracy"],
            "val_blend_macro_f1": m_b["macro_f1"],
            "val_blend_mae": m_b["ordinal_mae"],
            "val_blend_log_loss": m_b["multiclass_log_loss"],
            "training_duration_sec": fit_info["training_duration_sec"],
        })
        seed0_dropout_candidates[dp] = {
            "model": model,
            "fit_info": fit_info,
            "history": hist,
            "p_c_va": p_c_va,
            "p_s_va": p_s_va,
            "best_w": best_w,
            "best_t": best_t,
            "blend_rows": b_rows,
        }
        print(
            f"  dp={dp} | ep={fit_info['best_epoch']} val_loss={fit_info['best_val_loss']:.4f} | "
            f"w={best_w}, T={best_t:.3f} | val_acc={m_b['exact_accuracy']*100:.2f}% val_f1={m_b['macro_f1']:.4f}"
        )

    pd.DataFrame(dropout_rows).to_csv(OUT_DIR / "hyperparameter_search" / "dropout_validation_results.csv", index=False)
    best_dp_row = sorted(
        dropout_rows,
        key=lambda r: (-r["val_blend_macro_f1"], r["val_blend_mae"], r["val_blend_log_loss"]),
    )[0]
    frozen_dropout = float(best_dp_row["dropout"])
    print(f"3/6 Frozen dropout={frozen_dropout}. Training seeds {SEEDS} with per-seed validation (w, T) tuning (test metrics deferred until freeze)...")

    # Release non-selected dropout model
    for dp in list(seed0_dropout_candidates.keys()):
        if abs(dp - frozen_dropout) > 1e-9:
            del seed0_dropout_candidates[dp]

    # 3. Train seeds 0..4 sequentially, tuning (w, T) per seed strictly on validation,
    #    and saving test probability files WITHOUT computing any test metric yet!
    completed_seeds: list[int] = []
    histories: dict[int, list[dict[str, Any]]] = {}
    seed_selection_records: list[dict[str, Any]] = []
    blend_grid_rows: list[dict[str, Any]] = []
    threshold_mono_violations_val = 0

    for seed in SEEDS:
        elapsed_now = time.perf_counter() - t_wall0
        if seed > 0:
            avg_seed_sec = sum(r["fit_sec"] for r in seed_selection_records) / float(len(seed_selection_records))
            if elapsed_now + avg_seed_sec * 1.25 > TRAIN_BUDGET_SEC:
                print(f"Stopping before seed {seed} to preserve 10-min reserve.")
                break

        if seed == 0 and frozen_dropout in seed0_dropout_candidates:
            cand = seed0_dropout_candidates[frozen_dropout]
            model = cand["model"]
            fit_info = cand["fit_info"]
            hist = cand["history"]
            p_c_va, p_s_va = cand["p_c_va"], cand["p_s_va"]
            w_s, t_s, b_rows = cand["best_w"], cand["best_t"], cand["blend_rows"]
        else:
            model, fit_info, hist = train_one_run(X_tr, y_tr, X_va, y_va, dropout=frozen_dropout, seed=seed, device=device)
            q_va, p_c_va, p_s_va = predict_dual_heads(model, X_va, device)
            threshold_mono_violations_val += int(np.sum(np.diff(q_va, axis=1) > 1e-6))
            w_s, t_s, b_rows = tune_blend_and_temperature(y_va, p_c_va, p_s_va)

        histories[seed] = hist
        for br in b_rows:
            blend_grid_rows.append({"seed": seed, "dropout": frozen_dropout, **br})

        p_b_va = blend_and_scale_probs(p_c_va, p_s_va, w_s, t_s)
        vm_c = compute_all_metrics(y_va, p_c_va.argmax(axis=1), p_c_va)
        vm_s = compute_all_metrics(y_va, p_s_va.argmax(axis=1), p_s_va)
        vm_b = compute_all_metrics(y_va, p_b_va.argmax(axis=1), p_b_va)

        # Save checkpoint + validation predictions
        ckpt_dir = OUT_DIR / "checkpoints" / f"seed_{seed}"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), ckpt_dir / "model.pt")
        (ckpt_dir / "checkpoint_meta.json").write_text(json.dumps({
            **fit_info,
            "in_dim": CONCAT_DIM,
            "hidden": [512, 256],
            "num_classes": 7,
            "selected_w_coral": w_s,
            "selected_temperature": t_s,
        }, indent=2))

        for variant, pv in [("coral", p_c_va), ("softmax", p_s_va), ("blend", p_b_va)]:
            build_prob_df(va_ids, y_va, pv, variant=variant, seed_label=seed, split_name="validation").to_parquet(
                OUT_DIR / "predictions" / "per_seed" / f"e3_m3_seed{seed}_{variant}_val.parquet", index=False,
            )

        # Generate and save raw test probabilities ONLY (no test metrics/prints allowed yet!)
        q_te, p_c_te, p_s_te = predict_dual_heads(model, X_te, device)
        p_b_te = blend_and_scale_probs(p_c_te, p_s_te, w_s, t_s)
        for variant, pt in [("coral", p_c_te), ("softmax", p_s_te), ("blend", p_b_te)]:
            build_prob_df(te_ids, y_te, pt, variant=variant, seed_label=seed, split_name="test").to_parquet(
                OUT_DIR / "predictions" / "per_seed" / f"e3_m3_seed{seed}_{variant}_test.parquet", index=False,
            )
        np.save(ckpt_dir / "test_coral_q.npy", q_te.astype(np.float32))

        completed_seeds.append(seed)
        seed_selection_records.append({
            "seed": seed,
            "dropout": frozen_dropout,
            "best_epoch": fit_info["best_epoch"],
            "stopped_epoch": fit_info["stopped_epoch"],
            "fit_sec": fit_info["training_duration_sec"],
            "best_train_loss": fit_info["best_train_loss"],
            "best_val_loss": fit_info["best_val_loss"],
            "selected_w_coral": w_s,
            "selected_w_softmax": round(1.0 - w_s, 4),
            "selected_temperature": t_s,
            "val_coral_exact_accuracy": vm_c["exact_accuracy"],
            "val_coral_macro_f1": vm_c["macro_f1"],
            "val_softmax_exact_accuracy": vm_s["exact_accuracy"],
            "val_softmax_macro_f1": vm_s["macro_f1"],
            "val_blend_exact_accuracy": vm_b["exact_accuracy"],
            "val_blend_macro_f1": vm_b["macro_f1"],
            "val_blend_ordinal_mae": vm_b["ordinal_mae"],
            "val_blend_log_loss": vm_b["multiclass_log_loss"],
            "val_blend_ece": vm_b["ece"],
        })
        print(
            f"  Seed {seed} frozen | ep={fit_info['best_epoch']:2d} | w_coral={w_s:.1f}, T={t_s:.4f} | "
            f"val blend acc={vm_b['exact_accuracy']*100:.2f}% mf1={vm_b['macro_f1']:.4f} ({fit_info['training_duration_sec']:.1f}s)"
        )
        del model

    pd.DataFrame(blend_grid_rows).to_csv(OUT_DIR / "hyperparameter_search" / "per_seed_blend_search.csv", index=False)

    # Freeze model selection BEFORE computing any test metric
    frozen_selection_record = {
        "selection_frozen_before_test_evaluation": True,
        "completed_seeds": completed_seeds,
        "k_completed_of_5": len(completed_seeds),
        "frozen_dropout": frozen_dropout,
        "per_seed_selection": seed_selection_records,
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (OUT_DIR / "frozen_model_selection.json").write_text(json.dumps(frozen_selection_record, indent=2))
    _save_loss_curves(histories, OUT_DIR / "confusion_matrices" / "training_curves.png")

    # =========================================================================
    # 4. FROZEN TEST EVALUATION (Strictly post-selection!)
    # =========================================================================
    print("4/6 Model selection frozen. Evaluating saved test predictions (CORAL, Softmax, Blend)...")
    t_eval0 = time.perf_counter()
    prob_cols = [f"prob_{c.replace('-', '_')}" for c in CLASSES]

    per_seed_test_metrics: dict[str, dict[int, dict[str, Any]]] = {"coral": {}, "softmax": {}, "blend": {}}
    test_probs_loaded: dict[str, list[np.ndarray]] = {"coral": [], "softmax": [], "blend": []}
    val_probs_loaded: dict[str, list[np.ndarray]] = {"coral": [], "softmax": [], "blend": []}
    mono_violations_test = 0

    for seed in completed_seeds:
        q_te = np.load(OUT_DIR / "checkpoints" / f"seed_{seed}" / "test_coral_q.npy")
        mono_violations_test += int(np.sum(np.diff(q_te, axis=1) > 1e-6))
        for variant in ("coral", "softmax", "blend"):
            vdf = pd.read_parquet(OUT_DIR / "predictions" / "per_seed" / f"e3_m3_seed{seed}_{variant}_val.parquet")
            tdf = pd.read_parquet(OUT_DIR / "predictions" / "per_seed" / f"e3_m3_seed{seed}_{variant}_test.parquet")
            vp = vdf[prob_cols].to_numpy(dtype=np.float64)
            tp = tdf[prob_cols].to_numpy(dtype=np.float64)
            val_probs_loaded[variant].append(vp)
            test_probs_loaded[variant].append(tp)
            per_seed_test_metrics[variant][seed] = _compact_metrics(compute_all_metrics(y_te, tp.argmax(axis=1), tp))

    k_completed = len(completed_seeds)
    summary_keys = [
        "exact_accuracy",
        "adjacent_accuracy_pm1",
        "three_tier_accuracy",
        "macro_f1",
        "weighted_f1",
        "ordinal_mae",
        "qwk",
        "off_by_2_or_more_pct",
        "multiclass_log_loss",
        "multiclass_brier_score",
        "ece",
    ]
    seed_summary_by_variant: dict[str, dict[str, dict[str, float]]] = {}
    for variant in ("coral", "softmax", "blend"):
        seed_summary_by_variant[variant] = {}
        for mk in summary_keys:
            arr = np.array([per_seed_test_metrics[variant][s][mk] for s in completed_seeds], dtype=np.float64)
            seed_summary_by_variant[variant][mk] = {
                "mean": float(arr.mean()),
                "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
            }

    # Probability-averaged ensemble per head + blend
    ensemble_val_metrics: dict[str, Any] = {}
    ensemble_test_metrics: dict[str, Any] = {}
    ensemble_test_probs: dict[str, np.ndarray] = {}
    for variant in ("coral", "softmax", "blend"):
        vp_ens = np.mean(val_probs_loaded[variant], axis=0)
        tp_ens = np.mean(test_probs_loaded[variant], axis=0)
        validate_probs(vp_ens, len(y_va))
        validate_probs(tp_ens, len(y_te))
        ensemble_test_probs[variant] = tp_ens

        vm_e = compute_all_metrics(y_va, vp_ens.argmax(axis=1), vp_ens)
        tm_e = compute_all_metrics(y_te, tp_ens.argmax(axis=1), tp_ens)
        ci_e = compute_bootstrap_cis(
            y_te, tp_ens.argmax(axis=1), tp_ens, n_resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED,
        )
        ensemble_val_metrics[variant] = _compact_metrics(vm_e)
        ensemble_test_metrics[variant] = {
            **_compact_metrics(tm_e),
            "correct_count": int(np.sum(y_te == tp_ens.argmax(axis=1))),
            "bootstrap_95_ci": ci_e,
        }

        build_prob_df(
            te_ids, y_te, tp_ens, variant=variant, seed_label=",".join(map(str, completed_seeds)), split_name="test",
        ).to_parquet(OUT_DIR / "predictions" / f"e3_m3_ensemble_{variant}_test_predictions.parquet", index=False)

    # Save primary blend CSV + confusion matrices + calibration diagram
    ens_blend_prob = ensemble_test_probs["blend"]
    ens_blend_pred = ens_blend_prob.argmax(axis=1)
    build_prob_df(
        te_ids, y_te, ens_blend_prob, variant="blend", seed_label=",".join(map(str, completed_seeds)), split_name="test",
    ).to_csv(OUT_DIR / "predictions" / "e3_m3_ensemble_blend_test_predictions.csv", index=False)

    m_te_raw_ens = compute_all_metrics(y_te, ens_blend_pred, ens_blend_prob)
    save_cm_png(np.asarray(m_te_raw_ens["confusion_matrix_7class_counts"]), DISPLAY_CLASSES, f"E3 M3 Blend ({k_completed}-Seed Ens) — 7-Class CM", OUT_DIR / "confusion_matrices" / "full_test_blend_cm_7class.png", normalize=False)
    save_cm_png(np.asarray(m_te_raw_ens["confusion_matrix_7class_counts"]), DISPLAY_CLASSES, f"E3 M3 Blend ({k_completed}-Seed Ens) — 7-Class CM (%)", OUT_DIR / "confusion_matrices" / "full_test_blend_cm_7class_norm.png", normalize=True)
    _save_calibration_png(
        m_te_raw_ens["calibration_spec"]["ece_bins"],
        m_te_raw_ens["ece"],
        f"E3 M3 Blend ({k_completed}-Seed Ens) — 10-Bin Test Calibration",
        OUT_DIR / "confusion_matrices" / "full_test_blend_calibration.png",
    )

    # Also compute Seed 0 blend bootstrap CI for seed-matched comparison reporting
    s0_blend_prob = test_probs_loaded["blend"][0]
    s0_blend_ci = compute_bootstrap_cis(
        y_te, s0_blend_prob.argmax(axis=1), s0_blend_prob, n_resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED,
    )

    # 5. Canonical name-seen/unseen + organic-cue + missing-modality + error analysis
    print("5/6 Running canonical seen/unseen, paired Holm, organic-cue, and missing-modality analyses...")
    def _eval_mask(mask: np.ndarray, *, do_boot: bool) -> dict[str, Any]:
        n_sub = int(mask.sum())
        if n_sub == 0:
            return {"n_samples": 0, "descriptive_underpowered_lt50": True, "note": "0 rows in subgroup."}
        ys = y_te[mask]
        yp = ens_blend_pred[mask]
        pr = ens_blend_prob[mask]
        m = compute_all_metrics(ys, yp, pr)
        corr = int(np.sum(ys == yp))
        out = {
            "n_samples": n_sub,
            "correct_count": corr,
            "descriptive_underpowered_lt50": bool(n_sub < SMALL_SUBGROUP_THRESHOLD),
            **_compact_metrics(m),
        }
        if do_boot and n_sub >= SMALL_SUBGROUP_THRESHOLD:
            out["bootstrap_95_ci"] = compute_bootstrap_cis(ys, yp, pr, n_resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED)
        return out

    key_unseen = seen_unseen_masks["key_unseen_4650"]
    key_seen_empty = seen_unseen_masks["key_seen_plus_empty_2176"]
    key_seen_nonempty = seen_unseen_masks["key_seen_nonempty_2154"]
    empty_name = seen_unseen_masks["empty_name_22"]
    te_ing_empty = np.array([t.strip() == "" for t in te_df["_prepared_ing"].tolist()], dtype=bool)
    te_both_empty = empty_name & te_ing_empty

    unseen_res = _eval_mask(key_unseen, do_boot=True)
    seen_empty_res = _eval_mask(key_seen_empty, do_boot=True)
    weighted_check_acc = (seen_empty_res["correct_count"] + unseen_res["correct_count"]) / float(len(y_te))

    subgroup_analysis = {
        "canonical_key_complement": {
            "definition": "Canonical product_name_key partition matching E3 M1 (4,650 unseen vs 2,176 seen+empty).",
            "name_unseen_4650": unseen_res,
            "name_seen_plus_empty": seen_empty_res,
            "weighted_accuracy_verification": {
                "seen_plus_empty_correct": seen_empty_res["correct_count"],
                "unseen_4650_correct": unseen_res["correct_count"],
                "total_correct": int(np.sum(y_te == ens_blend_pred)),
                "total_rows": int(len(y_te)),
                "weighted_accuracy": weighted_check_acc,
                "saved_full_test_accuracy": ensemble_test_metrics["blend"]["exact_accuracy"],
                "exact_match": abs(weighted_check_acc - ensemble_test_metrics["blend"]["exact_accuracy"]) < 1e-12,
            },
        },
        "canonical_key_three_way": {
            "name_seen_nonempty_2154": _eval_mask(key_seen_nonempty, do_boot=True),
            "name_unseen_4650": unseen_res,
            "empty_name_22": _eval_mask(empty_name, do_boot=False),
        },
        "missing_modality": {
            "empty_name": _eval_mask(empty_name, do_boot=False),
            "empty_ingredients": _eval_mask(te_ing_empty, do_boot=False),
            "both_empty": _eval_mask(te_both_empty, do_boot=False),
        },
    }

    org_tr_n = np.array([has_organic_cue(t) for t in tr_df["_prepared_name"].tolist()], dtype=bool)
    org_va_n = np.array([has_organic_cue(t) for t in va_df["_prepared_name"].tolist()], dtype=bool)
    org_te_n = np.array([has_organic_cue(t) for t in te_df["_prepared_name"].tolist()], dtype=bool)
    org_te_ing = np.array([has_organic_cue(t) for t in te_df["_prepared_ing"].tolist()], dtype=bool)
    org_te_either = org_te_n | org_te_ing

    organic_audit = {
        "description": "Lexical organic/biological cues using exact E3 M1 regex (lexical cue association, not certification proof).",
        "cue_terms": ORGANIC_CUE_TERMS,
        "prevalence": {
            "train_product_name": {"count": int(org_tr_n.sum()), "pct": round(100.0 * org_tr_n.mean(), 4)},
            "validation_product_name": {"count": int(org_va_n.sum()), "pct": round(100.0 * org_va_n.mean(), 4)},
            "test_product_name": {"count": int(org_te_n.sum()), "pct": round(100.0 * org_te_n.mean(), 4)},
            "test_ingredients": {"count": int(org_te_ing.sum()), "pct": round(100.0 * org_te_ing.mean(), 4)},
            "test_either_modality": {"count": int(org_te_either.sum()), "pct": round(100.0 * org_te_either.mean(), 4)},
        },
        "by_product_name_cue": {
            "present": _eval_mask(org_te_n, do_boot=True),
            "absent": _eval_mask(~org_te_n, do_boot=True),
        },
        "by_either_modality_cue": {
            "present": _eval_mask(org_te_either, do_boot=True),
            "absent": _eval_mask(~org_te_either, do_boot=True),
        },
    }

    # Qualitative error analysis (high-confidence mistakes + large >=3 grade misses on unseen products)
    abs_err = np.abs(y_te - ens_blend_pred)
    max_p = ens_blend_prob.max(axis=1)
    unseen_wrong_idx = np.where((y_te != ens_blend_pred) & key_unseen)[0]
    high_conf_err_idx = unseen_wrong_idx[np.argsort(-max_p[unseen_wrong_idx])[:10]]
    large_err_idx = np.where((abs_err >= 3) & key_unseen)[0]
    large_err_top = large_err_idx[np.argsort(-abs_err[large_err_idx])[:10]]

    def _row_examples(indices: np.ndarray) -> list[dict[str, Any]]:
        out = []
        for idx in indices:
            i = int(idx)
            out.append({
                "row_id": int(te_ids[i]),
                "product_name_normalized": str(te_df["_prepared_name"].iloc[i])[:120],
                "ingredients_preview": str(te_df["_prepared_ing"].iloc[i])[:140],
                "true_grade": DISPLAY_CLASSES[int(y_te[i])],
                "predicted_grade": DISPLAY_CLASSES[int(ens_blend_pred[i])],
                "abs_grade_error": int(abs_err[i]),
                "max_prob": round(float(max_p[i]), 4),
            })
        return out

    error_analysis = {
        "n_unseen_errors": int(len(unseen_wrong_idx)),
        "n_unseen_off_by_3_plus": int(len(large_err_idx)),
        "top_high_confidence_unseen_errors": _row_examples(high_conf_err_idx),
        "sample_large_ordinal_errors_unseen": _row_examples(large_err_top),
        "limitation_note": "Product-name and ingredient lexical patterns often mirror broad supermarket product categories or naming conventions rather than verified life-cycle assessment impact.",
    }

    # 6. Paired comparisons (Ensemble family + Seed-0 matched family, separate Holm per scope!)
    def _load_aligned_probs(path: Path) -> tuple[np.ndarray, np.ndarray]:
        df = pd.read_parquet(path).set_index("row_id").loc[te_ids].reset_index()
        pr = df[prob_cols].to_numpy(dtype=np.float64)
        return pr.argmax(axis=1), pr

    def _run_paired_family(
        new_pred: np.ndarray,
        new_prob: np.ndarray,
        items: list[tuple[str, str, int, str, tuple[np.ndarray, np.ndarray] | None]],
    ) -> dict[str, Any]:
        full_d: dict[str, Any] = {}
        unseen_d: dict[str, Any] = {}
        full_ps: list[tuple[str, float]] = []
        unseen_ps: list[tuple[str, float]] = []
        missing_d: list[dict[str, str]] = []

        for key, pair_type, n_seeds_comp, desc, loaded in items:
            if loaded is None:
                missing_d.append({"key": key, "reason": desc})
                continue
            rp, rpr = loaded
            rf = paired_mcnemar_compare(y_te, new_pred, new_prob, rp, rpr)
            rf["pairing_classification"] = pair_type
            rf["comparator_seeds"] = n_seeds_comp
            rf["description"] = desc
            full_d[key] = rf
            full_ps.append((key, rf["mcnemar"]["raw_p_value"]))

            ru = paired_mcnemar_compare(
                y_te[key_unseen], new_pred[key_unseen], new_prob[key_unseen], rp[key_unseen], rpr[key_unseen],
            )
            ru["pairing_classification"] = pair_type
            ru["comparator_seeds"] = n_seeds_comp
            ru["description"] = desc
            unseen_d[key] = ru
            unseen_ps.append((key, ru["mcnemar"]["raw_p_value"]))

        for (k, _), ap in zip(full_ps, holm_adjust([p for _, p in full_ps])):
            full_d[k]["mcnemar"]["holm_adjusted_p_value"] = ap
        for (k, _), ap in zip(unseen_ps, holm_adjust([p for _, p in unseen_ps])):
            unseen_d[k]["mcnemar"]["holm_adjusted_p_value"] = ap

        return {
            "full_test": {"n_comparisons_in_holm_family": len(full_ps), "comparisons": full_d},
            "canonical_unseen_4650": {"n_comparisons_in_holm_family": len(unseen_ps), "comparisons": unseen_d},
            "unavailable_comparisons": missing_d,
        }

    # E1 M2 per-seed & 5-seed reconstructed ensemble
    e1_m2_s0_path = E1_M2_TEST_DIR / "m2_seed0_blend.parquet"
    e1_m2_all_paths = [E1_M2_TEST_DIR / f"m2_seed{s}_blend.parquet" for s in range(5)]
    e1_m2_ens = None
    if all(p.exists() for p in e1_m2_all_paths):
        e1_ens_pr = np.mean([_load_aligned_probs(p)[1] for p in e1_m2_all_paths], axis=0)
        e1_m2_ens = (e1_ens_pr.argmax(axis=1), e1_ens_pr)

    e2_m3_ens_path = E2_M3_DIR / "e2_m3_ensemble_test_predictions.parquet"
    e2_m3_s0_path = E2_M3_DIR / "per_seed" / "e2_m3_seed0_blend_test.parquet"
    e3_m2_ens_path = E3_M2_DIR / "e3_m2_test_predictions.parquet"
    e3_m2_s0_path = E3_M2_DIR / "per_seed" / "e3_m2_seed0_test.parquet"

    ensemble_paired = _run_paired_family(
        ens_blend_pred,
        ens_blend_prob,
        [
            ("vs_E1_M2_LaBSE_CORAL_5SeedAvg", "exploratory_reconstructed_5seed_avg_baseline", 5, "E1 M2 (5-seed blend averaged from saved per-seed parquets; no pre-saved ensemble artifact)", e1_m2_ens),
            ("vs_E2_M3_LaBSE_CORAL_Ens", "ensemble_vs_ensemble_controlled", 5, "E2 M3 Product-Only LaBSE Dual CORAL/Softmax (saved 5-seed ensemble)", _load_aligned_probs(e2_m3_ens_path) if e2_m3_ens_path.exists() else None),
            ("vs_E3_M1_C1_LogReg", "exploratory_5seed_ens_vs_single_linear", 1, "E3 M1 C1 Combined TF-IDF Logistic Regression (single deterministic model)", _load_aligned_probs(E3_M1_C1_PRED_PATH) if E3_M1_C1_PRED_PATH.exists() else None),
            ("vs_E3_M2_XGBoost_Ens", "ensemble_vs_ensemble_cross_family", 5, "E3 M2 Combined TF-IDF XGBoost C1 (saved 5-seed ensemble)", _load_aligned_probs(e3_m2_ens_path) if e3_m2_ens_path.exists() else None),
        ],
    )

    seed0_paired = _run_paired_family(
        s0_blend_prob.argmax(axis=1),
        s0_blend_prob,
        [
            ("vs_E1_M2_Seed0", "seed0_vs_seed0_matched", 1, "E1 M2 Ingredient-Only LaBSE Dual CORAL/Softmax (Seed 0)", _load_aligned_probs(e1_m2_s0_path) if e1_m2_s0_path.exists() else None),
            ("vs_E2_M3_Seed0", "seed0_vs_seed0_matched", 1, "E2 M3 Product-Only LaBSE Dual CORAL/Softmax (Seed 0)", _load_aligned_probs(e2_m3_s0_path) if e2_m3_s0_path.exists() else None),
            ("vs_E3_M1_C1_LogReg", "exploratory_seed0_vs_deterministic_linear", 1, "E3 M1 C1 Combined TF-IDF Logistic Regression (deterministic model)", _load_aligned_probs(E3_M1_C1_PRED_PATH) if E3_M1_C1_PRED_PATH.exists() else None),
            ("vs_E3_M2_Seed0", "seed0_vs_seed0_cross_family", 1, "E3 M2 Combined TF-IDF XGBoost C1 (Seed 0)", _load_aligned_probs(e3_m2_s0_path) if e3_m2_s0_path.exists() else None),
        ],
    )

    t_eval_sec = time.perf_counter() - t_eval0
    total_elapsed_sec = time.perf_counter() - t_wall0

    runtime_report = {
        "execution_status": "completed" if k_completed == 5 else "runtime_limited",
        "completed_seeds": completed_seeds,
        "k_completed_of_5": k_completed,
        "device": device,
        "total_elapsed_sec": round(total_elapsed_sec, 3),
        "cache_load_and_verify_sec": cache_audit["load_and_verify_sec"],
        "seed_training_sum_sec": round(sum(r["fit_sec"] for r in seed_selection_records), 3),
        "post_freeze_eval_and_save_sec": round(t_eval_sec, 3),
        "peak_rss_mb": round(peak_rss_mb(), 2),
        "threshold_monotonicity_violations_val": threshold_mono_violations_val,
        "threshold_monotonicity_violations_test": mono_violations_test,
    }

    w_vals = [r["selected_w_coral"] for r in seed_selection_records]
    config_record = {
        "model_id": MODEL_ID,
        "experiment_id": "E3 / Model 3",
        "split_strategy": split_info["strategy"],
        "split_hashes": split_info["hashes"],
        "input_columns": ["product_name_normalized", "ingredients_normalized"],
        "concat_order": "[name_embedding (768) | ingredient_embedding (768)]",
        "encoder": {
            "model_id": ENCODER_MODEL_ID,
            "pinned_revision": PINNED_REVISION,
            "embedding_dim_per_field": EMBEDDING_DIM,
            "combined_dim": CONCAT_DIM,
            "name_max_seq_length": PN_MAX_SEQ_LENGTH,
            "ingredient_max_seq_length": ING_MAX_SEQ_LENGTH,
            "normalize_embeddings": NORMALIZE_EMBEDDINGS,
            "frozen": True,
        },
        "architecture": {
            "in_dim": CONCAT_DIM,
            "hidden": [512, 256],
            "activation": "ReLU",
            "selected_dropout": frozen_dropout,
            "coral_head": "shared weights + 6 monotonically ordered biases",
            "softmax_head": "7-class linear logits",
            "lambda_coral": LAMBDA_CORAL,
        },
        "training": {
            "optimizer": "Adam",
            "lr": LR,
            "weight_decay": WEIGHT_DECAY,
            "batch_size": BATCH_SIZE,
            "max_epochs": MAX_EPOCHS,
            "patience": PATIENCE,
            "seeds": completed_seeds,
            "blend_and_temperature_tuning": "Per-seed validation grid search w in {0.0..1.0} + T in (0.1, 10.0) minimizing log loss; w selected by (-val_macro_f1, val_mae, val_log_loss).",
        },
        "environment": {
            "python": str(platform.python_version()),
            "platform": str(platform.platform()),
            "torch": str(torch.__version__),
            "sentence_transformers": str(sentence_transformers.__version__),
            "transformers": str(transformers.__version__),
            "numpy": str(np.__version__),
            "pandas": str(pd.__version__),
            "scipy": str(scipy.__version__),
            "scikit_learn": str(sklearn.__version__),
        },
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }

    summary = {
        "model_name": "E3 Model 3 — Combined Name + Ingredients Frozen LaBSE + Dual CORAL/Softmax MLP",
        "experiment_id": "E3 / Model 3",
        "execution_status": runtime_report["execution_status"],
        "k_completed_of_5": k_completed,
        "completed_seeds": completed_seeds,
        "split_strategy": split_info["strategy"],
        "split_info": split_info,
        "cache_audit": cache_audit,
        "config": config_record,
        "frozen_selection": frozen_selection_record,
        "runtime_report": runtime_report,
        "per_seed_test_metrics": {v: {str(s): per_seed_test_metrics[v][s] for s in completed_seeds} for v in ("coral", "softmax", "blend")},
        "seed_summary_5seed_or_k_of_5": seed_summary_by_variant,
        "seed0_blend_bootstrap_95_ci": s0_blend_ci,
        "ensemble_validation_metrics": ensemble_val_metrics,
        "ensemble_full_test_metrics": ensemble_test_metrics,
        "subgroup_analysis": subgroup_analysis,
        "organic_cue_audit": organic_audit,
        "error_analysis": error_analysis,
        "paired_comparisons_ensemble": ensemble_paired,
        "paired_comparisons_seed0": seed0_paired,
        "head_dominance_note": (
            f"Selected per-seed w_coral values: {w_vals}. "
            + ("Softmax dominates the blend (all weights <= 0.3)." if max(w_vals) <= 0.3 else "CORAL dominates the blend." if min(w_vals) >= 0.7 else "Both CORAL and Softmax contribute across seeds.")
        ),
    }

    (OUT_DIR / "config_e3_m3.yaml").write_text(yaml.safe_dump(config_record, sort_keys=False))
    (OUT_DIR / "runtime_report.json").write_text(json.dumps(runtime_report, indent=2))
    (OUT_DIR / "metrics" / "per_seed_test_metrics.json").write_text(json.dumps(summary["per_seed_test_metrics"], indent=2))
    (OUT_DIR / "metrics" / "seed_summary.json").write_text(json.dumps(seed_summary_by_variant, indent=2))
    (OUT_DIR / "metrics" / "ensemble_full_test_metrics.json").write_text(json.dumps(ensemble_test_metrics, indent=2))
    (OUT_DIR / "metrics" / "ensemble_validation_metrics.json").write_text(json.dumps(ensemble_val_metrics, indent=2))
    (OUT_DIR / "subgroups" / "seen_unseen_and_missing_modality.json").write_text(json.dumps(subgroup_analysis, indent=2))
    (OUT_DIR / "subgroups" / "organic_cue_audit.json").write_text(json.dumps(organic_audit, indent=2))
    (OUT_DIR / "subgroups" / "error_analysis.json").write_text(json.dumps(error_analysis, indent=2))
    (OUT_DIR / "comparisons" / "paired_comparisons_ensemble.json").write_text(json.dumps(ensemble_paired, indent=2))
    (OUT_DIR / "comparisons" / "paired_comparisons_seed0.json").write_text(json.dumps(seed0_paired, indent=2))
    (OUT_DIR / "e3_m3_summary.json").write_text(json.dumps(summary, indent=2))

    ft_b = ensemble_test_metrics["blend"]
    ci_b = ft_b["bootstrap_95_ci"]["exact_accuracy"]
    cu = subgroup_analysis["canonical_key_complement"]["name_unseen_4650"]
    cs = subgroup_analysis["canonical_key_complement"]["name_seen_plus_empty"]
    md = [
        f"# E3 M3 — Combined Name + Ingredients LaBSE Dual CORAL/Softmax MLP ({k_completed}/5 Seeds)",
        "",
        f"- **Status:** `{runtime_report['execution_status']}` | Device: `{device}` | Total runtime: `{total_elapsed_sec:.2f}s` | Peak RSS: `{runtime_report['peak_rss_mb']:.1f} MB`",
        f"- **Embeddings:** Reused verified LaBSE caches (`[name_768 | ing_768]` = `1,536-d`, `max_seq_length=256` for both fields)",
        f"- **Selected Dropout:** `{frozen_dropout}` | Per-seed `(w_coral, T)`: " + ", ".join(f"seed{r['seed']}=({r['selected_w_coral']}, {r['selected_temperature']:.4f})" for r in seed_selection_records),
        f"- **Ensemble Blend Full Test (`6,826`):** Exact Acc `{ft_b['exact_accuracy']*100:.2f}%` (95% CI `[{ci_b['ci_95_low']*100:.2f}%, {ci_b['ci_95_high']*100:.2f}%]`), Adj ±1 `{ft_b['adjacent_accuracy_pm1']*100:.2f}%`, 3-Tier `{ft_b['three_tier_accuracy']*100:.2f}%`, Macro-F1 `{ft_b['macro_f1']:.4f}`, QWK `{ft_b['qwk']:.4f}`, MAE `{ft_b['ordinal_mae']:.4f}`, ECE `{ft_b['ece']:.4f}`",
        f"- **Canonical Unseen (`4,650`) / Seen+Empty (`2,176`):** `{cu['exact_accuracy']*100:.2f}%` vs `{cs['exact_accuracy']*100:.2f}%`",
    ]
    (OUT_DIR / "experiment_report.md").write_text("\n".join(md) + "\n")
    print(f"=== {MODEL_ID} completed in {total_elapsed_sec:.2f}s | Ensemble Blend Full Test Exact Acc = {ft_b['exact_accuracy']*100:.2f}% ===")


if __name__ == "__main__":
    main()
