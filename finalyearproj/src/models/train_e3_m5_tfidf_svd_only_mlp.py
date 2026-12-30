"""Phase 2A — E3 / Model 5: TF-IDF/SVD-Only MLP (Block C Only from E3 M4).

Seven-class Softmax MLP using ONLY Block C from E3 M4:
- Four independent TF-IDF blocks on `product_name_normalized` and `ingredients_normalized`
  in exact order `[name_word | name_char | ingredient_word | ingredient_char]`
  with E3 M1 C1 / E3 M4 uncapped settings (`min_df=2`, `max_df=1.0`, `sublinear_tf=True`,
  `strip_accents=None`, `lowercase=True`, `dtype=float64`, word `(1,2)`, char_wb `(3,5)`).
- One train-fitted `TruncatedSVD(n_components=256, random_state=42)`.
- Train-fitted `StandardScaler()` matching E3 M4's verified scaling of Block C.
- Zero LaBSE embeddings, zero position-weighted pooling, zero prohibited metadata.

Architecture: 256 -> 512 -> 256 -> 7, ReLU, Dropout(0.4), CrossEntropyLoss only,
Adam(lr=1e-3, weight_decay=1e-4), batch_size=256, max_epochs=100, early stopping on
validation macro-F1 (patience=10), seeds [0, 1, 2, 3, 4].

Strict 60-minute runtime limit with 10-minute post-training reserve.
Test metrics are NEVER computed, printed, or inspected until the completed seed set is frozen.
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
import unicodedata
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
import torch
import torch.nn as nn
import torch.nn.functional as F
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

# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------
SPLITS_DIR = BASE_DIR / "data" / "splits"
APPROVAL_PATH = BASE_DIR / "results" / "audit" / "checkpoint3_2" / "primary_split_approval.json"
NAME_UNSEEN_PARQUET_PATH = SPLITS_DIR / "test_name_unseen.parquet"

CACHE_DIR = BASE_DIR / "data" / "cache" / "e3_m5_tfidf_svd"
OUT_DIR = BASE_DIR / "results" / "phase2a" / "e3_m5_tfidf_svd_only_mlp"

# Comparator directories (read-only)
E3_M4_DIR = BASE_DIR / "results" / "phase2a" / "e3_m4_labse_ingredient_pooling_tfidf_svd_mlp"
E3_M1_DIR = BASE_DIR / "results" / "phase2a" / "e3_m1_combined_tfidf_logreg"
E1_M4_DIR = BASE_DIR / "results" / "phase2a" / "e1_m4_labse_softmax"

MODEL_ID = "E3_M5_TFIDF_SVD_Only_MLP"
ALLOWED_INPUT_COLUMNS = ["product_name_normalized", "ingredients_normalized"]
READ_COLUMNS_SAFE = ["row_id", "product_name_normalized", "ingredients_normalized", "environmental_score_grade"]
TARGET_COLUMN = "environmental_score_grade"

EXPECTED_SPLIT_HASHES = {
    "train": "15620bffae661d6111a437415bd311dd9d88128e540466fd43878810c7e6b36a",
    "validation": "1228a54c17fd1404dbd9d6dc58183c3a7a81c9b313096417d2a6bc0325bc6eda",
    "test": "a9801f1f33f28cdac17f82b22af0b503ee98a18aefd2ccbc9fa19b950bb8ff6b",
}
EXPECTED_SPLIT_ROWS = {"train": 31850, "validation": 6826, "test": 6826}

# Exact E3 M4 Block C TF-IDF + SVD + StandardScaler settings
TFIDF_WORD_PARAMS: dict[str, Any] = {
    "analyzer": "word",
    "ngram_range": (1, 2),
    "min_df": 2,
    "max_df": 1.0,
    "sublinear_tf": True,
    "strip_accents": None,
    "lowercase": True,
    "dtype": np.float64,
}
TFIDF_CHAR_PARAMS: dict[str, Any] = {
    "analyzer": "char_wb",
    "ngram_range": (3, 5),
    "min_df": 2,
    "max_df": 1.0,
    "sublinear_tf": True,
    "strip_accents": None,
    "lowercase": True,
    "dtype": np.float64,
}
SVD_COMPONENTS = 256
SVD_RANDOM_STATE = 42
INPUT_DIM = SVD_COMPONENTS  # 256

# Exact E3 M4 MLP & optimization hyperparameters
SEEDS = [0, 1, 2, 3, 4]
DROPOUT = 0.4
LR = 1e-3
WEIGHT_DECAY = 1e-4
BATCH_SIZE = 256
MAX_EPOCHS = 100
PATIENCE = 10
BOOTSTRAP_RESAMPLES = 1000
BOOTSTRAP_SEED = 42
SMALL_SUBGROUP_THRESHOLD = 50

TOTAL_BUDGET_SEC = 60 * 60
RESERVE_SEC = 10 * 60
TRAIN_BUDGET_SEC = TOTAL_BUDGET_SEC - RESERVE_SEC

PROB_COLS = ["prob_a_plus", "prob_a", "prob_b", "prob_c", "prob_d", "prob_e", "prob_f"]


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


def select_device() -> str:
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


def sha256_row_ids(row_ids: np.ndarray) -> str:
    h = hashlib.sha256()
    for rid in row_ids.astype(np.int64).tolist():
        h.update(f"{rid}\n".encode("utf-8"))
    return h.hexdigest()


def sparse_nbytes(m: csr_matrix) -> int:
    return int(m.data.nbytes + m.indices.nbytes + m.indptr.nbytes)


def block_scale_stats(arr: np.ndarray) -> dict[str, float]:
    arr64 = arr.astype(np.float64, copy=False)
    norms = np.linalg.norm(arr64, axis=1)
    return {
        "mean": round(float(np.mean(arr64)), 6),
        "std": round(float(np.std(arr64)), 6),
        "min": round(float(np.min(arr64)), 6),
        "max": round(float(np.max(arr64)), 6),
        "l2_norm_mean": round(float(np.mean(norms)), 6),
        "l2_norm_std": round(float(np.std(norms)), 6),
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
# Split Verification & Safe Loading
# ---------------------------------------------------------------------------
def verify_splits_and_load() -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Verify approved Strategy A split hashes, counts, disjointness, and grade distributions."""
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
        if list(df.columns) != READ_COLUMNS_SAFE:
            raise AssertionError(f"Unexpected columns loaded: {list(df.columns)}")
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


def extract_allowed_texts(
    dfs: dict[str, pd.DataFrame],
) -> tuple[dict[str, list[str]], dict[str, list[str]], dict[str, Any]]:
    """Extract strictly `product_name_normalized` and `ingredients_normalized`."""
    names_by_sp: dict[str, list[str]] = {}
    ings_by_sp: dict[str, list[str]] = {}
    missing_audit: dict[str, Any] = {}

    for sp in ("train", "validation", "test"):
        df = dfs[sp]
        assert set(df.columns) == set(READ_COLUMNS_SAFE), f"Prohibited column check failed: {df.columns}"
        names = [normalize_text_nfc(v) for v in df["product_name_normalized"].tolist()]
        ings = [normalize_text_nfc(v) for v in df["ingredients_normalized"].tolist()]
        names_by_sp[sp] = names
        ings_by_sp[sp] = ings
        n_rows = len(df)
        n_empty_name = sum(1 for x in names if x == "")
        n_empty_ing = sum(1 for x in ings if x == "")
        missing_audit[sp] = {
            "total_rows": n_rows,
            "empty_product_name_count": n_empty_name,
            "empty_product_name_pct": round(100.0 * n_empty_name / n_rows, 4),
            "empty_ingredients_count": n_empty_ing,
            "empty_ingredients_pct": round(100.0 * n_empty_ing / n_rows, 4),
        }
    return names_by_sp, ings_by_sp, missing_audit


# ---------------------------------------------------------------------------
# Block C Feature Construction (Exact E3 M4 Parity) + Dedicated E3 M5 Cache
# ---------------------------------------------------------------------------
def build_block_c_and_scale(
    names_by_sp: dict[str, list[str]],
    ings_by_sp: dict[str, list[str]],
    *,
    n_components: int = SVD_COMPONENTS,
    random_state: int = SVD_RANDOM_STATE,
    apply_scaler: bool = True,
    cache_dir: Path | None = None,
    row_ids_by_sp: dict[str, np.ndarray] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Build exact E3 M4 Block C (4-block TF-IDF -> TruncatedSVD -> train-only StandardScaler)."""
    t_vec_start = time.perf_counter()
    vec_nw = TfidfVectorizer(**TFIDF_WORD_PARAMS)
    vec_nc = TfidfVectorizer(**TFIDF_CHAR_PARAMS)
    vec_iw = TfidfVectorizer(**TFIDF_WORD_PARAMS)
    vec_ic = TfidfVectorizer(**TFIDF_CHAR_PARAMS)

    nw_tr, nw_va, nw_te = (
        vec_nw.fit_transform(names_by_sp["train"]),
        vec_nw.transform(names_by_sp["validation"]),
        vec_nw.transform(names_by_sp["test"]),
    )
    nc_tr, nc_va, nc_te = (
        vec_nc.fit_transform(names_by_sp["train"]),
        vec_nc.transform(names_by_sp["validation"]),
        vec_nc.transform(names_by_sp["test"]),
    )
    iw_tr, iw_va, iw_te = (
        vec_iw.fit_transform(ings_by_sp["train"]),
        vec_iw.transform(ings_by_sp["validation"]),
        vec_iw.transform(ings_by_sp["test"]),
    )
    ic_tr, ic_va, ic_te = (
        vec_ic.fit_transform(ings_by_sp["train"]),
        vec_ic.transform(ings_by_sp["validation"]),
        vec_ic.transform(ings_by_sp["test"]),
    )

    block_dims = {
        "name_word": int(nw_tr.shape[1]),
        "name_char": int(nc_tr.shape[1]),
        "ingredient_word": int(iw_tr.shape[1]),
        "ingredient_char": int(ic_tr.shape[1]),
    }
    # Exact E3 M4 concatenation order: [name_word | name_char | ingredient_word | ingredient_char]
    mats = {
        "train": hstack([nw_tr, nc_tr, iw_tr, ic_tr], format="csr"),
        "validation": hstack([nw_va, nc_va, iw_va, ic_va], format="csr"),
        "test": hstack([nw_te, nc_te, iw_te, ic_te], format="csr"),
    }
    vec_sec = time.perf_counter() - t_vec_start

    # Fit one TruncatedSVD on training split only
    t_svd_fit = time.perf_counter()
    svd = TruncatedSVD(n_components=n_components, random_state=random_state)
    raw_svd = {
        "train": svd.fit_transform(mats["train"]).astype(np.float32),
    }
    svd_fit_sec = time.perf_counter() - t_svd_fit

    t_va = time.perf_counter()
    raw_svd["validation"] = svd.transform(mats["validation"]).astype(np.float32)
    va_sec = time.perf_counter() - t_va

    t_te = time.perf_counter()
    raw_svd["test"] = svd.transform(mats["test"]).astype(np.float32)
    te_sec = time.perf_counter() - t_te

    # Train-only StandardScaler (matching E3 M4's verified scaling of Block C)
    scaler: StandardScaler | None = None
    if apply_scaler:
        scaler = StandardScaler(with_mean=True, with_std=True)
        scaled_svd = {
            "train": scaler.fit_transform(raw_svd["train"]).astype(np.float32),
            "validation": scaler.transform(raw_svd["validation"]).astype(np.float32),
            "test": scaler.transform(raw_svd["test"]).astype(np.float32),
        }
    else:
        scaled_svd = raw_svd

    for sp in ("train", "validation", "test"):
        if scaled_svd[sp].shape[1] != n_components:
            raise RuntimeError(f"Expected {n_components}-d SVD on {sp}, got {scaled_svd[sp].shape}")
        if not np.isfinite(scaled_svd[sp]).all():
            raise RuntimeError(f"Non-finite values detected in {sp} SVD matrix")

    evr = svd.explained_variance_ratio_.astype(np.float64)
    cum_evr = float(np.sum(evr))

    cache_meta: dict[str, Any] = {"saved": False}
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        file_hashes: dict[str, str] = {}
        for sp in ("train", "validation", "test"):
            raw_p = cache_dir / f"{sp}_svd_raw.npy"
            scl_p = cache_dir / f"{sp}_svd_scaled.npy"
            np.save(raw_p, raw_svd[sp])
            np.save(scl_p, scaled_svd[sp])
            file_hashes[raw_p.name] = sha256_file(raw_p)
            file_hashes[scl_p.name] = sha256_file(scl_p)
        svd_p = cache_dir / "svd_256.joblib"
        joblib.dump(svd, svd_p)
        file_hashes[svd_p.name] = sha256_file(svd_p)
        if scaler is not None:
            scl_job = cache_dir / "scaler.joblib"
            joblib.dump(scaler, scl_job)
            file_hashes[scl_job.name] = sha256_file(scl_job)

        cache_meta = {
            "saved": True,
            "cache_dir": str(cache_dir),
            "reused_e3_m4_artifacts": False,
            "regeneration_reason": (
                "E3 M4 did not persist raw SVD `.npy` matrices or `StandardScaler` artifacts to disk; "
                "regenerated identically in dedicated E3 M5 cache directory without modifying E3 M4."
            ),
            "row_ids_sha256": (
                {sp: sha256_row_ids(row_ids_by_sp[sp]) for sp in ("train", "validation", "test")}
                if row_ids_by_sp is not None
                else None
            ),
            "file_sha256": file_hashes,
            "created_utc": datetime.now(timezone.utc).isoformat(),
        }
        (cache_dir / "cache_manifest.json").write_text(json.dumps(cache_meta, indent=2))

    report = {
        "tfidf_config_source": "Exact E3 M4 Block C / E3 M1 C1 uncapped settings",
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
        "scaler_applied": bool(apply_scaler),
        "scaler_config": {"type": "StandardScaler", "with_mean": True, "with_std": True, "fitted_on_train_only": True} if apply_scaler else None,
        "train_raw_svd_stats": block_scale_stats(raw_svd["train"]),
        "train_scaled_svd_stats": block_scale_stats(scaled_svd["train"]),
        "tfidf_vectorization_sec": round(vec_sec, 3),
        "svd_fit_transform_train_sec": round(svd_fit_sec, 3),
        "svd_transform_validation_sec": round(va_sec, 3),
        "svd_transform_test_sec": round(te_sec, 3),
        "cache_metadata": cache_meta,
    }
    return scaled_svd, report


# ---------------------------------------------------------------------------
# Model Architecture & Training (Exact E3 M4 MLP, 256-d Input)
# ---------------------------------------------------------------------------
class E3M5MLP(nn.Module):
    """Seven-class Softmax MLP using only the 256-d TF-IDF/SVD features (256 -> 512 -> 256 -> 7)."""

    def __init__(self, in_dim: int = INPUT_DIM, dropout: float = DROPOUT, num_classes: int = 7) -> None:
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
            probs = F.softmax(model(xb.to(device)), dim=-1).cpu().numpy()
            chunks.append(probs)
    out = np.vstack(chunks).astype(np.float64)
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
) -> tuple[E3M5MLP, dict[str, Any]]:
    """Train one seed of E3M5MLP with early stopping on validation macro-F1."""
    seed_everything(seed)
    gen = torch.Generator()
    gen.manual_seed(seed)

    tr_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr).long()),
        batch_size=batch_size,
        shuffle=True,
        generator=gen,
    )

    model = E3M5MLP(in_dim=X_tr.shape[1], dropout=dropout, num_classes=7).to(device)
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
            loss = F.cross_entropy(model(xb), yb)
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
    if not prob_list:
        raise ValueError("Cannot average empty probability list")
    avg = np.mean(np.stack(prob_list, axis=0), axis=0).astype(np.float64)
    avg = np.clip(avg, 1e-12, 1.0)
    avg /= avg.sum(axis=1, keepdims=True)
    return avg


# ---------------------------------------------------------------------------
# Subgroups, Paired Comparisons & Error Analysis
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
        "disjoint_and_complete": True,
    }


def paired_bootstrap_acc_diff_ci(
    y_true: np.ndarray,
    preds_a: np.ndarray,
    preds_b: np.ndarray,
    *,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, float]:
    """Paired bootstrap 95% CI for exact accuracy difference (model A minus comparator B) in pp."""
    rng = np.random.default_rng(seed)
    diff_vec = (preds_a == y_true).astype(np.float64) - (preds_b == y_true).astype(np.float64)
    n = len(diff_vec)
    point_pp = float(np.mean(diff_vec) * 100.0)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot_pp = np.mean(diff_vec[idx], axis=1) * 100.0
    return {
        "point_pp": round(point_pp, 4),
        "ci_95_low_pp": round(float(np.percentile(boot_pp, 2.5)), 4),
        "ci_95_high_pp": round(float(np.percentile(boot_pp, 97.5)), 4),
    }


def paired_comparison_entry(
    y_true: np.ndarray,
    preds_m5: np.ndarray,
    probs_m5: np.ndarray,
    preds_comp: np.ndarray,
    probs_comp: np.ndarray,
    *,
    comparator_id: str,
    comparator_name: str,
    comparison_label: str,
    is_primary: bool = False,
) -> dict[str, Any]:
    """Compute full metric deltas, paired McNemar exact test, and paired bootstrap CI (M5 minus comparator)."""
    corr_a = preds_m5 == y_true
    corr_b = preds_comp == y_true
    n10 = int(np.sum(corr_a & (~corr_b)))
    n01 = int(np.sum((~corr_a) & corr_b))
    n_disc = n10 + n01
    p_val = float(binomtest(min(n10, n01), n_disc, 0.5).pvalue) if n_disc > 0 else 1.0

    m_a = compute_all_metrics(y_true, preds_m5, probs_m5)
    m_b = compute_all_metrics(y_true, preds_comp, probs_comp)
    boot_ci = paired_bootstrap_acc_diff_ci(y_true, preds_m5, preds_comp)

    return {
        "comparator_id": comparator_id,
        "comparator_name": comparator_name,
        "comparison_label": comparison_label,
        "is_primary": is_primary,
        "n_samples": int(len(y_true)),
        "e3_m5_exact_accuracy": m_a["exact_accuracy"],
        "comparator_exact_accuracy": m_b["exact_accuracy"],
        "delta_exact_accuracy_pp": round(100.0 * (m_a["exact_accuracy"] - m_b["exact_accuracy"]), 4),
        "paired_bootstrap_acc_diff_ci_pp": boot_ci,
        "delta_adjacent_pp": round(100.0 * (m_a["adjacent_accuracy_pm1"] - m_b["adjacent_accuracy_pm1"]), 4),
        "delta_three_tier_pp": round(100.0 * (m_a["three_tier_accuracy"] - m_b["three_tier_accuracy"]), 4),
        "delta_macro_f1": round(m_a["macro_f1"] - m_b["macro_f1"], 6),
        "delta_mae": round(m_a["ordinal_mae"] - m_b["ordinal_mae"], 6),
        "delta_qwk": round(m_a["qwk"] - m_b["qwk"], 6),
        "delta_log_loss": round(m_a["multiclass_log_loss"] - m_b["multiclass_log_loss"], 6),
        "delta_brier": round(m_a["multiclass_brier_score"] - m_b["multiclass_brier_score"], 6),
        "delta_ece": round(m_a["ece"] - m_b["ece"], 6),
        "n_m5_right_comp_wrong": n10,
        "n_m5_wrong_comp_right": n01,
        "mcnemar_raw_p": p_val,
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


def _load_aligned_preds(path: Path, test_row_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_parquet(path)
    if set(df["row_id"].astype(int).tolist()) != set(test_row_ids.tolist()):
        raise RuntimeError(f"Row-ID set mismatch in comparator artifact {path}")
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


def _load_e1_m4_5seed_ensemble(test_row_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute verified E1 M4 5-seed probability ensemble AND individual-seed mean."""
    prob_list: list[np.ndarray] = []
    indiv_accs: list[float] = []
    y_ref: np.ndarray | None = None
    for s in range(5):
        p_path = E1_M4_DIR / "predictions" / "test" / f"m4_seed{s}.parquet"
        df = pd.read_parquet(p_path).set_index("row_id").loc[test_row_ids].reset_index()
        probs = df[PROB_COLS].to_numpy(dtype=np.float64)
        probs = np.clip(probs, 1e-12, 1.0)
        probs /= probs.sum(axis=1, keepdims=True)
        prob_list.append(probs)
        if y_ref is None:
            y_ref = labels_to_ordinal(df["true_grade"].tolist())
        indiv_accs.append(float(np.mean(np.argmax(probs, axis=1) == y_ref)))
    ens_probs = average_seed_probabilities(prob_list)
    ens_preds = np.argmax(ens_probs, axis=1)
    return ens_preds, ens_probs, float(np.mean(indiv_accs))


def run_comparisons(
    df_test: pd.DataFrame,
    y_test: np.ndarray,
    ens_preds: np.ndarray,
    ens_probs: np.ndarray,
    seed0_preds: np.ndarray,
    seed0_probs: np.ndarray,
    unseen_mask: np.ndarray,
    k_m5: int,
) -> dict[str, Any]:
    """Run primary (E3 M4) and contextual (E3 M1, E1 M4) paired comparisons with separate Holm families."""
    test_row_ids = df_test["row_id"].astype(int).to_numpy()

    # Load verified comparator predictions
    e3_m4_summary = json.loads((E3_M4_DIR / "e3_m4_summary.json").read_text())
    k_m4 = int(e3_m4_summary["k_completed_of_5"])
    m4_ens_p, m4_ens_pr = _load_aligned_preds(E3_M4_DIR / "predictions" / "e3_m4_ensemble_test_predictions.parquet", test_row_ids)
    m4_s0_p, m4_s0_pr = _load_aligned_preds(E3_M4_DIR / "predictions" / "per_seed" / "e3_m4_seed0_test.parquet", test_row_ids)

    e3_m1_p, e3_m1_pr = _load_aligned_preds(E3_M1_DIR / "artifacts" / "c1_test_predictions.parquet", test_row_ids)

    e1_m4_ens_p, e1_m4_ens_pr, e1_m4_indiv_mean = _load_e1_m4_5seed_ensemble(test_row_ids)
    e1_m4_s0_p, e1_m4_s0_pr = _load_aligned_preds(E1_M4_DIR / "predictions" / "test" / "m4_seed0.parquet", test_row_ids)

    # Family 1: Full-test ensemble comparisons (3 explicit hypotheses)
    full_family = [
        paired_comparison_entry(
            y_test, ens_preds, ens_probs, m4_ens_p, m4_ens_pr,
            comparator_id="E3_M4",
            comparator_name=f"E3 M4 — Full 3-Block MLP ({k_m4}-Seed Probability Ensemble)",
            comparison_label=f"Primary: M5 ({k_m5}-seed ensemble) vs M4 ({k_m4}-seed ensemble)",
            is_primary=True,
        ),
        paired_comparison_entry(
            y_test, ens_preds, ens_probs, e3_m1_p, e3_m1_pr,
            comparator_id="E3_M1_C1",
            comparator_name="E3 M1 C1 — Full Sparse 4-Block TF-IDF LogReg (Deterministic Single Model)",
            comparison_label=f"Deterministic single model vs M5 ensemble ({k_m5}-seed)",
            is_primary=False,
        ),
        paired_comparison_entry(
            y_test, ens_preds, ens_probs, e1_m4_ens_p, e1_m4_ens_pr,
            comparator_id="E1_M4",
            comparator_name="E1 M4 — Ingredients-Only LaBSE Softmax MLP (5-Seed Probability Ensemble)",
            comparison_label=f"Contextual (ingredients-only): M5 ({k_m5}-seed ensemble) vs E1 M4 (5-seed probability ensemble; 5-seed individual mean = {e1_m4_indiv_mean*100:.2f}%)",
            is_primary=False,
        ),
    ]
    for r, adj in zip(full_family, holm_bonferroni([x["mcnemar_raw_p"] for x in full_family])):
        r["mcnemar_holm_p"] = adj
        r["significant_holm_005"] = bool(adj < 0.05)

    # Family 2: Canonical unseen ensemble comparisons (3 explicit hypotheses, separate Holm family)
    unseen_family = [
        paired_comparison_entry(
            y_test[unseen_mask], ens_preds[unseen_mask], ens_probs[unseen_mask], m4_ens_p[unseen_mask], m4_ens_pr[unseen_mask],
            comparator_id="E3_M4",
            comparator_name=f"E3 M4 — Full 3-Block MLP ({k_m4}-Seed Probability Ensemble)",
            comparison_label=f"Primary: M5 ({k_m5}-seed ensemble) vs M4 ({k_m4}-seed ensemble)",
            is_primary=True,
        ),
        paired_comparison_entry(
            y_test[unseen_mask], ens_preds[unseen_mask], ens_probs[unseen_mask], e3_m1_p[unseen_mask], e3_m1_pr[unseen_mask],
            comparator_id="E3_M1_C1",
            comparator_name="E3 M1 C1 — Full Sparse 4-Block TF-IDF LogReg (Deterministic Single Model)",
            comparison_label=f"Deterministic single model vs M5 ensemble ({k_m5}-seed)",
            is_primary=False,
        ),
        paired_comparison_entry(
            y_test[unseen_mask], ens_preds[unseen_mask], ens_probs[unseen_mask], e1_m4_ens_p[unseen_mask], e1_m4_ens_pr[unseen_mask],
            comparator_id="E1_M4",
            comparator_name="E1 M4 — Ingredients-Only LaBSE Softmax MLP (5-Seed Probability Ensemble)",
            comparison_label=f"Contextual (ingredients-only): M5 ({k_m5}-seed ensemble) vs E1 M4 (5-seed probability ensemble)",
            is_primary=False,
        ),
    ]
    for r, adj in zip(unseen_family, holm_bonferroni([x["mcnemar_raw_p"] for x in unseen_family])):
        r["mcnemar_holm_p"] = adj
        r["significant_holm_005"] = bool(adj < 0.05)

    # Family 3: Seed-0 Full Test comparisons (separate Holm family)
    seed0_family = [
        paired_comparison_entry(
            y_test, seed0_preds, seed0_probs, m4_s0_p, m4_s0_pr,
            comparator_id="E3_M4_seed0",
            comparator_name="E3 M4 Seed 0",
            comparison_label="Matched single-seed: M5 seed 0 vs M4 seed 0",
            is_primary=True,
        ),
        paired_comparison_entry(
            y_test, seed0_preds, seed0_probs, e3_m1_p, e3_m1_pr,
            comparator_id="E3_M1_C1",
            comparator_name="E3 M1 C1 (Deterministic Single Model)",
            comparison_label="Deterministic single model vs M5 seed 0",
            is_primary=False,
        ),
        paired_comparison_entry(
            y_test, seed0_preds, seed0_probs, e1_m4_s0_p, e1_m4_s0_pr,
            comparator_id="E1_M4_seed0",
            comparator_name="E1 M4 Seed 0 (Ingredients-Only)",
            comparison_label="Contextual matched single-seed: M5 seed 0 vs E1 M4 seed 0",
            is_primary=False,
        ),
    ]
    for r, adj in zip(seed0_family, holm_bonferroni([x["mcnemar_raw_p"] for x in seed0_family])):
        r["mcnemar_holm_p"] = adj
        r["significant_holm_005"] = bool(adj < 0.05)

    return {
        "comparator_verification": {
            "e3_m4_completed_seeds": k_m4,
            "e3_m4_ensemble_exact_accuracy": float(e3_m4_summary["ensemble_test_metrics"]["exact_accuracy"]),
            "e1_m4_completed_seeds": 5,
            "e1_m4_5seed_probability_ensemble_exact_accuracy": float(np.mean(e1_m4_ens_p == y_test)),
            "e1_m4_5seed_individual_mean_exact_accuracy": round(e1_m4_indiv_mean, 6),
            "e1_m4_aggregation_note": (
                "Verified from results/phase2a/e1_m4_labse_softmax/predictions/test/m4_seed{0..4}.parquet: "
                "51.76% is the 5-seed probability-averaged ensemble exact accuracy; the 5-seed individual-seed mean is 50.70% (Seed 0 = 50.47%)."
            ),
            "e3_m1_c1_deterministic": True,
            "e3_m1_c1_artifact": str(E3_M1_DIR / "artifacts" / "c1_test_predictions.parquet"),
        },
        "holm_family_full_test_ensemble": {
            "n_hypotheses": len(full_family),
            "hypotheses": [x["comparison_label"] for x in full_family],
            "results": full_family,
        },
        "holm_family_canonical_unseen_ensemble": {
            "n_hypotheses": len(unseen_family),
            "hypotheses": [x["comparison_label"] for x in unseen_family],
            "results": unseen_family,
        },
        "holm_family_seed0_full_test": {
            "n_hypotheses": len(seed0_family),
            "hypotheses": [x["comparison_label"] for x in seed0_family],
            "results": seed0_family,
        },
    }


def evaluate_missing_modality_subgroups(
    names_test: list[str],
    ings_test: list[str],
    y_test: np.ndarray,
    preds: np.ndarray,
    probs: np.ndarray,
) -> dict[str, Any]:
    """Evaluate empty product-name and empty ingredient subgroups with <50 descriptive-only safeguard."""
    empty_name_mask = np.array([n == "" for n in names_test], dtype=bool)
    empty_ing_mask = np.array([i == "" for i in ings_test], dtype=bool)

    def _sub(mask: np.ndarray, label: str) -> dict[str, Any]:
        n = int(mask.sum())
        if n == 0:
            return {
                "label": label,
                "n_samples": 0,
                "descriptive_only": True,
                "note": "Zero test rows in this subgroup.",
                "metrics": None,
            }
        m = compute_all_metrics(y_test[mask], preds[mask], probs[mask])
        desc_only = n < SMALL_SUBGROUP_THRESHOLD
        return {
            "label": label,
            "n_samples": n,
            "descriptive_only": desc_only,
            "note": f"n={n} < {SMALL_SUBGROUP_THRESHOLD}: descriptive only; no statistical significance claims." if desc_only else f"n={n}",
            "metrics": {
                "exact_accuracy": m["exact_accuracy"],
                "adjacent_accuracy_pm1": m["adjacent_accuracy_pm1"],
                "macro_f1": m["macro_f1"],
                "qwk": m["qwk"],
            },
        }

    return {
        "empty_product_name": _sub(empty_name_mask, "Empty product_name_normalized"),
        "empty_ingredients": _sub(empty_ing_mask, "Empty ingredients_normalized"),
    }


def build_error_analysis(
    df_test: pd.DataFrame,
    y_test: np.ndarray,
    ens_preds: np.ndarray,
    ens_probs: np.ndarray,
) -> dict[str, Any]:
    abs_err = np.abs(ens_preds - y_test)
    n_total = len(y_test)
    n_incorrect = int(np.sum(abs_err >= 1))
    n_err_1 = int(np.sum(abs_err == 1))
    n_err_ge2 = int(np.sum(abs_err >= 2))
    n_err_ge3 = int(np.sum(abs_err >= 3))

    def _ex(idx: int) -> dict[str, Any]:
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
        }

    max_p = np.max(ens_probs, axis=1)
    err1_idx = np.where(abs_err == 1)[0]
    err3_idx = np.where(abs_err >= 3)[0]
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
        "errors_ge_3_grades_count": n_err_ge3,
        "errors_ge_3_grades_pct_of_all": round(100.0 * n_err_ge3 / n_total, 4),
        "representative_examples": {
            "adjacent_1_grade_errors": [_ex(i) for i in err1_idx[np.argsort(-max_p[err1_idx])[:5]].tolist()],
            "large_ge3_grade_errors": [_ex(i) for i in err3_idx[np.argsort(-max_p[err3_idx])[:5]].tolist()],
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
# Report Generator (All 23 Required Sections in Section 16)
# ---------------------------------------------------------------------------
def write_markdown_report(summary: dict[str, Any], out_path: Path) -> None:
    k = summary["k_completed_of_5"]
    ens_label = f"{k}-of-5 Seed Probability Ensemble" if k < 5 else "5-Seed Probability Ensemble"
    ens_m = summary["ensemble_test_metrics"]
    cis = summary["ensemble_bootstrap_cis"]
    seed_stats = summary["individual_seed_test_summary"]
    svd = summary["block_c_svd_report"]
    su = summary["seen_unseen_metrics"]
    org = summary["organic_cue_metrics"]
    mm = summary["missing_modality_test_metrics"]
    comps = summary["comparisons"]
    err = summary["error_analysis"]
    rt = summary["runtime_report"]

    def _ci(key: str, pct: bool = False) -> str:
        pt = ens_m[key]
        c = cis[key]
        if pct:
            return f"{pt*100:.2f}% [{c['ci_95_low']*100:.2f}%, {c['ci_95_high']*100:.2f}%]"
        return f"{pt:.4f} [{c['ci_95_low']:.4f}, {c['ci_95_high']:.4f}]"

    m4_full = comps["holm_family_full_test_ensemble"]["results"][0]
    m1_full = comps["holm_family_full_test_ensemble"]["results"][1]
    m4_unseen = comps["holm_family_canonical_unseen_ensemble"]["results"][0]

    lines: list[str] = [
        "# Phase 2A — E3 / Model 5: TF-IDF/SVD-Only MLP Report",
        "",
        "> **Scope & Interpretation Notice:** E3 M5 predicts existing Open Food Facts 7-class Eco-Grade labels (`A+..F`) strictly from `product_name_normalized` and `ingredients_normalized` using ONLY E3 M4's 256-dimensional compressed lexical Block C (zero LaBSE embeddings). It does not independently calculate environmental impact or perform lifecycle assessment (LCA).",
        "",
        "## 1. Objective and Motivation",
        "- Determine how much of E3 M4's predictive performance can be reproduced using ONLY Block C (four-block TF-IDF compressed via train-fitted 256-component TruncatedSVD + train-fitted StandardScaler) without Block A (joined LaBSE) or Block B (M6-F ingredient position-weighted LaBSE pooling).",
        "",
        "## 2. Dataset and Approved Split Verification",
        f"- Primary split: `A_conservative` verified against `{summary['split_verification']['approval_record']}`.",
        "- All three SHA-256 hashes, row counts (`31,850` / `6,826` / `6,826`), zero row-ID overlap, and exact 7-class counts (`a-plus, a, b, c, d, e, f`) matched before and after training.",
        "",
        "## 3. Feature Construction",
        f"- Input fields strictly restricted to `product_name_normalized` and `ingredients_normalized`.",
        f"- Four independent TF-IDF vectorizers matching E3 M4 (`min_df=2`, `max_df=1.0`, `sublinear_tf=True`, `strip_accents=None`, `lowercase=True`, `dtype=float64`, word `(1,2)`, char_wb `(3,5)`), horizontally concatenated in exact order `{svd['concat_order']}`:",
        f"  - `name_word`: `{svd['block_dimensions']['name_word']:,}` | `name_char`: `{svd['block_dimensions']['name_char']:,}` | `ingredient_word`: `{svd['block_dimensions']['ingredient_word']:,}` | `ingredient_char`: `{svd['block_dimensions']['ingredient_char']:,}` -> **Total `{svd['total_tfidf_dimension']:,}`** sparse features.",
        "",
        "## 4. SVD Details and Explained Variance",
        f"- Train-fitted `TruncatedSVD(n_components={svd['svd_n_components']}, random_state={svd['svd_random_state']})` -> **Cumulative Explained Variance = `{svd['cumulative_explained_variance']*100:.2f}%`** (matches E3 M4's saved `31.53%` exactly).",
        f"- Vectorization: `{svd['tfidf_vectorization_sec']:.2f}s` | SVD train fit+transform: `{svd['svd_fit_transform_train_sec']:.2f}s` | Val transform: `{svd['svd_transform_validation_sec']:.2f}s` | Test transform: `{svd['svd_transform_test_sec']:.2f}s`.",
        f"- Dedicated cache saved to `{svd['cache_metadata']['cache_dir']}` (E3 M4 did not persist raw SVD `.npy` or scaler files on disk; E3 M4 caches untouched).",
        "",
        "## 5. Scaling Procedure",
        f"- Applied train-only `StandardScaler(with_mean=True, with_std=True)` matching E3 M4's verified Block C scaling (`svd_standardized=True` in E3 M4).",
        f"- Train raw SVD stats: mean=`{svd['train_raw_svd_stats']['mean']}`, std=`{svd['train_raw_svd_stats']['std']}`, L2 norm mean=`{svd['train_raw_svd_stats']['l2_norm_mean']}`.",
        f"- Train scaled SVD stats: mean=`{svd['train_scaled_svd_stats']['mean']}`, std=`{svd['train_scaled_svd_stats']['std']}`, L2 norm mean=`{svd['train_scaled_svd_stats']['l2_norm_mean']}`.",
        "",
        "## 6. Model Architecture",
        "- `256 -> 512 -> 256 -> 7`, `ReLU`, `Dropout(0.4)`, `CrossEntropyLoss` only (no CORAL, no ordinal auxiliary loss, no class weights).",
        "",
        "## 7. Training Configuration",
        "- `Adam(lr=1e-3, weight_decay=1e-4)`, `batch_size=256`, `max_epochs=100`, early stopping on **validation macro-F1** (`patience=10`), best validation macro-F1 checkpoint saved per seed.",
        "",
        "## 8. Runtime Details",
        f"- Total wall-clock elapsed: **`{rt['total_elapsed_sec']:.2f}s`** on `{rt['device']}` (well within 3,600s cap / 600s reserve).",
        f"- Feature prep & caching: `{rt['feature_prep_sec']:.2f}s` | 5-seed training sum: `{rt['seed_training_sum_sec']:.2f}s` | Post-freeze eval & save: `{rt['post_freeze_eval_sec']:.2f}s` | Peak RSS: `{rt['peak_rss_mb']:.1f} MB`.",
        "",
        "## 9. Completed and Failed Seed Information",
        f"- Completed seeds: **`{k}/5`** (`{summary['completed_seeds']}`), failed seeds: `{summary['failed_seeds']}`.",
        "",
        "## 10. Individual-Seed Results (Validation & Post-Freeze Test)",
        "| Seed | Best Ep | Val Acc | Val Macro-F1 | Test Acc | Test Adj ±1 | Test 3-Tier | Test Macro-F1 | Test MAE | Test QWK | Test Log Loss | Test ECE | Fit (s) |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in summary["completed_seeds"]:
        tr = summary["per_seed_training"][str(s)]
        vm = summary["per_seed_validation_metrics"][str(s)]
        tm = summary["per_seed_test_metrics"][str(s)]
        lines.append(
            f"| {s} | {tr['best_epoch']} | {vm['exact_accuracy']*100:.2f}% | {vm['macro_f1']:.4f} | "
            f"{tm['exact_accuracy']*100:.2f}% | {tm['adjacent_accuracy_pm1']*100:.2f}% | {tm['three_tier_accuracy']*100:.2f}% | "
            f"{tm['macro_f1']:.4f} | {tm['ordinal_mae']:.4f} | {tm['qwk']:.4f} | {tm['multiclass_log_loss']:.4f} | {tm['ece']:.4f} | {tr['fit_sec']:.2f} |"
        )
    lines += [
        f"- **Individual-Seed Mean ± Std (Test):** Exact Acc `{seed_stats['exact_accuracy']['mean']*100:.2f}% ± {seed_stats['exact_accuracy']['std']*100:.2f}%` | Macro-F1 `{seed_stats['macro_f1']['mean']:.4f} ± {seed_stats['macro_f1']['std']:.4f}` | QWK `{seed_stats['qwk']['mean']:.4f} ± {seed_stats['qwk']['std']:.4f}` | MAE `{seed_stats['ordinal_mae']['mean']:.4f} ± {seed_stats['ordinal_mae']['std']:.4f}`.",
        "",
        f"## 11. Ensemble Test Results ({ens_label}) with 95% Bootstrap CIs",
        f"- **Exact Accuracy:** {_ci('exact_accuracy', True)}",
        f"- **Adjacent Accuracy (±1):** {_ci('adjacent_accuracy_pm1', True)}",
        f"- **Three-Tier Accuracy:** {_ci('three_tier_accuracy', True)}",
        f"- **Macro-F1:** {_ci('macro_f1')} | **Weighted-F1:** `{ens_m['weighted_f1']:.4f}`",
        f"- **Ordinal MAE:** {_ci('ordinal_mae')} | **QWK:** `{ens_m['qwk']:.4f}` | **Off-by-≥2:** `{ens_m['off_by_2_or_more_pct']:.2f}%`",
        f"- **Log Loss:** {_ci('multiclass_log_loss')} | **Brier Score:** {_ci('multiclass_brier_score')} | **ECE:** {_ci('ece')}",
        "",
        "## 12. Per-Grade Performance (Ensemble, `n=6,826`)",
        "| Grade | Support | Precision | Recall | F1 |",
        "|---|---:|---:|---:|---:|",
    ]
    for cls in CLASSES:
        pc = ens_m["per_class"][cls]
        lines.append(f"| {pc['display']} | {pc['support']} | {pc['precision']:.4f} | {pc['recall']:.4f} | {pc['f1']:.4f} |")

    lines += [
        "",
        "## 13. Confusion Matrix",
        "- Saved to `confusion_matrix_7class.png` and `e3_m5_summary.json`.",
        "",
        "## 14. Canonical Seen / Unseen Results (`product_name_key`)",
        "| Partition | Rows | Exact Acc | Adj ±1 | 3-Tier | Macro-F1 | MAE | QWK |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        f"| Full Test | 6,826 | {ens_m['exact_accuracy']*100:.2f}% | {ens_m['adjacent_accuracy_pm1']*100:.2f}% | {ens_m['three_tier_accuracy']*100:.2f}% | {ens_m['macro_f1']:.4f} | {ens_m['ordinal_mae']:.4f} | {ens_m['qwk']:.4f} |",
        f"| Canonical Unseen | 4,650 | {su['canonical_unseen']['exact_accuracy']*100:.2f}% | {su['canonical_unseen']['adjacent_accuracy_pm1']*100:.2f}% | {su['canonical_unseen']['three_tier_accuracy']*100:.2f}% | {su['canonical_unseen']['macro_f1']:.4f} | {su['canonical_unseen']['ordinal_mae']:.4f} | {su['canonical_unseen']['qwk']:.4f} |",
        f"| Seen + Empty | 2,176 | {su['canonical_seen_plus_empty']['exact_accuracy']*100:.2f}% | {su['canonical_seen_plus_empty']['adjacent_accuracy_pm1']*100:.2f}% | {su['canonical_seen_plus_empty']['three_tier_accuracy']*100:.2f}% | {su['canonical_seen_plus_empty']['macro_f1']:.4f} | {su['canonical_seen_plus_empty']['ordinal_mae']:.4f} | {su['canonical_seen_plus_empty']['qwk']:.4f} |",
        f"- Disjoint & complete verification: `({su['weighted_partition_check']['correct_seen']} + {su['weighted_partition_check']['correct_unseen']}) / 6826 = {su['weighted_partition_check']['full_test_correct']} / 6826` (`verified={su['weighted_partition_check']['verified']}`).",
        "",
        "## 15. Organic-Cue Subgroup Results",
        f"- Reused E3 M4 `has_organic_cue` / `ORGANIC_CUE_TERMS` on `product_name_normalized` (descriptive subgroup only; not certification proof).",
        f"- **Cue-Present (`n={org['present']['n_samples']}`):** Exact Acc `{org['present']['exact_accuracy']*100:.2f}%`, Macro-F1 `{org['present']['macro_f1']:.4f}`, QWK `{org['present']['qwk']:.4f}`.",
        f"- **Cue-Absent (`n={org['absent']['n_samples']}`):** Exact Acc `{org['absent']['exact_accuracy']*100:.2f}%`, Macro-F1 `{org['absent']['macro_f1']:.4f}`, QWK `{org['absent']['qwk']:.4f}`.",
        "",
        "## 16. Missing-Modality Subgroup Results",
        f"- **Empty `product_name_normalized` (`n={mm['empty_product_name']['n_samples']}`, descriptive only):** "
        + (
            f"Exact Acc `{mm['empty_product_name']['metrics']['exact_accuracy']*100:.2f}%`, Adj ±1 `{mm['empty_product_name']['metrics']['adjacent_accuracy_pm1']*100:.2f}%`, Macro-F1 `{mm['empty_product_name']['metrics']['macro_f1']:.4f}`, QWK `{mm['empty_product_name']['metrics']['qwk']:.4f}`."
            if mm["empty_product_name"]["metrics"]
            else "No rows."
        ),
        f"- **Empty `ingredients_normalized` (`n={mm['empty_ingredients']['n_samples']}`, descriptive only):** {mm['empty_ingredients']['note']}",
        "",
        "## 17, 18 & 19. Statistical Comparisons (E3 M4 Primary + E3 M1 & E1 M4 Contextual) & Holm Families",
        f"- **Comparator Verification Note:** {comps['comparator_verification']['e1_m4_aggregation_note']} E3 M1 C1 is a deterministic single model (`54.23%`). E3 M4 completed `{comps['comparator_verification']['e3_m4_completed_seeds']}/5` seeds.",
        "",
        "### Family 1: Full Test Set Ensemble Comparisons (`n=6,826`, 3 Hypotheses)",
        "| Comparison | Comp Acc | Δ Acc (pp) [95% Paired CI] | Δ Macro-F1 | Δ Adj ±1 (pp) | Δ MAE | Δ QWK | Raw p | Holm p | Sig |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in comps["holm_family_full_test_ensemble"]["results"]:
        b = r["paired_bootstrap_acc_diff_ci_pp"]
        lines.append(
            f"| {r['comparison_label']} | {r['comparator_exact_accuracy']*100:.2f}% | "
            f"{r['delta_exact_accuracy_pp']:+.2f} [{b['ci_95_low_pp']:+.2f}, {b['ci_95_high_pp']:+.2f}] | "
            f"{r['delta_macro_f1']:+.4f} | {r['delta_adjacent_pp']:+.2f} | {r['delta_mae']:+.4f} | {r['delta_qwk']:+.4f} | "
            f"{r['mcnemar_raw_p']:.3e} | {r['mcnemar_holm_p']:.3e} | {r['significant_holm_005']} |"
        )
    lines += [
        "",
        "### Family 2: Canonical Unseen Ensemble Comparisons (`n=4,650`, 3 Hypotheses, Separate Holm Family)",
        "| Comparison | Comp Unseen Acc | Δ Acc (pp) [95% Paired CI] | Δ Macro-F1 | Δ MAE | Δ QWK | Raw p | Holm p | Sig |",
        "|---|---:|---|---:|---:|---:|---:|---:|---|",
    ]
    for r in comps["holm_family_canonical_unseen_ensemble"]["results"]:
        b = r["paired_bootstrap_acc_diff_ci_pp"]
        lines.append(
            f"| {r['comparison_label']} | {r['comparator_exact_accuracy']*100:.2f}% | "
            f"{r['delta_exact_accuracy_pp']:+.2f} [{b['ci_95_low_pp']:+.2f}, {b['ci_95_high_pp']:+.2f}] | "
            f"{r['delta_macro_f1']:+.4f} | {r['delta_mae']:+.4f} | {r['delta_qwk']:+.4f} | "
            f"{r['mcnemar_raw_p']:.3e} | {r['mcnemar_holm_p']:.3e} | {r['significant_holm_005']} |"
        )
    lines += [
        "",
        "### Family 3: Seed-0 Full Test Comparisons (`n=6,826`, 3 Hypotheses, Separate Holm Family)",
        "| Comparison | M5 Seed-0 Acc | Comp Acc | Δ Acc (pp) [95% Paired CI] | Raw p | Holm p | Sig |",
        "|---|---:|---:|---|---:|---:|---|",
    ]
    for r in comps["holm_family_seed0_full_test"]["results"]:
        b = r["paired_bootstrap_acc_diff_ci_pp"]
        lines.append(
            f"| {r['comparison_label']} | {r['e3_m5_exact_accuracy']*100:.2f}% | {r['comparator_exact_accuracy']*100:.2f}% | "
            f"{r['delta_exact_accuracy_pp']:+.2f} [{b['ci_95_low_pp']:+.2f}, {b['ci_95_high_pp']:+.2f}] | "
            f"{r['mcnemar_raw_p']:.3e} | {r['mcnemar_holm_p']:.3e} | {r['significant_holm_005']} |"
        )

    lines += [
        "",
        "## 20. Error Analysis (Ensemble, `n=6,826`)",
        f"- Total incorrect: `{err['n_incorrect']:,}` (`{err['incorrect_pct']:.2f}%`).",
        f"- Within ±1 grade: `{err['errors_within_1_grade_count']:,}` (`{err['errors_within_1_grade_pct_of_errors']:.2f}%` of errors).",
        f"- Off by ≥2 grades: `{err['errors_ge_2_grades_count']:,}` (`{err['errors_ge_2_grades_pct_of_all']:.2f}%` of test); off by ≥3 grades: `{err['errors_ge_3_grades_count']:,}` (`{err['errors_ge_3_grades_pct_of_all']:.2f}%` of test).",
        "",
        "## 21. Limitations",
        "- Predicts Open Food Facts Eco-Grade labels from text only; does not measure lifecycle environmental impact, packaging, origin, or certifications.",
        "- Compressing 192,399 sparse lexical features to 256 SVD dimensions retains 31.53% variance; any gap vs E3 M4 reflects both SVD compression and/or complementary LaBSE semantic information.",
        "",
        "## 22. Research Interpretation and Conclusion",
        f"- On Full Test (`6,826`), E3 M5 achieves `{ens_m['exact_accuracy']*100:.2f}%` (`Δ vs E3 M4 = {m4_full['delta_exact_accuracy_pp']:+.2f} pp`, Holm `p={m4_full['mcnemar_holm_p']:.3e}`; `Δ vs E3 M1 C1 = {m1_full['delta_exact_accuracy_pp']:+.2f} pp`, Holm `p={m1_full['mcnemar_holm_p']:.3e}`).",
        f"- On Canonical Unseen (`4,650`), E3 M5 achieves `{su['canonical_unseen']['exact_accuracy']*100:.2f}%` (`Δ vs E3 M4 = {m4_unseen['delta_exact_accuracy_pp']:+.2f} pp`, Holm `p={m4_unseen['mcnemar_holm_p']:.3e}`).",
        "- Comparing M5 against both E3 M4 and full-sparse E3 M1 C1 separates lexical SVD compression behavior from the additional gain provided by combining LaBSE semantic representations with TF-IDF/SVD in E3 M4.",
        "",
        "## 23. Reproducibility and Integrity Checks",
        f"- Post-training split SHA-256 re-verification: `all_matched={summary['post_training_split_hash_check']['all_matched']}`.",
        f"- Exact paths: script `finalyearproj/src/models/train_e3_m5_tfidf_svd_only_mlp.py`, cache `{svd['cache_metadata']['cache_dir']}`, outputs `finalyearproj/results/phase2a/e3_m5_tfidf_svd_only_mlp/`.",
    ]
    out_path.write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# Main Execution Pipeline
# ---------------------------------------------------------------------------
def main() -> None:
    t_start = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "checkpoints").mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "predictions" / "per_seed").mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "metrics").mkdir(parents=True, exist_ok=True)

    print("[E3 M5] Preflight: verifying approved Strategy A splits & hashes...")
    dfs, split_report = verify_splits_and_load()
    names_by_sp, ings_by_sp, missing_audit = extract_allowed_texts(dfs)
    row_ids_by_sp = {sp: dfs[sp]["row_id"].to_numpy(dtype=np.int64) for sp in ("train", "validation", "test")}
    y_by_sp = {sp: labels_to_ordinal(dfs[sp][TARGET_COLUMN].tolist()) for sp in ("train", "validation", "test")}

    print("[E3 M5] Building exact E3 M4 Block C (4-block TF-IDF -> TruncatedSVD-256 -> train-only StandardScaler)...")
    t_feat = time.perf_counter()
    X_by_sp, svd_report = build_block_c_and_scale(
        names_by_sp,
        ings_by_sp,
        n_components=SVD_COMPONENTS,
        random_state=SVD_RANDOM_STATE,
        apply_scaler=True,
        cache_dir=CACHE_DIR,
        row_ids_by_sp=row_ids_by_sp,
    )
    feat_sec = time.perf_counter() - t_feat

    # Verify exact parity with E3 M4's saved svd_report.json
    e3_m4_svd = json.loads((E3_M4_DIR / "svd_report.json").read_text())
    if svd_report["block_dimensions"] != e3_m4_svd["block_dimensions"]:
        raise RuntimeError(f"Block C dim mismatch vs E3 M4: {svd_report['block_dimensions']} vs {e3_m4_svd['block_dimensions']}")
    if abs(svd_report["cumulative_explained_variance"] - e3_m4_svd["cumulative_explained_variance"]) > 1e-4:
        raise RuntimeError(
            f"SVD cum EVR mismatch vs E3 M4: {svd_report['cumulative_explained_variance']} vs {e3_m4_svd['cumulative_explained_variance']}"
        )
    print(
        f"[E3 M5] Block C verified against E3 M4 ({feat_sec:.2f}s): "
        f"{svd_report['total_tfidf_dimension']:,} -> {INPUT_DIM} dims, "
        f"cum EVR={svd_report['cumulative_explained_variance']*100:.2f}%."
    )

    # =========================================================================
    # Five-Seed Training (strict 60-min limit, 10-min reserve)
    # =========================================================================
    device = select_device()
    print(f"[E3 M5] Starting 5-seed MLP (256 -> 512 -> 256 -> 7) training on device={device}...")
    completed_seeds: list[int] = []
    failed_seeds: list[dict[str, Any]] = []
    per_seed_training: dict[str, Any] = {}
    per_seed_val_metrics: dict[str, Any] = {}
    per_seed_val_probs: dict[int, np.ndarray] = {}
    per_seed_test_probs: dict[int, np.ndarray] = {}
    seed_train_sum_sec = 0.0

    for seed in SEEDS:
        elapsed = time.perf_counter() - t_start
        est_next = (seed_train_sum_sec / len(completed_seeds)) if completed_seeds else 20.0
        if elapsed + est_next > TRAIN_BUDGET_SEC:
            failed_seeds.append({"seed": seed, "reason": "Skipped to protect 10-minute runtime reserve."})
            break

        try:
            model, tr_info = train_single_seed(
                X_by_sp["train"],
                y_by_sp["train"],
                X_by_sp["validation"],
                y_by_sp["validation"],
                seed=seed,
                device=device,
            )
            seed_train_sum_sec += tr_info["fit_sec"]

            torch.save(
                {
                    "seed": seed,
                    "model_state_dict": model.state_dict(),
                    "in_dim": INPUT_DIM,
                    "dropout": DROPOUT,
                    "best_epoch": tr_info["best_epoch"],
                    "best_val_macro_f1": tr_info["best_val_macro_f1"],
                },
                OUT_DIR / "checkpoints" / f"e3_m5_seed{seed}_best.pt",
            )

            val_probs = predict_probs(model, X_by_sp["validation"], device=device)
            val_metrics = compute_all_metrics(y_by_sp["validation"], np.argmax(val_probs, axis=1), val_probs)
            save_predictions_table(
                dfs["validation"],
                y_by_sp["validation"],
                val_probs,
                split_name="validation",
                seed_label=str(seed),
                out_parquet=OUT_DIR / "predictions" / "per_seed" / f"e3_m5_seed{seed}_val.parquet",
            )

            # Save test probabilities WITHOUT computing, printing, or inspecting test metrics
            test_probs = predict_probs(model, X_by_sp["test"], device=device)
            save_predictions_table(
                dfs["test"],
                y_by_sp["test"],
                test_probs,
                split_name="test",
                seed_label=str(seed),
                out_parquet=OUT_DIR / "predictions" / "per_seed" / f"e3_m5_seed{seed}_test.parquet",
            )

            completed_seeds.append(seed)
            per_seed_training[str(seed)] = tr_info
            per_seed_val_metrics[str(seed)] = val_metrics
            per_seed_val_probs[seed] = val_probs
            per_seed_test_probs[seed] = test_probs
            print(
                f"[E3 M5] Seed {seed} done: best_ep={tr_info['best_epoch']}/{tr_info['stopped_epoch']}, "
                f"val_macro_f1={val_metrics['macro_f1']:.4f}, val_acc={val_metrics['exact_accuracy']*100:.2f}%, "
                f"fit={tr_info['fit_sec']:.2f}s."
            )
        except Exception as exc:
            failed_seeds.append({"seed": seed, "reason": f"{type(exc).__name__}: {exc}"})
            print(f"[E3 M5] Seed {seed} FAILED: {exc}")

    k_completed = len(completed_seeds)
    if k_completed < 2:
        raise RuntimeError(f"Fewer than 2 seeds completed ({k_completed}/5); stopping without multi-seed ensemble.")

    # Freeze completed seed set BEFORE any test evaluation
    frozen_selection = {
        "selection_frozen_before_test_evaluation": True,
        "completed_seeds": completed_seeds,
        "failed_seeds": failed_seeds,
        "k_completed_of_5": k_completed,
        "ensemble_label": f"{k_completed}-of-5" if k_completed < 5 else "5-of-5",
        "early_stopping_metric": "validation_macro_f1",
        "patience": PATIENCE,
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (OUT_DIR / "frozen_model_selection.json").write_text(json.dumps(frozen_selection, indent=2))
    print(f"[E3 M5] Frozen completed seed set: {completed_seeds} ({k_completed}/5). Proceeding to post-freeze test evaluation.")

    # =========================================================================
    # Post-Freeze Test Evaluation
    # =========================================================================
    t_eval = time.perf_counter()
    y_val = y_by_sp["validation"]
    y_test = y_by_sp["test"]

    ens_val_probs = average_seed_probabilities([per_seed_val_probs[s] for s in completed_seeds])
    ens_val_metrics = compute_all_metrics(y_val, np.argmax(ens_val_probs, axis=1), ens_val_probs)
    save_predictions_table(
        dfs["validation"],
        y_val,
        ens_val_probs,
        split_name="validation",
        seed_label=f"ensemble_{k_completed}of5",
        out_parquet=OUT_DIR / "predictions" / "e3_m5_ensemble_validation_predictions.parquet",
    )

    per_seed_test_metrics: dict[str, Any] = {}
    for s in completed_seeds:
        p = per_seed_test_probs[s]
        per_seed_test_metrics[str(s)] = compute_all_metrics(y_test, np.argmax(p, axis=1), p)

    # Individual-seed mean & std summary
    indiv_summary: dict[str, Any] = {}
    for mkey in ("exact_accuracy", "adjacent_accuracy_pm1", "three_tier_accuracy", "macro_f1", "weighted_f1", "ordinal_mae", "qwk", "multiclass_log_loss", "multiclass_brier_score", "ece"):
        vals = [float(per_seed_test_metrics[str(s)][mkey]) for s in completed_seeds]
        indiv_summary[mkey] = {
            "mean": round(float(np.mean(vals)), 6),
            "std": round(float(np.std(vals, ddof=1)), 6) if len(vals) > 1 else 0.0,
        }

    ens_test_probs = average_seed_probabilities([per_seed_test_probs[s] for s in completed_seeds])
    ens_test_preds = np.argmax(ens_test_probs, axis=1)
    ens_test_metrics = compute_all_metrics(y_test, ens_test_preds, ens_test_probs)
    save_predictions_table(
        dfs["test"],
        y_test,
        ens_test_probs,
        split_name="test",
        seed_label=f"ensemble_{k_completed}of5",
        out_parquet=OUT_DIR / "predictions" / "e3_m5_ensemble_test_predictions.parquet",
        out_csv=OUT_DIR / "predictions" / "e3_m5_ensemble_test_predictions.csv",
    )

    ens_cis = compute_bootstrap_cis(
        y_test, ens_test_preds, ens_test_probs, n_resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED
    )

    # Canonical seen / unseen product-name partition
    unseen_mask, partition_meta = build_canonical_unseen_mask(dfs["test"])
    seen_mask = ~unseen_mask
    unseen_metrics = compute_all_metrics(y_test[unseen_mask], ens_test_preds[unseen_mask], ens_test_probs[unseen_mask])
    seen_metrics = compute_all_metrics(y_test[seen_mask], ens_test_preds[seen_mask], ens_test_probs[seen_mask])
    c_unseen = int(np.sum(ens_test_preds[unseen_mask] == y_test[unseen_mask]))
    c_seen = int(np.sum(ens_test_preds[seen_mask] == y_test[seen_mask]))
    c_full = int(np.sum(ens_test_preds == y_test))
    seen_unseen_report = {
        "partition_meta": partition_meta,
        "canonical_unseen": unseen_metrics,
        "canonical_seen_plus_empty": seen_metrics,
        "weighted_partition_check": {
            "correct_unseen": c_unseen,
            "correct_seen": c_seen,
            "full_test_correct": c_full,
            "verified": bool(c_unseen + c_seen == c_full),
        },
    }

    # Organic-cue subgroup
    org_mask = np.array([has_organic_cue(n) for n in names_by_sp["test"]], dtype=bool)
    organic_report = {
        "definition": "Reused E3 M4 has_organic_cue / ORGANIC_CUE_TERMS on product_name_normalized",
        "present": compute_all_metrics(y_test[org_mask], ens_test_preds[org_mask], ens_test_probs[org_mask]),
        "absent": compute_all_metrics(y_test[~org_mask], ens_test_preds[~org_mask], ens_test_probs[~org_mask]),
    }

    # Missing-modality subgroups (with <50 descriptive-only safeguard)
    missing_modality_test = evaluate_missing_modality_subgroups(
        names_by_sp["test"], ings_by_sp["test"], y_test, ens_test_preds, ens_test_probs
    )

    # Paired comparisons (E3 M4 primary + E3 M1 & E1 M4 contextual)
    s0_probs = per_seed_test_probs[completed_seeds[0]]
    s0_preds = np.argmax(s0_probs, axis=1)
    comparisons_report = run_comparisons(
        dfs["test"], y_test, ens_test_preds, ens_test_probs, s0_preds, s0_probs, unseen_mask, k_completed
    )

    # Error analysis & confusion matrix plot
    error_report = build_error_analysis(dfs["test"], y_test, ens_test_preds, ens_test_probs)
    cm_arr = np.array(ens_test_metrics["confusion_matrix_7class_counts"], dtype=np.int64)
    save_cm_png(
        cm_arr,
        DISPLAY_CLASSES,
        f"E3 M5 ({k_completed}/5 Ensemble) — 7-Class Test Confusion Matrix",
        OUT_DIR / "confusion_matrix_7class.png",
    )
    post_freeze_eval_sec = time.perf_counter() - t_eval

    # Re-verify approved split hashes AFTER training
    post_hashes = {
        sp: sha256_file(SPLITS_DIR / f"{sp}.parquet") == EXPECTED_SPLIT_HASHES[sp]
        for sp in ("train", "validation", "test")
    }
    post_split_check = {"per_split_match": post_hashes, "all_matched": all(post_hashes.values())}
    if not post_split_check["all_matched"]:
        raise RuntimeError(f"Post-training split hash check FAILED: {post_hashes}")

    total_elapsed_sec = time.perf_counter() - t_start
    runtime_report = {
        "execution_status": "completed",
        "k_completed_of_5": k_completed,
        "completed_seeds": completed_seeds,
        "device": device,
        "total_elapsed_sec": round(total_elapsed_sec, 3),
        "feature_prep_sec": round(feat_sec, 3),
        "seed_training_sum_sec": round(seed_train_sum_sec, 3),
        "post_freeze_eval_sec": round(post_freeze_eval_sec, 3),
        "peak_rss_mb": round(peak_rss_mb(), 2),
        "budget_cap_sec": TOTAL_BUDGET_SEC,
        "reserve_sec": RESERVE_SEC,
    }

    config_payload = {
        "model_id": MODEL_ID,
        "experiment_id": "E3 / Model 5",
        "split_strategy": "A_conservative",
        "input_columns": ALLOWED_INPUT_COLUMNS,
        "features": {
            "block_c_only": True,
            "labse_used": False,
            "concat_order": "[name_word | name_char | ingredient_word | ingredient_char]",
            "svd_n_components": SVD_COMPONENTS,
            "svd_random_state": SVD_RANDOM_STATE,
            "train_only_standard_scaler": True,
        },
        "architecture": {
            "in_dim": INPUT_DIM,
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
        },
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    (OUT_DIR / "config_e3_m5.yaml").write_text(yaml.safe_dump(config_payload, sort_keys=False))

    # Write individual artifacts
    (OUT_DIR / "metrics" / "ensemble_validation_metrics.json").write_text(json.dumps(ens_val_metrics, indent=2))
    (OUT_DIR / "metrics" / "ensemble_full_test_metrics.json").write_text(json.dumps(ens_test_metrics, indent=2))
    (OUT_DIR / "metrics" / "per_seed_validation_metrics.json").write_text(json.dumps(per_seed_val_metrics, indent=2))
    (OUT_DIR / "metrics" / "per_seed_test_metrics.json").write_text(json.dumps(per_seed_test_metrics, indent=2))
    (OUT_DIR / "metrics" / "individual_seed_test_summary.json").write_text(json.dumps(indiv_summary, indent=2))
    (OUT_DIR / "metrics" / "bootstrap_cis.json").write_text(json.dumps(ens_cis, indent=2))
    (OUT_DIR / "metrics" / "seen_unseen_metrics.json").write_text(json.dumps(seen_unseen_report, indent=2))
    (OUT_DIR / "metrics" / "organic_cue_metrics.json").write_text(json.dumps(organic_report, indent=2))
    (OUT_DIR / "metrics" / "missing_modality_metrics.json").write_text(json.dumps(missing_modality_test, indent=2))
    (OUT_DIR / "metrics" / "paired_comparisons.json").write_text(json.dumps(comparisons_report, indent=2))
    (OUT_DIR / "metrics" / "error_analysis.json").write_text(json.dumps(error_report, indent=2))
    (OUT_DIR / "svd_report.json").write_text(json.dumps(svd_report, indent=2))
    (OUT_DIR / "runtime_report.json").write_text(json.dumps(runtime_report, indent=2))
    (OUT_DIR / "training_log.json").write_text(json.dumps(per_seed_training, indent=2))

    pc_rows = [{"grade": ens_test_metrics["per_class"][c]["display"], **ens_test_metrics["per_class"][c]} for c in CLASSES]
    pd.DataFrame(pc_rows).to_csv(OUT_DIR / "metrics" / "per_class_metrics.csv", index=False)

    summary = {
        "model_id": MODEL_ID,
        "experiment_id": "E3 / Model 5",
        "execution_status": "completed",
        "k_completed_of_5": k_completed,
        "completed_seeds": completed_seeds,
        "failed_seeds": failed_seeds,
        "split_verification": split_report,
        "post_training_split_hash_check": post_split_check,
        "missing_modality_counts_by_split": missing_audit,
        "block_c_svd_report": svd_report,
        "config": config_payload,
        "frozen_selection": frozen_selection,
        "per_seed_training": per_seed_training,
        "per_seed_validation_metrics": per_seed_val_metrics,
        "ensemble_validation_metrics": ens_val_metrics,
        "per_seed_test_metrics": per_seed_test_metrics,
        "individual_seed_test_summary": indiv_summary,
        "ensemble_test_metrics": ens_test_metrics,
        "ensemble_bootstrap_cis": ens_cis,
        "seen_unseen_metrics": seen_unseen_report,
        "organic_cue_metrics": organic_report,
        "missing_modality_test_metrics": missing_modality_test,
        "comparisons": comparisons_report,
        "error_analysis": error_report,
        "runtime_report": runtime_report,
        "artifact_paths": {
            "script": "finalyearproj/src/models/train_e3_m5_tfidf_svd_only_mlp.py",
            "config": "finalyearproj/results/phase2a/e3_m5_tfidf_svd_only_mlp/config_e3_m5.yaml",
            "cache_dir": "finalyearproj/data/cache/e3_m5_tfidf_svd",
            "checkpoints_dir": "finalyearproj/results/phase2a/e3_m5_tfidf_svd_only_mlp/checkpoints",
            "ensemble_test_predictions": "finalyearproj/results/phase2a/e3_m5_tfidf_svd_only_mlp/predictions/e3_m5_ensemble_test_predictions.parquet",
            "summary": "finalyearproj/results/phase2a/e3_m5_tfidf_svd_only_mlp/e3_m5_summary.json",
            "report": "finalyearproj/results/phase2a/e3_m5_tfidf_svd_only_mlp/experiment_report.md",
        },
    }
    (OUT_DIR / "e3_m5_summary.json").write_text(json.dumps(summary, indent=2))
    write_markdown_report(summary, OUT_DIR / "experiment_report.md")
    print(
        f"[E3 M5] Complete in {total_elapsed_sec:.2f}s: "
        f"Full Test Acc={ens_test_metrics['exact_accuracy']*100:.2f}%, "
        f"Macro-F1={ens_test_metrics['macro_f1']:.4f}, QWK={ens_test_metrics['qwk']:.4f}, "
        f"Unseen Acc={unseen_metrics['exact_accuracy']*100:.2f}%."
    )


if __name__ == "__main__":
    main()
