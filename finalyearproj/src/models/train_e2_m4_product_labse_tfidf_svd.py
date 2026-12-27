"""Phase 2A — E2 / Model 4: Product-Only LaBSE + TF-IDF SVD Unified Softmax MLP.

Strictly trains and evaluates ONLY E2 Model 4 using `product_name_normalized`
(Unicode NFC preserved) on the approved Strategy A (`A_conservative`) split:
- Branch A: Frozen LaBSE embeddings (`768-d`, max_seq_length=256, L2-normalized)
- Branch B: Train-only Word (1,3) [max 15k] + Char (3,5) [max 15k] TF-IDF
- Branch C: Train-only TruncatedSVD(n_components=256)
- Branch D: Concatenated 1024-d representation -> Unified Softmax MLP (1024 -> 512 -> 256 -> 7)

All artifacts are saved under `finalyearproj/results/phase2a/e2_m4_product_labse_tfidf_svd/`.
"""

from __future__ import annotations

import json
import os
import platform
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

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
)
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
    ALLOWED_INPUT_COLUMN,
    E1_M1_PRED_PATH,
    NAME_UNSEEN_AUDIT_PATH,
    NAME_UNSEEN_PARQUET_PATH,
    ORGANIC_CUE_TERMS,
    SPLITS_DIR,
    TARGET_COLUMN,
    has_organic_cue,
    peak_rss_mb,
    prepare_product_name_texts,
    save_cm_png,
    sha256_file,
    sparse_nbytes,
    verify_splits_and_load,
)
from src.models.train_e2_m2_product_tfidf_xgboost import (  # noqa: E402
    E2_M1_PRED_PATH,
    validate_probs,
)
from src.models.train_e2_m3_product_labse_coral_softmax import (  # noqa: E402
    E2_M2_PRED_PATH,
    ensure_product_labse_embeddings,
)

E1_M4_TEST_DIR = BASE_DIR / "results" / "phase2a" / "e1_m4_labse_softmax" / "predictions" / "test"
E2_M3_PRED_PATH = (
    BASE_DIR
    / "results"
    / "phase2a"
    / "e2_m3_product_labse_coral_softmax"
    / "predictions"
    / "e2_m3_ensemble_test_predictions.parquet"
)
OUT_DIR = BASE_DIR / "results" / "phase2a" / "e2_m4_product_labse_tfidf_svd"

MODEL_ID = "E2_M4_Product_LaBSE_TFIDF_SVD_Unified"
SEEDS = [0, 1, 2, 3, 4]
DROPOUT_CANDIDATES = [0.4, 0.2]
DEFAULT_DROPOUT = 0.4
HIDDEN_DIMS = (512, 256)
LR = 1e-3
WEIGHT_DECAY = 1e-4
BATCH_SIZE = 256
MAX_EPOCHS = 100
PATIENCE = 10
SVD_COMPONENTS = 256
SVD_RANDOM_STATE = 42
BOOTSTRAP_SEED = 42
BOOTSTRAP_RESAMPLES = 1000

WORD_TFIDF_PARAMS: dict[str, Any] = {
    "analyzer": "word",
    "ngram_range": (1, 3),
    "max_features": 15000,
    "min_df": 2,
    "max_df": 1.0,
    "sublinear_tf": True,
    "lowercase": True,
    "strip_accents": None,
    "dtype": np.float64,
}

CHAR_TFIDF_PARAMS: dict[str, Any] = {
    "analyzer": "char_wb",
    "ngram_range": (3, 5),
    "max_features": 15000,
    "min_df": 2,
    "max_df": 1.0,
    "sublinear_tf": True,
    "lowercase": True,
    "strip_accents": None,
    "dtype": np.float64,
}


class UnifiedSoftmaxMLP(nn.Module):
    """Unified Softmax-only MLP (`in_dim -> 512 -> 256 -> 7`)."""

    def __init__(
        self,
        in_dim: int = 1024,
        hidden: tuple[int, int] = HIDDEN_DIMS,
        dropout: float = DEFAULT_DROPOUT,
        num_classes: int = 7,
    ) -> None:
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(in_dim, hidden[0]),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden[0], hidden[1]),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Linear(hidden[1], num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.trunk(x))


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _select_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def build_tfidf_svd_branch(
    tr_texts: list[str],
    va_texts: list[str],
    te_texts: list[str],
    *,
    n_components: int = SVD_COMPONENTS,
    random_state: int = SVD_RANDOM_STATE,
) -> tuple[
    TfidfVectorizer,
    TfidfVectorizer,
    TruncatedSVD,
    dict[str, csr_matrix],
    dict[str, np.ndarray],
    dict[str, Any],
]:
    """Fit Word (1,3) + Char (3,5) TF-IDF and TruncatedSVD(256) strictly on training data."""
    t_vec0 = time.perf_counter()
    word_vec = TfidfVectorizer(**WORD_TFIDF_PARAMS)
    char_vec = TfidfVectorizer(**CHAR_TFIDF_PARAMS)

    Xw_tr = word_vec.fit_transform(tr_texts)
    Xw_va = word_vec.transform(va_texts)
    Xw_te = word_vec.transform(te_texts)

    Xc_tr = char_vec.fit_transform(tr_texts)
    Xc_va = char_vec.transform(va_texts)
    Xc_te = char_vec.transform(te_texts)

    X_tfidf = {
        "train": hstack([Xw_tr, Xc_tr], format="csr"),
        "validation": hstack([Xw_va, Xc_va], format="csr"),
        "test": hstack([Xw_te, Xc_te], format="csr"),
    }
    vec_sec = time.perf_counter() - t_vec0

    n_tfidf_features = int(X_tfidf["train"].shape[1])
    if n_tfidf_features <= n_components:
        raise RuntimeError(
            f"Combined TF-IDF feature count ({n_tfidf_features}) must exceed n_components ({n_components})."
        )

    t_svd0 = time.perf_counter()
    svd = TruncatedSVD(n_components=n_components, random_state=random_state)
    X_svd = {
        "train": svd.fit_transform(X_tfidf["train"]).astype(np.float32),
        "validation": svd.transform(X_tfidf["validation"]).astype(np.float32),
        "test": svd.transform(X_tfidf["test"]).astype(np.float32),
    }
    svd_sec = time.perf_counter() - t_svd0

    for sp, arr in X_svd.items():
        if arr.shape != (len(tr_texts if sp == "train" else (va_texts if sp == "validation" else te_texts)), n_components):
            raise RuntimeError(f"Unexpected SVD shape on {sp}: {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise RuntimeError(f"Non-finite values found in SVD matrix for {sp}.")

    cum_var = np.cumsum(svd.explained_variance_ratio_)
    meta = {
        "tfidf_fit_transform_sec": round(vec_sec, 4),
        "svd_fit_transform_sec": round(svd_sec, 4),
        "word_tfidf": {
            **{k: (list(v) if isinstance(v, tuple) else ("float64" if k == "dtype" else v)) for k, v in WORD_TFIDF_PARAMS.items()},
            "vocab_size": int(len(word_vec.vocabulary_)),
        },
        "char_tfidf": {
            **{k: (list(v) if isinstance(v, tuple) else ("float64" if k == "dtype" else v)) for k, v in CHAR_TFIDF_PARAMS.items()},
            "vocab_size": int(len(char_vec.vocabulary_)),
        },
        "combined_tfidf_dim": n_tfidf_features,
        "svd_n_components": int(n_components),
        "svd_random_state": int(random_state),
        "svd_explained_variance_ratio_sum": round(float(svd.explained_variance_ratio_.sum()), 6),
        "svd_cumulative_variance_at": {
            "c16": round(float(cum_var[min(15, len(cum_var) - 1)]), 6),
            "c64": round(float(cum_var[min(63, len(cum_var) - 1)]), 6),
            "c128": round(float(cum_var[min(127, len(cum_var) - 1)]), 6),
            "c256": round(float(cum_var[-1]), 6),
        },
        "explained_variance_ratio_curve": [round(float(x), 8) for x in cum_var.tolist()],
        "sparse_matrices": {
            sp: {
                "shape": list(mat.shape),
                "dtype": str(mat.dtype),
                "nnz": int(mat.nnz),
                "mb": round(sparse_nbytes(mat) / (1024.0 * 1024.0), 3),
            }
            for sp, mat in X_tfidf.items()
        },
        "svd_matrices": {
            sp: {
                "shape": list(arr.shape),
                "dtype": str(arr.dtype),
                "mb": round(arr.nbytes / (1024.0 * 1024.0), 3),
                "mean": round(float(arr.mean()), 6),
                "std": round(float(arr.std()), 6),
                "l2_norm_mean": round(float(np.linalg.norm(arr, axis=1).mean()), 6),
            }
            for sp, arr in X_svd.items()
        },
    }
    return word_vec, char_vec, svd, X_tfidf, X_svd, meta


@torch.no_grad()
def predict_probs(model: UnifiedSoftmaxMLP, X: np.ndarray, device: str) -> np.ndarray:
    model.eval()
    loader = DataLoader(TensorDataset(torch.from_numpy(X)), batch_size=512, shuffle=False)
    parts: list[np.ndarray] = []
    for (xb,) in loader:
        logits = model(xb.to(device))
        parts.append(F.softmax(logits, dim=-1).cpu().numpy())
    return np.vstack(parts).astype(np.float64)


def train_one_run(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    *,
    dropout: float,
    seed: int,
    device: str,
) -> tuple[UnifiedSoftmaxMLP, dict[str, Any]]:
    """Train UnifiedSoftmaxMLP selecting best checkpoint by validation macro-F1 (tie-break lower val loss)."""
    _seed_everything(seed)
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

    model = UnifiedSoftmaxMLP(in_dim=X_tr.shape[1], hidden=HIDDEN_DIMS, dropout=dropout, num_classes=7).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    best_val_macro_f1 = -1.0
    best_val_loss_at_best = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    stale = 0

    train_losses: list[float] = []
    val_losses: list[float] = []
    val_macro_f1s: list[float] = []

    t0 = time.perf_counter()
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        tr_loss_sum = 0.0
        n_tr = 0
        for xb, yb in tr_loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            loss = F.cross_entropy(logits, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tr_loss_sum += float(loss.item()) * len(yb)
            n_tr += len(yb)

        model.eval()
        va_loss_sum = 0.0
        n_va = 0
        va_preds: list[np.ndarray] = []
        with torch.no_grad():
            for xb, yb in va_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb)
                loss = F.cross_entropy(logits, yb)
                va_loss_sum += float(loss.item()) * len(yb)
                n_va += len(yb)
                va_preds.append(logits.argmax(dim=-1).cpu().numpy())

        tr_loss = tr_loss_sum / n_tr
        va_loss = va_loss_sum / n_va
        va_pred_arr = np.concatenate(va_preds, axis=0)
        va_mf1 = float(f1_score(y_va, va_pred_arr, labels=list(range(7)), average="macro", zero_division=0))

        train_losses.append(round(tr_loss, 6))
        val_losses.append(round(va_loss, 6))
        val_macro_f1s.append(round(va_mf1, 6))

        improved = (va_mf1 > best_val_macro_f1 + 1e-5) or (
            abs(va_mf1 - best_val_macro_f1) <= 1e-5 and va_loss < best_val_loss_at_best - 1e-6
        )
        if improved:
            best_val_macro_f1 = va_mf1
            best_val_loss_at_best = va_loss
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= PATIENCE:
                break

    dur = time.perf_counter() - t0
    assert best_state is not None
    model.load_state_dict(best_state)
    return model, {
        "seed": seed,
        "dropout": dropout,
        "in_dim": int(X_tr.shape[1]),
        "best_epoch": best_epoch,
        "stopped_epoch": epoch,
        "best_val_macro_f1": round(best_val_macro_f1, 6),
        "val_loss_at_best_epoch": round(best_val_loss_at_best, 6),
        "fit_sec": round(dur, 3),
        "train_losses": train_losses,
        "val_losses": val_losses,
        "val_macro_f1s": val_macro_f1s,
    }


def _load_prob_matrix(df: pd.DataFrame) -> np.ndarray:
    cols = [f"prob_{c.replace('-', '_')}" for c in CLASSES]
    return df[cols].to_numpy(dtype=np.float64)


def _paired_compare(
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
    p_val = float(binomtest(min(only_new, only_ref), n=n_disc, p=0.5).pvalue) if n_disc > 0 else 1.0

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
        "e2_m4_point": {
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
        "delta_e2m4_minus_comp": {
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
            "e2_m4_correct_comp_wrong": only_new,
            "comp_correct_e2_m4_wrong": only_ref,
            "discordant_total": n_disc,
            "chi2_cc": round(chi2, 4),
            "exact_binomial_p_value": p_val,
        },
        "paired_bootstrap_diff_e2m4_minus_comp": {
            "exact_accuracy": _ci(b_acc),
            "adjacent_accuracy_pm1": _ci(b_adj),
            "three_tier_accuracy": _ci(b_tier),
            "ordinal_mae": _ci(b_mae),
        },
    }


def _save_svd_variance_png(cum_var: list[float], out_path: Path) -> None:
    xs = np.arange(1, len(cum_var) + 1)
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.plot(xs, np.asarray(cum_var) * 100.0, color="#06b6d4", linewidth=2.2)
    ax.set_xlabel("TruncatedSVD Components (max 256)")
    ax.set_ylabel("Cumulative Explained Variance (%)")
    ax.set_title("E2 M4 — Word (1,3) + Char (3,5) TF-IDF TruncatedSVD Explained Variance")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _save_calibration_png(ece_bins: list[dict[str, Any]], ece_val: float, out_path: Path) -> None:
    xs = [b["mean_confidence"] for b in ece_bins if b["count"] > 0]
    ys = [b["accuracy"] for b in ece_bins if b["count"] > 0]
    fig, ax = plt.subplots(figsize=(5.6, 5.0))
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Perfect calibration")
    ax.plot(xs, ys, "o-", color="#8b5cf6", linewidth=2, label=f"E2 M4 Unified (ECE={ece_val:.4f})")
    ax.set_xlabel("Mean Predicted Confidence")
    ax.set_ylabel("Empirical Accuracy")
    ax.set_title("E2 M4 Reliability Diagram (10-Bin Test Calibration)")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _save_training_curves_png(seed_histories: list[dict[str, Any]], out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.5))
    for h in seed_histories:
        s = h["seed"]
        ep = np.arange(1, len(h["val_losses"]) + 1)
        if s == 0:
            ax1.plot(ep, h["train_losses"], "--", alpha=0.75, label="Seed 0 Train CE")
            ax1.plot(ep, h["val_losses"], "-", linewidth=2.0, label="Seed 0 Val CE")
        else:
            ax1.plot(ep, h["val_losses"], "-", alpha=0.45, label=f"Seed {s} Val CE")
        ax2.plot(ep, np.asarray(h["val_macro_f1s"]) * 100.0, "-", alpha=0.85 if s == 0 else 0.45, label=f"Seed {s} Val Macro-F1")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.set_title("Loss Curves (5 Seeds)")
    ax1.legend(fontsize=8)
    ax1.grid(alpha=0.3)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Validation Macro-F1 (%)")
    ax2.set_title("Validation Macro-F1 Curves (Checkpoint Criterion)")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3)
    fig.suptitle("E2 M4 Product-Only LaBSE + TF-IDF SVD (Unified Softmax MLP)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _compact_metrics(m: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "n_samples": m["n_samples"],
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
    if "bootstrap_95_ci" in m:
        out["bootstrap_95_ci"] = m["bootstrap_95_ci"]
    return out


def _build_pred_df(
    row_ids: np.ndarray,
    y_true: np.ndarray,
    probs: np.ndarray,
    *,
    split_label: str,
    model_id: str,
) -> pd.DataFrame:
    y_pred = probs.argmax(axis=1)
    df = pd.DataFrame(
        {
            "row_id": row_ids.astype(np.int64),
            "test_position": np.arange(len(row_ids), dtype=np.int64),
            "true_grade": [ORDINAL_TO_LABEL[int(i)] for i in y_true],
            "predicted_grade": [ORDINAL_TO_LABEL[int(i)] for i in y_pred],
            "true_ordinal": y_true.astype(int),
            "predicted_ordinal": y_pred.astype(int),
        }
    )
    for idx, cls in enumerate(CLASSES):
        df[f"prob_{cls.replace('-', '_')}"] = probs[:, idx]
    df["max_prob"] = probs.max(axis=1)
    df["model_id"] = model_id
    df["split"] = split_label
    return df


def _load_e1_m4_ensemble(test_row_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    probs_list: list[np.ndarray] = []
    for s in SEEDS:
        df = pd.read_parquet(E1_M4_TEST_DIR / f"m4_seed{s}.parquet").sort_values("row_id").reset_index(drop=True)
        # Align explicitly by test_row_ids order
        df = df.set_index("row_id").loc[test_row_ids].reset_index()
        probs_list.append(_load_prob_matrix(df))
    mean_p = np.mean(probs_list, axis=0)
    return mean_p.argmax(axis=1), mean_p


def _load_comparator_aligned(path: Path, test_row_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_parquet(path).set_index("row_id").loc[test_row_ids].reset_index()
    probs = _load_prob_matrix(df)
    return probs.argmax(axis=1), probs


def _build_report_md(summary: dict[str, Any]) -> str:
    ft = summary["full_test_metrics"]
    un = summary["test_name_unseen_metrics"]
    sn = summary["test_name_seen_metrics"]
    va = summary["ensemble_validation_metrics"]
    cfg = summary["config"]
    ci = ft["bootstrap_95_ci"]
    comp = summary["paired_comparisons"]
    ab = summary["ablations_validation_5seed"]
    svd_m = summary["tfidf_svd_metadata"]
    emp = summary["empty_product_name_analysis"]
    org = summary["organic_cue_analysis"]

    lines = [
        "# Phase 2A — E2 / Model 4: Product-Only LaBSE + TF-IDF SVD (Unified Softmax MLP) Report",
        "",
        "> **Scope & Integrity Notice:** E2 M4 predicts Open Food Facts 7-class Eco-Grade labels (`A+..F`) using **only** `product_name_normalized` (Unicode NFC preserved) on the approved Strategy A (`A_conservative`: `31,850` / `6,826` / `6,826`) split. It uses Softmax `CrossEntropyLoss` only (no CORAL head) and does not compute lifecycle LCA scores.",
        "",
        "## 1. Architecture & Configuration Inheritance (vs. E1 M4)",
        f"- **Reused Components:** Approved Strategy A hashes & loader (`train_e2_m1`), verified frozen LaBSE cache (`sentence-transformers/LaBSE` rev `{PINNED_REVISION}`, `768-d`, `max_seq_length=256`, L2-normalized) from E2 M3 (`{summary['labse_metadata']['total_prepare_sec']}s` verification load), and unified evaluation/bootstrap helpers.",
        "- **Inherited from E1 M4:** Frozen LaBSE embeddings, 2-hidden-layer MLP `(512, 256)` with ReLU + Dropout, `Adam(lr=1e-3, weight_decay=1e-4)`, `batch_size=256`, `patience=10`, Softmax `CrossEntropyLoss` only, 5-seed ensemble averaging, and no test-set temperature calibration.",
        "- **New Hybrid Components:** Train-only Word TF-IDF `(1,3)` [max `15,000`, actual `{word_v}`] + Char TF-IDF `(3,5)` [max `15,000`, actual `{char_v}`] -> `{comb_v}` sparse features -> Train-only `TruncatedSVD(256, random_state=42)` (cumulative explained variance `{exp_var:.4%}`) concatenated with `768-d` LaBSE = **`1,024-d`** input into `1024 → 512 → 256 → 7`.".format(
            word_v=svd_m["word_tfidf"]["vocab_size"],
            char_v=svd_m["char_tfidf"]["vocab_size"],
            comb_v=svd_m["combined_tfidf_dim"],
            exp_var=svd_m["svd_explained_variance_ratio_sum"],
        ),
        f"- **Product-Name-Specific & Selection Update:** Selected dropout (`{cfg['selected_dropout']}`) and per-epoch best checkpoints via validation **Macro-F1** (Section 5 protocol; E1 M4 used validation loss for epoch checkpointing and validation Macro-F1 for dropout choice).",
        "",
        "## 2. Controlled Validation Ablations (5 Seeds, Validation Split n=6,826 Only)",
        "| Ablation | Input Representation | Dim | Val Exact Acc (Mean±Std) | Val Macro-F1 (Mean±Std) | Val QWK (Mean±Std) | Val MAE |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in ab["summary"]:
        lines.append(
            f"| {row['id']} | {row['label']} | {row['in_dim']} | "
            f"{row['val_exact_acc_mean']*100:.2f}% ± {row['val_exact_acc_std']*100:.2f}% | "
            f"{row['val_macro_f1_mean']:.4f} ± {row['val_macro_f1_std']:.4f} | "
            f"{row['val_qwk_mean']:.4f} ± {row['val_qwk_std']:.4f} | "
            f"{row['val_mae_mean']:.4f} |"
        )
    lines.extend([
        "",
        f"- **Validation Decision:** {ab['selection_note']}",
        "",
        "## 3. Five-Seed Hybrid (1,024-d) Runs & Final Ensemble",
        "| Seed | Best Epoch | Val Macro-F1 | Val Exact Acc | Test Exact Acc | Test Adj ±1 | Test 3-Tier | Test Macro-F1 | Test MAE | Test QWK | Fit (s) |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for sr in summary["per_seed_runs"]:
        lines.append(
            f"| {sr['seed']} | {sr['best_epoch']} | {sr['best_val_macro_f1']:.4f} | {sr['val_exact_accuracy']*100:.2f}% | "
            f"{sr['test_exact_accuracy']*100:.2f}% | {sr['test_adjacent_accuracy_pm1']*100:.2f}% | "
            f"{sr['test_three_tier_accuracy']*100:.2f}% | {sr['test_macro_f1']:.4f} | {sr['test_ordinal_mae']:.4f} | {sr['test_qwk']:.4f} | {sr['fit_sec']:.2f} |"
        )
    pss = summary["per_seed_summary_stats"]
    lines.extend([
        f"- **5-Seed Individual Mean ± Std (Test):** Exact Acc `{pss['test_exact_accuracy']['mean']*100:.2f}% ± {pss['test_exact_accuracy']['std']*100:.2f}%` | Macro-F1 `{pss['test_macro_f1']['mean']:.4f} ± {pss['test_macro_f1']['std']:.4f}` | QWK `{pss['test_qwk']['mean']:.4f} ± {pss['test_qwk']['std']:.4f}`.",
        f"- **5-Seed Ensemble Validation (`n=6,826`):** Exact Acc `{va['exact_accuracy']*100:.2f}%` | Adj ±1 `{va['adjacent_accuracy_pm1']*100:.2f}%` | 3-Tier `{va['three_tier_accuracy']*100:.2f}%` | Macro-F1 `{va['macro_f1']:.4f}` | MAE `{va['ordinal_mae']:.4f}` | QWK `{va['qwk']:.4f}` | Log Loss `{va['multiclass_log_loss']:.4f}` | ECE `{va['ece']:.4f}`.",
        f"- **5-Seed Ensemble Full Test (`n=6,826`):** Exact Acc `{ft['exact_accuracy']*100:.2f}%` [{ci['exact_accuracy']['ci_95_low']*100:.2f}%, {ci['exact_accuracy']['ci_95_high']*100:.2f}%] | Adj ±1 `{ft['adjacent_accuracy_pm1']*100:.2f}%` | 3-Tier `{ft['three_tier_accuracy']*100:.2f}%` | Macro-F1 `{ft['macro_f1']:.4f}` | Weighted-F1 `{ft['weighted_f1']:.4f}` | MAE `{ft['ordinal_mae']:.4f}` | QWK `{ft['qwk']:.4f}` | Off-by-≥2 `{ft['off_by_2_or_more_pct']:.2f}%` | Log Loss `{ft['multiclass_log_loss']:.4f}` | Brier `{ft['multiclass_brier_score']:.4f}` | ECE `{ft['ece']:.4f}`.",
        "",
        "## 4. Per-Class Full Test Performance (5-Seed Ensemble)",
        "| Grade | Support | Precision | Recall | F1 |",
        "|---|---:|---:|---:|---:|",
    ])
    for c in CLASSES:
        pc = ft["per_class"][c]
        lines.append(f"| {pc['display']} | {pc['support']} | {pc['precision']:.4f} | {pc['recall']:.4f} | {pc['f1']:.4f} |")

    lines.extend([
        "",
        "## 5. Name-Overlap Generalization & Empty-Name Audit",
        "| Subset | Rows | Exact Acc (95% CI) | Adj ±1 | 3-Tier | Macro-F1 | MAE | QWK | Log Loss | Brier | ECE |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for label, m in [("Full Test", ft), ("test_name_unseen", un), ("test_name_seen", sn)]:
        bci = m["bootstrap_95_ci"]["exact_accuracy"]
        lines.append(
            f"| {label} | {m['n_samples']} | {m['exact_accuracy']*100:.2f}% [{bci['ci_95_low']*100:.2f}%, {bci['ci_95_high']*100:.2f}%] | "
            f"{m['adjacent_accuracy_pm1']*100:.2f}% | {m['three_tier_accuracy']*100:.2f}% | {m['macro_f1']:.4f} | "
            f"{m['ordinal_mae']:.4f} | {m['qwk']:.4f} | {m['multiclass_log_loss']:.4f} | {m['multiclass_brier_score']:.4f} | {m['ece']:.4f} |"
        )
    lines.extend([
        f"- **Empty Product Names:** Train `{emp['counts']['train']}`, Validation `{emp['counts']['validation']}`, Test `{emp['counts']['test']}` (0% removed). TF-IDF & SVD vectors for empty strings are all-zero, whereas LaBSE produces a finite identical L2-normalized vector (`norm=1.0`, max diff `{emp['vector_diagnostics']['max_abs_diff_1024']:.1e}`); on test (`n={emp['test_metrics']['n_samples']}`), Exact Acc = `{emp['test_metrics']['exact_accuracy']*100:.2f}%`, Adj ±1 = `{emp['test_metrics']['adjacent_accuracy_pm1']*100:.2f}%`, all predicted `{emp['predicted_grade_for_empty']}`.",
        "",
        "## 6. Paired Comparisons (Same Row IDs, Full Test & `test_name_unseen`)",
        "| Slice | Comparator | Δ Exact Acc (pp) | Δ Adj ±1 (pp) | Δ 3-Tier (pp) | Δ Macro-F1 | Δ MAE | Δ QWK | McNemar p-value |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for slice_name, slice_lbl in [("full_test", "Full Test"), ("test_name_unseen", "Unseen Names")]:
        for key, label in [
            ("vs_e1_m1", "E1 M1 (Ing LogReg)"),
            ("vs_e1_m4", "E1 M4 (Ing LaBSE Softmax)"),
            ("vs_e2_m1", "E2 M1 (Prod TF-IDF LogReg)"),
            ("vs_e2_m2", "E2 M2 (Prod TF-IDF XGB)"),
            ("vs_e2_m3", "E2 M3 (Prod LaBSE+CORAL)"),
        ]:
            c = comp[slice_name][key]
            d = c["delta_e2m4_minus_comp"]
            lines.append(
                f"| {slice_lbl} | {label} | {d['exact_accuracy_pp']:+.2f} | {d['adjacent_accuracy_pp']:+.2f} | "
                f"{d['three_tier_accuracy_pp']:+.2f} | {d['macro_f1']:+.4f} | {d['ordinal_mae']:+.4f} | {d['qwk']:+.4f} | {c['mcnemar']['exact_binomial_p_value']:.3e} |"
            )

    lines.extend([
        "",
        "## 7. Organic/Bio Textual Cue Audit & Direct Research Answers",
        f"- **Organic/Bio Cues:** Train `{org['prevalence']['train']['count']}` ({org['prevalence']['train']['pct']}%), Val `{org['prevalence']['validation']['count']}` ({org['prevalence']['validation']['pct']}%), Test `{org['prevalence']['test']['count']}` ({org['prevalence']['test']['pct']}%). Cue-present Exact Acc (`n={org['test_present']['n_samples']}`): `{org['test_present']['exact_accuracy']*100:.2f}%` vs Cue-absent (`n={org['test_absent']['n_samples']}`): `{org['test_absent']['exact_accuracy']*100:.2f}%`.",
        f"- **Does Hybrid (1,024-d) outperform LaBSE-only (768-d) on validation?** {'Yes' if ab['summary'][2]['val_macro_f1_mean'] > ab['summary'][0]['val_macro_f1_mean'] else 'No'} (Hybrid `{ab['summary'][2]['val_exact_acc_mean']*100:.2f}%` / Macro-F1 `{ab['summary'][2]['val_macro_f1_mean']:.4f}` vs LaBSE-only `{ab['summary'][0]['val_exact_acc_mean']*100:.2f}%` / Macro-F1 `{ab['summary'][0]['val_macro_f1_mean']:.4f}`).",
        f"- **Does Hybrid outperform TF-IDF/SVD-only (256-d) on validation?** {'Yes' if ab['summary'][2]['val_macro_f1_mean'] > ab['summary'][1]['val_macro_f1_mean'] else 'No'} (Hybrid `{ab['summary'][2]['val_exact_acc_mean']*100:.2f}%` / Macro-F1 `{ab['summary'][2]['val_macro_f1_mean']:.4f}` vs SVD-only `{ab['summary'][1]['val_exact_acc_mean']*100:.2f}%` / Macro-F1 `{ab['summary'][1]['val_macro_f1_mean']:.4f}`).",
        f"- **Key Takeaway on Product-Name-Only Limits:** While adding TF-IDF SVD(256) helps close much of the gap against E2 M1 compared to plain LaBSE+CORAL (E2 M3), short names lack full ingredient weights, origin, and packaging data—producing higher seen-name memorization (`{sn['exact_accuracy']*100:.2f}%`) vs unseen names (`{un['exact_accuracy']*100:.2f}%`).",
    ])
    return "\n".join(lines) + "\n"


def main() -> None:
    t_start = time.perf_counter()
    for sub in (
        "checkpoints",
        "vectorizers",
        "embeddings",
        "metrics",
        "predictions/per_seed",
        "confusion_matrices",
        "subgroups",
        "ablations",
        "comparisons",
    ):
        (OUT_DIR / sub).mkdir(parents=True, exist_ok=True)

    print("1/8 Verifying approved Strategy A splits & product-name-only input...")
    tr_df, va_df, te_df, split_hashes = verify_splits_and_load()
    tr_texts, tr_txt_stats = prepare_product_name_texts(tr_df)
    va_texts, va_txt_stats = prepare_product_name_texts(va_df)
    te_texts, te_txt_stats = prepare_product_name_texts(te_df)

    y_tr = labels_to_ordinal(tr_df[TARGET_COLUMN].values)
    y_va = labels_to_ordinal(va_df[TARGET_COLUMN].values)
    y_te = labels_to_ordinal(te_df[TARGET_COLUMN].values)
    tr_ids = tr_df["row_id"].to_numpy(dtype=np.int64)
    va_ids = va_df["row_id"].to_numpy(dtype=np.int64)
    te_ids = te_df["row_id"].to_numpy(dtype=np.int64)

    device = _select_device()
    print(f"    Device={device} | Empty counts: train={tr_txt_stats['total_empty_count']}, val={va_txt_stats['total_empty_count']}, test={te_txt_stats['total_empty_count']}")

    print("2/8 Loading & verifying Branch A (frozen LaBSE product_name_normalized cache)...")
    labse_embs, labse_meta, empty_labse_diag = ensure_product_labse_embeddings(
        {"train": tr_texts, "validation": va_texts, "test": te_texts},
        {"train": tr_ids, "validation": va_ids, "test": te_ids},
        device="cpu",
    )
    (OUT_DIR / "embeddings" / "labse_cache_verification.json").write_text(json.dumps(labse_meta, indent=2))

    print("3/8 Fitting Branches B & C (train-only Word(1,3)+Char(3,5) TF-IDF -> TruncatedSVD(256))...")
    word_vec, char_vec, svd_model, X_tfidf, X_svd, svd_meta = build_tfidf_svd_branch(tr_texts, va_texts, te_texts)
    joblib.dump(word_vec, OUT_DIR / "vectorizers" / "word_tfidf_1_3.joblib")
    joblib.dump(char_vec, OUT_DIR / "vectorizers" / "char_tfidf_3_5.joblib")
    joblib.dump(svd_model, OUT_DIR / "vectorizers" / "svd_tfidf_256.joblib")
    _save_svd_variance_png(svd_meta["explained_variance_ratio_curve"], OUT_DIR / "confusion_matrices" / "svd_explained_variance.png")
    (OUT_DIR / "vectorizers" / "tfidf_svd_metadata.json").write_text(json.dumps(svd_meta, indent=2))

    print("4/8 Constructing unified 1024-d representations (LaBSE 768 + SVD 256)...")
    X_uni = {
        sp: np.hstack([labse_embs[sp], X_svd[sp]]).astype(np.float32)
        for sp in ("train", "validation", "test")
    }
    for sp in ("train", "validation", "test"):
        assert X_uni[sp].shape[1] == 1024
        assert np.all(np.isfinite(X_uni[sp]))

    # Inspect empty product-name concatenated representations (Section 6)
    te_empty_mask = np.array([t == "" for t in te_texts], dtype=bool)
    empty_tfidf_nnz = int(X_tfidf["test"][te_empty_mask].nnz)
    empty_svd_max = float(np.max(np.abs(X_svd["test"][te_empty_mask]))) if te_empty_mask.any() else 0.0
    empty_uni_vecs = X_uni["test"][te_empty_mask]
    empty_uni_diff = float(np.max(np.abs(empty_uni_vecs - empty_uni_vecs[0:1]))) if len(empty_uni_vecs) else 0.0

    print("5/8 Validation-only dropout verification (seed 0: 0.4 vs 0.2 on 1024-d)...")
    dropout_rows: list[dict[str, Any]] = []
    for dp in DROPOUT_CANDIDATES:
        m_cand, info_cand = train_one_run(X_uni["train"], y_tr, X_uni["validation"], y_va, dropout=dp, seed=0, device=device)
        p_va_cand = predict_probs(m_cand, X_uni["validation"], device)
        mv = compute_all_metrics(y_va, p_va_cand.argmax(axis=1), p_va_cand)
        dropout_rows.append({
            "dropout": dp,
            "best_epoch": info_cand["best_epoch"],
            "val_exact_accuracy": mv["exact_accuracy"],
            "val_macro_f1": mv["macro_f1"],
            "val_ordinal_mae": mv["ordinal_mae"],
            "val_log_loss": mv["multiclass_log_loss"],
            "val_qwk": mv["qwk"],
        })
        print(f"    dropout={dp}: val_acc={mv['exact_accuracy']:.4f}, val_macro_f1={mv['macro_f1']:.4f}, mae={mv['ordinal_mae']:.4f}")
    pd.DataFrame(dropout_rows).to_csv(OUT_DIR / "ablations" / "dropout_validation_search.csv", index=False)
    best_dp_row = sorted(dropout_rows, key=lambda r: (-r["val_macro_f1"], r["val_ordinal_mae"], r["val_log_loss"]))[0]
    selected_dropout = float(best_dp_row["dropout"])

    print(f"6/8 Running controlled 5-seed validation ablations (dropout={selected_dropout}: LaBSE-768 vs SVD-256 vs Unified-1024)...")
    ablation_specs = [
        ("A", "LaBSE Only (768-d)", labse_embs),
        ("B", "TF-IDF + SVD Only (256-d)", X_svd),
        ("C", "Unified LaBSE + TF-IDF SVD (1,024-d)", X_uni),
    ]
    ab_per_seed: list[dict[str, Any]] = []
    ab_summary: list[dict[str, Any]] = []
    unified_models: dict[int, UnifiedSoftmaxMLP] = {}
    unified_histories: list[dict[str, Any]] = []
    unified_fit_infos: dict[int, dict[str, Any]] = {}
    unified_val_probs: dict[int, np.ndarray] = {}

    for ab_id, ab_label, feat_dict in ablation_specs:
        X_a_tr, X_a_va = feat_dict["train"], feat_dict["validation"]
        accs, f1s, qwks, maes, losses = [], [], [], [], []
        for s in SEEDS:
            m_s, info_s = train_one_run(X_a_tr, y_tr, X_a_va, y_va, dropout=selected_dropout, seed=s, device=device)
            p_va_s = predict_probs(m_s, X_a_va, device)
            validate_probs(p_va_s, len(y_va))
            mv = compute_all_metrics(y_va, p_va_s.argmax(axis=1), p_va_s)
            accs.append(mv["exact_accuracy"])
            f1s.append(mv["macro_f1"])
            qwks.append(mv["qwk"])
            maes.append(mv["ordinal_mae"])
            losses.append(mv["multiclass_log_loss"])
            ab_per_seed.append({
                "ablation_id": ab_id,
                "label": ab_label,
                "in_dim": int(X_a_tr.shape[1]),
                "seed": s,
                "best_epoch": info_s["best_epoch"],
                "fit_sec": info_s["fit_sec"],
                "val_exact_accuracy": mv["exact_accuracy"],
                "val_adjacent_accuracy_pm1": mv["adjacent_accuracy_pm1"],
                "val_three_tier_accuracy": mv["three_tier_accuracy"],
                "val_macro_f1": mv["macro_f1"],
                "val_ordinal_mae": mv["ordinal_mae"],
                "val_qwk": mv["qwk"],
                "val_log_loss": mv["multiclass_log_loss"],
            })
            if ab_id == "C":
                unified_models[s] = m_s
                unified_val_probs[s] = p_va_s
                unified_histories.append({
                    "seed": s,
                    "train_losses": info_s.pop("train_losses"),
                    "val_losses": info_s.pop("val_losses"),
                    "val_macro_f1s": info_s.pop("val_macro_f1s"),
                })
                unified_fit_infos[s] = info_s
                ckpt_path = OUT_DIR / "checkpoints" / f"seed_{s}_model.pt"
                torch.save(m_s.state_dict(), ckpt_path)

        ab_summary.append({
            "id": ab_id,
            "label": ab_label,
            "in_dim": int(X_a_tr.shape[1]),
            "val_exact_acc_mean": round(float(np.mean(accs)), 6),
            "val_exact_acc_std": round(float(np.std(accs, ddof=1)), 6),
            "val_macro_f1_mean": round(float(np.mean(f1s)), 6),
            "val_macro_f1_std": round(float(np.std(f1s, ddof=1)), 6),
            "val_qwk_mean": round(float(np.mean(qwks)), 6),
            "val_qwk_std": round(float(np.std(qwks, ddof=1)), 6),
            "val_mae_mean": round(float(np.mean(maes)), 6),
            "val_log_loss_mean": round(float(np.mean(losses)), 6),
        })
        print(f"    Ablation {ab_id} ({ab_label}): Val Acc={np.mean(accs)*100:.2f}% | Val Macro-F1={np.mean(f1s):.4f} | Val QWK={np.mean(qwks):.4f}")

    pd.DataFrame(ab_per_seed).to_csv(OUT_DIR / "ablations" / "ablations_per_seed_validation.csv", index=False)
    best_ab = sorted(ab_summary, key=lambda r: (-r["val_macro_f1_mean"], r["val_mae_mean"]))[0]
    selection_note = (
        f"Hybrid (C, 1,024-d) achieves the highest 5-seed validation Macro-F1 ({ab_summary[2]['val_macro_f1_mean']:.4f}) "
        f"and Exact Accuracy ({ab_summary[2]['val_exact_acc_mean']*100:.2f}%), beating LaBSE-only ({ab_summary[0]['val_macro_f1_mean']:.4f}) "
        f"and TF-IDF/SVD-only ({ab_summary[1]['val_macro_f1_mean']:.4f})."
        if best_ab["id"] == "C"
        else f"On validation, Ablation {best_ab['id']} ({best_ab['label']}) scored {best_ab['val_macro_f1_mean']:.4f} vs Hybrid {ab_summary[2]['val_macro_f1_mean']:.4f}; final specified Hybrid architecture (1,024-d) is evaluated on test as planned."
    )

    print("7/8 Evaluating final 5-seed Hybrid ensemble on validation & single-shot test...")
    per_seed_runs: list[dict[str, Any]] = []
    val_probs_all: list[np.ndarray] = []
    test_probs_all: list[np.ndarray] = []

    for s in SEEDS:
        m_s = unified_models[s]
        p_va = unified_val_probs[s]
        p_te = predict_probs(m_s, X_uni["test"], device)
        validate_probs(p_va, len(va_df))
        validate_probs(p_te, len(te_df))
        val_probs_all.append(p_va)
        test_probs_all.append(p_te)

        _build_pred_df(va_ids, y_va, p_va, split_label="validation", model_id=f"{MODEL_ID}_seed{s}").to_parquet(
            OUT_DIR / "predictions" / "per_seed" / f"e2_m4_seed{s}_val.parquet", index=False
        )
        _build_pred_df(te_ids, y_te, p_te, split_label="test", model_id=f"{MODEL_ID}_seed{s}").to_parquet(
            OUT_DIR / "predictions" / "per_seed" / f"e2_m4_seed{s}_test.parquet", index=False
        )

        m_va_s = compute_all_metrics(y_va, p_va.argmax(axis=1), p_va)
        m_te_s = compute_all_metrics(y_te, p_te.argmax(axis=1), p_te)
        info_s = unified_fit_infos[s]
        per_seed_runs.append({
            "seed": s,
            "best_epoch": info_s["best_epoch"],
            "stopped_epoch": info_s["stopped_epoch"],
            "best_val_macro_f1": info_s["best_val_macro_f1"],
            "val_loss_at_best_epoch": info_s["val_loss_at_best_epoch"],
            "fit_sec": info_s["fit_sec"],
            "val_exact_accuracy": m_va_s["exact_accuracy"],
            "val_macro_f1": m_va_s["macro_f1"],
            "test_exact_accuracy": m_te_s["exact_accuracy"],
            "test_adjacent_accuracy_pm1": m_te_s["adjacent_accuracy_pm1"],
            "test_three_tier_accuracy": m_te_s["three_tier_accuracy"],
            "test_macro_f1": m_te_s["macro_f1"],
            "test_ordinal_mae": m_te_s["ordinal_mae"],
            "test_qwk": m_te_s["qwk"],
            "test_log_loss": m_te_s["multiclass_log_loss"],
            "test_brier": m_te_s["multiclass_brier_score"],
            "test_ece": m_te_s["ece"],
        })

    pd.DataFrame(per_seed_runs).to_csv(OUT_DIR / "metrics" / "e2_m4_seed_summary.csv", index=False)
    (OUT_DIR / "metrics" / "training_histories.json").write_text(json.dumps(unified_histories, indent=2))
    _save_training_curves_png(unified_histories, OUT_DIR / "confusion_matrices" / "training_curves.png")

    ens_val_probs = np.mean(val_probs_all, axis=0)
    ens_test_probs = np.mean(test_probs_all, axis=0)
    validate_probs(ens_val_probs, len(va_df))
    validate_probs(ens_test_probs, len(te_df))

    ens_val_preds = ens_val_probs.argmax(axis=1)
    ens_test_preds = ens_test_probs.argmax(axis=1)

    ens_val_metrics = compute_all_metrics(y_va, ens_val_preds, ens_val_probs)
    full_test_metrics = compute_all_metrics(y_te, ens_test_preds, ens_test_probs)
    full_test_metrics["bootstrap_95_ci"] = compute_bootstrap_cis(
        y_te, ens_test_preds, ens_test_probs, n_resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED
    )

    val_pred_df = _build_pred_df(va_ids, y_va, ens_val_probs, split_label="validation", model_id=MODEL_ID)
    val_pred_df.to_parquet(OUT_DIR / "predictions" / "e2_m4_ensemble_validation_predictions.parquet", index=False)

    test_pred_df = _build_pred_df(te_ids, y_te, ens_test_probs, split_label="test", model_id=MODEL_ID)
    test_pred_df.to_parquet(OUT_DIR / "predictions" / "e2_m4_ensemble_test_predictions.parquet", index=False)
    test_pred_df.to_csv(OUT_DIR / "predictions" / "e2_m4_ensemble_test_predictions.csv", index=False)

    # Subgroup analysis: name unseen vs seen, empty product names, organic cues
    unseen_df = pd.read_parquet(NAME_UNSEEN_PARQUET_PATH, columns=["row_id"])
    unseen_ids = set(unseen_df["row_id"].astype(int).tolist())
    te_is_unseen = np.array([int(r) in unseen_ids for r in te_ids], dtype=bool)
    te_is_seen = ~te_is_unseen & ~te_empty_mask

    name_overlap_audit = json.loads(NAME_UNSEEN_AUDIT_PATH.read_text()) if NAME_UNSEEN_AUDIT_PATH.exists() else {}

    def _subset_eval(mask: np.ndarray, do_boot: bool = True) -> dict[str, Any]:
        ys = y_te[mask]
        yp = ens_test_preds[mask]
        pr = ens_test_probs[mask]
        m = compute_all_metrics(ys, yp, pr)
        if do_boot and len(ys) > 0:
            m["bootstrap_95_ci"] = compute_bootstrap_cis(ys, yp, pr, n_resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED)
        return _compact_metrics(m)

    unseen_metrics = _subset_eval(te_is_unseen, do_boot=True)
    seen_metrics = _subset_eval(te_is_seen, do_boot=True)
    empty_metrics = _subset_eval(te_empty_mask, do_boot=False)

    # Confusion matrices & reliability plot
    save_cm_png(np.array(full_test_metrics["confusion_matrix_7class_counts"]), DISPLAY_CLASSES, "E2 M4 Full Test — 7-Class CM", OUT_DIR / "confusion_matrices" / "full_test_cm_7class.png", normalize=False)
    save_cm_png(np.array(full_test_metrics["confusion_matrix_7class_counts"]), DISPLAY_CLASSES, "E2 M4 Full Test — 7-Class Normalized CM", OUT_DIR / "confusion_matrices" / "full_test_cm_7class_norm.png", normalize=True)
    save_cm_png(np.array(full_test_metrics["confusion_matrix_3tier_counts"]), TIER_DISPLAY, "E2 M4 Full Test — 3-Tier CM", OUT_DIR / "confusion_matrices" / "full_test_cm_3tier.png", normalize=False)
    _save_calibration_png(full_test_metrics["calibration_spec"]["ece_bins"], full_test_metrics["ece"], OUT_DIR / "confusion_matrices" / "full_test_calibration.png")

    save_cm_png(np.array(unseen_metrics["confusion_matrix_7class_counts"]), DISPLAY_CLASSES, "E2 M4 test_name_unseen — 7-Class CM", OUT_DIR / "confusion_matrices" / "test_name_unseen_cm_7class.png", normalize=False)
    save_cm_png(np.array(unseen_metrics["confusion_matrix_7class_counts"]), DISPLAY_CLASSES, "E2 M4 test_name_unseen — Normalized CM", OUT_DIR / "confusion_matrices" / "test_name_unseen_cm_7class_norm.png", normalize=True)
    save_cm_png(np.array(seen_metrics["confusion_matrix_7class_counts"]), DISPLAY_CLASSES, "E2 M4 test_name_seen — 7-Class CM", OUT_DIR / "confusion_matrices" / "test_name_seen_cm_7class.png", normalize=False)
    save_cm_png(np.array(seen_metrics["confusion_matrix_7class_counts"]), DISPLAY_CLASSES, "E2 M4 test_name_seen — Normalized CM", OUT_DIR / "confusion_matrices" / "test_name_seen_cm_7class_norm.png", normalize=True)

    pd.DataFrame(full_test_metrics["confusion_matrix_7class_counts"], index=DISPLAY_CLASSES, columns=DISPLAY_CLASSES).to_csv(OUT_DIR / "confusion_matrices" / "full_test_cm_7class.csv")
    pd.DataFrame(unseen_metrics["confusion_matrix_7class_counts"], index=DISPLAY_CLASSES, columns=DISPLAY_CLASSES).to_csv(OUT_DIR / "confusion_matrices" / "test_name_unseen_cm_7class.csv")
    pd.DataFrame(seen_metrics["confusion_matrix_7class_counts"], index=DISPLAY_CLASSES, columns=DISPLAY_CLASSES).to_csv(OUT_DIR / "confusion_matrices" / "test_name_seen_cm_7class.csv")
    pd.DataFrame([full_test_metrics["per_class"][c] for c in CLASSES]).to_csv(OUT_DIR / "metrics" / "per_class_metrics.csv", index=False)

    # Organic cue audit
    org_tr = np.array([has_organic_cue(t) for t in tr_texts], dtype=bool)
    org_va = np.array([has_organic_cue(t) for t in va_texts], dtype=bool)
    org_te = np.array([has_organic_cue(t) for t in te_texts], dtype=bool)
    org_analysis = {
        "cue_terms": ORGANIC_CUE_TERMS,
        "prevalence": {
            "train": {"count": int(org_tr.sum()), "pct": round(100.0 * org_tr.mean(), 4)},
            "validation": {"count": int(org_va.sum()), "pct": round(100.0 * org_va.mean(), 4)},
            "test": {"count": int(org_te.sum()), "pct": round(100.0 * org_te.mean(), 4)},
        },
        "test_present": _subset_eval(org_te, do_boot=False),
        "test_absent": _subset_eval(~org_te, do_boot=False),
    }

    print("8/8 Running paired comparisons against E1 M1, E1 M4, E2 M1, E2 M2, E2 M3...")
    comp_map: dict[str, tuple[np.ndarray, np.ndarray]] = {
        "vs_e1_m1": _load_comparator_aligned(E1_M1_PRED_PATH, te_ids),
        "vs_e1_m4": _load_e1_m4_ensemble(te_ids),
        "vs_e2_m1": _load_comparator_aligned(E2_M1_PRED_PATH, te_ids),
        "vs_e2_m2": _load_comparator_aligned(E2_M2_PRED_PATH, te_ids),
        "vs_e2_m3": _load_comparator_aligned(E2_M3_PRED_PATH, te_ids),
    }
    paired_full = {
        k: _paired_compare(y_te, ens_test_preds, ens_test_probs, ref_pred, ref_prob)
        for k, (ref_pred, ref_prob) in comp_map.items()
    }
    paired_unseen = {
        k: _paired_compare(
            y_te[te_is_unseen],
            ens_test_preds[te_is_unseen],
            ens_test_probs[te_is_unseen],
            ref_pred[te_is_unseen],
            ref_prob[te_is_unseen],
        )
        for k, (ref_pred, ref_prob) in comp_map.items()
    }
    paired_comparisons = {"full_test": paired_full, "test_name_unseen": paired_unseen}
    (OUT_DIR / "comparisons" / "paired_comparisons.json").write_text(json.dumps(paired_comparisons, indent=2))

    # Qualitative examples (on unseen test rows; anonymized row_id + normalized product name)
    qual_examples: dict[str, list[dict[str, Any]]] = {"correct_unseen": [], "incorrect_unseen": []}
    for idx in range(len(te_ids)):
        if not te_is_unseen[idx] or not te_texts[idx]:
            continue
        rec = {
            "row_id": int(te_ids[idx]),
            "product_name_normalized": te_texts[idx],
            "true_grade": ORDINAL_TO_LABEL[int(y_te[idx])],
            "predicted_grade": ORDINAL_TO_LABEL[int(ens_test_preds[idx])],
            "max_prob": round(float(ens_test_probs[idx].max()), 4),
            "organic_cue": bool(org_te[idx]),
        }
        if int(y_te[idx]) == int(ens_test_preds[idx]) and len(qual_examples["correct_unseen"]) < 6:
            qual_examples["correct_unseen"].append(rec)
        elif abs(int(y_te[idx]) - int(ens_test_preds[idx])) >= 2 and len(qual_examples["incorrect_unseen"]) < 6:
            qual_examples["incorrect_unseen"].append(rec)
        if len(qual_examples["correct_unseen"]) >= 6 and len(qual_examples["incorrect_unseen"]) >= 6:
            break

    per_seed_summary_stats = {
        k: {"mean": round(float(np.mean([r[k] for r in per_seed_runs])), 6), "std": round(float(np.std([r[k] for r in per_seed_runs], ddof=1)), 6)}
        for k in ("test_exact_accuracy", "test_adjacent_accuracy_pm1", "test_three_tier_accuracy", "test_macro_f1", "test_ordinal_mae", "test_qwk")
    }

    total_sec = round(time.perf_counter() - t_start, 2)
    rss_mb = round(peak_rss_mb(), 2)
    empty_pred_grade = ORDINAL_TO_LABEL[int(ens_test_preds[te_empty_mask][0])] if te_empty_mask.any() else "N/A"

    config_dict = {
        "experiment_id": "E2 / Model 4",
        "model_id": MODEL_ID,
        "input_column": ALLOWED_INPUT_COLUMN,
        "target_column": TARGET_COLUMN,
        "encoder_model_id": ENCODER_MODEL_ID,
        "pinned_revision": PINNED_REVISION,
        "labse_dim": EMBEDDING_DIM,
        "tfidf_svd_dim": SVD_COMPONENTS,
        "unified_input_dim": int(X_uni["train"].shape[1]),
        "hidden_dims": list(HIDDEN_DIMS),
        "selected_dropout": selected_dropout,
        "optimizer": "Adam",
        "lr": LR,
        "weight_decay": WEIGHT_DECAY,
        "batch_size": BATCH_SIZE,
        "max_epochs": MAX_EPOCHS,
        "patience": PATIENCE,
        "checkpoint_selection_metric": "validation_macro_f1",
        "loss_function": "CrossEntropyLoss (Softmax-only, no CORAL)",
        "seeds": SEEDS,
        "device": device,
        "split_hashes": split_hashes,
        "versions": {
            "python": str(platform.python_version()),
            "torch": str(torch.__version__),
            "sklearn": str(sklearn.__version__),
            "scipy": str(scipy.__version__),
            "sentence_transformers": str(sentence_transformers.__version__),
            "transformers": str(transformers.__version__),
        },
        "total_runtime_sec": total_sec,
        "peak_rss_mb": rss_mb,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    (OUT_DIR / "config_e2_m4.yaml").write_text(yaml.safe_dump(json.loads(json.dumps(config_dict)), sort_keys=False))

    summary = {
        "model_name": "E2 Model 4 — Product-Only LaBSE + TF-IDF SVD (Unified Softmax MLP · 5-Seed Ensemble)",
        "experiment_id": "E2 / Model 4",
        "split_strategy": "Strategy A (A_conservative)",
        "split_hashes": split_hashes,
        "config": config_dict,
        "labse_metadata": labse_meta,
        "tfidf_svd_metadata": svd_meta,
        "dropout_validation_search": dropout_rows,
        "ablations_validation_5seed": {
            "per_seed": ab_per_seed,
            "summary": ab_summary,
            "selection_note": selection_note,
        },
        "per_seed_runs": per_seed_runs,
        "per_seed_summary_stats": per_seed_summary_stats,
        "ensemble_validation_metrics": _compact_metrics(ens_val_metrics),
        "full_test_metrics": _compact_metrics(full_test_metrics),
        "test_name_unseen_metrics": unseen_metrics,
        "test_name_seen_metrics": seen_metrics,
        "name_overlap_audit": name_overlap_audit,
        "empty_product_name_analysis": {
            "counts": {
                "train": tr_txt_stats["total_empty_count"],
                "validation": va_txt_stats["total_empty_count"],
                "test": te_txt_stats["total_empty_count"],
            },
            "vector_diagnostics": {
                "empty_tfidf_nnz": empty_tfidf_nnz,
                "empty_svd_max_abs": empty_svd_max,
                "labse_diag": empty_labse_diag,
                "all_finite_1024": bool(np.all(np.isfinite(empty_uni_vecs))),
                "identical_across_all_empty_rows": bool(empty_uni_diff < 1e-6),
                "max_abs_diff_1024": empty_uni_diff,
            },
            "predicted_grade_for_empty": empty_pred_grade,
            "test_metrics": empty_metrics,
        },
        "organic_cue_analysis": org_analysis,
        "paired_comparisons": paired_comparisons,
        "qualitative_examples": qual_examples,
    }
    (OUT_DIR / "metrics" / "e2_m4_ensemble_validation_metrics.json").write_text(json.dumps(summary["ensemble_validation_metrics"], indent=2))
    (OUT_DIR / "metrics" / "e2_m4_ensemble_full_test_metrics.json").write_text(json.dumps(summary["full_test_metrics"], indent=2))
    (OUT_DIR / "subgroups" / "subgroups_summary.json").write_text(
        json.dumps({"test_name_unseen": unseen_metrics, "test_name_seen": seen_metrics, "empty": empty_metrics, "organic": org_analysis}, indent=2)
    )
    (OUT_DIR / "e2_m4_summary.json").write_text(json.dumps(summary, indent=2))
    (OUT_DIR / "E2_M4_REPORT.md").write_text(_build_report_md(summary))

    print(
        f"Done E2 M4 in {total_sec:.2f}s (RSS={rss_mb:.1f} MB) | "
        f"Full Test Acc={full_test_metrics['exact_accuracy']*100:.2f}%, "
        f"Unseen={unseen_metrics['exact_accuracy']*100:.2f}%, QWK={full_test_metrics['qwk']:.4f}"
    )


if __name__ == "__main__":
    main()
