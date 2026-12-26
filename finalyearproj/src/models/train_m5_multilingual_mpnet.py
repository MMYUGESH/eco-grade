"""Phase 2A — E1 / Model 5 (M5): Ingredients-Only Multilingual MPNet + MLP (Softmax-Only).

Generates chunked, resumable, split-isolated embeddings using
`sentence-transformers/paraphrase-multilingual-mpnet-base-v2` (pinned revision
`4328cf26390c98c5e3c738b4460a05b95f4911f5`) into
`finalyearproj/data/cache/m5_multilingual_mpnet/`, then trains a 7-class Softmax-only
MLP (768 -> 512 -> 256 -> 7) with CrossEntropyLoss on the approved Strategy A
(`A_conservative`) split, saving all artifacts under:
`finalyearproj/results/phase2a/e1_m5_multilingual_mpnet/`.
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
os.environ.setdefault("HF_HUB_OFFLINE", "1")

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
from sentence_transformers import SentenceTransformer
from torch.utils.data import DataLoader, TensorDataset

BASE_DIR = Path(__file__).resolve().parents[2]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.embeddings.generate_labse_embeddings import (  # noqa: E402
    sha256_file,
    sha256_row_ids,
    verify_approved_splits,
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

SPLITS_DIR = BASE_DIR / "data" / "splits"
CACHE_DIR = BASE_DIR / "data" / "cache" / "m5_multilingual_mpnet"
M1_DIR = BASE_DIR / "results" / "phase2a" / "e1_m1_ingredients"
M2_DIR = BASE_DIR / "results" / "phase2a" / "e1_m2_labse_coral"
XGB_DIR = BASE_DIR / "results" / "phase2a" / "e1_xgboost_baseline"
M3B_DIR = BASE_DIR / "results" / "phase2a" / "e1_m3b_ordinal_xgboost"
M4_DIR = BASE_DIR / "results" / "phase2a" / "e1_m4_labse_softmax"
OUT_DIR = BASE_DIR / "results" / "phase2a" / "e1_m5_multilingual_mpnet"

MODEL_ID = "M5_Multilingual_MPNet_Softmax"
ENCODER_NAME = "paraphrase-multilingual-mpnet-base-v2"
ENCODER_MODEL_ID = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
PINNED_REVISION = "4328cf26390c98c5e3c738b4460a05b95f4911f5"
TOKENIZER_CLASS = "XLMRobertaTokenizerFast"
EMBEDDING_DIM = 768
MAX_SEQ_LENGTH = 128  # Verified native sentence_bert_config.json & tokenizer_config.json limit
NORMALIZE_EMBEDDINGS = True
TEXT_FIELD = "ingredients_normalized"
CHUNK_SIZE = 1000
EMB_BATCH_SIZE = 64

DROPOUT_GRID = [0.2, 0.4]
SEEDS = [0, 1, 2, 3, 4]
LR = 1e-3
WEIGHT_DECAY = 1e-4
BATCH_SIZE = 256
MAX_EPOCHS = 100
PATIENCE = 10
BOOTSTRAP_RESAMPLES = 1000
BOOTSTRAP_SEED = 42
MAX_ESTIMATED_TOTAL_SEC = 2 * 3600


class MPNetSoftmaxMLP(nn.Module):
    """MLP trunk (768 -> 512 -> 256) with 7-class Softmax classification head only."""

    def __init__(
        self,
        in_dim: int = 768,
        hidden: tuple[int, int] = (512, 256),
        dropout: float = 0.2,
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


def _peak_rss_mb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return float(rss) / (1024.0 * 1024.0)
    return float(rss) / 1024.0


def _is_valid_m5_cache(split_name: str, split_info: dict[str, Any]) -> tuple[bool, dict[str, Any] | None]:
    npy_path = CACHE_DIR / f"{split_name}.npy"
    man_path = CACHE_DIR / f"{split_name}_manifest.json"
    if not (npy_path.exists() and man_path.exists()):
        return False, None
    try:
        man = json.loads(man_path.read_text())
    except Exception:
        return False, None

    checks = [
        man.get("encoder_model_id") == ENCODER_MODEL_ID,
        man.get("pinned_revision") == PINNED_REVISION,
        man.get("embedding_dim") == EMBEDDING_DIM,
        man.get("max_seq_length") == MAX_SEQ_LENGTH,
        man.get("text_field") == TEXT_FIELD,
        man.get("normalize_embeddings") is NORMALIZE_EMBEDDINGS,
        man.get("split_name") == split_name,
        man.get("row_count") == split_info["row_count"],
        man.get("row_ids_sha256") == split_info["row_ids_sha256"],
        man.get("split_parquet_sha256") == split_info["sha256"],
    ]
    if not all(checks):
        return False, None
    if sha256_file(npy_path) != man.get("embedding_file_sha256"):
        return False, None
    arr = np.load(npy_path, mmap_mode="r")
    if arr.shape != (split_info["row_count"], EMBEDDING_DIM) or not np.all(np.isfinite(arr)):
        return False, None
    return True, man


def _ensure_m5_embeddings(split_infos: dict[str, dict[str, Any]], device: str) -> dict[str, dict[str, Any]]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    manifests: dict[str, dict[str, Any]] = {}
    encoder: SentenceTransformer | None = None

    for split_name in ("train", "validation", "test"):
        sinfo = split_infos[split_name]
        valid, man = _is_valid_m5_cache(split_name, sinfo)
        if valid and man is not None:
            manifests[split_name] = {**man, "loaded_from_cache": True}
            print(f"    [{split_name}] Reused verified M5 cache ({sinfo['row_count']:,} x {EMBEDDING_DIM}).")
            continue

        if encoder is None:
            print(f"    Loading frozen {ENCODER_MODEL_ID} (rev={PINNED_REVISION[:12]}) on {device}...")
            encoder = SentenceTransformer(
                ENCODER_MODEL_ID,
                device=device,
                local_files_only=True,
            )
            encoder.eval()
            for p in encoder.parameters():
                p.requires_grad = False
            assert int(encoder.get_sentence_embedding_dimension()) == EMBEDDING_DIM
            assert int(encoder.max_seq_length) == MAX_SEQ_LENGTH

        texts: list[str] = sinfo["texts"]
        n = len(texts)
        chunks_dir = CACHE_DIR / f"{split_name}_chunks"
        chunks_dir.mkdir(parents=True, exist_ok=True)

        t0 = time.perf_counter()
        parts: list[np.ndarray] = []
        with torch.inference_mode():
            for start in range(0, n, CHUNK_SIZE):
                end = min(start + CHUNK_SIZE, n)
                chunk_file = chunks_dir / f"chunk_{start:06d}_{end:06d}.npy"
                if chunk_file.exists():
                    arr = np.load(chunk_file)
                    if arr.shape == (end - start, EMBEDDING_DIM):
                        parts.append(arr)
                        continue
                emb = encoder.encode(
                    texts[start:end],
                    batch_size=EMB_BATCH_SIZE,
                    normalize_embeddings=NORMALIZE_EMBEDDINGS,
                    convert_to_numpy=True,
                    show_progress_bar=False,
                ).astype(np.float32)
                np.save(chunk_file, emb)
                parts.append(emb)
                if (end % 5000 == 0) or (end == n):
                    print(f"    [{split_name}] encoded {end:,} / {n:,} ({time.perf_counter() - t0:.1f}s)")

        full = np.vstack(parts).astype(np.float32)
        assert full.shape == (n, EMBEDDING_DIM)
        assert bool(np.all(np.isfinite(full)))

        npy_path = CACHE_DIR / f"{split_name}.npy"
        np.save(npy_path, full)
        dur = time.perf_counter() - t0
        manifest = {
            "encoder_name": ENCODER_NAME,
            "encoder_model_id": ENCODER_MODEL_ID,
            "pinned_revision": PINNED_REVISION,
            "tokenizer_class": type(encoder.tokenizer).__name__,
            "embedding_dim": EMBEDDING_DIM,
            "max_seq_length": MAX_SEQ_LENGTH,
            "text_field": TEXT_FIELD,
            "text_preprocessing": "Unicode preserved; fillna(''); no ASCII stripping or translation",
            "normalize_embeddings": NORMALIZE_EMBEDDINGS,
            "dtype": "float32",
            "split_name": split_name,
            "row_count": n,
            "row_ids_sha256": sinfo["row_ids_sha256"],
            "split_parquet_sha256": sinfo["sha256"],
            "embedding_file_sha256": sha256_file(npy_path),
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "device_used": device,
            "generation_duration_sec": round(dur, 3),
            "software_versions": {
                "sentence_transformers": sentence_transformers.__version__,
                "transformers": transformers.__version__,
                "torch": torch.__version__,
            },
            "loaded_from_cache": False,
        }
        (CACHE_DIR / f"{split_name}_manifest.json").write_text(json.dumps(manifest, indent=2))
        manifests[split_name] = manifest

    return manifests


@torch.no_grad()
def _predict_probs(model: MPNetSoftmaxMLP, X: np.ndarray, device: str) -> np.ndarray:
    model.eval()
    loader = DataLoader(TensorDataset(torch.from_numpy(X)), batch_size=512, shuffle=False)
    probs: list[np.ndarray] = []
    for (xb,) in loader:
        logits = model(xb.to(device))
        probs.append(F.softmax(logits, dim=-1).cpu().numpy())
    return np.vstack(probs).astype(np.float64)


def _train_one_run(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    *,
    dropout: float,
    seed: int,
    device: str,
) -> tuple[MPNetSoftmaxMLP, dict[str, Any]]:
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

    model = MPNetSoftmaxMLP(in_dim=X_tr.shape[1], hidden=(512, 256), dropout=dropout, num_classes=7).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    best_val_loss = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    stale = 0
    train_losses: list[float] = []
    val_losses: list[float] = []

    t0 = time.perf_counter()
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        tr_loss_sum = 0.0
        n_tr = 0
        for xb, yb in tr_loader:
            xb, yb = xb.to(device), yb.to(device)
            loss = F.cross_entropy(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tr_loss_sum += float(loss.item()) * len(yb)
            n_tr += len(yb)

        model.eval()
        va_loss_sum = 0.0
        n_va = 0
        with torch.no_grad():
            for xb, yb in va_loader:
                xb, yb = xb.to(device), yb.to(device)
                loss = F.cross_entropy(model(xb), yb)
                va_loss_sum += float(loss.item()) * len(yb)
                n_va += len(yb)

        tr_loss = tr_loss_sum / n_tr
        va_loss = va_loss_sum / n_va
        train_losses.append(tr_loss)
        val_losses.append(va_loss)

        if va_loss < best_val_loss - 1e-6:
            best_val_loss = va_loss
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= PATIENCE:
                break

    duration = time.perf_counter() - t0
    assert best_state is not None
    model.load_state_dict(best_state)
    return model, {
        "seed": seed,
        "dropout": dropout,
        "best_epoch": best_epoch,
        "stopped_epoch": epoch,
        "best_val_loss": round(best_val_loss, 6),
        "training_duration_sec": round(duration, 3),
        "train_losses": train_losses,
        "val_losses": val_losses,
    }


def _verify_probs(p: np.ndarray, label: str, n_rows: int) -> None:
    if p.shape != (n_rows, 7):
        raise RuntimeError(f"{label} prob shape {p.shape} != ({n_rows}, 7)")
    if not np.all(np.isfinite(p)) or np.any(p < 0.0) or np.any(p > 1.0):
        raise RuntimeError(f"{label} invalid probabilities")
    if not np.allclose(p.sum(axis=1), 1.0, atol=1e-5):
        raise RuntimeError(f"{label} probability row sums do not sum to 1")


def _build_pred_df(row_ids: np.ndarray, y_true: np.ndarray, y_prob: np.ndarray, seed: int) -> pd.DataFrame:
    y_pred = y_prob.argmax(axis=1)
    data: dict[str, Any] = {
        "row_id": row_ids.astype(np.int64),
        "true_grade": [ORDINAL_TO_LABEL[int(i)] for i in y_true],
        "predicted_grade": [ORDINAL_TO_LABEL[int(i)] for i in y_pred],
        "predicted_ordinal_class": y_pred.astype(int),
    }
    for idx, cls_lbl in enumerate(CLASSES):
        data[f"prob_{cls_lbl.replace('-', '_')}"] = y_prob[:, idx]
    data["max_prob"] = y_prob.max(axis=1)
    data["seed"] = int(seed)
    data["model_id"] = MODEL_ID
    return pd.DataFrame(data)


def _save_cm_png(cm: np.ndarray, labels: list[str], title: str, out_path: Path, *, normalize: bool = False) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 5.8) if len(labels) == 7 else (5.2, 4.4))
    data = cm.astype(np.float64)
    if normalize:
        rs = data.sum(axis=1, keepdims=True)
        data = np.divide(data, np.where(rs == 0, 1.0, rs))
    im = ax.imshow(data, cmap="Blues", aspect="auto")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    thresh = data.max() / 2.0 if data.size else 0.5
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            txt = f"{data[i, j]*100:.1f}%" if normalize else f"{int(cm[i, j]):,}"
            ax.text(
                j, i, txt,
                ha="center", va="center",
                color="white" if data[i, j] > thresh else "black",
                fontsize=8 if len(labels) == 7 else 9,
            )
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _save_per_class_plot(metrics_dict: dict[str, Any], out_path: Path) -> None:
    per_cls = metrics_dict["per_class"]
    labels = [per_cls[c]["display"] for c in CLASSES]
    prec = [per_cls[c]["precision"] for c in CLASSES]
    rec = [per_cls[c]["recall"] for c in CLASSES]
    f1 = [per_cls[c]["f1"] for c in CLASSES]
    x = np.arange(len(labels))
    w = 0.25
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    ax.bar(x - w, prec, width=w, label="Precision")
    ax.bar(x, rec, width=w, label="Recall")
    ax.bar(x + w, f1, width=w, label="F1")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("Score")
    ax.set_title("M5 Multilingual MPNet + MLP Softmax-Only (Seed 0 Test) — Per-Class Precision, Recall, F1")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _save_calibration_plot(metrics_dict: dict[str, Any], out_path: Path) -> None:
    bins = metrics_dict["calibration_spec"]["ece_bins"]
    confs = [b["mean_confidence"] for b in bins if b["count"] > 0]
    accs = [b["accuracy"] for b in bins if b["count"] > 0]
    counts = [b["count"] for b in bins if b["count"] > 0]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.8, 6.4), gridspec_kw={"height_ratios": [3, 1]}, sharex=True)
    ax1.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
    ax1.plot(confs, accs, "o-", label=f"M5 MPNet Softmax (ECE={metrics_dict['ece']:.4f})")
    ax1.set_ylabel("Observed Accuracy")
    ax1.set_ylim(0.0, 1.0)
    ax1.set_xlim(0.0, 1.0)
    ax1.set_title("M5 Multilingual MPNet + MLP (Seed 0 Test) — Reliability Diagram (10 Bins)")
    ax1.legend()
    ax1.grid(alpha=0.3)
    centers = [(b["lower"] + b["upper"]) / 2.0 for b in bins if b["count"] > 0]
    ax2.bar(centers, counts, width=0.08, alpha=0.75)
    ax2.set_xlabel("Mean Predicted Confidence")
    ax2.set_ylabel("Count")
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _save_confidence_dist(y_prob: np.ndarray, out_path: Path) -> None:
    max_p = y_prob.max(axis=1)
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    ax.hist(max_p, bins=25, range=(0.0, 1.0), color="#10b981", edgecolor="white", alpha=0.85)
    ax.set_xlabel("Maximum Predicted Probability")
    ax.set_ylabel("Test Samples")
    ax.set_title("M5 Multilingual MPNet + MLP (Seed 0 Test) — Prediction Confidence Distribution")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _save_loss_curves(seed_histories: list[dict[str, Any]], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    for h in seed_histories:
        s = h["seed"]
        epochs = np.arange(1, len(h["val_losses"]) + 1)
        if s == 0:
            ax.plot(epochs, h["train_losses"], "--", alpha=0.75, label="Seed 0 Train CE")
            ax.plot(epochs, h["val_losses"], "-", linewidth=2.0, label="Seed 0 Val CE")
        else:
            ax.plot(epochs, h["val_losses"], "-", alpha=0.45, label=f"Seed {s} Val CE")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.set_title("M5 Multilingual MPNet + MLP Softmax-Only — Training & Validation Loss Curves")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    t_total_start = time.perf_counter()

    for sub in (
        "hyperparameter_search",
        "embeddings",
        "metrics",
        "plots",
        "predictions/validation",
        "predictions/test",
        "confusion_matrices",
    ):
        (OUT_DIR / sub).mkdir(parents=True, exist_ok=True)
    for s in SEEDS:
        (OUT_DIR / "checkpoints" / f"seed_{s}").mkdir(parents=True, exist_ok=True)

    print("1/6 Verifying approved Strategy A splits & generating/verifying M5 MPNet embeddings...")
    split_infos = verify_approved_splits()
    device = _select_device()
    emb_manifests = _ensure_m5_embeddings(split_infos, device=device)
    (OUT_DIR / "embeddings" / "embedding_generation_log.json").write_text(json.dumps(emb_manifests, indent=2))

    tr_df = pd.read_parquet(SPLITS_DIR / "train.parquet", columns=["row_id", "ingredients_normalized", "environmental_score_grade"])
    va_df = pd.read_parquet(SPLITS_DIR / "validation.parquet", columns=["row_id", "ingredients_normalized", "environmental_score_grade"])
    te_df = pd.read_parquet(SPLITS_DIR / "test.parquet", columns=["row_id", "ingredients_normalized", "environmental_score_grade"])

    empty_stats = {}
    for name, df in [("train", tr_df), ("validation", va_df), ("test", te_df)]:
        cnt = int((df["ingredients_normalized"].fillna("").astype(str).str.strip() == "").sum())
        empty_stats[name] = {"count": cnt, "pct": round(cnt / len(df) * 100.0, 4), "total": len(df)}

    t_load = time.perf_counter()
    X_tr = np.load(CACHE_DIR / "train.npy").astype(np.float32)
    X_va = np.load(CACHE_DIR / "validation.npy").astype(np.float32)
    X_te = np.load(CACHE_DIR / "test.npy").astype(np.float32)
    cache_load_sec = time.perf_counter() - t_load

    assert X_tr.shape == (len(tr_df), EMBEDDING_DIM)
    assert X_va.shape == (len(va_df), EMBEDDING_DIM)
    assert X_te.shape == (len(te_df), EMBEDDING_DIM)
    assert bool(np.all(np.isfinite(X_tr)) and np.all(np.isfinite(X_va)) and np.all(np.isfinite(X_te)))

    y_tr = labels_to_ordinal(tr_df["environmental_score_grade"].values)
    y_va = labels_to_ordinal(va_df["environmental_score_grade"].values)
    y_te = labels_to_ordinal(te_df["environmental_score_grade"].values)

    print(f"    Embeddings loaded in {cache_load_sec:.2f}s | device={device}")
    print(f"2/6 Running Seed-0 dropout selection (grid={DROPOUT_GRID})...")
    val_cand_rows: list[dict[str, Any]] = []
    for dp in DROPOUT_GRID:
        model, fit_info = _train_one_run(X_tr, y_tr, X_va, y_va, dropout=dp, seed=0, device=device)
        p_va = _predict_probs(model, X_va, device)
        _verify_probs(p_va, f"dp_{dp}_val", len(va_df))
        m_va = compute_all_metrics(y_va, p_va.argmax(axis=1), p_va)
        val_cand_rows.append({
            "dropout": dp,
            "best_epoch": fit_info["best_epoch"],
            "stopped_epoch": fit_info["stopped_epoch"],
            "best_val_loss": fit_info["best_val_loss"],
            "val_exact_accuracy": m_va["exact_accuracy"],
            "val_adjacent_accuracy_pm1": m_va["adjacent_accuracy_pm1"],
            "val_three_tier_accuracy": m_va["three_tier_accuracy"],
            "val_macro_f1": m_va["macro_f1"],
            "val_ordinal_mae": m_va["ordinal_mae"],
            "val_qwk": m_va["qwk"],
            "val_log_loss": m_va["multiclass_log_loss"],
            "training_duration_sec": fit_info["training_duration_sec"],
        })
        print(
            f"    dropout={dp} | best_ep={fit_info['best_epoch']} | val_loss={fit_info['best_val_loss']:.4f} | "
            f"val_acc={m_va['exact_accuracy']:.4f} | val_macro_f1={m_va['macro_f1']:.4f} | mae={m_va['ordinal_mae']:.4f}"
        )

    pd.DataFrame(val_cand_rows).to_csv(OUT_DIR / "hyperparameter_search" / "m5_validation_results.csv", index=False)
    best_cand = sorted(val_cand_rows, key=lambda r: (-r["val_macro_f1"], r["val_ordinal_mae"], r["val_log_loss"]))[0]
    frozen_dropout = float(best_cand["dropout"])
    print(f"3/6 Frozen dropout={frozen_dropout} | Running 5-seed final training (seeds={SEEDS})...")

    seed_logs: list[dict[str, Any]] = []
    seed_histories: list[dict[str, Any]] = []
    val_metrics_by_seed: dict[int, dict[str, Any]] = {}
    test_metrics_by_seed: dict[int, dict[str, Any]] = {}
    seed0_test_probs: np.ndarray | None = None
    t_five_start = time.perf_counter()

    for s in SEEDS:
        model, fit_info = _train_one_run(X_tr, y_tr, X_va, y_va, dropout=frozen_dropout, seed=s, device=device)
        seed_histories.append({
            "seed": s,
            "train_losses": fit_info.pop("train_losses"),
            "val_losses": fit_info.pop("val_losses"),
        })

        ckpt_dir = OUT_DIR / "checkpoints" / f"seed_{s}"
        torch.save(model.state_dict(), ckpt_dir / "model.pt")
        (ckpt_dir / "checkpoint_meta.json").write_text(json.dumps({
            **fit_info,
            "in_dim": EMBEDDING_DIM,
            "hidden": [512, 256],
            "num_classes": 7,
        }, indent=2))

        t_iv = time.perf_counter()
        p_va = _predict_probs(model, X_va, device)
        va_inf_sec = time.perf_counter() - t_iv

        t_it = time.perf_counter()
        p_te = _predict_probs(model, X_te, device)
        te_inf_sec = time.perf_counter() - t_it

        _verify_probs(p_va, f"seed_{s}_val", len(va_df))
        _verify_probs(p_te, f"seed_{s}_test", len(te_df))

        va_df_pred = _build_pred_df(va_df["row_id"].values, y_va, p_va, seed=s)
        te_df_pred = _build_pred_df(te_df["row_id"].values, y_te, p_te, seed=s)
        va_df_pred.to_parquet(OUT_DIR / "predictions" / "validation" / f"m5_seed{s}.parquet", index=False)
        te_df_pred.to_parquet(OUT_DIR / "predictions" / "test" / f"m5_seed{s}.parquet", index=False)

        vm = compute_all_metrics(y_va, p_va.argmax(axis=1), p_va)
        tm = compute_all_metrics(y_te, p_te.argmax(axis=1), p_te)
        val_metrics_by_seed[s] = vm
        test_metrics_by_seed[s] = tm

        if s == 0:
            seed0_test_probs = p_te
            va_df_pred.to_parquet(OUT_DIR / "predictions" / "m5_validation_predictions.parquet", index=False)
            te_df_pred.to_parquet(OUT_DIR / "predictions" / "m5_test_predictions.parquet", index=False)

        seed_logs.append({
            **fit_info,
            "val_inf_sec": round(va_inf_sec, 3),
            "test_inf_sec": round(te_inf_sec, 3),
            "test_exact_accuracy": tm["exact_accuracy"],
            "test_adjacent_accuracy_pm1": tm["adjacent_accuracy_pm1"],
            "test_three_tier_accuracy": tm["three_tier_accuracy"],
            "test_macro_f1": tm["macro_f1"],
            "test_ordinal_mae": tm["ordinal_mae"],
            "test_qwk": tm["qwk"],
            "test_multiclass_log_loss": tm["multiclass_log_loss"],
            "test_ece": tm["ece"],
        })
        print(
            f"    seed={s} | ep={fit_info['best_epoch']:2d} | test_acc={tm['exact_accuracy']*100:.2f}% | "
            f"adj={tm['adjacent_accuracy_pm1']*100:.2f}% | macro_f1={tm['macro_f1']:.4f} | "
            f"qwk={tm['qwk']:.4f} ({fit_info['training_duration_sec']:.1f}s)"
        )

    five_seed_sec = time.perf_counter() - t_five_start

    print("4/6 Computing Seed-0 bootstrap CIs, 5-seed summary, and plots...")
    summary_keys = [
        "exact_accuracy",
        "adjacent_accuracy_pm1",
        "three_tier_accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_precision",
        "weighted_recall",
        "weighted_f1",
        "three_tier_macro_f1",
        "ordinal_mae",
        "off_by_2_or_more_pct",
        "qwk",
        "multiclass_log_loss",
        "multiclass_brier_score",
        "ece",
    ]
    five_seed_summary: dict[str, dict[str, float]] = {}
    for k in summary_keys:
        vals = np.array([test_metrics_by_seed[s][k] for s in SEEDS], dtype=np.float64)
        five_seed_summary[k] = {"mean": float(vals.mean()), "std": float(vals.std(ddof=1))}

    assert seed0_test_probs is not None
    bootstrap_cis = compute_bootstrap_cis(
        y_te, seed0_test_probs.argmax(axis=1), seed0_test_probs, n_resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED
    )
    (OUT_DIR / "metrics" / "bootstrap_cis.json").write_text(json.dumps(bootstrap_cis, indent=2))
    pd.DataFrame(seed_logs).to_csv(OUT_DIR / "metrics" / "m5_seed_summary.csv", index=False)

    s0_test = test_metrics_by_seed[0]
    (OUT_DIR / "metrics" / "m5_validation_metrics.json").write_text(
        json.dumps({"seed_0_full": val_metrics_by_seed[0], "per_seed": {str(k): v for k, v in val_metrics_by_seed.items()}}, indent=2)
    )
    (OUT_DIR / "metrics" / "m5_test_metrics.json").write_text(
        json.dumps(
            {
                "five_seed_summary": five_seed_summary,
                "seed_0_full": s0_test,
                "bootstrap_95_cis_seed_0": bootstrap_cis,
                "per_seed": {str(k): v for k, v in test_metrics_by_seed.items()},
            },
            indent=2,
        )
    )

    pc_rows = [{"grade": c, **s0_test["per_class"][c]} for c in CLASSES]
    pd.DataFrame(pc_rows).to_csv(OUT_DIR / "per_class_metrics.csv", index=False)

    cm7 = np.array(s0_test["confusion_matrix_7class_counts"], dtype=int)
    cm7_norm = np.array(s0_test["confusion_matrix_7class_normalized"], dtype=np.float64)
    cm3 = np.array(s0_test["confusion_matrix_3tier_counts"], dtype=int)
    pd.DataFrame(cm7, index=DISPLAY_CLASSES, columns=DISPLAY_CLASSES).to_csv(OUT_DIR / "confusion_matrices" / "m5_test_7class_counts.csv")
    pd.DataFrame(cm7_norm, index=DISPLAY_CLASSES, columns=DISPLAY_CLASSES).to_csv(OUT_DIR / "confusion_matrices" / "m5_test_7class_normalized.csv")
    pd.DataFrame(cm3, index=TIER_DISPLAY, columns=TIER_DISPLAY).to_csv(OUT_DIR / "confusion_matrices" / "m5_test_3tier.csv")

    _save_cm_png(cm7, DISPLAY_CLASSES, "M5 Multilingual MPNet (Seed 0 Test) — 7-Class Counts", OUT_DIR / "confusion_matrices" / "m5_test_7class.png", normalize=False)
    _save_cm_png(cm7, DISPLAY_CLASSES, "M5 Multilingual MPNet (Seed 0 Test) — 7-Class Normalized", OUT_DIR / "confusion_matrices" / "m5_test_7class_normalized.png", normalize=True)
    _save_cm_png(cm3, TIER_DISPLAY, "M5 Multilingual MPNet (Seed 0 Test) — 3-Tier Counts", OUT_DIR / "confusion_matrices" / "m5_test_3tier.png", normalize=False)
    _save_per_class_plot(s0_test, OUT_DIR / "plots" / "per_class_performance.png")
    _save_calibration_plot(s0_test, OUT_DIR / "plots" / "calibration_plot.png")
    _save_confidence_dist(seed0_test_probs, OUT_DIR / "plots" / "confidence_distribution.png")
    _save_loss_curves(seed_histories, OUT_DIR / "plots" / "loss_curves.png")

    cfg = {
        "experiment_id": "E1_M5_MultilingualMPNet_SoftmaxOnly",
        "model_id": MODEL_ID,
        "split_strategy": "A_conservative",
        "split_hashes": {k: v["sha256"] for k, v in split_infos.items()},
        "input_feature": "ingredients_normalized",
        "encoder": {
            "model_id": ENCODER_MODEL_ID,
            "pinned_revision": PINNED_REVISION,
            "tokenizer_class": TOKENIZER_CLASS,
            "embedding_dim": EMBEDDING_DIM,
            "max_seq_length": MAX_SEQ_LENGTH,
            "max_seq_length_note": "Verified native sentence_bert_config.json & tokenizer_config.json limit (128 vs LaBSE 256)",
            "normalize_embeddings": True,
            "frozen": True,
        },
        "architecture": {
            "layers": [768, 512, 256, 7],
            "activation": "ReLU",
            "head": "7-class Softmax only (CrossEntropyLoss)",
            "coral_or_ordinal_loss": False,
        },
        "training": {
            "optimizer": "Adam",
            "lr": LR,
            "weight_decay": WEIGHT_DECAY,
            "batch_size": BATCH_SIZE,
            "max_epochs": MAX_EPOCHS,
            "patience": PATIENCE,
            "selected_dropout": frozen_dropout,
            "seeds": SEEDS,
            "device": device,
        },
    }
    (OUT_DIR / "config_m5.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

    total_exec_sec = time.perf_counter() - t_total_start
    peak_rss = _peak_rss_mb()

    training_log = {
        "environment": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "torch": torch.__version__,
            "sentence_transformers": sentence_transformers.__version__,
            "transformers": transformers.__version__,
            "scikit_learn": sklearn.__version__,
            "scipy": scipy.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "device": device,
        },
        "split_hashes_verified": {k: v["sha256"] for k, v in split_infos.items()},
        "empty_ingredients": empty_stats,
        "embedding_cache": {
            "cache_dir": str(CACHE_DIR),
            "cache_load_sec": round(cache_load_sec, 3),
            "manifests": emb_manifests,
            "shapes": {"train": list(X_tr.shape), "validation": list(X_va.shape), "test": list(X_te.shape)},
            "dtype": str(X_tr.dtype),
        },
        "dropout_selection": {"grid": DROPOUT_GRID, "selected_dropout": frozen_dropout, "candidates": val_cand_rows},
        "five_seed_runs": seed_logs,
        "five_seed_summary": five_seed_summary,
        "explainability_limitation": "Multilingual MPNet embeddings are dense 768-d representations; TF-IDF-style token importance is not applicable.",
        "selective_prediction": {"available_in_prior_models": False, "note": "No prior completed model includes selective prediction."},
        "timings_sec": {
            "embedding_gen_total_sec": round(sum(m["generation_duration_sec"] for m in emb_manifests.values()), 3),
            "cache_load_sec": round(cache_load_sec, 3),
            "five_seed_total_sec": round(five_seed_sec, 3),
            "total_execution_sec": round(total_exec_sec, 3),
        },
        "peak_rss_mb": round(peak_rss, 2),
    }
    (OUT_DIR / "training_log.json").write_text(json.dumps(training_log, indent=2))

    print("5/6 Writing 6-model comparison report and final Markdown report...")
    m1_test = json.loads((M1_DIR / "metrics" / "m1_test_metrics.json").read_text())
    m2_test = json.loads((M2_DIR / "metrics" / "m2_test_metrics.json").read_text())
    xgb_test = json.loads((XGB_DIR / "metrics" / "xgb_test_metrics.json").read_text())
    m3b_test = json.loads((M3B_DIR / "metrics" / "m3b_test_metrics.json").read_text())
    m4_test = json.loads((M4_DIR / "metrics" / "m4_test_metrics.json").read_text())

    m2_blend = m2_test["blend"]["five_seed_summary"]
    xgb_5s = xgb_test["five_seed_summary"]
    m3b_5s = m3b_test["five_seed_summary"]
    m4_5s = m4_test["five_seed_summary"]

    def _ms(s: dict[str, dict[str, float]], k: str, pct: bool = False) -> str:
        m, sd = s[k]["mean"], s[k]["std"]
        return f"{m*100:.2f}% ± {sd*100:.2f}%" if pct else f"{m:.4f} ± {sd:.4f}"

    comp_lines = [
        "# Phase 2A — E1 Complete 6-Model Comparison: M1, M2, XGBoostBaseline, M3b, M4, M5",
        "",
        "| Metric (Test, 6,826 rows) | M1 (Seed 0) | M2 Blend (5-Seed) | XGBBaseline (5-Seed) | M3b Ordinal (5-Seed) | M4 LaBSE Softmax (5-Seed) | M5 MPNet Softmax (5-Seed) | M5 (Seed 0 + 95% CI) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        f"| Exact Accuracy | {m1_test['exact_accuracy']*100:.2f}% | {_ms(m2_blend, 'exact_accuracy', True)} | {_ms(xgb_5s, 'exact_accuracy', True)} | {_ms(m3b_5s, 'exact_accuracy', True)} | {_ms(m4_5s, 'exact_accuracy', True)} | {_ms(five_seed_summary, 'exact_accuracy', True)} | {s0_test['exact_accuracy']*100:.2f}% [{bootstrap_cis['exact_accuracy']['ci_95_low']*100:.2f}%, {bootstrap_cis['exact_accuracy']['ci_95_high']*100:.2f}%] |",
        f"| Adjacent Accuracy (±1) | {m1_test['adjacent_accuracy_pm1']*100:.2f}% | {_ms(m2_blend, 'adjacent_accuracy_pm1', True)} | {_ms(xgb_5s, 'adjacent_accuracy_pm1', True)} | {_ms(m3b_5s, 'adjacent_accuracy_pm1', True)} | {_ms(m4_5s, 'adjacent_accuracy_pm1', True)} | {_ms(five_seed_summary, 'adjacent_accuracy_pm1', True)} | {s0_test['adjacent_accuracy_pm1']*100:.2f}% [{bootstrap_cis['adjacent_accuracy_pm1']['ci_95_low']*100:.2f}%, {bootstrap_cis['adjacent_accuracy_pm1']['ci_95_high']*100:.2f}%] |",
        f"| Three-Tier Accuracy | {m1_test['three_tier_accuracy']*100:.2f}% | {_ms(m2_blend, 'three_tier_accuracy', True)} | {_ms(xgb_5s, 'three_tier_accuracy', True)} | {_ms(m3b_5s, 'three_tier_accuracy', True)} | {_ms(m4_5s, 'three_tier_accuracy', True)} | {_ms(five_seed_summary, 'three_tier_accuracy', True)} | {s0_test['three_tier_accuracy']*100:.2f}% [{bootstrap_cis['three_tier_accuracy']['ci_95_low']*100:.2f}%, {bootstrap_cis['three_tier_accuracy']['ci_95_high']*100:.2f}%] |",
        f"| Macro-F1 | {m1_test['macro_f1']:.4f} | {_ms(m2_blend, 'macro_f1')} | {_ms(xgb_5s, 'macro_f1')} | {_ms(m3b_5s, 'macro_f1')} | {_ms(m4_5s, 'macro_f1')} | {_ms(five_seed_summary, 'macro_f1')} | {s0_test['macro_f1']:.4f} [{bootstrap_cis['macro_f1']['ci_95_low']:.4f}, {bootstrap_cis['macro_f1']['ci_95_high']:.4f}] |",
        f"| Weighted-F1 | {m1_test['weighted_f1']:.4f} | {_ms(m2_blend, 'weighted_f1')} | {_ms(xgb_5s, 'weighted_f1')} | {_ms(m3b_5s, 'weighted_f1')} | {_ms(m4_5s, 'weighted_f1')} | {_ms(five_seed_summary, 'weighted_f1')} | {s0_test['weighted_f1']:.4f} |",
        f"| Ordinal MAE | {m1_test['ordinal_mae']:.4f} | {_ms(m2_blend, 'ordinal_mae')} | {_ms(xgb_5s, 'ordinal_mae')} | {_ms(m3b_5s, 'ordinal_mae')} | {_ms(m4_5s, 'ordinal_mae')} | {_ms(five_seed_summary, 'ordinal_mae')} | {s0_test['ordinal_mae']:.4f} [{bootstrap_cis['ordinal_mae']['ci_95_low']:.4f}, {bootstrap_cis['ordinal_mae']['ci_95_high']:.4f}] |",
        f"| QWK | {m1_test['qwk']:.4f} | {_ms(m2_blend, 'qwk')} | {_ms(xgb_5s, 'qwk')} | {_ms(m3b_5s, 'qwk')} | {_ms(m4_5s, 'qwk')} | {_ms(five_seed_summary, 'qwk')} | {s0_test['qwk']:.4f} |",
        f"| Off-by-≥2 Rate | {m1_test['off_by_2_or_more_pct']:.2f}% | {m2_blend['off_by_2_or_more_pct']['mean']:.2f}% ± {m2_blend['off_by_2_or_more_pct']['std']:.2f}% | {xgb_5s['off_by_2_or_more_pct']['mean']:.2f}% ± {xgb_5s['off_by_2_or_more_pct']['std']:.2f}% | {m3b_5s['off_by_2_or_more_pct']['mean']:.2f}% ± {m3b_5s['off_by_2_or_more_pct']['std']:.2f}% | {m4_5s['off_by_2_or_more_pct']['mean']:.2f}% ± {m4_5s['off_by_2_or_more_pct']['std']:.2f}% | {five_seed_summary['off_by_2_or_more_pct']['mean']:.2f}% ± {five_seed_summary['off_by_2_or_more_pct']['std']:.2f}% | {s0_test['off_by_2_or_more_pct']:.2f}% |",
        f"| Log Loss | {m1_test['multiclass_log_loss']:.4f} | {_ms(m2_blend, 'multiclass_log_loss')} | {_ms(xgb_5s, 'multiclass_log_loss')} | {_ms(m3b_5s, 'multiclass_log_loss')} | {_ms(m4_5s, 'multiclass_log_loss')} | {_ms(five_seed_summary, 'multiclass_log_loss')} | {s0_test['multiclass_log_loss']:.4f} [{bootstrap_cis['multiclass_log_loss']['ci_95_low']:.4f}, {bootstrap_cis['multiclass_log_loss']['ci_95_high']:.4f}] |",
        f"| Brier Score | {m1_test['multiclass_brier_score']:.4f} | {_ms(m2_blend, 'multiclass_brier_score')} | {_ms(xgb_5s, 'multiclass_brier_score')} | {_ms(m3b_5s, 'multiclass_brier_score')} | {_ms(m4_5s, 'multiclass_brier_score')} | {_ms(five_seed_summary, 'multiclass_brier_score')} | {s0_test['multiclass_brier_score']:.4f} [{bootstrap_cis['multiclass_brier_score']['ci_95_low']:.4f}, {bootstrap_cis['multiclass_brier_score']['ci_95_high']:.4f}] |",
        f"| ECE (10-bin) | {m1_test['ece']:.4f} | {_ms(m2_blend, 'ece')} | {_ms(xgb_5s, 'ece')} | {_ms(m3b_5s, 'ece')} | {_ms(m4_5s, 'ece')} | {_ms(five_seed_summary, 'ece')} | {s0_test['ece']:.4f} [{bootstrap_cis['ece']['ci_95_low']:.4f}, {bootstrap_cis['ece']['ci_95_high']:.4f}] |",
        "",
        "## M4 (LaBSE) vs. M5 (Multilingual MPNet) Controlled Comparison",
        f"- **Exact Accuracy:** M5 `{five_seed_summary['exact_accuracy']['mean']*100:.2f}%` vs. M4 `{m4_5s['exact_accuracy']['mean']*100:.2f}%`.",
        f"- **Adjacent Accuracy (±1):** M5 `{five_seed_summary['adjacent_accuracy_pm1']['mean']*100:.2f}%` vs. M4 `{m4_5s['adjacent_accuracy_pm1']['mean']*100:.2f}%`.",
        f"- **Macro-F1:** M5 `{five_seed_summary['macro_f1']['mean']:.4f}` vs. M4 `{m4_5s['macro_f1']['mean']:.4f}`.",
        f"- **Ordinal MAE / QWK:** M5 MAE `{five_seed_summary['ordinal_mae']['mean']:.4f}`, QWK `{five_seed_summary['qwk']['mean']:.4f}` vs. M4 MAE `{m4_5s['ordinal_mae']['mean']:.4f}`, QWK `{m4_5s['qwk']['mean']:.4f}`.",
        f"- **Calibration (LogLoss / ECE):** M5 LogLoss `{five_seed_summary['multiclass_log_loss']['mean']:.4f}`, ECE `{five_seed_summary['ece']['mean']:.4f}` vs. M4 LogLoss `{m4_5s['multiclass_log_loss']['mean']:.4f}`, ECE `{m4_5s['ece']['mean']:.4f}`.",
        "",
    ]
    (OUT_DIR / "comparison_m1_to_m5.md").write_text("\n".join(comp_lines))

    e_cls = s0_test["per_class"]["e"]
    f_cls = s0_test["per_class"]["f"]
    emb_total_sec = sum(m["generation_duration_sec"] for m in emb_manifests.values())
    report_lines = [
        "# Phase 2A — E1 / Model 5 (M5: Multilingual MPNet + MLP Softmax-Only) Report",
        "",
        "> **Scope & Interpretation Notice:** M5 predicts existing Open Food Facts Eco-Grade labels (`environmental_score_grade`) from `ingredients_normalized` only. It does **not** independently calculate lifecycle environmental impact.",
        "",
        "## 1. Objective & Encoder Provenance",
        f"- Evaluates `{ENCODER_MODEL_ID}` (pinned commit `{PINNED_REVISION}`, `{TOKENIZER_CLASS}`, `max_seq_length={MAX_SEQ_LENGTH}`, L2-normalized `768-d` embeddings) with the exact same `768 → 512 → 256 → 7` Softmax-only MLP used in M4.",
        f"- **Sequence length disclosure:** `paraphrase-multilingual-mpnet-base-v2` has native `max_seq_length=128` in `sentence_bert_config.json` & `tokenizer_config.json`, whereas M4 (`LaBSE`) used `256`.",
        "",
        "## 2. Embedding Cache & Training Configuration",
        f"- **Cache:** `{CACHE_DIR}` (total encoding time `{emb_total_sec:.2f}s` on `{device}`; cache load `{cache_load_sec:.2f}s`).",
        f"- **Selected Dropout (Seed-0 Val):** `{frozen_dropout}` (Adam `lr={LR}`, `weight_decay={WEIGHT_DECAY}`, `batch_size={BATCH_SIZE}`, `patience={PATIENCE}`).",
        "",
        "## 3. Five-Seed Test Results (Seeds 0–4)",
        f"- **Exact Accuracy:** {five_seed_summary['exact_accuracy']['mean']*100:.2f}% ± {five_seed_summary['exact_accuracy']['std']*100:.2f}%",
        f"- **Adjacent Accuracy (±1):** {five_seed_summary['adjacent_accuracy_pm1']['mean']*100:.2f}% ± {five_seed_summary['adjacent_accuracy_pm1']['std']*100:.2f}%",
        f"- **Three-Tier Accuracy:** {five_seed_summary['three_tier_accuracy']['mean']*100:.2f}% ± {five_seed_summary['three_tier_accuracy']['std']*100:.2f}%",
        f"- **Macro-F1:** {five_seed_summary['macro_f1']['mean']:.4f} ± {five_seed_summary['macro_f1']['std']:.4f}",
        f"- **Ordinal MAE:** {five_seed_summary['ordinal_mae']['mean']:.4f} ± {five_seed_summary['ordinal_mae']['std']:.4f}",
        f"- **QWK:** {five_seed_summary['qwk']['mean']:.4f} ± {five_seed_summary['qwk']['std']:.4f}",
        f"- **Log Loss:** {five_seed_summary['multiclass_log_loss']['mean']:.4f} ± {five_seed_summary['multiclass_log_loss']['std']:.4f}",
        f"- **Brier Score:** {five_seed_summary['multiclass_brier_score']['mean']:.4f} ± {five_seed_summary['multiclass_brier_score']['std']:.4f}",
        f"- **ECE (10-bin):** {five_seed_summary['ece']['mean']:.4f} ± {five_seed_summary['ece']['std']:.4f}",
        "",
        "## 4. Minority Classes (Seed 0 Test)",
        f"- **Grade E (`support={e_cls['support']}`):** Precision `{e_cls['precision']:.4f}`, Recall `{e_cls['recall']:.4f}`, F1 `{e_cls['f1']:.4f}`.",
        f"- **Grade F (`support={f_cls['support']}`):** Precision `{f_cls['precision']:.4f}`, Recall `{f_cls['recall']:.4f}`, F1 `{f_cls['f1']:.4f}`.",
        "",
        "## 5. Runtime, Explainability & Comparison",
        f"- **5-seed training time:** `{five_seed_sec:.2f}s` | **Total execution:** `{total_exec_sec:.2f}s` | **Peak RSS:** `{peak_rss:.2f} MB`.",
        "- **Explainability:** Dense 768-d MPNet embeddings do not support token-level TF-IDF feature importance.",
        "- **Selective prediction:** Not included (no prior model has a completed selective prediction analysis).",
        "- See `comparison_m1_to_m5.md` for the full 6-model comparison and M4-vs-M5 analysis.",
        "",
    ]
    (OUT_DIR / "phase2a_e1_m5_report.md").write_text("\n".join(report_lines))
    print(f"6/6 Done! Total execution: {total_exec_sec:.2f}s | Peak RSS: {peak_rss:.2f} MB")


if __name__ == "__main__":
    main()
