"""Phase 2A — E2 / Model 3: Product-Only LaBSE + Dual CORAL and Softmax MLP.

Strictly reproduces E1 M2's LaBSEDualCoralMLP architecture, combined loss,
and validation-only blend + temperature protocol on `product_name_normalized`
under Strategy A (`A_conservative`), saving all artifacts under:
`finalyearproj/results/phase2a/e2_m3_product_labse_coral_softmax/`.
"""

from __future__ import annotations

import hashlib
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
from sentence_transformers import SentenceTransformer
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
from src.models.m2_labse_coral_model import (  # noqa: E402
    LaBSEDualCoralMLP,
    blend_and_scale_probs,
    coral_loss_fn,
    coral_probs_to_class_probs,
    tune_blend_and_temperature,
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
    save_calibration_png,
    save_cm_png,
    sha256_file,
    sha256_row_ids,
    verify_splits_and_load,
)
from src.models.train_e2_m2_product_tfidf_xgboost import (  # noqa: E402
    E2_M1_PRED_PATH,
    paired_compare_with_counts,
    validate_probs,
)

E2_M2_PRED_PATH = BASE_DIR / "results" / "phase2a" / "e2_m2_product_tfidf_xgboost" / "predictions" / "e2_m2_ensemble_test_predictions.parquet"
EMBED_CACHE_DIR = BASE_DIR / "data" / "cache" / "embeddings" / "LaBSE" / "product_name_normalized"
OUT_DIR = BASE_DIR / "results" / "phase2a" / "e2_m3_product_labse_coral_softmax"

MODEL_ID = "E2_M3_Product_LaBSE_DualCoral_Softmax"
DROPOUT_GRID = [0.2, 0.4]
SEEDS = [0, 1, 2, 3, 4]
LR = 1e-3
WEIGHT_DECAY = 1e-4
BATCH_SIZE = 256
ENCODE_BATCH_SIZE = 128
MAX_EPOCHS = 100
PATIENCE = 10
LAMBDA_CORAL = 1.0
BOOTSTRAP_RESAMPLES = 1000
BOOTSTRAP_SEED = 42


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


def _sha256_texts(texts: list[str]) -> str:
    h = hashlib.sha256()
    for t in texts:
        h.update(t.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def ensure_product_labse_embeddings(
    texts_by_split: dict[str, list[str]],
    row_ids_by_split: dict[str, np.ndarray],
    device: str,
) -> tuple[dict[str, np.ndarray], dict[str, Any], dict[str, Any]]:
    """Extract or load verified frozen LaBSE embeddings for `product_name_normalized`."""
    EMBED_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    embs_by_split: dict[str, np.ndarray] = {}
    manifests: dict[str, Any] = {}
    t_load0 = time.perf_counter()

    encoder: SentenceTransformer | None = None
    generated_any = False

    def _get_encoder() -> SentenceTransformer:
        nonlocal encoder
        if encoder is None:
            encoder = SentenceTransformer(ENCODER_MODEL_ID, device=device, local_files_only=True)
            encoder.max_seq_length = MAX_SEQ_LENGTH
            for p in encoder.parameters():
                p.requires_grad_(False)
            encoder.eval()
        return encoder

    for sp in ("train", "validation", "test"):
        texts = texts_by_split[sp]
        rids = row_ids_by_split[sp]
        texts_hash = _sha256_texts(texts)
        rids_hash = sha256_row_ids(rids)
        npy_path = EMBED_CACHE_DIR / f"{sp}.npy"
        man_path = EMBED_CACHE_DIR / f"{sp}_manifest.json"

        cache_ok = False
        if npy_path.exists() and man_path.exists():
            try:
                man = json.loads(man_path.read_text())
                checks = [
                    man.get("encoder_model_id") == ENCODER_MODEL_ID,
                    man.get("pinned_revision") == PINNED_REVISION,
                    man.get("text_field") == ALLOWED_INPUT_COLUMN,
                    man.get("embedding_dim") == EMBEDDING_DIM,
                    man.get("max_seq_length") == MAX_SEQ_LENGTH,
                    man.get("normalize_embeddings") is NORMALIZE_EMBEDDINGS,
                    man.get("row_count") == len(texts),
                    man.get("row_ids_sha256") == rids_hash,
                    man.get("texts_sha256") == texts_hash,
                    man.get("embedding_file_sha256") == sha256_file(npy_path),
                ]
                if all(checks):
                    arr = np.load(npy_path).astype(np.float32)
                    if arr.shape == (len(texts), EMBEDDING_DIM) and np.all(np.isfinite(arr)):
                        embs_by_split[sp] = arr
                        manifests[sp] = man
                        cache_ok = True
            except Exception:
                cache_ok = False

        if not cache_ok:
            generated_any = True
            enc = _get_encoder()
            t_sp0 = time.perf_counter()
            with torch.no_grad():
                arr = enc.encode(
                    texts,
                    batch_size=ENCODE_BATCH_SIZE,
                    show_progress_bar=False,
                    normalize_embeddings=NORMALIZE_EMBEDDINGS,
                    convert_to_numpy=True,
                ).astype(np.float32)
            sp_sec = time.perf_counter() - t_sp0
            assert arr.shape == (len(texts), EMBEDDING_DIM)
            assert np.all(np.isfinite(arr))
            np.save(npy_path, arr)
            man = {
                "split_name": sp,
                "encoder_model_id": ENCODER_MODEL_ID,
                "pinned_revision": PINNED_REVISION,
                "text_field": ALLOWED_INPUT_COLUMN,
                "embedding_dim": EMBEDDING_DIM,
                "max_seq_length": MAX_SEQ_LENGTH,
                "normalize_embeddings": NORMALIZE_EMBEDDINGS,
                "dtype": str(arr.dtype),
                "row_count": len(texts),
                "row_ids_sha256": rids_hash,
                "texts_sha256": texts_hash,
                "embedding_file_sha256": sha256_file(npy_path),
                "generation_sec": round(sp_sec, 3),
                "created_utc": datetime.now(timezone.utc).isoformat(),
            }
            man_path.write_text(json.dumps(man, indent=2))
            embs_by_split[sp] = arr
            manifests[sp] = man
            print(f"    Encoded {sp}: shape={arr.shape}, sec={sp_sec:.2f}s")

    # Inspect raw and normalized LaBSE embedding for empty string "" (Task 3.3)
    enc = _get_encoder()
    with torch.no_grad():
        raw_empty = enc.encode([""], show_progress_bar=False, normalize_embeddings=False, convert_to_numpy=True).astype(np.float64)[0]
        norm_empty = enc.encode([""], show_progress_bar=False, normalize_embeddings=True, convert_to_numpy=True).astype(np.float64)[0]
    te_empty_mask = np.array([t == "" for t in texts_by_split["test"]], dtype=bool)
    te_empty_embs = embs_by_split["test"][te_empty_mask]
    max_pair_diff = float(np.max(np.abs(te_empty_embs - te_empty_embs[0:1]))) if len(te_empty_embs) else 0.0
    empty_emb_diag = {
        "empty_test_rows": int(te_empty_mask.sum()),
        "raw_norm_l2": round(float(np.linalg.norm(raw_empty)), 6),
        "normalized_l2_norm": round(float(np.linalg.norm(norm_empty)), 6),
        "all_finite": bool(np.all(np.isfinite(te_empty_embs))),
        "differs_from_zero_vector": bool(np.linalg.norm(te_empty_embs[0]) > 0.1),
        "identical_across_all_empty_rows": bool(max_pair_diff < 1e-6),
        "max_abs_diff_across_empty_rows": max_pair_diff,
    }

    total_emb_sec = round(time.perf_counter() - t_load0, 3)
    meta = {
        "cache_dir": str(EMBED_CACHE_DIR),
        "generated_fresh": generated_any,
        "total_prepare_sec": total_emb_sec,
        "manifests": manifests,
        "empty_string_embedding_diagnostic": empty_emb_diag,
    }
    return embs_by_split, meta, empty_emb_diag


@torch.no_grad()
def _predict_heads(model: LaBSEDualCoralMLP, X: np.ndarray, device: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    loader = DataLoader(TensorDataset(torch.from_numpy(X)), batch_size=512, shuffle=False)
    q_list, coral_list, soft_list = [], [], []
    for (xb,) in loader:
        xb = xb.to(device)
        out = model(xb)
        q = torch.sigmoid(out["coral_logits"]).cpu().numpy()
        p_coral = coral_probs_to_class_probs(q)
        p_soft = F.softmax(out["softmax_logits"], dim=-1).cpu().numpy()
        q_list.append(q)
        coral_list.append(p_coral)
        soft_list.append(p_soft)
    return np.vstack(q_list), np.vstack(coral_list), np.vstack(soft_list)


def _train_one_run(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    *,
    dropout: float,
    seed: int,
    device: str,
) -> tuple[LaBSEDualCoralMLP, dict[str, Any], list[dict[str, Any]]]:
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

    model = LaBSEDualCoralMLP(in_dim=X_tr.shape[1], hidden=(512, 256), dropout=dropout, num_classes=7).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    best_val_loss = float("inf")
    best_tr_loss = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    stale = 0
    history: list[dict[str, Any]] = []

    t0 = time.perf_counter()
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        tr_sum, n_tr = 0.0, 0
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
        va_sum, n_va = 0.0, 0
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
            best_tr_loss = tr_loss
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
    fit_info = {
        "seed": seed,
        "dropout": dropout,
        "best_epoch": best_epoch,
        "stopped_epoch": epoch,
        "best_train_loss": round(best_tr_loss, 6),
        "best_val_loss": round(best_val_loss, 6),
        "training_duration_sec": round(dur, 3),
    }
    return model, fit_info, history


def _evaluate_and_save_cm(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    *,
    tag: str,
    title_prefix: str,
    with_ci: bool = True,
) -> dict[str, Any]:
    metrics = compute_all_metrics(y_true, y_pred, y_prob)
    if with_ci and len(y_true) >= 30:
        metrics["bootstrap_95_ci"] = compute_bootstrap_cis(
            y_true, y_pred, y_prob, n_resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED
        )
    cm7 = np.asarray(metrics["confusion_matrix_7class_counts"], dtype=int)
    cm3 = np.asarray(metrics["confusion_matrix_3tier_counts"], dtype=int)
    pd.DataFrame(cm7, index=DISPLAY_CLASSES, columns=DISPLAY_CLASSES).to_csv(
        OUT_DIR / "confusion_matrices" / f"{tag}_cm_7class.csv"
    )
    save_cm_png(cm7, DISPLAY_CLASSES, f"{title_prefix} — 7-Class CM", OUT_DIR / "confusion_matrices" / f"{tag}_cm_7class.png", normalize=False)
    save_cm_png(cm7, DISPLAY_CLASSES, f"{title_prefix} — Normalized CM", OUT_DIR / "confusion_matrices" / f"{tag}_cm_7class_norm.png", normalize=True)
    save_cm_png(cm3, TIER_DISPLAY, f"{title_prefix} — 3-Tier CM", OUT_DIR / "confusion_matrices" / f"{tag}_cm_3tier.png", normalize=False)
    return metrics


def _save_loss_curve_png(histories: dict[int, list[dict[str, Any]]], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for s, h in histories.items():
        eps = [r["epoch"] for r in h]
        tr_l = [r["train_loss"] for r in h]
        va_l = [r["val_loss"] for r in h]
        if s == 0:
            ax.plot(eps, tr_l, "--", alpha=0.7, label="Seed 0 train loss")
            ax.plot(eps, va_l, "-", linewidth=2, label="Seed 0 val loss")
        else:
            ax.plot(eps, va_l, alpha=0.45, linewidth=1.1, label=f"Seed {s} val")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Combined Loss (CE + CORAL)")
    ax.set_title("E2 M3 Training & Validation Loss Curves")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    t0_total = time.perf_counter()
    for sub in (
        "embeddings",
        "hyperparameter_search",
        "checkpoints",
        "metrics",
        "confusion_matrices",
        "predictions/per_seed",
        "subgroups",
    ):
        (OUT_DIR / sub).mkdir(parents=True, exist_ok=True)
    for s in SEEDS:
        (OUT_DIR / "checkpoints" / f"seed_{s}").mkdir(parents=True, exist_ok=True)

    print("1/8 Verifying approved Strategy A splits & product_name_normalized...")
    tr_df, va_df, te_df, split_hashes_before = verify_splits_and_load()
    tr_texts, tr_prep = prepare_product_name_texts(tr_df)
    va_texts, va_prep = prepare_product_name_texts(va_df)
    te_texts, te_prep = prepare_product_name_texts(te_df)

    y_tr = labels_to_ordinal(tr_df[TARGET_COLUMN].values)
    y_va = labels_to_ordinal(va_df[TARGET_COLUMN].values)
    y_te = labels_to_ordinal(te_df[TARGET_COLUMN].values)
    print(f"    Empty counts: train={tr_prep['total_empty_count']}, val={va_prep['total_empty_count']}, test={te_prep['total_empty_count']}")

    device = _select_device()
    print(f"2/8 Extracting/verifying frozen LaBSE embeddings (dim=768, max_seq=256) on device={device}...")
    embs_by_split, emb_meta, empty_emb_diag = ensure_product_labse_embeddings(
        {"train": tr_texts, "validation": va_texts, "test": te_texts},
        {"train": tr_df["row_id"].astype(int).values, "validation": va_df["row_id"].astype(int).values, "test": te_df["row_id"].astype(int).values},
        device=device,
    )
    (OUT_DIR / "embeddings" / "embedding_metadata.json").write_text(json.dumps(emb_meta, indent=2))
    X_tr, X_va, X_te = embs_by_split["train"], embs_by_split["validation"], embs_by_split["test"]

    print(f"3/8 Running dropout & blend+temperature selection on Seed 0 validation ({DROPOUT_GRID})...")
    val_cand_rows: list[dict[str, Any]] = []
    blend_search_all: list[dict[str, Any]] = []

    for dp in DROPOUT_GRID:
        model, fit_info, _ = _train_one_run(X_tr, y_tr, X_va, y_va, dropout=dp, seed=0, device=device)
        _, p_c_va, p_s_va = _predict_heads(model, X_va, device)

        m_c = compute_all_metrics(y_va, p_c_va.argmax(axis=1), p_c_va)
        m_s = compute_all_metrics(y_va, p_s_va.argmax(axis=1), p_s_va)
        best_w, best_t, b_rows = tune_blend_and_temperature(y_va, p_c_va, p_s_va)
        for br in b_rows:
            blend_search_all.append({"dropout": dp, **br})

        p_b_uncal = best_w * p_c_va + (1.0 - best_w) * p_s_va
        m_b_uncal = compute_all_metrics(y_va, p_b_uncal.argmax(axis=1), p_b_uncal)

        p_b_va = blend_and_scale_probs(p_c_va, p_s_va, best_w, best_t)
        m_b = compute_all_metrics(y_va, p_b_va.argmax(axis=1), p_b_va)

        val_cand_rows.append({
            "dropout": dp,
            "best_epoch": fit_info["best_epoch"],
            "best_train_loss": fit_info["best_train_loss"],
            "best_val_loss": fit_info["best_val_loss"],
            "val_coral_macro_f1": m_c["macro_f1"],
            "val_softmax_macro_f1": m_s["macro_f1"],
            "selected_w_coral": best_w,
            "selected_temperature": best_t,
            "val_blend_precal_log_loss": m_b_uncal["multiclass_log_loss"],
            "val_blend_precal_ece": m_b_uncal["ece"],
            "val_blend_exact_acc": m_b["exact_accuracy"],
            "val_blend_macro_f1": m_b["macro_f1"],
            "val_blend_mae": m_b["ordinal_mae"],
            "val_blend_log_loss": m_b["multiclass_log_loss"],
            "val_blend_ece": m_b["ece"],
            "training_duration_sec": fit_info["training_duration_sec"],
        })
        print(
            f"    dp={dp} | ep={fit_info['best_epoch']} val_loss={fit_info['best_val_loss']:.4f} | "
            f"CORAL F1={m_c['macro_f1']:.4f} Softmax F1={m_s['macro_f1']:.4f} | "
            f"Blend(w={best_w}, T={best_t:.3f}) F1={m_b['macro_f1']:.4f} Acc={m_b['exact_accuracy']*100:.2f}%"
        )

    pd.DataFrame(val_cand_rows).to_csv(OUT_DIR / "hyperparameter_search" / "e2_m3_validation_results.csv", index=False)
    pd.DataFrame(blend_search_all).to_csv(OUT_DIR / "hyperparameter_search" / "e2_m3_blend_search.csv", index=False)

    best_cand = sorted(val_cand_rows, key=lambda r: (-r["val_blend_macro_f1"], r["val_blend_mae"], r["val_blend_log_loss"]))[0]
    frozen_dp = float(best_cand["dropout"])
    frozen_w = float(best_cand["selected_w_coral"])
    frozen_t = float(best_cand["selected_temperature"])
    print(f"4/8 Frozen config: dropout={frozen_dp}, w_coral={frozen_w}, T={frozen_t:.4f}. Training 5 seeds...")

    va_row_ids = va_df["row_id"].astype(int).values
    te_row_ids = te_df["row_id"].astype(int).values

    seed_rows: list[dict[str, Any]] = []
    histories: dict[int, list[dict[str, Any]]] = {}
    probs_va_by_variant: dict[str, list[np.ndarray]] = {"coral": [], "softmax": [], "blend": [], "blend_uncal": []}
    probs_te_by_variant: dict[str, list[np.ndarray]] = {"coral": [], "softmax": [], "blend": [], "blend_uncal": []}
    threshold_mono_violations = 0

    for seed in SEEDS:
        model, fit_info, hist = _train_one_run(X_tr, y_tr, X_va, y_va, dropout=frozen_dp, seed=seed, device=device)
        histories[seed] = hist

        ckpt_dir = OUT_DIR / "checkpoints" / f"seed_{seed}"
        torch.save(model.state_dict(), ckpt_dir / "model.pt")
        (ckpt_dir / "checkpoint_meta.json").write_text(json.dumps({
            **fit_info, "frozen_w_coral": frozen_w, "frozen_temperature": frozen_t,
            "lambda_coral": LAMBDA_CORAL, "in_dim": EMBEDDING_DIM, "hidden": [512, 256], "num_classes": 7,
        }, indent=2))

        q_va, p_c_va, p_s_va = _predict_heads(model, X_va, device)
        q_te, p_c_te, p_s_te = _predict_heads(model, X_te, device)

        # Verify threshold monotonicity q_0 >= q_1 >= ... >= q_5
        threshold_mono_violations += int(np.sum(np.diff(q_te, axis=1) > 1e-6))

        p_b_va_uncal = frozen_w * p_c_va + (1.0 - frozen_w) * p_s_va
        p_b_te_uncal = frozen_w * p_c_te + (1.0 - frozen_w) * p_s_te
        p_b_va = blend_and_scale_probs(p_c_va, p_s_va, frozen_w, frozen_t)
        p_b_te = blend_and_scale_probs(p_c_te, p_s_te, frozen_w, frozen_t)

        for variant, p_va, p_te in [
            ("coral", p_c_va, p_c_te),
            ("softmax", p_s_va, p_s_te),
            ("blend", p_b_va, p_b_te),
            ("blend_uncal", p_b_va_uncal, p_b_te_uncal),
        ]:
            validate_probs(p_va, len(va_df))
            validate_probs(p_te, len(te_df))
            probs_va_by_variant[variant].append(p_va)
            probs_te_by_variant[variant].append(p_te)
            if variant in ("coral", "softmax", "blend"):
                df_te_s = pd.DataFrame({
                    "row_id": te_row_ids,
                    "true_grade": [ORDINAL_TO_LABEL[int(i)] for i in y_te],
                    "predicted_grade": [ORDINAL_TO_LABEL[int(i)] for i in p_te.argmax(axis=1)],
                    "prob_a_plus": p_te[:, 0], "prob_a": p_te[:, 1], "prob_b": p_te[:, 2],
                    "prob_c": p_te[:, 3], "prob_d": p_te[:, 4], "prob_e": p_te[:, 5], "prob_f": p_te[:, 6],
                    "variant": variant, "seed": seed,
                })
                df_te_s.to_parquet(OUT_DIR / "predictions" / "per_seed" / f"e2_m3_seed{seed}_{variant}_test.parquet", index=False)

        vm_b = compute_all_metrics(y_va, p_b_va.argmax(axis=1), p_b_va)
        tm_b = compute_all_metrics(y_te, p_b_te.argmax(axis=1), p_b_te)
        tm_c = compute_all_metrics(y_te, p_c_te.argmax(axis=1), p_c_te)
        tm_s = compute_all_metrics(y_te, p_s_te.argmax(axis=1), p_s_te)

        seed_rows.append({
            "seed": seed,
            "best_epoch": fit_info["best_epoch"],
            "stopped_epoch": fit_info["stopped_epoch"],
            "best_train_loss": fit_info["best_train_loss"],
            "best_val_loss": fit_info["best_val_loss"],
            "fit_sec": fit_info["training_duration_sec"],
            "val_blend_exact_accuracy": vm_b["exact_accuracy"],
            "val_blend_macro_f1": vm_b["macro_f1"],
            "val_blend_qwk": vm_b["qwk"],
            "test_coral_exact_accuracy": tm_c["exact_accuracy"],
            "test_coral_macro_f1": tm_c["macro_f1"],
            "test_softmax_exact_accuracy": tm_s["exact_accuracy"],
            "test_softmax_macro_f1": tm_s["macro_f1"],
            "test_blend_exact_accuracy": tm_b["exact_accuracy"],
            "test_blend_adjacent_accuracy_pm1": tm_b["adjacent_accuracy_pm1"],
            "test_blend_three_tier_accuracy": tm_b["three_tier_accuracy"],
            "test_blend_macro_f1": tm_b["macro_f1"],
            "test_blend_weighted_f1": tm_b["weighted_f1"],
            "test_blend_ordinal_mae": tm_b["ordinal_mae"],
            "test_blend_qwk": tm_b["qwk"],
            "test_blend_off_by_2_or_more_pct": tm_b["off_by_2_or_more_pct"],
            "test_blend_log_loss": tm_b["multiclass_log_loss"],
            "test_blend_brier_score": tm_b["multiclass_brier_score"],
            "test_blend_ece": tm_b["ece"],
        })
        print(
            f"    seed={seed} | ep={fit_info['best_epoch']:2d} | test blend acc={tm_b['exact_accuracy']*100:.2f}% "
            f"mf1={tm_b['macro_f1']:.4f} qwk={tm_b['qwk']:.4f} (soft={tm_s['exact_accuracy']*100:.2f}%, coral={tm_c['exact_accuracy']*100:.2f}%)"
        )

    pd.DataFrame(seed_rows).to_csv(OUT_DIR / "metrics" / "e2_m3_seed_summary.csv", index=False)
    _save_loss_curve_png(histories, OUT_DIR / "confusion_matrices" / "loss_curves.png")

    print("5/8 Computing 5-seed probability-averaged ensemble & head diagnostics...")
    p_ens_va_blend = np.mean(probs_va_by_variant["blend"], axis=0)
    p_ens_va_uncal = np.mean(probs_va_by_variant["blend_uncal"], axis=0)
    p_ens_te_blend = np.mean(probs_te_by_variant["blend"], axis=0)
    p_ens_te_coral = np.mean(probs_te_by_variant["coral"], axis=0)
    p_ens_te_softmax = np.mean(probs_te_by_variant["softmax"], axis=0)
    p_ens_te_uncal = np.mean(probs_te_by_variant["blend_uncal"], axis=0)

    for arr in (p_ens_va_blend, p_ens_te_blend, p_ens_te_coral, p_ens_te_softmax):
        validate_probs(arr, len(arr))

    ens_va_metrics = compute_all_metrics(y_va, p_ens_va_blend.argmax(axis=1), p_ens_va_blend)
    ens_va_uncal_metrics = compute_all_metrics(y_va, p_ens_va_uncal.argmax(axis=1), p_ens_va_uncal)
    ens_te_blend = _evaluate_and_save_cm(y_te, p_ens_te_blend.argmax(axis=1), p_ens_te_blend, tag="full_test_blend", title_prefix="E2 M3 Ensemble Blend (n=6,826)")
    ens_te_coral = compute_all_metrics(y_te, p_ens_te_coral.argmax(axis=1), p_ens_te_coral)
    ens_te_softmax = compute_all_metrics(y_te, p_ens_te_softmax.argmax(axis=1), p_ens_te_softmax)
    ens_te_uncal = compute_all_metrics(y_te, p_ens_te_uncal.argmax(axis=1), p_ens_te_uncal)
    save_calibration_png(ens_te_blend["calibration_spec"]["ece_bins"], ens_te_blend["ece"], OUT_DIR / "confusion_matrices" / "full_test_calibration.png")

    seed_summary_stats = {}
    for k in (
        "test_blend_exact_accuracy",
        "test_blend_adjacent_accuracy_pm1",
        "test_blend_three_tier_accuracy",
        "test_blend_macro_f1",
        "test_blend_weighted_f1",
        "test_blend_ordinal_mae",
        "test_blend_qwk",
        "test_blend_off_by_2_or_more_pct",
        "test_blend_log_loss",
        "test_blend_brier_score",
        "test_blend_ece",
    ):
        vals = np.array([r[k] for r in seed_rows], dtype=np.float64)
        seed_summary_stats[k] = {"mean": float(vals.mean()), "std": float(vals.std(ddof=1))}

    per_class_rows = [
        {"grade": g, "display": d["display"], "ordinal": d["ordinal"], "precision": d["precision"], "recall": d["recall"], "f1": d["f1"], "support": d["support"], "predicted_count": d["predicted_count"]}
        for g, d in ens_te_blend["per_class"].items()
    ]
    pd.DataFrame(per_class_rows).to_csv(OUT_DIR / "metrics" / "per_class_metrics.csv", index=False)

    # Save primary ensemble predictions
    te_pred_ens = p_ens_te_blend.argmax(axis=1)
    ens_pred_df = pd.DataFrame({
        "row_id": te_row_ids,
        "test_position": np.arange(len(te_df), dtype=int),
        "true_grade": [ORDINAL_TO_LABEL[int(x)] for x in y_te],
        "predicted_grade": [ORDINAL_TO_LABEL[int(x)] for x in te_pred_ens],
        "true_ordinal": y_te,
        "predicted_ordinal": te_pred_ens,
        "prob_a_plus": p_ens_te_blend[:, 0], "prob_a": p_ens_te_blend[:, 1], "prob_b": p_ens_te_blend[:, 2],
        "prob_c": p_ens_te_blend[:, 3], "prob_d": p_ens_te_blend[:, 4], "prob_e": p_ens_te_blend[:, 5], "prob_f": p_ens_te_blend[:, 6],
        "model_id": MODEL_ID,
        "seeds": ",".join(map(str, SEEDS)),
        "blend_w_coral": frozen_w,
        "temperature": frozen_t,
        "split": "test",
    })
    ens_pred_df.to_parquet(OUT_DIR / "predictions" / "e2_m3_ensemble_test_predictions.parquet", index=False)
    ens_pred_df.to_csv(OUT_DIR / "predictions" / "e2_m3_ensemble_test_predictions.csv", index=False)

    print("6/8 Running overlap subgroups (unseen/seen/empty) & organic-cue audit...")
    unseen_audit = json.loads(NAME_UNSEEN_AUDIT_PATH.read_text())
    unseen_ids = set(pd.read_parquet(NAME_UNSEEN_PARQUET_PATH, columns=["row_id"])["row_id"].astype(int).tolist())
    unseen_mask = np.array([rid in unseen_ids for rid in te_row_ids], dtype=bool)
    empty_mask = np.array([t == "" for t in te_texts], dtype=bool)
    seen_mask = (~unseen_mask) & (~empty_mask)
    assert int(unseen_mask.sum()) == int(unseen_audit["retained_rows"]) == 4650
    assert int(empty_mask.sum()) == int(unseen_audit["empty_or_missing_in_test_excluded"]) == 22
    assert int(seen_mask.sum()) == int(unseen_audit["exact_overlap_with_train_before_filtering"]) == 2154

    unseen_metrics = _evaluate_and_save_cm(y_te[unseen_mask], te_pred_ens[unseen_mask], p_ens_te_blend[unseen_mask], tag="test_name_unseen", title_prefix="E2 M3 test_name_unseen (n=4,650)")
    seen_metrics = _evaluate_and_save_cm(y_te[seen_mask], te_pred_ens[seen_mask], p_ens_te_blend[seen_mask], tag="test_name_seen", title_prefix="E2 M3 test_name_seen (n=2,154)")

    y_emp, p_emp, prob_emp = y_te[empty_mask], te_pred_ens[empty_mask], p_ens_te_blend[empty_mask]
    emp_metrics = {
        "n_rows": int(empty_mask.sum()),
        "pct_of_test": round(float(empty_mask.mean() * 100.0), 4),
        "empty_embedding_diagnostic": empty_emb_diag,
        "note": "LaBSE encodes empty strings as identical non-zero L2-normalized [CLS]/[SEP] vectors (norm=1.0), so the MLP outputs one constant prediction vector across all 22 rows.",
        "exact_accuracy": float(np.mean(p_emp == y_emp)),
        "adjacent_accuracy_pm1": float(np.mean(np.abs(y_emp - p_emp) <= 1)),
        "three_tier_accuracy": float(np.mean(ordinal_to_tier(y_emp) == ordinal_to_tier(p_emp))),
        "true_grade_distribution": {DISPLAY_CLASSES[i]: int(np.sum(y_emp == i)) for i in range(7)},
        "predicted_grade_distribution": {DISPLAY_CLASSES[i]: int(np.sum(p_emp == i)) for i in range(7)},
        "mean_predicted_prob_per_class": {DISPLAY_CLASSES[i]: round(float(prob_emp[:, i].mean()), 6) for i in range(7)},
    }

    tr_org = np.array([has_organic_cue(t) for t in tr_texts], dtype=bool)
    va_org = np.array([has_organic_cue(t) for t in va_texts], dtype=bool)
    te_org = np.array([has_organic_cue(t) for t in te_texts], dtype=bool)
    m_org_pos = compute_all_metrics(y_te[te_org], te_pred_ens[te_org], p_ens_te_blend[te_org])
    m_org_neg = compute_all_metrics(y_te[~te_org], te_pred_ens[~te_org], p_ens_te_blend[~te_org])
    organic_audit = {
        "terms_checked": ORGANIC_CUE_TERMS,
        "prevalence": {
            "train": {"count": int(tr_org.sum()), "total": len(tr_texts), "pct": round(float(tr_org.mean() * 100.0), 2)},
            "validation": {"count": int(va_org.sum()), "total": len(va_texts), "pct": round(float(va_org.mean() * 100.0), 2)},
            "test": {"count": int(te_org.sum()), "total": len(te_texts), "pct": round(float(te_org.mean() * 100.0), 2)},
        },
        "test_organic_cue_present": {"n": int(te_org.sum()), "true_grade_distribution": {DISPLAY_CLASSES[i]: int(np.sum(y_te[te_org] == i)) for i in range(7)}, "exact_accuracy": m_org_pos["exact_accuracy"], "adjacent_accuracy_pm1": m_org_pos["adjacent_accuracy_pm1"], "three_tier_accuracy": m_org_pos["three_tier_accuracy"], "macro_f1": m_org_pos["macro_f1"], "qwk": m_org_pos["qwk"]},
        "test_organic_cue_absent": {"n": int((~te_org).sum()), "true_grade_distribution": {DISPLAY_CLASSES[i]: int(np.sum(y_te[~te_org] == i)) for i in range(7)}, "exact_accuracy": m_org_neg["exact_accuracy"], "adjacent_accuracy_pm1": m_org_neg["adjacent_accuracy_pm1"], "three_tier_accuracy": m_org_neg["three_tier_accuracy"], "macro_f1": m_org_neg["macro_f1"], "qwk": m_org_neg["qwk"]},
    }

    print("7/8 Running paired comparisons against E1 M1, E2 M1, and E2 M2 on identical row IDs...")
    prob_cols = ["prob_a_plus", "prob_a", "prob_b", "prob_c", "prob_d", "prob_e", "prob_f"]

    def _load_comp(path: Path, pred_col: str, true_col: str) -> tuple[np.ndarray, np.ndarray]:
        df = pd.read_parquet(path).set_index("row_id").loc[te_row_ids].reset_index()
        assert np.array_equal(df["row_id"].astype(int).values, te_row_ids)
        assert np.array_equal(labels_to_ordinal(df[true_col].values), y_te)
        return labels_to_ordinal(df[pred_col].values), df[prob_cols].values.astype(np.float64)

    e1_pred, e1_prob = _load_comp(E1_M1_PRED_PATH, "predicted_label", "true_label")
    e2m1_pred, e2m1_prob = _load_comp(E2_M1_PRED_PATH, "predicted_grade", "true_grade")
    e2m2_pred, e2m2_prob = _load_comp(E2_M2_PRED_PATH, "predicted_grade", "true_grade")

    def _compare_all_slices(p_comp: np.ndarray, pr_comp: np.ndarray) -> dict[str, Any]:
        return {
            "full_test": paired_compare_with_counts(y_te, te_pred_ens, p_ens_te_blend, p_comp, pr_comp),
            "test_name_unseen": paired_compare_with_counts(y_te[unseen_mask], te_pred_ens[unseen_mask], p_ens_te_blend[unseen_mask], p_comp[unseen_mask], pr_comp[unseen_mask]),
            "test_name_seen": paired_compare_with_counts(y_te[seen_mask], te_pred_ens[seen_mask], p_ens_te_blend[seen_mask], p_comp[seen_mask], pr_comp[seen_mask]),
        }

    paired_vs_e1_m1 = _compare_all_slices(e1_pred, e1_prob)
    paired_vs_e2_m1 = _compare_all_slices(e2m1_pred, e2m1_prob)
    paired_vs_e2_m2 = _compare_all_slices(e2m2_pred, e2m2_prob)

    print("8/8 Verifying split hashes, saving JSON/YAML/Markdown reports...")
    split_hashes_after = {}
    for sp in ("train", "validation", "test"):
        h = sha256_file(SPLITS_DIR / f"{sp}.parquet")
        if h != split_hashes_before[sp]["sha256"]:
            raise RuntimeError(f"Split hash mutated for {sp}!")
        split_hashes_after[sp] = h

    total_sec = round(time.perf_counter() - t0_total, 2)
    rss_mb = round(peak_rss_mb(), 2)

    cfg = {
        "model_id": MODEL_ID,
        "input_column": ALLOWED_INPUT_COLUMN,
        "target_column": TARGET_COLUMN,
        "encoder_model_id": ENCODER_MODEL_ID,
        "pinned_revision": PINNED_REVISION,
        "embedding_dim": EMBEDDING_DIM,
        "max_seq_length": MAX_SEQ_LENGTH,
        "normalize_embeddings": NORMALIZE_EMBEDDINGS,
        "architecture": "768 -> 512 -> 256 (ReLU + Dropout) -> Dual CORAL (6 thresholds) + Softmax (7 classes)",
        "optimizer": "Adam",
        "lr": LR,
        "weight_decay": WEIGHT_DECAY,
        "batch_size": BATCH_SIZE,
        "max_epochs": MAX_EPOCHS,
        "patience": PATIENCE,
        "lambda_coral": LAMBDA_CORAL,
        "selected_dropout": frozen_dp,
        "selected_w_coral": frozen_w,
        "selected_temperature": frozen_t,
        "seeds": SEEDS,
        "device": device,
    }
    (OUT_DIR / "config_e2_m3.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

    summary = {
        "model_name": "E2 Model 3 — Product-Only LaBSE + Dual CORAL & Softmax MLP (5-Seed Ensemble)",
        "experiment_id": "E2 / Model 3",
        "model_id": MODEL_ID,
        "split_strategy": "Strategy A (A_conservative)",
        "config": cfg,
        "split_hashes": split_hashes_after,
        "preprocessing_stats": {"train": tr_prep, "validation": va_prep, "test": te_prep},
        "embedding_metadata": emb_meta,
        "hyperparameter_search": val_cand_rows,
        "blend_search_sample": [r for r in blend_search_all if abs(r["dropout"] - frozen_dp) < 1e-9],
        "per_seed_runs": seed_rows,
        "per_seed_summary_stats": seed_summary_stats,
        "calibration_diagnostics": {
            "val_pre_temp": {"log_loss": ens_va_uncal_metrics["multiclass_log_loss"], "brier": ens_va_uncal_metrics["multiclass_brier_score"], "ece": ens_va_uncal_metrics["ece"]},
            "val_post_temp": {"log_loss": ens_va_metrics["multiclass_log_loss"], "brier": ens_va_metrics["multiclass_brier_score"], "ece": ens_va_metrics["ece"]},
            "test_pre_temp": {"log_loss": ens_te_uncal["multiclass_log_loss"], "brier": ens_te_uncal["multiclass_brier_score"], "ece": ens_te_uncal["ece"]},
            "test_post_temp": {"log_loss": ens_te_blend["multiclass_log_loss"], "brier": ens_te_blend["multiclass_brier_score"], "ece": ens_te_blend["ece"]},
            "coral_monotonicity_violations": threshold_mono_violations,
        },
        "head_diagnostics_test": {
            "coral": {"exact_accuracy": ens_te_coral["exact_accuracy"], "adjacent_accuracy_pm1": ens_te_coral["adjacent_accuracy_pm1"], "three_tier_accuracy": ens_te_coral["three_tier_accuracy"], "macro_f1": ens_te_coral["macro_f1"], "ordinal_mae": ens_te_coral["ordinal_mae"], "qwk": ens_te_coral["qwk"], "log_loss": ens_te_coral["multiclass_log_loss"], "ece": ens_te_coral["ece"]},
            "softmax": {"exact_accuracy": ens_te_softmax["exact_accuracy"], "adjacent_accuracy_pm1": ens_te_softmax["adjacent_accuracy_pm1"], "three_tier_accuracy": ens_te_softmax["three_tier_accuracy"], "macro_f1": ens_te_softmax["macro_f1"], "ordinal_mae": ens_te_softmax["ordinal_mae"], "qwk": ens_te_softmax["qwk"], "log_loss": ens_te_softmax["multiclass_log_loss"], "ece": ens_te_softmax["ece"]},
            "blend": {"exact_accuracy": ens_te_blend["exact_accuracy"], "adjacent_accuracy_pm1": ens_te_blend["adjacent_accuracy_pm1"], "three_tier_accuracy": ens_te_blend["three_tier_accuracy"], "macro_f1": ens_te_blend["macro_f1"], "ordinal_mae": ens_te_blend["ordinal_mae"], "qwk": ens_te_blend["qwk"], "log_loss": ens_te_blend["multiclass_log_loss"], "ece": ens_te_blend["ece"]},
        },
        "ensemble_validation_metrics": ens_va_metrics,
        "full_test_metrics": ens_te_blend,
        "test_name_unseen_metrics": unseen_metrics,
        "test_name_seen_metrics": seen_metrics,
        "empty_name_metrics": emp_metrics,
        "organic_cue_analysis": organic_audit,
        "paired_vs_e1_m1": paired_vs_e1_m1,
        "paired_vs_e2_m1": paired_vs_e2_m1,
        "paired_vs_e2_m2": paired_vs_e2_m2,
        "per_class_metrics": per_class_rows,
        "timings_sec": {"embedding_sec": emb_meta["total_prepare_sec"], "total_fit_sec": round(sum(r["fit_sec"] for r in seed_rows), 2), "total_execution_sec": total_sec},
        "peak_rss_mb": rss_mb,
    }
    (OUT_DIR / "e2_m3_summary.json").write_text(json.dumps(summary, indent=2))

    def _pct(x: float) -> str:
        return f"{x * 100:.2f}%"

    ft, un, sn = ens_te_blend, unseen_metrics, seen_metrics
    report = f"""# Phase 2A — E2 / Model 3: Product-Only LaBSE + Dual CORAL & Softmax MLP

> **Controlled Modality Comparison:** Strictly reproduces E1 M2's frozen LaBSE (`768-d`), shared MLP (`768→512→256`), dual CORAL+Softmax loss (`lambda_coral=1.0`), Adam (`lr=1e-3, wd=1e-4`), and validation-only blend/temperature selection on **`{ALLOWED_INPUT_COLUMN}`** (Unicode NFC preserved).

## 1. Configuration & Frozen Selection
- **Encoder:** `{ENCODER_MODEL_ID}` (rev `{PINNED_REVISION}`), frozen, `max_seq_length={MAX_SEQ_LENGTH}`, `normalize_embeddings=True`, `{device}`.
- **Empty String Diagnostic (`n={empty_emb_diag['empty_test_rows']}`):** Raw L2 norm `{empty_emb_diag['raw_norm_l2']}`, normalized `{empty_emb_diag['normalized_l2_norm']}`, identical across all empty rows (`diff={empty_emb_diag['max_abs_diff_across_empty_rows']:.1e}`), differs from zero vector.
- **Seed-0 Selection (`dropout in [0.2, 0.4]`):** Selected **`dropout={frozen_dp}`**, **`w_coral={frozen_w}`**, **`T={frozen_t:.4f}`**.
- **CORAL Monotonicity Violations:** `{threshold_mono_violations}` (ordered biases enforced via `cumsum(softplus)`).

## 2. Five-Seed Individual & Ensemble Results
| Seed | Best Ep | Val Loss | Test Blend Acc | Adj ±1 | 3-Tier | Macro-F1 | QWK | Softmax Acc | CORAL Acc |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
""" + "\n".join(
        f"| {r['seed']} | {r['best_epoch']} | {r['best_val_loss']:.4f} | {_pct(r['test_blend_exact_accuracy'])} | {_pct(r['test_blend_adjacent_accuracy_pm1'])} | {_pct(r['test_blend_three_tier_accuracy'])} | {r['test_blend_macro_f1']:.4f} | {r['test_blend_qwk']:.4f} | {_pct(r['test_softmax_exact_accuracy'])} | {_pct(r['test_coral_exact_accuracy'])} |"
        for r in seed_rows
    ) + f"""

- **Per-Seed Mean ± Std (Blend Test):** Exact Acc `{_pct(seed_summary_stats['test_blend_exact_accuracy']['mean'])} ± {seed_summary_stats['test_blend_exact_accuracy']['std']*100:.2f}%`, Macro-F1 `{seed_summary_stats['test_blend_macro_f1']['mean']:.4f} ± {seed_summary_stats['test_blend_macro_f1']['std']:.4f}`, QWK `{seed_summary_stats['test_blend_qwk']['mean']:.4f} ± {seed_summary_stats['test_blend_qwk']['std']:.4f}`.

### Head Diagnostics & Temperature Scaling (5-Seed Ensemble, Full Test)
| Head / Stage | Exact Acc | Adj ±1 | 3-Tier | Macro-F1 | MAE ↓ | QWK ↑ | Log Loss ↓ | ECE ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **CORAL Head** | {_pct(ens_te_coral['exact_accuracy'])} | {_pct(ens_te_coral['adjacent_accuracy_pm1'])} | {_pct(ens_te_coral['three_tier_accuracy'])} | {ens_te_coral['macro_f1']:.4f} | {ens_te_coral['ordinal_mae']:.4f} | {ens_te_coral['qwk']:.4f} | {ens_te_coral['multiclass_log_loss']:.4f} | {ens_te_coral['ece']:.4f} |
| **Softmax Head** | {_pct(ens_te_softmax['exact_accuracy'])} | {_pct(ens_te_softmax['adjacent_accuracy_pm1'])} | {_pct(ens_te_softmax['three_tier_accuracy'])} | {ens_te_softmax['macro_f1']:.4f} | {ens_te_softmax['ordinal_mae']:.4f} | {ens_te_softmax['qwk']:.4f} | {ens_te_softmax['multiclass_log_loss']:.4f} | {ens_te_softmax['ece']:.4f} |
| **Final Blended (`w={frozen_w}, T={frozen_t:.3f}`)** | {_pct(ft['exact_accuracy'])} | {_pct(ft['adjacent_accuracy_pm1'])} | {_pct(ft['three_tier_accuracy'])} | {ft['macro_f1']:.4f} | {ft['ordinal_mae']:.4f} | {ft['qwk']:.4f} | {ft['multiclass_log_loss']:.4f} | {ft['ece']:.4f} |

### Ensemble Overlap Generalization
| Slice | Rows (% Test) | Exact Acc [95% CI] | Adj ±1 | 3-Tier | Macro-F1 | MAE ↓ | QWK ↑ | Off-by-≥2 ↓ | Log Loss ↓ | Brier ↓ | ECE ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Full Test** | 6,826 (100%) | {_pct(ft['exact_accuracy'])} [{_pct(ft['bootstrap_95_ci']['exact_accuracy']['ci_95_low'])}, {_pct(ft['bootstrap_95_ci']['exact_accuracy']['ci_95_high'])}] | {_pct(ft['adjacent_accuracy_pm1'])} | {_pct(ft['three_tier_accuracy'])} | {ft['macro_f1']:.4f} | {ft['ordinal_mae']:.4f} | {ft['qwk']:.4f} | {ft['off_by_2_or_more_pct']:.2f}% | {ft['multiclass_log_loss']:.4f} | {ft['multiclass_brier_score']:.4f} | {ft['ece']:.4f} |
| **`test_name_unseen`** | 4,650 (68.12%) | {_pct(un['exact_accuracy'])} [{_pct(un['bootstrap_95_ci']['exact_accuracy']['ci_95_low'])}, {_pct(un['bootstrap_95_ci']['exact_accuracy']['ci_95_high'])}] | {_pct(un['adjacent_accuracy_pm1'])} | {_pct(un['three_tier_accuracy'])} | {un['macro_f1']:.4f} | {un['ordinal_mae']:.4f} | {un['qwk']:.4f} | {un['off_by_2_or_more_pct']:.2f}% | {un['multiclass_log_loss']:.4f} | {un['multiclass_brier_score']:.4f} | {un['ece']:.4f} |
| **`test_name_seen`** | 2,154 (31.56%) | {_pct(sn['exact_accuracy'])} [{_pct(sn['bootstrap_95_ci']['exact_accuracy']['ci_95_low'])}, {_pct(sn['bootstrap_95_ci']['exact_accuracy']['ci_95_high'])}] | {_pct(sn['adjacent_accuracy_pm1'])} | {_pct(sn['three_tier_accuracy'])} | {sn['macro_f1']:.4f} | {sn['ordinal_mae']:.4f} | {sn['qwk']:.4f} | {sn['off_by_2_or_more_pct']:.2f}% | {sn['multiclass_log_loss']:.4f} | {sn['multiclass_brier_score']:.4f} | {sn['ece']:.4f} |

- **Grade E (`679`) F1:** `{ft['per_class']['e']['f1']:.4f}` | **Grade F (`224`) F1:** `{ft['per_class']['f']['f1']:.4f}`.

## 3. Paired Comparisons (Identical Row IDs)
- **vs. E2 M1 (`Product LogReg`, Full Test):** Δ Exact Acc `{paired_vs_e2_m1['full_test']['delta_e2m2_minus_comp']['exact_accuracy_pp']:+.2f} pp`, Δ QWK `{paired_vs_e2_m1['full_test']['delta_e2m2_minus_comp']['qwk']:+.4f}` (`McNemar p={paired_vs_e2_m1['full_test']['mcnemar']['exact_binomial_p_value']:.3e}`) | Unseen Δ Acc `{paired_vs_e2_m1['test_name_unseen']['delta_e2m2_minus_comp']['exact_accuracy_pp']:+.2f} pp` (`p={paired_vs_e2_m1['test_name_unseen']['mcnemar']['exact_binomial_p_value']:.3e}`).
- **vs. E2 M2 (`Product XGBoost`, Full Test):** Δ Exact Acc `{paired_vs_e2_m2['full_test']['delta_e2m2_minus_comp']['exact_accuracy_pp']:+.2f} pp`, Δ QWK `{paired_vs_e2_m2['full_test']['delta_e2m2_minus_comp']['qwk']:+.4f}` (`McNemar p={paired_vs_e2_m2['full_test']['mcnemar']['exact_binomial_p_value']:.3e}`) | Unseen Δ Acc `{paired_vs_e2_m2['test_name_unseen']['delta_e2m2_minus_comp']['exact_accuracy_pp']:+.2f} pp` (`p={paired_vs_e2_m2['test_name_unseen']['mcnemar']['exact_binomial_p_value']:.3e}`).
- **vs. E1 M1 (`Ingredients LogReg`, Full Test):** Δ Exact Acc `{paired_vs_e1_m1['full_test']['delta_e2m2_minus_comp']['exact_accuracy_pp']:+.2f} pp`, Δ QWK `{paired_vs_e1_m1['full_test']['delta_e2m2_minus_comp']['qwk']:+.4f}` (`McNemar p={paired_vs_e1_m1['full_test']['mcnemar']['exact_binomial_p_value']:.3e}`).
- **Empty Names (`n={emp_metrics['n_rows']}`):** Exact Acc `{_pct(emp_metrics['exact_accuracy'])}`, Adj ±1 `{_pct(emp_metrics['adjacent_accuracy_pm1'])}`, Predicted `{emp_metrics['predicted_grade_distribution']}`.
- **Organic Cues (`n={organic_audit['test_organic_cue_present']['n']}`):** Present `{_pct(organic_audit['test_organic_cue_present']['exact_accuracy'])}` vs. absent `{_pct(organic_audit['test_organic_cue_absent']['exact_accuracy'])}`.
- **Runtime & Peak Memory:** `{total_sec:.2f}s` total (`{emb_meta['total_prepare_sec']:.2f}s` LaBSE, `{summary['timings_sec']['total_fit_sec']:.2f}s` fit) | `{rss_mb:.2f} MB` peak RSS.
"""
    (OUT_DIR / "E2_M3_REPORT.md").write_text(report)
    print(f"Done! E2 Model 3 complete in {total_sec:.2f}s. Artifacts saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
