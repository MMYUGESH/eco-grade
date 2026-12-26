"""Phase 2A — E1 / Model 2 (M2): Ingredients-Only Frozen LaBSE + MLP with Dual CORAL & Softmax Heads.

Strictly trains, tunes, evaluates, and reports ONLY M2 using `ingredients_normalized`
on the approved Strategy A (`A_conservative`) split.
"""

from __future__ import annotations

import json
import os
import platform
import random
import sys
import time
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
from torch.utils.data import DataLoader, TensorDataset

BASE_DIR = Path(__file__).resolve().parents[2]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.embeddings.generate_labse_embeddings import (  # noqa: E402
    CACHE_DIR,
    EMBEDDING_DIM,
    ENCODER_MODEL_ID,
    MAX_SEQ_LENGTH,
    PINNED_REVISION,
    ensure_all_labse_embeddings,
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
from src.models.m2_labse_coral_model import (  # noqa: E402
    LaBSEDualCoralMLP,
    blend_and_scale_probs,
    coral_loss_fn,
    coral_probs_to_class_probs,
    tune_blend_and_temperature,
)

SPLITS_DIR = BASE_DIR / "data" / "splits"
M1_TEST_METRICS_PATH = BASE_DIR / "results" / "phase2a" / "e1_m1_ingredients" / "metrics" / "m1_test_metrics.json"
OUT_DIR = BASE_DIR / "results" / "phase2a" / "e1_m2_labse_coral"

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


def _save_cm_png(cm: np.ndarray, labels: list[str], title: str, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 5.8) if len(labels) == 7 else (5.2, 4.4))
    data = cm.astype(np.float64)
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
            ax.text(
                j, i, f"{int(cm[i, j]):,}",
                ha="center", va="center",
                color="white" if data[i, j] > thresh else "black",
                fontsize=8 if len(labels) == 7 else 9,
            )
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


@torch.no_grad()
def _predict_heads(model: LaBSEDualCoralMLP, X: np.ndarray, device: str) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    loader = DataLoader(TensorDataset(torch.from_numpy(X)), batch_size=512, shuffle=False)
    coral_probs_list: list[np.ndarray] = []
    softmax_probs_list: list[np.ndarray] = []
    for (xb,) in loader:
        xb = xb.to(device)
        out = model(xb)
        q = torch.sigmoid(out["coral_logits"]).cpu().numpy()
        p_coral = coral_probs_to_class_probs(q)
        p_soft = F.softmax(out["softmax_logits"], dim=-1).cpu().numpy()
        coral_probs_list.append(p_coral)
        softmax_probs_list.append(p_soft)
    return np.vstack(coral_probs_list), np.vstack(softmax_probs_list)


def _train_one_run(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    *,
    dropout: float,
    seed: int,
    device: str,
) -> tuple[LaBSEDualCoralMLP, dict[str, Any]]:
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
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    stale = 0

    t0 = time.perf_counter()
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        tr_loss_sum = 0.0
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
            tr_loss_sum += float(loss.item()) * len(yb)
            n_tr += len(yb)

        model.eval()
        va_loss_sum = 0.0
        n_va = 0
        with torch.no_grad():
            for xb, yb in va_loader:
                xb, yb = xb.to(device), yb.to(device)
                out = model(xb)
                ce = F.cross_entropy(out["softmax_logits"], yb)
                cl = coral_loss_fn(out["coral_logits"], yb)
                loss = ce + LAMBDA_CORAL * cl
                va_loss_sum += float(loss.item()) * len(yb)
                n_va += len(yb)
        va_loss = va_loss_sum / n_va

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
    }


def _build_and_verify_pred_df(
    row_ids: np.ndarray,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    variant: str,
    seed: int,
) -> pd.DataFrame:
    y_pred = y_prob.argmax(axis=1)
    row_sums = y_prob.sum(axis=1)
    assert len(row_ids) == len(y_true) == len(y_prob)
    assert bool(np.all(np.isfinite(y_prob))), f"Non-finite probs for {variant} seed {seed}"
    assert bool(np.all((y_prob >= 0.0) & (y_prob <= 1.0))), f"Probs out of [0,1] for {variant} seed {seed}"
    assert bool(np.allclose(row_sums, 1.0, atol=1e-5)), f"Probs don't sum to 1 for {variant} seed {seed}"

    data: dict[str, Any] = {
        "row_id": row_ids.astype(np.int64),
        "true_label": [ORDINAL_TO_LABEL[int(i)] for i in y_true],
        "predicted_label": [ORDINAL_TO_LABEL[int(i)] for i in y_pred],
    }
    for idx, cls_lbl in enumerate(CLASSES):
        data[f"prob_{cls_lbl.replace('-', '_')}"] = y_prob[:, idx].astype(np.float64)
    data["variant"] = variant
    data["seed"] = int(seed)
    df = pd.DataFrame(data)
    assert df["row_id"].isna().sum() == 0 and df["row_id"].duplicated().sum() == 0
    return df


def main() -> None:
    for sub in (
        "hyperparameter_search",
        "embeddings",
        "metrics",
        "predictions/validation",
        "predictions/test",
        "confusion_matrices/coral",
        "confusion_matrices/softmax",
        "confusion_matrices/blend",
    ):
        (OUT_DIR / sub).mkdir(parents=True, exist_ok=True)
    for s in SEEDS:
        (OUT_DIR / "checkpoints" / f"seed_{s}").mkdir(parents=True, exist_ok=True)

    print("1/6 Verifying approved Strategy A splits & LaBSE caches...")
    split_infos = verify_approved_splits()
    emb_manifests = ensure_all_labse_embeddings()
    (OUT_DIR / "embeddings" / "embedding_generation_log.json").write_text(json.dumps(emb_manifests, indent=2))

    # Load targets & empty counts
    tr_df = pd.read_parquet(SPLITS_DIR / "train.parquet", columns=["row_id", "ingredients_normalized", "environmental_score_grade"])
    va_df = pd.read_parquet(SPLITS_DIR / "validation.parquet", columns=["row_id", "ingredients_normalized", "environmental_score_grade"])
    te_df = pd.read_parquet(SPLITS_DIR / "test.parquet", columns=["row_id", "ingredients_normalized", "environmental_score_grade"])

    empty_stats = {}
    for name, df in [("train", tr_df), ("validation", va_df), ("test", te_df)]:
        cnt = int((df["ingredients_normalized"].fillna("").astype(str).str.strip() == "").sum())
        empty_stats[name] = {"count": cnt, "pct": round(cnt / len(df) * 100.0, 4), "total": len(df)}

    X_tr = np.load(CACHE_DIR / "train.npy").astype(np.float32)
    X_va = np.load(CACHE_DIR / "validation.npy").astype(np.float32)
    X_te = np.load(CACHE_DIR / "test.npy").astype(np.float32)
    assert X_tr.shape == (len(tr_df), EMBEDDING_DIM)
    assert X_va.shape == (len(va_df), EMBEDDING_DIM)
    assert X_te.shape == (len(te_df), EMBEDDING_DIM)

    y_tr = labels_to_ordinal(tr_df["environmental_score_grade"].values)
    y_va = labels_to_ordinal(va_df["environmental_score_grade"].values)
    y_te = labels_to_ordinal(te_df["environmental_score_grade"].values)

    device = _select_device()
    print(f"2/6 Running dropout selection (grid={DROPOUT_GRID}, seed=0) on device={device}...")

    val_cand_rows: list[dict[str, Any]] = []
    blend_search_all: list[dict[str, Any]] = []

    for dp in DROPOUT_GRID:
        model, fit_info = _train_one_run(X_tr, y_tr, X_va, y_va, dropout=dp, seed=0, device=device)
        p_c_va, p_s_va = _predict_heads(model, X_va, device)

        m_c = compute_all_metrics(y_va, p_c_va.argmax(axis=1), p_c_va)
        m_s = compute_all_metrics(y_va, p_s_va.argmax(axis=1), p_s_va)
        best_w, best_t, b_rows = tune_blend_and_temperature(y_va, p_c_va, p_s_va)
        for br in b_rows:
            blend_search_all.append({"dropout": dp, **br})

        p_b_va = blend_and_scale_probs(p_c_va, p_s_va, best_w, best_t)
        m_b = compute_all_metrics(y_va, p_b_va.argmax(axis=1), p_b_va)

        val_cand_rows.append({
            "dropout": dp,
            "best_epoch": fit_info["best_epoch"],
            "best_val_loss": fit_info["best_val_loss"],
            "val_coral_macro_f1": m_c["macro_f1"],
            "val_coral_mae": m_c["ordinal_mae"],
            "val_softmax_macro_f1": m_s["macro_f1"],
            "val_softmax_mae": m_s["ordinal_mae"],
            "selected_w_coral": best_w,
            "selected_temperature": best_t,
            "val_blend_macro_f1": m_b["macro_f1"],
            "val_blend_mae": m_b["ordinal_mae"],
            "val_blend_log_loss": m_b["multiclass_log_loss"],
            "val_blend_exact_acc": m_b["exact_accuracy"],
            "training_duration_sec": fit_info["training_duration_sec"],
        })
        print(
            f"    dropout={dp} | best_ep={fit_info['best_epoch']} val_loss={fit_info['best_val_loss']:.4f} | "
            f"CORAL F1={m_c['macro_f1']:.4f} Softmax F1={m_s['macro_f1']:.4f} "
            f"Blend(w={best_w}, T={best_t:.3f}) F1={m_b['macro_f1']:.4f} MAE={m_b['ordinal_mae']:.4f}"
        )

    pd.DataFrame(val_cand_rows).to_csv(OUT_DIR / "hyperparameter_search" / "m2_validation_results.csv", index=False)
    pd.DataFrame(blend_search_all).to_csv(OUT_DIR / "hyperparameter_search" / "m2_blend_search.csv", index=False)

    best_cand = sorted(
        val_cand_rows,
        key=lambda r: (-r["val_blend_macro_f1"], r["val_blend_mae"], r["val_blend_log_loss"]),
    )[0]
    frozen_dropout = float(best_cand["dropout"])
    frozen_w = float(best_cand["selected_w_coral"])
    frozen_t = float(best_cand["selected_temperature"])
    print(f"3/6 Frozen configuration: dropout={frozen_dropout}, w_coral={frozen_w}, temperature={frozen_t:.4f}")

    print(f"4/6 Running 5-seed final training (seeds={SEEDS}) with frozen config...")
    seed_logs: list[dict[str, Any]] = []
    val_metrics_by_variant: dict[str, dict[int, dict[str, Any]]] = {"coral": {}, "softmax": {}, "blend": {}}
    test_metrics_by_variant: dict[str, dict[int, dict[str, Any]]] = {"coral": {}, "softmax": {}, "blend": {}}

    seed0_val_probs: dict[str, np.ndarray] = {}
    seed0_test_probs: dict[str, np.ndarray] = {}

    for s in SEEDS:
        model, fit_info = _train_one_run(X_tr, y_tr, X_va, y_va, dropout=frozen_dropout, seed=s, device=device)
        seed_logs.append(fit_info)

        # Save checkpoint + metadata
        ckpt_dir = OUT_DIR / "checkpoints" / f"seed_{s}"
        torch.save(model.state_dict(), ckpt_dir / "model.pt")
        (ckpt_dir / "checkpoint_meta.json").write_text(json.dumps({
            **fit_info,
            "frozen_w_coral": frozen_w,
            "frozen_temperature": frozen_t,
            "lambda_coral": LAMBDA_CORAL,
            "in_dim": EMBEDDING_DIM,
            "hidden": [512, 256],
            "num_classes": 7,
        }, indent=2))

        p_c_va, p_s_va = _predict_heads(model, X_va, device)
        p_b_va = blend_and_scale_probs(p_c_va, p_s_va, frozen_w, frozen_t)

        p_c_te, p_s_te = _predict_heads(model, X_te, device)
        p_b_te = blend_and_scale_probs(p_c_te, p_s_te, frozen_w, frozen_t)

        for variant, p_va, p_te in [
            ("coral", p_c_va, p_c_te),
            ("softmax", p_s_va, p_s_te),
            ("blend", p_b_va, p_b_te),
        ]:
            val_pred_df = _build_and_verify_pred_df(va_df["row_id"].values, y_va, p_va, variant=variant, seed=s)
            test_pred_df = _build_and_verify_pred_df(te_df["row_id"].values, y_te, p_te, variant=variant, seed=s)
            val_pred_df.to_parquet(OUT_DIR / "predictions" / "validation" / f"m2_seed{s}_{variant}.parquet", index=False)
            test_pred_df.to_parquet(OUT_DIR / "predictions" / "test" / f"m2_seed{s}_{variant}.parquet", index=False)

            val_metrics_by_variant[variant][s] = compute_all_metrics(y_va, p_va.argmax(axis=1), p_va)
            test_metrics_by_variant[variant][s] = compute_all_metrics(y_te, p_te.argmax(axis=1), p_te)

            if s == 0:
                seed0_val_probs[variant] = p_va
                seed0_test_probs[variant] = p_te

        print(
            f"    seed={s} | ep={fit_info['best_epoch']:2d} | test blend acc={test_metrics_by_variant['blend'][s]['exact_accuracy']*100:.2f}% "
            f"macro_f1={test_metrics_by_variant['blend'][s]['macro_f1']:.4f} mae={test_metrics_by_variant['blend'][s]['ordinal_mae']:.4f} "
            f"qwk={test_metrics_by_variant['blend'][s]['qwk']:.4f} ({fit_info['training_duration_sec']:.1f}s)"
        )

    print("5/6 Computing seed-0 bootstrap CIs, 5-seed mean±std summary, and confusion matrices...")
    summary_metric_keys = [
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

    val_metrics_out: dict[str, Any] = {}
    test_metrics_out: dict[str, Any] = {}
    seed_summary_rows: list[dict[str, Any]] = []

    for variant in ("coral", "softmax", "blend"):
        val_ci_s0 = compute_bootstrap_cis(
            y_va, seed0_val_probs[variant].argmax(axis=1), seed0_val_probs[variant],
            n_resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED,
        )
        test_ci_s0 = compute_bootstrap_cis(
            y_te, seed0_test_probs[variant].argmax(axis=1), seed0_test_probs[variant],
            n_resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED,
        )

        val_agg = {}
        test_agg = {}
        for k in summary_metric_keys:
            v_vals = np.array([val_metrics_by_variant[variant][s][k] for s in SEEDS], dtype=np.float64)
            t_vals = np.array([test_metrics_by_variant[variant][s][k] for s in SEEDS], dtype=np.float64)
            val_agg[k] = {"mean": float(v_vals.mean()), "std": float(v_vals.std(ddof=1))}
            test_agg[k] = {"mean": float(t_vals.mean()), "std": float(t_vals.std(ddof=1))}
            seed_summary_rows.append({
                "variant": variant,
                "metric": k,
                "val_mean": float(v_vals.mean()),
                "val_std": float(v_vals.std(ddof=1)),
                "test_mean": float(t_vals.mean()),
                "test_std": float(t_vals.std(ddof=1)),
                "test_seed0": float(test_metrics_by_variant[variant][0][k]),
            })

        val_metrics_out[variant] = {
            "five_seed_summary": val_agg,
            "seed_0_full": {**val_metrics_by_variant[variant][0], "bootstrap_95_ci": val_ci_s0},
            "per_seed": {str(s): val_metrics_by_variant[variant][s] for s in SEEDS},
        }
        test_metrics_out[variant] = {
            "five_seed_summary": test_agg,
            "seed_0_full": {**test_metrics_by_variant[variant][0], "bootstrap_95_ci": test_ci_s0},
            "per_seed": {str(s): test_metrics_by_variant[variant][s] for s in SEEDS},
        }

        # Confusion matrices for seed-0 test predictions
        cm_dir = OUT_DIR / "confusion_matrices" / variant
        cm7 = np.array(test_metrics_by_variant[variant][0]["confusion_matrix_7class_counts"], dtype=int)
        cm7_norm = np.array(test_metrics_by_variant[variant][0]["confusion_matrix_7class_normalized"], dtype=np.float64)
        cm3 = np.array(test_metrics_by_variant[variant][0]["confusion_matrix_3tier_counts"], dtype=int)
        pd.DataFrame(cm7, index=DISPLAY_CLASSES, columns=DISPLAY_CLASSES).to_csv(cm_dir / f"m2_{variant}_test_7class_counts.csv")
        pd.DataFrame(cm7_norm, index=DISPLAY_CLASSES, columns=DISPLAY_CLASSES).to_csv(cm_dir / f"m2_{variant}_test_7class_normalized.csv")
        pd.DataFrame(cm3, index=TIER_DISPLAY, columns=TIER_DISPLAY).to_csv(cm_dir / f"m2_{variant}_test_3tier.csv")
        _save_cm_png(cm7, DISPLAY_CLASSES, f"M2 ({variant.upper()}, Seed 0) — Test 7-Class Counts", cm_dir / f"m2_{variant}_test_7class.png")
        _save_cm_png(cm3, TIER_DISPLAY, f"M2 ({variant.upper()}, Seed 0) — Test 3-Tier Counts", cm_dir / f"m2_{variant}_test_3tier.png")

    (OUT_DIR / "metrics" / "m2_validation_metrics.json").write_text(json.dumps(val_metrics_out, indent=2))
    (OUT_DIR / "metrics" / "m2_test_metrics.json").write_text(json.dumps(test_metrics_out, indent=2))
    pd.DataFrame(seed_summary_rows).to_csv(OUT_DIR / "metrics" / "m2_seed_summary.csv", index=False)

    # Per-class metrics CSV (all 3 variants, seed-0 test + 5-seed mean F1)
    pc_rows = []
    for variant in ("coral", "softmax", "blend"):
        for lbl in CLASSES:
            s0 = test_metrics_by_variant[variant][0]["per_class"][lbl]
            f1_5 = np.array([test_metrics_by_variant[variant][s]["per_class"][lbl]["f1"] for s in SEEDS])
            pc_rows.append({
                "variant": variant,
                "grade": lbl,
                "display": s0["display"],
                "ordinal": s0["ordinal"],
                "test_seed0_precision": s0["precision"],
                "test_seed0_recall": s0["recall"],
                "test_seed0_f1": s0["f1"],
                "test_5seed_f1_mean": float(f1_5.mean()),
                "test_5seed_f1_std": float(f1_5.std(ddof=1)),
                "support": s0["support"],
                "seed0_predicted_count": s0["predicted_count"],
            })
    pd.DataFrame(pc_rows).to_csv(OUT_DIR / "per_class_metrics.csv", index=False)

    # Save config_m2.yaml & training_log.json
    split_hashes = {s: split_infos[s]["sha256"] for s in ("train", "validation", "test")}
    config_m2 = {
        "experiment_id": "E1_M2",
        "model_name": "Ingredients-Only Frozen LaBSE + MLP (Dual CORAL + Softmax)",
        "split_strategy": "A_conservative",
        "split_hashes": split_hashes,
        "input_feature": "ingredients_normalized",
        "encoder": {
            "model_id": ENCODER_MODEL_ID,
            "pinned_revision": PINNED_REVISION,
            "embedding_dim": EMBEDDING_DIM,
            "max_seq_length": MAX_SEQ_LENGTH,
            "normalize_embeddings": True,
            "frozen": True,
        },
        "architecture": {
            "trunk": [768, 512, 256],
            "coral_head": "shared linear weights + 6 monotonically ordered biases (b_0 >= ... >= b_5)",
            "softmax_head": "7-class linear logits",
            "lambda_coral": LAMBDA_CORAL,
        },
        "training": {
            "optimizer": "Adam", "lr": LR, "weight_decay": WEIGHT_DECAY,
            "batch_size": BATCH_SIZE, "max_epochs": MAX_EPOCHS, "patience": PATIENCE,
            "seeds": SEEDS,
        },
        "frozen_selected": {
            "dropout": frozen_dropout,
            "w_coral": frozen_w,
            "w_softmax": round(1.0 - frozen_w, 1),
            "temperature": frozen_t,
            "temperature_method": "softmax(log(clip(w*p_coral + (1-w)*p_softmax, 1e-15, 1.0)) / T)",
        },
    }
    (OUT_DIR / "config_m2.yaml").write_text(yaml.safe_dump(config_m2, sort_keys=False))

    training_log = {
        "environment": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "torch": torch.__version__,
            "sentence_transformers": sentence_transformers.__version__,
            "transformers": transformers.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
            "device_used_for_mlp": device,
        },
        "split_hashes_verified": split_hashes,
        "empty_ingredients": empty_stats,
        "embedding_manifests": emb_manifests,
        "dropout_selection": {"selected_dropout": frozen_dropout, "selected_w_coral": frozen_w, "selected_temperature": frozen_t},
        "five_seed_runs": seed_logs,
    }
    (OUT_DIR / "training_log.json").write_text(json.dumps(training_log, indent=2))

    print("6/6 Writing phase2a_e1_m2_report.md...")
    m1_test = json.loads(M1_TEST_METRICS_PATH.read_text()) if M1_TEST_METRICS_PATH.exists() else None
    _write_m2_report(OUT_DIR / "phase2a_e1_m2_report.md", config_m2, training_log, val_cand_rows, val_metrics_out, test_metrics_out, m1_test)
    b_agg = test_metrics_out["blend"]["five_seed_summary"]
    print(
        f"M2 complete! Blend 5-seed Test: Acc={b_agg['exact_accuracy']['mean']*100:.2f}±{b_agg['exact_accuracy']['std']*100:.2f}%, "
        f"Macro-F1={b_agg['macro_f1']['mean']:.4f}±{b_agg['macro_f1']['std']:.4f}, "
        f"QWK={b_agg['qwk']['mean']:.4f}±{b_agg['qwk']['std']:.4f}"
    )


def _write_m2_report(
    out_path: Path,
    cfg: dict[str, Any],
    log: dict[str, Any],
    val_cands: list[dict[str, Any]],
    val_out: dict[str, Any],
    test_out: dict[str, Any],
    m1_test: dict[str, Any] | None,
) -> None:
    sel = cfg["frozen_selected"]
    emb = log["embedding_manifests"]
    emp = log["empty_ingredients"]

    def _pm(d: dict[str, Any], k: str, pct: bool = False) -> str:
        m, s = d[k]["mean"], d[k]["std"]
        return f"{m*100:.2f}% ± {s*100:.2f}%" if pct else f"{m:.4f} ± {s:.4f}"

    def _ci(ci: dict[str, Any], k: str, pct: bool = False) -> str:
        lo, hi = ci[k]["ci_95_low"], ci[k]["ci_95_high"]
        return f"[{lo*100:.2f}%, {hi*100:.2f}%]" if pct else f"[{lo:.4f}, {hi:.4f}]"

    lines = [
        "# Phase 2A — E1 / Model 2 (M2): Ingredients-Only Frozen LaBSE + MLP (Dual CORAL + Softmax)",
        "",
        "## 1. Dataset, Split-Hash & Empty-Text Verification",
        f"- Approved split: **Strategy A (`A_conservative`)** — Train: 31,850, Validation: 6,826, Test: 6,826 (`test_ingredient_unseen` = full test set).",
        f"- SHA-256 verified against `primary_split_approval.json`: `train={log['split_hashes_verified']['train'][:16]}...`, `val={log['split_hashes_verified']['validation'][:16]}...`, `test={log['split_hashes_verified']['test'][:16]}...` (**PASS**).",
        f"- Empty `ingredients_normalized` counts: train={emp['train']['count']}, validation={emp['validation']['count']}, test={emp['test']['count']}.",
        "",
        "## 2. Frozen LaBSE Embedding Cache",
        f"- Model: `{ENCODER_MODEL_ID}` (pinned revision `{PINNED_REVISION}`), dim=`{EMBEDDING_DIM}`, max_seq_length=`{MAX_SEQ_LENGTH}`, `normalize_embeddings=True`, frozen.",
        f"- Cache: `finalyearproj/data/cache/embeddings/LaBSE/ingredients_normalized/`",
        f"  - Train: {emb['train']['unique_text_count_within_split']:,} unique / 31,850 rows on `{emb['train']['device_used']}` in **{emb['train']['generation_duration_sec']:.1f}s**",
        f"  - Validation: {emb['validation']['unique_text_count_within_split']:,} unique / 6,826 rows on `{emb['validation']['device_used']}` in **{emb['validation']['generation_duration_sec']:.1f}s**",
        f"  - Test: {emb['test']['unique_text_count_within_split']:,} unique / 6,826 rows on `{emb['test']['device_used']}` in **{emb['test']['generation_duration_sec']:.1f}s**",
        "",
        "## 3. Architecture, Dropout Selection & Validation-Tuned Blend",
        "- Shared MLP trunk `768 -> 512 -> 256` (ReLU + Dropout) + True CORAL head (shared weights + 6 monotonically ordered biases) + 7-class Softmax head; `total_loss = softmax_CE + 1.0 * coral_loss`; Adam (`lr=1e-3, wd=1e-4, bs=256, max_epochs=100, patience=10`).",
        "",
        "| Dropout | Best Ep | Val Loss | Val CORAL F1 / MAE | Val Softmax F1 / MAE | Tuned `w` / `T` | Val Blend F1 | Val Blend MAE | Val Blend LogLoss |",
        "|---:|---:|---:|---|---|---|---:|---:|---:|",
    ]
    for r in val_cands:
        lines.append(
            f"| {r['dropout']} | {r['best_epoch']} | {r['best_val_loss']:.4f} | "
            f"{r['val_coral_macro_f1']:.4f} / {r['val_coral_mae']:.4f} | "
            f"{r['val_softmax_macro_f1']:.4f} / {r['val_softmax_mae']:.4f} | "
            f"{r['selected_w_coral']:.1f} / {r['selected_temperature']:.4f} | "
            f"{r['val_blend_macro_f1']:.4f} | {r['val_blend_mae']:.4f} | {r['val_blend_log_loss']:.4f} |"
        )
    lines.extend([
        "",
        f"- **Frozen Selected Config:** `dropout={sel['dropout']}`, `w_coral={sel['w_coral']:.1f}` (`w_softmax={sel['w_softmax']:.1f}`), `temperature={sel['temperature']:.4f}`.",
        "",
        "## 4. Five-Seed Test Summary (Mean ± Std across Seeds 0–4) & Seed-0 95% Bootstrap CIs",
        "",
        "| Metric | CORAL-only (5-seed) | Softmax-only (5-seed) | Blend (5-seed) | Blend Seed-0 95% CI |",
        "|---|---:|---:|---:|---|",
    ])
    for label, key, is_pct in [
        ("Exact Accuracy", "exact_accuracy", True),
        ("Adjacent Accuracy (±1)", "adjacent_accuracy_pm1", True),
        ("Three-Tier Accuracy", "three_tier_accuracy", True),
        ("Macro-F1", "macro_f1", False),
        ("Ordinal MAE", "ordinal_mae", False),
        ("Quadratic Weighted Kappa (QWK)", "qwk", False),
        ("Off-by-≥2 Rate", "off_by_2_or_more_pct", False),
        ("Multiclass Log Loss", "multiclass_log_loss", False),
        ("Multiclass Brier Score", "multiclass_brier_score", False),
        ("ECE (10 bins)", "ece", False),
    ]:
        ci_str = _ci(test_out["blend"]["seed_0_full"]["bootstrap_95_ci"], key, is_pct) if key in test_out["blend"]["seed_0_full"]["bootstrap_95_ci"] else "—"
        lines.append(
            f"| {label} | {_pm(test_out['coral']['five_seed_summary'], key, is_pct)} | "
            f"{_pm(test_out['softmax']['five_seed_summary'], key, is_pct)} | "
            f"**{_pm(test_out['blend']['five_seed_summary'], key, is_pct)}** | {ci_str} |"
        )

    lines.extend([
        "",
        "## 5. Per-Grade Test Performance (Blend, Seed 0 + 5-Seed F1)",
        "",
        "| Grade | Display | Support | Seed-0 Precision | Seed-0 Recall | Seed-0 F1 | 5-Seed F1 Mean ± Std |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for lbl in CLASSES:
        s0 = test_out["blend"]["seed_0_full"]["per_class"][lbl]
        f1s = np.array([test_out["blend"]["per_seed"][str(s)]["per_class"][lbl]["f1"] for s in SEEDS])
        lines.append(
            f"| `{lbl}` | {s0['display']} | {s0['support']:,} | {s0['precision']:.4f} | {s0['recall']:.4f} | "
            f"{s0['f1']:.4f} | {f1s.mean():.4f} ± {f1s.std(ddof=1):.4f} |"
        )

    lines.extend([
        "",
        "## 6. Per-Seed Training Log (Frozen Config)",
        "",
        "| Seed | Best Epoch | Stopped Epoch | Best Val Loss | Duration (s) | Test Blend Acc | Test Blend Macro-F1 |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in log["five_seed_runs"]:
        s = r["seed"]
        tm_s = test_out["blend"]["per_seed"][str(s)]
        lines.append(
            f"| {s} | {r['best_epoch']} | {r['stopped_epoch']} | {r['best_val_loss']:.4f} | "
            f"{r['training_duration_sec']:.2f} | {tm_s['exact_accuracy']*100:.2f}% | {tm_s['macro_f1']:.4f} |"
        )

    if m1_test is not None:
        b5 = test_out["blend"]["five_seed_summary"]
        lines.extend([
            "",
            "## 7. Comparison with Completed M1 (Ingredients-Only TF-IDF + LogReg)",
            "",
            "| Metric (Full Test, 6,826 rows) | M1 (TF-IDF + LogReg) | M2 Blend (LaBSE + MLP, 5-seed) | Difference (M2 − M1) |",
            "|---|---:|---:|---:|",
            f"| Exact Accuracy | {m1_test['exact_accuracy']*100:.2f}% | {b5['exact_accuracy']['mean']*100:.2f}% ± {b5['exact_accuracy']['std']*100:.2f}% | {(b5['exact_accuracy']['mean']-m1_test['exact_accuracy'])*100:+.2f} pp |",
            f"| Adjacent Accuracy (±1) | {m1_test['adjacent_accuracy_pm1']*100:.2f}% | {b5['adjacent_accuracy_pm1']['mean']*100:.2f}% ± {b5['adjacent_accuracy_pm1']['std']*100:.2f}% | {(b5['adjacent_accuracy_pm1']['mean']-m1_test['adjacent_accuracy_pm1'])*100:+.2f} pp |",
            f"| Three-Tier Accuracy | {m1_test['three_tier_accuracy']*100:.2f}% | {b5['three_tier_accuracy']['mean']*100:.2f}% ± {b5['three_tier_accuracy']['std']*100:.2f}% | {(b5['three_tier_accuracy']['mean']-m1_test['three_tier_accuracy'])*100:+.2f} pp |",
            f"| Macro-F1 | {m1_test['macro_f1']:.4f} | {b5['macro_f1']['mean']:.4f} ± {b5['macro_f1']['std']:.4f} | {b5['macro_f1']['mean']-m1_test['macro_f1']:+.4f} |",
            f"| Ordinal MAE | {m1_test['ordinal_mae']:.4f} | {b5['ordinal_mae']['mean']:.4f} ± {b5['ordinal_mae']['std']:.4f} | {b5['ordinal_mae']['mean']-m1_test['ordinal_mae']:+.4f} |",
            f"| QWK | {m1_test['qwk']:.4f} | {b5['qwk']['mean']:.4f} ± {b5['qwk']['std']:.4f} | {b5['qwk']['mean']-m1_test['qwk']:+.4f} |",
            f"| Multiclass Log Loss | {m1_test['multiclass_log_loss']:.4f} | {b5['multiclass_log_loss']['mean']:.4f} ± {b5['multiclass_log_loss']['std']:.4f} | {b5['multiclass_log_loss']['mean']-m1_test['multiclass_log_loss']:+.4f} |",
            f"| Multiclass Brier Score | {m1_test['multiclass_brier_score']:.4f} | {b5['multiclass_brier_score']['mean']:.4f} ± {b5['multiclass_brier_score']['std']:.4f} | {b5['multiclass_brier_score']['mean']-m1_test['multiclass_brier_score']:+.4f} |",
            f"| ECE | {m1_test['ece']:.4f} | {b5['ece']['mean']:.4f} ± {b5['ece']['std']:.4f} | {b5['ece']['mean']-m1_test['ece']:+.4f} |",
        ])

    lines.extend([
        "",
        "## 8. Limitations & Deviations",
        "- 84 identical-description groups with conflicting grades; 69 provenance ties remain pending human review; multilingual ingredient text; Strategy A ingredient-disjoint test evaluation.",
        "- Statistical significance is not claimed from overlapping confidence intervals alone.",
        "",
        "**STOPPED after M2** — awaiting explicit approval before starting M3a or any other model.",
        "",
    ])
    out_path.write_text("\n".join(lines))


if __name__ == "__main__":
    main()
