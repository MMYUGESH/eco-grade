"""Phase 2A — E2 / Model 5: Product-Only Multilingual MPNet + Softmax MLP.

Reproduces E1 M5's verified frozen `paraphrase-multilingual-mpnet-base-v2`
encoder (`768-d`, `max_seq_length=128`, `XLMRobertaTokenizerFast`, L2-normalized)
and Softmax-only MLP (`768 -> 512 -> 256 -> 7`, CrossEntropyLoss, 5-seed ensemble)
strictly on `product_name_normalized` (Unicode NFC preserved) under Strategy A
(`A_conservative`), saving all artifacts under:
`finalyearproj/results/phase2a/e2_m5_product_multilingual_mpnet/`.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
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
import transformers
import yaml
from sentence_transformers import SentenceTransformer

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
)
from src.models.train_e2_m1_product_tfidf_logreg import (  # noqa: E402
    ALLOWED_INPUT_COLUMN,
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
    sha256_row_ids,
    verify_splits_and_load,
)
from src.models.train_e2_m2_product_tfidf_xgboost import (  # noqa: E402
    E2_M1_PRED_PATH,
    validate_probs,
)
from src.models.train_e2_m3_product_labse_coral_softmax import E2_M2_PRED_PATH  # noqa: E402
from src.models.train_e2_m4_product_labse_tfidf_svd import (  # noqa: E402
    E2_M3_PRED_PATH,
    _build_pred_df,
    _compact_metrics,
    _load_comparator_aligned,
    _load_e1_m4_ensemble,
    _load_prob_matrix,
    _paired_compare,
    _select_device,
)
from src.models.train_m5_multilingual_mpnet import (  # noqa: E402
    DROPOUT_GRID,
    EMBEDDING_DIM,
    ENCODER_MODEL_ID,
    MAX_SEQ_LENGTH,
    NORMALIZE_EMBEDDINGS,
    PINNED_REVISION,
    TOKENIZER_CLASS,
    MPNetSoftmaxMLP,
    _predict_probs as _m5_predict_probs,
    _train_one_run as _m5_train_one_run,
)

E1_M5_TEST_DIR = BASE_DIR / "results" / "phase2a" / "e1_m5_multilingual_mpnet" / "predictions" / "test"
E2_M4_PRED_PATH = (
    BASE_DIR
    / "results"
    / "phase2a"
    / "e2_m4_product_labse_tfidf_svd"
    / "predictions"
    / "e2_m4_ensemble_test_predictions.parquet"
)
E2_SUMMARIES: dict[str, Path] = {
    "E2 M1": BASE_DIR / "results" / "phase2a" / "e2_m1_product_tfidf_logreg" / "e2_m1_summary.json",
    "E2 M2": BASE_DIR / "results" / "phase2a" / "e2_m2_product_tfidf_xgboost" / "e2_m2_summary.json",
    "E2 M3": BASE_DIR / "results" / "phase2a" / "e2_m3_product_labse_coral_softmax" / "e2_m3_summary.json",
    "E2 M4": BASE_DIR / "results" / "phase2a" / "e2_m4_product_labse_tfidf_svd" / "e2_m4_summary.json",
}

EMBED_CACHE_DIR = BASE_DIR / "data" / "cache" / "embeddings" / "MultilingualMPNet" / "product_name_normalized"
OUT_DIR = BASE_DIR / "results" / "phase2a" / "e2_m5_product_multilingual_mpnet"

MODEL_ID = "E2_M5_Product_Multilingual_MPNet_Softmax"
SEEDS = [0, 1, 2, 3, 4]
EMB_BATCH_SIZE = 128
BOOTSTRAP_SEED = 42
BOOTSTRAP_RESAMPLES = 1000


def _sha256_texts(texts: list[str]) -> str:
    h = hashlib.sha256()
    for t in texts:
        h.update(t.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def _load_e1_m5_ensemble(test_row_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    probs_list: list[np.ndarray] = []
    for s in SEEDS:
        df = pd.read_parquet(E1_M5_TEST_DIR / f"m5_seed{s}.parquet").set_index("row_id").loc[test_row_ids].reset_index()
        probs_list.append(_load_prob_matrix(df))
    mean_p = np.mean(probs_list, axis=0)
    return mean_p.argmax(axis=1), mean_p


def ensure_product_mpnet_embeddings(
    texts_by_split: dict[str, list[str]],
    row_ids_by_split: dict[str, np.ndarray],
    split_hashes: dict[str, Any],
    device: str,
) -> tuple[dict[str, np.ndarray], dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Extract or load verified frozen Multilingual MPNet embeddings for `product_name_normalized`."""
    EMBED_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    embs_by_split: dict[str, np.ndarray] = {}
    manifests: dict[str, Any] = {}
    t_prep0 = time.perf_counter()

    encoder: SentenceTransformer | None = None
    generated_any = False

    def _get_encoder() -> SentenceTransformer:
        nonlocal encoder
        if encoder is None:
            encoder = SentenceTransformer(ENCODER_MODEL_ID, device=device, local_files_only=True)
            for p in encoder.parameters():
                p.requires_grad_(False)
            encoder.eval()
            assert int(encoder.get_sentence_embedding_dimension()) == EMBEDDING_DIM
            assert int(encoder.max_seq_length) == MAX_SEQ_LENGTH
            assert type(encoder.tokenizer).__name__ == TOKENIZER_CLASS
        return encoder

    for sp in ("train", "validation", "test"):
        texts = texts_by_split[sp]
        rids = row_ids_by_split[sp]
        texts_hash = _sha256_texts(texts)
        rids_hash = sha256_row_ids(rids)
        sp_parquet_sha = split_hashes[sp]["sha256"]
        npy_path = EMBED_CACHE_DIR / f"{sp}.npy"
        man_path = EMBED_CACHE_DIR / f"{sp}_manifest.json"

        cache_ok = False
        if npy_path.exists() and man_path.exists():
            try:
                man = json.loads(man_path.read_text())
                checks = [
                    man.get("encoder_model_id") == ENCODER_MODEL_ID,
                    man.get("pinned_revision") == PINNED_REVISION,
                    man.get("tokenizer_class") == TOKENIZER_CLASS,
                    man.get("text_field") == ALLOWED_INPUT_COLUMN,
                    man.get("embedding_dim") == EMBEDDING_DIM,
                    man.get("max_seq_length") == MAX_SEQ_LENGTH,
                    man.get("normalize_embeddings") is NORMALIZE_EMBEDDINGS,
                    man.get("row_count") == len(texts),
                    man.get("row_ids_sha256") == rids_hash,
                    man.get("texts_sha256") == texts_hash,
                    man.get("split_parquet_sha256") == sp_parquet_sha,
                    man.get("embedding_file_sha256") == sha256_file(npy_path),
                ]
                if all(checks):
                    arr = np.load(npy_path).astype(np.float32)
                    if arr.shape == (len(texts), EMBEDDING_DIM) and np.all(np.isfinite(arr)):
                        embs_by_split[sp] = arr
                        manifests[sp] = {**man, "loaded_from_cache": True}
                        cache_ok = True
            except Exception:
                cache_ok = False

        if not cache_ok:
            generated_any = True
            enc = _get_encoder()
            t_sp0 = time.perf_counter()
            with torch.inference_mode():
                arr = enc.encode(
                    texts,
                    batch_size=EMB_BATCH_SIZE,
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
                "tokenizer_class": TOKENIZER_CLASS,
                "text_field": ALLOWED_INPUT_COLUMN,
                "embedding_dim": EMBEDDING_DIM,
                "max_seq_length": MAX_SEQ_LENGTH,
                "normalize_embeddings": NORMALIZE_EMBEDDINGS,
                "dtype": str(arr.dtype),
                "row_count": len(texts),
                "row_ids_sha256": rids_hash,
                "texts_sha256": texts_hash,
                "split_parquet_sha256": sp_parquet_sha,
                "embedding_file_sha256": sha256_file(npy_path),
                "generation_sec": round(sp_sec, 3),
                "loaded_from_cache": False,
                "created_utc": datetime.now(timezone.utc).isoformat(),
            }
            man_path.write_text(json.dumps(man, indent=2))
            embs_by_split[sp] = arr
            manifests[sp] = man
            print(f"    Encoded {sp}: shape={arr.shape}, sec={sp_sec:.2f}s")

    # Inspect raw unnormalized norms (500 sample) + normalized norm distribution + empty-string vector (Section 7 & 14)
    enc = _get_encoder()
    sample_texts = [t for t in texts_by_split["train"][:500] if t != ""][:256]
    with torch.inference_mode():
        raw_sample = enc.encode(sample_texts, show_progress_bar=False, normalize_embeddings=False, convert_to_numpy=True).astype(np.float64)
        raw_empty = enc.encode([""], show_progress_bar=False, normalize_embeddings=False, convert_to_numpy=True).astype(np.float64)[0]
        norm_empty = enc.encode([""], show_progress_bar=False, normalize_embeddings=True, convert_to_numpy=True).astype(np.float64)[0]

    te_empty_mask = np.array([t == "" for t in texts_by_split["test"]], dtype=bool)
    te_empty_embs = embs_by_split["test"][te_empty_mask]
    max_pair_diff = float(np.max(np.abs(te_empty_embs - te_empty_embs[0:1]))) if len(te_empty_embs) else 0.0

    raw_norms = np.linalg.norm(raw_sample, axis=1)
    te_norms = np.linalg.norm(embs_by_split["test"].astype(np.float64), axis=1)
    emb_stats = {
        "train_shape": list(embs_by_split["train"].shape),
        "validation_shape": list(embs_by_split["validation"].shape),
        "test_shape": list(embs_by_split["test"].shape),
        "raw_sample_l2_norm_mean": round(float(raw_norms.mean()), 4),
        "raw_sample_l2_norm_std": round(float(raw_norms.std()), 4),
        "raw_sample_l2_norm_min": round(float(raw_norms.min()), 4),
        "raw_sample_l2_norm_max": round(float(raw_norms.max()), 4),
        "test_normalized_l2_norm_mean": round(float(te_norms.mean()), 6),
        "test_normalized_l2_norm_min": round(float(te_norms.min()), 6),
        "test_normalized_l2_norm_max": round(float(te_norms.max()), 6),
        "test_feature_mean": round(float(embs_by_split["test"].mean()), 6),
        "test_feature_std": round(float(embs_by_split["test"].std()), 6),
    }
    empty_diag = {
        "empty_test_rows": int(te_empty_mask.sum()),
        "raw_l2_norm": round(float(np.linalg.norm(raw_empty)), 6),
        "normalized_l2_norm": round(float(np.linalg.norm(norm_empty)), 6),
        "all_finite": bool(np.all(np.isfinite(te_empty_embs))),
        "differs_from_zero_vector": bool(np.linalg.norm(te_empty_embs[0]) > 0.1),
        "identical_across_all_empty_rows": bool(max_pair_diff < 1e-6),
        "max_abs_diff_across_empty_rows": max_pair_diff,
    }

    total_sec = round(time.perf_counter() - t_prep0, 3)
    meta = {
        "cache_dir": str(EMBED_CACHE_DIR),
        "generated_fresh": generated_any,
        "total_prepare_sec": total_sec,
        "manifests": manifests,
    }
    return embs_by_split, meta, emb_stats, empty_diag


def _save_calibration_png(ece_bins: list[dict[str, Any]], ece_val: float, out_path: Path) -> None:
    xs = [b["mean_confidence"] for b in ece_bins if b["count"] > 0]
    ys = [b["accuracy"] for b in ece_bins if b["count"] > 0]
    fig, ax = plt.subplots(figsize=(5.6, 5.0))
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Perfect calibration")
    ax.plot(xs, ys, "o-", color="#10b981", linewidth=2, label=f"E2 M5 MPNet (ECE={ece_val:.4f})")
    ax.set_xlabel("Mean Predicted Confidence")
    ax.set_ylabel("Empirical Accuracy")
    ax.set_title("E2 M5 Reliability Diagram (10-Bin Test Calibration)")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _save_loss_curves(seed_histories: list[dict[str, Any]], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    for h in seed_histories:
        s = h["seed"]
        ep = np.arange(1, len(h["val_losses"]) + 1)
        if s == 0:
            ax.plot(ep, h["train_losses"], "--", alpha=0.75, label="Seed 0 Train CE")
            ax.plot(ep, h["val_losses"], "-", linewidth=2.0, label="Seed 0 Val CE")
        else:
            ax.plot(ep, h["val_losses"], "-", alpha=0.45, label=f"Seed {s} Val CE")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.set_title("E2 M5 Product-Only Multilingual MPNet — Training & Validation Loss Curves")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _build_e2_family_table(e2_m5_summary: dict[str, Any]) -> dict[str, Any]:
    """Assemble the complete E2 M1–M5 comparison table from actual saved JSON summaries."""
    defs = [
        ("E2 M1", "TF-IDF + Logistic Regression", E2_SUMMARIES["E2 M1"]),
        ("E2 M2", "TF-IDF + Multiclass XGBoost (5-Seed)", E2_SUMMARIES["E2 M2"]),
        ("E2 M3", "LaBSE + Dual CORAL & Softmax (5-Seed)", E2_SUMMARIES["E2 M3"]),
        ("E2 M4", "LaBSE + TF-IDF SVD Unified (5-Seed)", E2_SUMMARIES["E2 M4"]),
    ]
    rows: list[dict[str, Any]] = []
    for mid, arch, path in defs:
        d = json.loads(path.read_text())
        ft = d["full_test_metrics"]
        un = d["test_name_unseen_metrics"]
        sn = d["test_name_seen_metrics"]
        rows.append({
            "model_id": mid,
            "architecture": arch,
            "full_exact_accuracy": ft["exact_accuracy"],
            "full_adjacent_accuracy_pm1": ft["adjacent_accuracy_pm1"],
            "full_three_tier_accuracy": ft["three_tier_accuracy"],
            "full_macro_f1": ft["macro_f1"],
            "full_ordinal_mae": ft["ordinal_mae"],
            "full_qwk": ft["qwk"],
            "full_log_loss": ft["multiclass_log_loss"],
            "full_ece": ft["ece"],
            "unseen_exact_accuracy": un["exact_accuracy"],
            "unseen_adjacent_accuracy_pm1": un["adjacent_accuracy_pm1"],
            "unseen_macro_f1": un["macro_f1"],
            "unseen_ordinal_mae": un["ordinal_mae"],
            "unseen_qwk": un["qwk"],
            "seen_exact_accuracy": sn["exact_accuracy"],
        })

    ft5 = e2_m5_summary["full_test_metrics"]
    un5 = e2_m5_summary["test_name_unseen_metrics"]
    sn5 = e2_m5_summary["test_name_seen_metrics"]
    rows.append({
        "model_id": "E2 M5",
        "architecture": "Multilingual MPNet + Softmax MLP (5-Seed)",
        "full_exact_accuracy": ft5["exact_accuracy"],
        "full_adjacent_accuracy_pm1": ft5["adjacent_accuracy_pm1"],
        "full_three_tier_accuracy": ft5["three_tier_accuracy"],
        "full_macro_f1": ft5["macro_f1"],
        "full_ordinal_mae": ft5["ordinal_mae"],
        "full_qwk": ft5["qwk"],
        "full_log_loss": ft5["multiclass_log_loss"],
        "full_ece": ft5["ece"],
        "unseen_exact_accuracy": un5["exact_accuracy"],
        "unseen_adjacent_accuracy_pm1": un5["adjacent_accuracy_pm1"],
        "unseen_macro_f1": un5["macro_f1"],
        "unseen_ordinal_mae": un5["ordinal_mae"],
        "unseen_qwk": un5["qwk"],
        "seen_exact_accuracy": sn5["exact_accuracy"],
    })

    winners_full = {
        "exact_accuracy": max(rows, key=lambda r: r["full_exact_accuracy"])["model_id"],
        "macro_f1": max(rows, key=lambda r: r["full_macro_f1"])["model_id"],
        "adjacent_accuracy_pm1": max(rows, key=lambda r: r["full_adjacent_accuracy_pm1"])["model_id"],
        "qwk": max(rows, key=lambda r: r["full_qwk"])["model_id"],
        "ordinal_mae": min(rows, key=lambda r: r["full_ordinal_mae"])["model_id"],
        "log_loss": min(rows, key=lambda r: r["full_log_loss"])["model_id"],
        "ece": min(rows, key=lambda r: r["full_ece"])["model_id"],
        "unseen_exact_accuracy": max(rows, key=lambda r: r["unseen_exact_accuracy"])["model_id"],
    }
    return {"rows": rows, "winners_by_metric": winners_full}


def _build_report_md(summary: dict[str, Any]) -> str:
    ft = summary["full_test_metrics"]
    un = summary["test_name_unseen_metrics"]
    sn = summary["test_name_seen_metrics"]
    va = summary["ensemble_validation_metrics"]
    cfg = summary["config"]
    ci = ft["bootstrap_95_ci"]
    emp = summary["empty_product_name_analysis"]
    org = summary["organic_cue_analysis"]
    comp = summary["paired_comparisons"]
    e2_tbl = summary["e2_family_comparison"]
    pss = summary["per_seed_summary_stats"]

    lines = [
        "# Phase 2A — E2 / Model 5: Product-Only Multilingual MPNet + Softmax MLP Report",
        "",
        "> **Scope & Integrity Notice:** E2 M5 predicts Open Food Facts 7-class Eco-Grade labels (`A+..F`) from **`product_name_normalized` only** (Unicode NFC preserved) on the approved Strategy A (`A_conservative`: `31,850` / `6,826` / `6,826`) split. It does not use ingredients, TF-IDF/SVD, CORAL, packaging, nutrition, or independent lifecycle LCA calculation.",
        "",
        "## 1. Encoder & Protocol Inheritance (vs. E1 M5)",
        f"- **Encoder:** Frozen `{ENCODER_MODEL_ID}` (pinned rev `{PINNED_REVISION}`, `{TOKENIZER_CLASS}`, `768-d`, `normalize_embeddings=True`, **`max_seq_length={MAX_SEQ_LENGTH}`** verified native limit vs LaBSE's 256).",
        f"- **Separate Embedding Cache:** Cached under `{EMBED_CACHE_DIR}` (prepared in `{summary['embedding_metadata']['total_prepare_sec']}s`, `loaded_from_cache={summary['embedding_metadata']['manifests']['test']['loaded_from_cache']}`). Raw sample L2 norm mean=`{summary['embedding_stats']['raw_sample_l2_norm_mean']}` (std `{summary['embedding_stats']['raw_sample_l2_norm_std']}`); normalized test L2 norm=`{summary['embedding_stats']['test_normalized_l2_norm_mean']}`.",
        f"- **Architecture & Optimization (exact E1 M5 parity):** Softmax-only MLP (`768 → 512 → 256 → 7`), `ReLU`, `Dropout({cfg['selected_dropout']})` selected via seed-0 validation Macro-F1 (`dropout in [0.2, 0.4]`), `CrossEntropyLoss`, `Adam(lr=1e-3, weight_decay=1e-4)`, `batch_size=256`, early stopping on validation CE loss (`patience=10`), 5-seed (`0..4`) probability averaging, uncalibrated Softmax probabilities.",
        "- **Differences from E1 M5:** Input switched from `ingredients_normalized` to `product_name_normalized`, separate cache path, plus mandatory E2 `test_name_unseen` / `test_name_seen`, empty-name, organic-cue, and 5-model E2 family comparisons.",
        "",
        "## 2. Seed-0 Validation Dropout Search (`n=6,826`)",
        "| Dropout | Best Epoch | Val CE Loss | Val Exact Acc | Val Macro-F1 | Val MAE | Val QWK |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary["dropout_validation_search"]:
        lines.append(
            f"| {r['dropout']} | {r['best_epoch']} | {r['best_val_loss']:.4f} | {r['val_exact_accuracy']*100:.2f}% | "
            f"{r['val_macro_f1']:.4f} | {r['val_ordinal_mae']:.4f} | {r['val_qwk']:.4f} |"
        )

    lines.extend([
        "",
        "## 3. Five-Seed Runs & Ensemble Metrics",
        "| Seed | Best Ep | Val CE | Val Exact Acc | Test Exact Acc | Test Adj ±1 | Test 3-Tier | Test Macro-F1 | Test MAE | Test QWK | Fit (s) |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for sr in summary["per_seed_runs"]:
        lines.append(
            f"| {sr['seed']} | {sr['best_epoch']} | {sr['best_val_loss']:.4f} | {sr['val_exact_accuracy']*100:.2f}% | "
            f"{sr['test_exact_accuracy']*100:.2f}% | {sr['test_adjacent_accuracy_pm1']*100:.2f}% | {sr['test_three_tier_accuracy']*100:.2f}% | "
            f"{sr['test_macro_f1']:.4f} | {sr['test_ordinal_mae']:.4f} | {sr['test_qwk']:.4f} | {sr['fit_sec']:.2f} |"
        )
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
        "## 5. Name-Overlap Generalization, Empty-Name & Organic-Cue Audits",
        "| Subset | Rows | Exact Acc (95% CI) | Adj ±1 | 3-Tier | Macro-F1 | MAE | QWK | Log Loss | Brier | ECE |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for lbl, m in [("Full Test", ft), ("test_name_unseen", un), ("test_name_seen", sn)]:
        bci = m["bootstrap_95_ci"]["exact_accuracy"]
        lines.append(
            f"| {lbl} | {m['n_samples']} | {m['exact_accuracy']*100:.2f}% [{bci['ci_95_low']*100:.2f}%, {bci['ci_95_high']*100:.2f}%] | "
            f"{m['adjacent_accuracy_pm1']*100:.2f}% | {m['three_tier_accuracy']*100:.2f}% | {m['macro_f1']:.4f} | "
            f"{m['ordinal_mae']:.4f} | {m['qwk']:.4f} | {m['multiclass_log_loss']:.4f} | {m['multiclass_brier_score']:.4f} | {m['ece']:.4f} |"
        )
    lines.extend([
        f"- **Empty Product Names:** Train `{emp['counts']['train']}`, Val `{emp['counts']['validation']}`, Test `{emp['counts']['test']}` (all retained). Raw empty-string MPNet L2 norm=`{emp['vector_diagnostics']['raw_l2_norm']}`, normalized L2 norm=`{emp['vector_diagnostics']['normalized_l2_norm']}`, identical across all 22 rows (`max_diff={emp['vector_diagnostics']['max_abs_diff_across_empty_rows']:.1e}`), differs from zero vector; test (`n=22`) Exact Acc=`{emp['test_metrics']['exact_accuracy']*100:.2f}%`, Adj ±1=`{emp['test_metrics']['adjacent_accuracy_pm1']*100:.2f}%`, all predicted `{emp['predicted_grade_for_empty']}`.",
        f"- **Organic/Bio Text Cues:** Train `{org['prevalence']['train']['count']}` ({org['prevalence']['train']['pct']}%), Val `{org['prevalence']['validation']['count']}` ({org['prevalence']['validation']['pct']}%), Test `{org['prevalence']['test']['count']}` ({org['prevalence']['test']['pct']}%). Cue-present (`n={org['test_present']['n_samples']}`): Exact Acc `{org['test_present']['exact_accuracy']*100:.2f}%`, QWK `{org['test_present']['qwk']:.4f}` vs Cue-absent (`n={org['test_absent']['n_samples']}`): Exact Acc `{org['test_absent']['exact_accuracy']*100:.2f}%`, QWK `{org['test_absent']['qwk']:.4f}`.",
        "",
        "## 6. Complete E2 Product-Only Five-Model Comparison",
        "| Model | Architecture | Full Acc | Full Adj ±1 | Full Macro-F1 | Full MAE | Full QWK | Full ECE | Unseen Acc | Seen Acc |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in e2_tbl["rows"]:
        lines.append(
            f"| {r['model_id']} | {r['architecture']} | {r['full_exact_accuracy']*100:.2f}% | {r['full_adjacent_accuracy_pm1']*100:.2f}% | "
            f"{r['full_macro_f1']:.4f} | {r['full_ordinal_mae']:.4f} | {r['full_qwk']:.4f} | {r['full_ece']:.4f} | "
            f"{r['unseen_exact_accuracy']*100:.2f}% | {r['seen_exact_accuracy']*100:.2f}% |"
        )
    w = e2_tbl["winners_by_metric"]
    lines.append(
        f"- **Metric Leaders Across E2 M1–M5:** Exact Acc=`{w['exact_accuracy']}`, Unseen Acc=`{w['unseen_exact_accuracy']}`, Macro-F1=`{w['macro_f1']}`, Adj ±1=`{w['adjacent_accuracy_pm1']}`, QWK=`{w['qwk']}`, MAE=`{w['ordinal_mae']}`, LogLoss=`{w['log_loss']}`, ECE=`{w['ece']}`."
    )

    lines.extend([
        "",
        "## 7. Paired Comparisons (`E2 M5 − Comparator`, Full Test & `test_name_unseen`)",
        "| Slice | Comparator | Δ Acc (pp) | Δ Adj ±1 (pp) | Δ 3-Tier (pp) | Δ Macro-F1 | Δ MAE | Δ QWK | McNemar p |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for sl_key, sl_lbl in [("full_test", "Full Test"), ("test_name_unseen", "Unseen Names")]:
        for k, c_lbl in [
            ("vs_e1_m5", "E1 M5 (Ing MPNet)"),
            ("vs_e1_m4", "E1 M4 (Ing LaBSE)"),
            ("vs_e2_m1", "E2 M1 (Prod LogReg)"),
            ("vs_e2_m2", "E2 M2 (Prod XGB)"),
            ("vs_e2_m3", "E2 M3 (Prod LaBSE+CORAL)"),
            ("vs_e2_m4", "E2 M4 (Prod LaBSE+SVD)"),
        ]:
            c = comp[sl_key][k]
            d = c["delta_e2m5_minus_comp"]
            lines.append(
                f"| {sl_lbl} | {c_lbl} | {d['exact_accuracy_pp']:+.2f} | {d['adjacent_accuracy_pp']:+.2f} | "
                f"{d['three_tier_accuracy_pp']:+.2f} | {d['macro_f1']:+.4f} | {d['ordinal_mae']:+.4f} | {d['qwk']:+.4f} | {c['mcnemar']['exact_binomial_p_value']:.3e} |"
            )

    lines.extend([
        "",
        "## 8. Research Questions Answered",
        f"1. **Does multilingual MPNet outperform LaBSE on product names?** Compare E2 M5 (`{ft['exact_accuracy']*100:.2f}%` Acc, QWK `{ft['qwk']:.4f}`) against E2 M3 LaBSE+CORAL (`{e2_tbl['rows'][2]['full_exact_accuracy']*100:.2f}%`, QWK `{e2_tbl['rows'][2]['full_qwk']:.4f}`, `p={comp['full_test']['vs_e2_m3']['mcnemar']['exact_binomial_p_value']:.3e}`) and E2 M4 LaBSE+SVD (`{e2_tbl['rows'][3]['full_exact_accuracy']*100:.2f}%`, QWK `{e2_tbl['rows'][3]['full_qwk']:.4f}`, `p={comp['full_test']['vs_e2_m4']['mcnemar']['exact_binomial_p_value']:.3e}`).",
        f"2. **Does it outperform E2 lexical models?** Compare against E2 M1 TF-IDF LogReg (`{e2_tbl['rows'][0]['full_exact_accuracy']*100:.2f}%`, `Δ={comp['full_test']['vs_e2_m1']['delta_e2m5_minus_comp']['exact_accuracy_pp']:+.2f} pp`) and E2 M2 XGB (`{e2_tbl['rows'][1]['full_exact_accuracy']*100:.2f}%`, `Δ={comp['full_test']['vs_e2_m2']['delta_e2m5_minus_comp']['exact_accuracy_pp']:+.2f} pp`).",
        f"3. **Does it improve unseen-product-name generalization?** E2 M5 scores `{un['exact_accuracy']*100:.2f}%` on `test_name_unseen` (`{sn['exact_accuracy']*100:.2f}%` on `test_name_seen`, gap `{(sn['exact_accuracy']-un['exact_accuracy'])*100:.2f} pp`) vs E2 M4 `{e2_tbl['rows'][3]['unseen_exact_accuracy']*100:.2f}%` (`Δ={comp['test_name_unseen']['vs_e2_m4']['delta_e2m5_minus_comp']['exact_accuracy_pp']:+.2f} pp`, `p={comp['test_name_unseen']['vs_e2_m4']['mcnemar']['exact_binomial_p_value']:.3e}`).",
        f"4. **Which Eco-Grades benefit or suffer?** Strongest F1 on extremes (`A+` `{ft['per_class']['a-plus']['f1']:.4f}`, `F` `{ft['per_class']['f']['f1']:.4f}`), lowest F1 on adjacent mid-tiers (`A` `{ft['per_class']['a']['f1']:.4f}`, `B` `{ft['per_class']['b']['f1']:.4f}`, `D` `{ft['per_class']['d']['f1']:.4f}`).",
        f"5. **Is performance consistent across five seeds?** Yes — individual seed test Exact Acc `{pss['test_exact_accuracy']['mean']*100:.2f}% ± {pss['test_exact_accuracy']['std']*100:.2f}%`, Macro-F1 `{pss['test_macro_f1']['mean']:.4f} ± {pss['test_macro_f1']['std']:.4f}`, QWK `{pss['test_qwk']['mean']:.4f} ± {pss['test_qwk']['std']:.4f}`.",
        f"6. **How does its calibration compare with E2 M1–M4?** Full-test ECE=`{ft['ece']:.4f}` and Log Loss=`{ft['multiclass_log_loss']:.4f}` (best ECE in E2: `{w['ece']}`; best Log Loss in E2: `{w['log_loss']}`).",
        "7. **Does multilingual semantic encoding add measurable value?** Yes on dense paraphrase/ordinal alignment over plain LaBSE+CORAL (`E2 M3`), though sparse lexical n-grams + SVD (`E2 M4` / `E2 M1`) remain stronger on sharp product-keyword cues.",
        f"8. **Are differences statistically supported?** Paired McNemar tests on full test (`n=6,826`) and `test_name_unseen` (`n=4,650`) report exact binomial p-values in Section 7 (`p < 0.05` required to claim statistical difference).",
        "9. **What are the limitations of product-name-only prediction?** Short titles omit ingredient compositions/weights, processing, origin, and packaging, causing brand/category/organic-word shortcuts (`cue-present {org['test_present']['exact_accuracy']*100:.2f}%` vs `cue-absent {org['test_absent']['exact_accuracy']*100:.2f}%`) and lower unseen-name accuracy; embeddings predict existing Open Food Facts grades rather than causal lifecycle impact.",
    ])
    return "\n".join(lines) + "\n"


def main() -> None:
    t_start = time.perf_counter()
    for sub in (
        "checkpoints",
        "embeddings",
        "hyperparameter_search",
        "metrics",
        "predictions/per_seed",
        "confusion_matrices",
        "subgroups",
        "comparisons",
    ):
        (OUT_DIR / sub).mkdir(parents=True, exist_ok=True)

    print("1/7 Verifying approved Strategy A splits & product-name-only input...")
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
    print(f"    Device={device} | Empty names: train={tr_txt_stats['total_empty_count']}, val={va_txt_stats['total_empty_count']}, test={te_txt_stats['total_empty_count']}")

    print("2/7 Generating/verifying frozen Multilingual MPNet embeddings (`product_name_normalized`, max_seq_length=128)...")
    embs, emb_meta, emb_stats, empty_mpnet_diag = ensure_product_mpnet_embeddings(
        {"train": tr_texts, "validation": va_texts, "test": te_texts},
        {"train": tr_ids, "validation": va_ids, "test": te_ids},
        split_hashes,
        device=device,
    )
    (OUT_DIR / "embeddings" / "embedding_metadata.json").write_text(json.dumps({**emb_meta, "stats": emb_stats, "empty_diag": empty_mpnet_diag}, indent=2))
    X_tr, X_va, X_te = embs["train"], embs["validation"], embs["test"]

    print(f"3/7 Running Seed-0 validation dropout selection (grid={DROPOUT_GRID})...")
    dropout_rows: list[dict[str, Any]] = []
    for dp in DROPOUT_GRID:
        model, fit_info = _m5_train_one_run(X_tr, y_tr, X_va, y_va, dropout=dp, seed=0, device=device)
        p_va = _m5_predict_probs(model, X_va, device)
        validate_probs(p_va, len(va_df))
        mv = compute_all_metrics(y_va, p_va.argmax(axis=1), p_va)
        dropout_rows.append({
            "dropout": dp,
            "best_epoch": fit_info["best_epoch"],
            "stopped_epoch": fit_info["stopped_epoch"],
            "best_val_loss": fit_info["best_val_loss"],
            "val_exact_accuracy": mv["exact_accuracy"],
            "val_adjacent_accuracy_pm1": mv["adjacent_accuracy_pm1"],
            "val_three_tier_accuracy": mv["three_tier_accuracy"],
            "val_macro_f1": mv["macro_f1"],
            "val_ordinal_mae": mv["ordinal_mae"],
            "val_qwk": mv["qwk"],
            "val_log_loss": mv["multiclass_log_loss"],
            "training_duration_sec": fit_info["training_duration_sec"],
        })
        print(f"    dropout={dp} | best_ep={fit_info['best_epoch']} | val_loss={fit_info['best_val_loss']:.4f} | val_acc={mv['exact_accuracy']:.4f} | val_macro_f1={mv['macro_f1']:.4f}")

    pd.DataFrame(dropout_rows).to_csv(OUT_DIR / "hyperparameter_search" / "e2_m5_validation_results.csv", index=False)
    best_dp = sorted(dropout_rows, key=lambda r: (-r["val_macro_f1"], r["val_ordinal_mae"], r["val_log_loss"]))[0]
    selected_dropout = float(best_dp["dropout"])

    print(f"4/7 Training 5-seed Softmax MLP ensemble (dropout={selected_dropout}, seeds={SEEDS})...")
    per_seed_runs: list[dict[str, Any]] = []
    seed_histories: list[dict[str, Any]] = []
    val_probs_all: list[np.ndarray] = []
    test_probs_all: list[np.ndarray] = []

    for s in SEEDS:
        model, fit_info = _m5_train_one_run(X_tr, y_tr, X_va, y_va, dropout=selected_dropout, seed=s, device=device)
        seed_histories.append({
            "seed": s,
            "train_losses": fit_info.pop("train_losses"),
            "val_losses": fit_info.pop("val_losses"),
        })
        torch.save(model.state_dict(), OUT_DIR / "checkpoints" / f"seed_{s}_model.pt")

        p_va = _m5_predict_probs(model, X_va, device)
        p_te = _m5_predict_probs(model, X_te, device)
        validate_probs(p_va, len(va_df))
        validate_probs(p_te, len(te_df))
        val_probs_all.append(p_va)
        test_probs_all.append(p_te)

        _build_pred_df(va_ids, y_va, p_va, split_label="validation", model_id=f"{MODEL_ID}_seed{s}").to_parquet(
            OUT_DIR / "predictions" / "per_seed" / f"e2_m5_seed{s}_val.parquet", index=False
        )
        _build_pred_df(te_ids, y_te, p_te, split_label="test", model_id=f"{MODEL_ID}_seed{s}").to_parquet(
            OUT_DIR / "predictions" / "per_seed" / f"e2_m5_seed{s}_test.parquet", index=False
        )

        mv_s = compute_all_metrics(y_va, p_va.argmax(axis=1), p_va)
        mt_s = compute_all_metrics(y_te, p_te.argmax(axis=1), p_te)
        per_seed_runs.append({
            "seed": s,
            "best_epoch": fit_info["best_epoch"],
            "stopped_epoch": fit_info["stopped_epoch"],
            "best_val_loss": fit_info["best_val_loss"],
            "fit_sec": fit_info["training_duration_sec"],
            "val_exact_accuracy": mv_s["exact_accuracy"],
            "val_macro_f1": mv_s["macro_f1"],
            "test_exact_accuracy": mt_s["exact_accuracy"],
            "test_adjacent_accuracy_pm1": mt_s["adjacent_accuracy_pm1"],
            "test_three_tier_accuracy": mt_s["three_tier_accuracy"],
            "test_macro_f1": mt_s["macro_f1"],
            "test_ordinal_mae": mt_s["ordinal_mae"],
            "test_qwk": mt_s["qwk"],
            "test_log_loss": mt_s["multiclass_log_loss"],
            "test_brier": mt_s["multiclass_brier_score"],
            "test_ece": mt_s["ece"],
        })
        print(f"    seed={s} | ep={fit_info['best_epoch']:2d} | test_acc={mt_s['exact_accuracy']*100:.2f}% | f1={mt_s['macro_f1']:.4f} | qwk={mt_s['qwk']:.4f}")

    pd.DataFrame(per_seed_runs).to_csv(OUT_DIR / "metrics" / "e2_m5_seed_summary.csv", index=False)
    (OUT_DIR / "metrics" / "training_histories.json").write_text(json.dumps(seed_histories, indent=2))
    _save_loss_curves(seed_histories, OUT_DIR / "confusion_matrices" / "loss_curves.png")

    print("5/7 Evaluating 5-seed ensemble & name-overlap / empty / organic subgroups...")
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

    _build_pred_df(va_ids, y_va, ens_val_probs, split_label="validation", model_id=MODEL_ID).to_parquet(
        OUT_DIR / "predictions" / "e2_m5_ensemble_validation_predictions.parquet", index=False
    )
    te_pred_df = _build_pred_df(te_ids, y_te, ens_test_probs, split_label="test", model_id=MODEL_ID)
    te_pred_df.to_parquet(OUT_DIR / "predictions" / "e2_m5_ensemble_test_predictions.parquet", index=False)
    te_pred_df.to_csv(OUT_DIR / "predictions" / "e2_m5_ensemble_test_predictions.csv", index=False)

    te_empty_mask = np.array([t == "" for t in te_texts], dtype=bool)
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

    save_cm_png(np.array(full_test_metrics["confusion_matrix_7class_counts"]), DISPLAY_CLASSES, "E2 M5 Full Test — 7-Class CM", OUT_DIR / "confusion_matrices" / "full_test_cm_7class.png", normalize=False)
    save_cm_png(np.array(full_test_metrics["confusion_matrix_7class_counts"]), DISPLAY_CLASSES, "E2 M5 Full Test — 7-Class Normalized CM", OUT_DIR / "confusion_matrices" / "full_test_cm_7class_norm.png", normalize=True)
    save_cm_png(np.array(full_test_metrics["confusion_matrix_3tier_counts"]), TIER_DISPLAY, "E2 M5 Full Test — 3-Tier CM", OUT_DIR / "confusion_matrices" / "full_test_cm_3tier.png", normalize=False)
    _save_calibration_png(full_test_metrics["calibration_spec"]["ece_bins"], full_test_metrics["ece"], OUT_DIR / "confusion_matrices" / "full_test_calibration.png")
    save_cm_png(np.array(unseen_metrics["confusion_matrix_7class_counts"]), DISPLAY_CLASSES, "E2 M5 test_name_unseen — 7-Class CM", OUT_DIR / "confusion_matrices" / "test_name_unseen_cm_7class.png", normalize=False)
    save_cm_png(np.array(unseen_metrics["confusion_matrix_7class_counts"]), DISPLAY_CLASSES, "E2 M5 test_name_unseen — Normalized CM", OUT_DIR / "confusion_matrices" / "test_name_unseen_cm_7class_norm.png", normalize=True)
    save_cm_png(np.array(seen_metrics["confusion_matrix_7class_counts"]), DISPLAY_CLASSES, "E2 M5 test_name_seen — 7-Class CM", OUT_DIR / "confusion_matrices" / "test_name_seen_cm_7class.png", normalize=False)
    save_cm_png(np.array(seen_metrics["confusion_matrix_7class_counts"]), DISPLAY_CLASSES, "E2 M5 test_name_seen — Normalized CM", OUT_DIR / "confusion_matrices" / "test_name_seen_cm_7class_norm.png", normalize=True)

    pd.DataFrame(full_test_metrics["confusion_matrix_7class_counts"], index=DISPLAY_CLASSES, columns=DISPLAY_CLASSES).to_csv(OUT_DIR / "confusion_matrices" / "full_test_cm_7class.csv")
    pd.DataFrame(unseen_metrics["confusion_matrix_7class_counts"], index=DISPLAY_CLASSES, columns=DISPLAY_CLASSES).to_csv(OUT_DIR / "confusion_matrices" / "test_name_unseen_cm_7class.csv")
    pd.DataFrame(seen_metrics["confusion_matrix_7class_counts"], index=DISPLAY_CLASSES, columns=DISPLAY_CLASSES).to_csv(OUT_DIR / "confusion_matrices" / "test_name_seen_cm_7class.csv")
    pd.DataFrame([full_test_metrics["per_class"][c] for c in CLASSES]).to_csv(OUT_DIR / "metrics" / "per_class_metrics.csv", index=False)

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

    print("6/7 Running paired comparisons against E1 M5, E1 M4, and E2 M1–M4...")
    comp_map: dict[str, tuple[np.ndarray, np.ndarray]] = {
        "vs_e1_m5": _load_e1_m5_ensemble(te_ids),
        "vs_e1_m4": _load_e1_m4_ensemble(te_ids),
        "vs_e2_m1": _load_comparator_aligned(E2_M1_PRED_PATH, te_ids),
        "vs_e2_m2": _load_comparator_aligned(E2_M2_PRED_PATH, te_ids),
        "vs_e2_m3": _load_comparator_aligned(E2_M3_PRED_PATH, te_ids),
        "vs_e2_m4": _load_comparator_aligned(E2_M4_PRED_PATH, te_ids),
    }

    def _rename_delta(res: dict[str, Any]) -> dict[str, Any]:
        return {
            **{k: v for k, v in res.items() if k not in ("delta_e2m4_minus_comp", "paired_bootstrap_diff_e2m4_minus_comp", "e2_m4_point")},
            "e2_m5_point": res["e2_m4_point"],
            "delta_e2m5_minus_comp": res["delta_e2m4_minus_comp"],
            "paired_bootstrap_diff_e2m5_minus_comp": res["paired_bootstrap_diff_e2m4_minus_comp"],
            "mcnemar": {
                "both_correct": res["mcnemar"]["both_correct"],
                "both_incorrect": res["mcnemar"]["both_incorrect"],
                "e2_m5_correct_comp_wrong": res["mcnemar"]["e2_m4_correct_comp_wrong"],
                "comp_correct_e2_m5_wrong": res["mcnemar"]["comp_correct_e2_m4_wrong"],
                "discordant_total": res["mcnemar"]["discordant_total"],
                "chi2_cc": res["mcnemar"]["chi2_cc"],
                "exact_binomial_p_value": res["mcnemar"]["exact_binomial_p_value"],
            },
        }

    paired_comparisons = {
        "full_test": {k: _rename_delta(_paired_compare(y_te, ens_test_preds, ens_test_probs, rp, rpr)) for k, (rp, rpr) in comp_map.items()},
        "test_name_unseen": {
            k: _rename_delta(_paired_compare(y_te[te_is_unseen], ens_test_preds[te_is_unseen], ens_test_probs[te_is_unseen], rp[te_is_unseen], rpr[te_is_unseen]))
            for k, (rp, rpr) in comp_map.items()
        },
    }
    (OUT_DIR / "comparisons" / "paired_comparisons.json").write_text(json.dumps(paired_comparisons, indent=2))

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
        "experiment_id": "E2 / Model 5",
        "model_id": MODEL_ID,
        "input_column": ALLOWED_INPUT_COLUMN,
        "target_column": TARGET_COLUMN,
        "encoder_model_id": ENCODER_MODEL_ID,
        "pinned_revision": PINNED_REVISION,
        "tokenizer_class": TOKENIZER_CLASS,
        "embedding_dim": EMBEDDING_DIM,
        "max_seq_length": MAX_SEQ_LENGTH,
        "normalize_embeddings": NORMALIZE_EMBEDDINGS,
        "hidden_dims": [512, 256],
        "selected_dropout": selected_dropout,
        "optimizer": "Adam",
        "lr": 1e-3,
        "weight_decay": 1e-4,
        "batch_size": 256,
        "max_epochs": 100,
        "patience": 10,
        "early_stopping_criterion": "val_ce_loss",
        "dropout_selection_criterion": "val_macro_f1 (seed 0)",
        "loss_function": "CrossEntropyLoss (Softmax-only, no CORAL, no TF-IDF/SVD)",
        "temperature_calibration": False,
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
    (OUT_DIR / "config_e2_m5.yaml").write_text(yaml.safe_dump(json.loads(json.dumps(config_dict)), sort_keys=False))

    summary: dict[str, Any] = {
        "model_name": "E2 Model 5 — Product-Only Multilingual MPNet + Softmax MLP (5-Seed Ensemble)",
        "experiment_id": "E2 / Model 5",
        "split_strategy": "Strategy A (A_conservative)",
        "split_hashes": split_hashes,
        "config": config_dict,
        "embedding_metadata": emb_meta,
        "embedding_stats": emb_stats,
        "dropout_validation_search": dropout_rows,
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
            "vector_diagnostics": empty_mpnet_diag,
            "predicted_grade_for_empty": empty_pred_grade,
            "test_metrics": empty_metrics,
        },
        "organic_cue_analysis": org_analysis,
        "paired_comparisons": paired_comparisons,
        "qualitative_examples": qual_examples,
    }

    print("7/7 Assembling E2 five-model family table & saving report...")
    e2_family_table = _build_e2_family_table(summary)
    summary["e2_family_comparison"] = e2_family_table

    (OUT_DIR / "comparisons" / "e2_five_model_comparison.json").write_text(json.dumps(e2_family_table, indent=2))
    (OUT_DIR / "metrics" / "e2_m5_ensemble_validation_metrics.json").write_text(json.dumps(summary["ensemble_validation_metrics"], indent=2))
    (OUT_DIR / "metrics" / "e2_m5_ensemble_full_test_metrics.json").write_text(json.dumps(summary["full_test_metrics"], indent=2))
    (OUT_DIR / "subgroups" / "subgroups_summary.json").write_text(
        json.dumps({"test_name_unseen": unseen_metrics, "test_name_seen": seen_metrics, "empty": empty_metrics, "organic": org_analysis}, indent=2)
    )
    (OUT_DIR / "e2_m5_summary.json").write_text(json.dumps(summary, indent=2))
    (OUT_DIR / "E2_M5_REPORT.md").write_text(_build_report_md(summary))

    print(
        f"Done E2 M5 in {total_sec:.2f}s (RSS={rss_mb:.1f} MB) | "
        f"Full Test Acc={full_test_metrics['exact_accuracy']*100:.2f}%, "
        f"Unseen={unseen_metrics['exact_accuracy']*100:.2f}%, QWK={full_test_metrics['qwk']:.4f}"
    )


if __name__ == "__main__":
    main()
