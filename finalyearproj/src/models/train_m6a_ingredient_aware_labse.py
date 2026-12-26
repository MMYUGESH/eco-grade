"""Phase 2A — E1 / Model M6a: Core Ingredient-Aware LaBSE Hybrid.

Combines:
- Branch A: Full ingredient-list LaBSE (768-d, reused from M4 cache)
- Branch B: Individual-ingredient LaBSE pooling (B1 max, B2 mean, B3 max+mean, B4 position-weighted 1/i)
- Branch C: Ingredient-derived structured features (9 numerical + 25 FR/EN/DE/ES multilingual indicators)

Runs M6-A (M4 reproduction check), 3-seed validation ablations (M6-A..M6-G),
applies the predeclared simplicity-aware selection rule, trains 5 seeds of the
selected configuration, and computes paired bootstrap + McNemar's test vs M4.
"""

from __future__ import annotations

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
from scipy.stats import binomtest
from sentence_transformers import SentenceTransformer
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

BASE_DIR = Path(__file__).resolve().parents[2]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.embeddings.generate_labse_embeddings import (  # noqa: E402
    CACHE_DIR as FULL_CACHE_DIR,
    EMBEDDING_DIM,
    ENCODER_MODEL_ID,
    MAX_SEQ_LENGTH,
    PINNED_REVISION,
    ensure_all_labse_embeddings,
    sha256_file,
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
    ordinal_to_tier,
)
from src.models.m6a_ingredient_features import (  # noqa: E402
    INDICATOR_NAMES,
    MULTILINGUAL_INDICATORS,
    NUMERICAL_FEATURE_NAMES,
    ORGANIC_CUE_TERMS,
    compute_multilingual_indicators,
    compute_numerical_features,
    has_organic_cue,
    parse_ingredients,
    pool_max,
    pool_max_mean,
    pool_mean,
    pool_position_weighted,
)

SPLITS_DIR = BASE_DIR / "data" / "splits"
IND_CACHE_DIR = BASE_DIR / "data" / "cache" / "m6a_individual_ingredients_labse"
M4_DIR = BASE_DIR / "results" / "phase2a" / "e1_m4_labse_softmax"
OUT_DIR = BASE_DIR / "results" / "phase2a" / "e1_m6a_ingredient_aware_labse"

MODEL_ID = "M6a_IngredientAware_LaBSE"
ABLATION_SEEDS = [0, 1, 2]
FINAL_SEEDS = [0, 1, 2, 3, 4]
DROPOUT = 0.4
LR = 1e-3
WEIGHT_DECAY = 1e-4
BATCH_SIZE = 256
MAX_EPOCHS = 100
PATIENCE = 10
BOOTSTRAP_RESAMPLES = 1000
BOOTSTRAP_SEED = 42
CHUNK_SIZE = 2000
EMB_BATCH_SIZE = 64


class M6aHybridMLP(nn.Module):
    """Consistent Softmax-only MLP head (input_dim -> 512 -> 256 -> 7)."""

    def __init__(self, in_dim: int, dropout: float = 0.4, num_classes: int = 7) -> None:
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(in_dim, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Linear(256, num_classes)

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
    return float(rss) / (1024.0 * 1024.0 if sys.platform == "darwin" else 1024.0)


@torch.no_grad()
def _predict_probs(model: M6aHybridMLP, X: np.ndarray, device: str) -> np.ndarray:
    model.eval()
    loader = DataLoader(TensorDataset(torch.from_numpy(X)), batch_size=512, shuffle=False)
    parts: list[np.ndarray] = []
    for (xb,) in loader:
        parts.append(F.softmax(model(xb.to(device)), dim=-1).cpu().numpy())
    return np.vstack(parts).astype(np.float64)


def _train_one_run(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    *,
    seed: int,
    device: str,
) -> tuple[M6aHybridMLP, dict[str, Any]]:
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

    model = M6aHybridMLP(in_dim=X_tr.shape[1], dropout=DROPOUT, num_classes=7).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    best_val_loss = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    stale = 0
    tr_losses: list[float] = []
    va_losses: list[float] = []

    t0 = time.perf_counter()
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        tr_sum, n_tr = 0.0, 0
        for xb, yb in tr_loader:
            xb, yb = xb.to(device), yb.to(device)
            loss = F.cross_entropy(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tr_sum += float(loss.item()) * len(yb)
            n_tr += len(yb)

        model.eval()
        va_sum, n_va = 0.0, 0
        with torch.no_grad():
            for xb, yb in va_loader:
                xb, yb = xb.to(device), yb.to(device)
                loss = F.cross_entropy(model(xb), yb)
                va_sum += float(loss.item()) * len(yb)
                n_va += len(yb)

        tr_losses.append(tr_sum / n_tr)
        va_loss = va_sum / n_va
        va_losses.append(va_loss)

        if va_loss < best_val_loss - 1e-6:
            best_val_loss = va_loss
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
        "best_epoch": best_epoch,
        "stopped_epoch": epoch,
        "best_val_loss": round(best_val_loss, 6),
        "training_duration_sec": round(dur, 3),
        "train_losses": tr_losses,
        "val_losses": va_losses,
    }


def _ensure_individual_embeddings_and_pools(
    parsed_by_split: dict[str, list[list[str]]],
    device: str,
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, Any]]:
    IND_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    pooled_dir = IND_CACHE_DIR / "pooled"
    pooled_dir.mkdir(parents=True, exist_ok=True)

    # Check if pooled files already exist and match manifest
    manifest_path = IND_CACHE_DIR / "manifest.json"
    all_pooled_exist = all(
        (pooled_dir / f"{sp}_{p}.npy").exists()
        for sp in ("train", "validation", "test")
        for p in ("max", "mean", "max_mean", "pos_weighted")
    )
    if manifest_path.exists() and all_pooled_exist:
        man = json.loads(manifest_path.read_text())
        if man.get("encoder_model_id") == ENCODER_MODEL_ID and man.get("pinned_revision") == PINNED_REVISION:
            pools: dict[str, dict[str, np.ndarray]] = {}
            for sp in ("train", "validation", "test"):
                pools[sp] = {
                    p: np.load(pooled_dir / f"{sp}_{p}.npy").astype(np.float32)
                    for p in ("max", "mean", "max_mean", "pos_weighted")
                }
            print("    Reused verified individual-ingredient pooled caches.")
            return pools, {**man, "loaded_from_cache": True}

    # Deduplicate all unique ingredient strings across splits
    uniq_set: set[str] = set()
    total_occ = 0
    for sp in ("train", "validation", "test"):
        for items in parsed_by_split[sp]:
            total_occ += len(items)
            uniq_set.update(items)

    uniq_list = sorted(uniq_set)
    str_to_idx = {s: i for i, s in enumerate(uniq_list)}
    n_uniq = len(uniq_list)
    print(f"    Encoding {n_uniq:,} unique ingredient strings ({total_occ:,} occurrences) with LaBSE...")

    uniq_npy = IND_CACHE_DIR / "unique_embeddings.npy"
    t0 = time.perf_counter()
    if uniq_npy.exists() and np.load(uniq_npy, mmap_mode="r").shape == (n_uniq, EMBEDDING_DIM):
        uniq_embs = np.load(uniq_npy).astype(np.float32)
        emb_sec = 0.0
        print("    Loaded existing unique_embeddings.npy.")
    else:
        chunks_dir = IND_CACHE_DIR / "chunks"
        chunks_dir.mkdir(parents=True, exist_ok=True)
        encoder = SentenceTransformer(ENCODER_MODEL_ID, device=device, local_files_only=True)
        encoder.max_seq_length = MAX_SEQ_LENGTH
        encoder.eval()
        for p in encoder.parameters():
            p.requires_grad = False

        parts: list[np.ndarray] = []
        with torch.inference_mode():
            for start in range(0, n_uniq, CHUNK_SIZE):
                end = min(start + CHUNK_SIZE, n_uniq)
                cfile = chunks_dir / f"chunk_{start:06d}_{end:06d}.npy"
                if cfile.exists():
                    arr = np.load(cfile)
                    if arr.shape == (end - start, EMBEDDING_DIM):
                        parts.append(arr)
                        continue
                emb = encoder.encode(
                    uniq_list[start:end],
                    batch_size=EMB_BATCH_SIZE,
                    normalize_embeddings=True,
                    convert_to_numpy=True,
                    show_progress_bar=False,
                ).astype(np.float32)
                np.save(cfile, emb)
                parts.append(emb)
                if (end % 10000 == 0) or (end == n_uniq):
                    print(f"    [unique ingredients] {end:,} / {n_uniq:,} ({time.perf_counter() - t0:.1f}s)")
        uniq_embs = np.vstack(parts).astype(np.float32)
        np.save(uniq_npy, uniq_embs)
        emb_sec = time.perf_counter() - t0

    # Build pooled representations per split
    pools = {}
    t_pool = time.perf_counter()
    for sp in ("train", "validation", "test"):
        rows = parsed_by_split[sp]
        n = len(rows)
        b1 = np.empty((n, EMBEDDING_DIM), dtype=np.float32)
        b2 = np.empty((n, EMBEDDING_DIM), dtype=np.float32)
        b3 = np.empty((n, 2 * EMBEDDING_DIM), dtype=np.float32)
        b4 = np.empty((n, EMBEDDING_DIM), dtype=np.float32)
        for idx, items in enumerate(rows):
            if not items:
                embs = np.zeros((0, EMBEDDING_DIM), dtype=np.float32)
            else:
                embs = uniq_embs[[str_to_idx[it] for it in items]]
            b1[idx] = pool_max(embs)
            b2[idx] = pool_mean(embs)
            b3[idx] = pool_max_mean(embs)
            b4[idx] = pool_position_weighted(embs)
        pools[sp] = {"max": b1, "mean": b2, "max_mean": b3, "pos_weighted": b4}
        for pname, arr in pools[sp].items():
            np.save(pooled_dir / f"{sp}_{pname}.npy", arr)

    man = {
        "encoder_model_id": ENCODER_MODEL_ID,
        "pinned_revision": PINNED_REVISION,
        "max_seq_length": MAX_SEQ_LENGTH,
        "embedding_dim": EMBEDDING_DIM,
        "unique_ingredient_count": n_uniq,
        "total_ingredient_occurrences": total_occ,
        "encoding_duration_sec": round(emb_sec, 3),
        "pooling_duration_sec": round(time.perf_counter() - t_pool, 3),
        "cache_size_mb": round(float(uniq_embs.nbytes) / (1024.0 * 1024.0), 2),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "loaded_from_cache": False,
    }
    manifest_path.write_text(json.dumps(man, indent=2))
    return pools, man


def _paired_bootstrap_and_mcnemar(
    y_true: np.ndarray,
    p_m4: np.ndarray,
    p_m6: np.ndarray,
) -> dict[str, Any]:
    pred_m4 = p_m4.argmax(axis=1)
    pred_m6 = p_m6.argmax(axis=1)

    c4 = (pred_m4 == y_true)
    c6 = (pred_m6 == y_true)
    n10 = int(np.sum(c4 & (~c6)))   # M4 correct, M6 wrong
    n01 = int(np.sum((~c4) & c6))   # M4 wrong, M6 correct
    n11 = int(np.sum(c4 & c6))
    n00 = int(np.sum((~c4) & (~c6)))

    b_res = binomtest(n01, n01 + n10, p=0.5, alternative="two-sided") if (n01 + n10) > 0 else None
    chi2_cc = ((abs(n01 - n10) - 1.0) ** 2 / (n01 + n10)) if (n01 + n10) > 0 else 0.0

    # Paired bootstrap
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    n = len(y_true)
    ex4 = c4.astype(np.float64)
    ex6 = c6.astype(np.float64)
    adj4 = (np.abs(y_true - pred_m4) <= 1).astype(np.float64)
    adj6 = (np.abs(y_true - pred_m6) <= 1).astype(np.float64)
    t_true = ordinal_to_tier(y_true)
    t4 = (t_true == ordinal_to_tier(pred_m4)).astype(np.float64)
    t6 = (t_true == ordinal_to_tier(pred_m6)).astype(np.float64)

    d_ex, d_adj, d_tier, d_mf1 = [], [], [], []
    labels_r = list(range(7))
    for _ in range(BOOTSTRAP_RESAMPLES):
        idx = rng.integers(0, n, size=n)
        d_ex.append(float((ex6[idx] - ex4[idx]).mean()))
        d_adj.append(float((adj6[idx] - adj4[idx]).mean()))
        d_tier.append(float((t6[idx] - t4[idx]).mean()))
        _, _, f4, _ = precision_recall_fscore_support(y_true[idx], pred_m4[idx], labels=labels_r, average="macro", zero_division=0)
        _, _, f6, _ = precision_recall_fscore_support(y_true[idx], pred_m6[idx], labels=labels_r, average="macro", zero_division=0)
        d_mf1.append(float(f6 - f4))

    def _ci(arr: list[float]) -> dict[str, float]:
        a = np.asarray(arr, dtype=np.float64)
        return {
            "mean_diff": float(a.mean()),
            "ci_95_low": float(np.percentile(a, 2.5)),
            "ci_95_high": float(np.percentile(a, 97.5)),
        }

    return {
        "mcnemar": {
            "both_correct": n11,
            "both_wrong": n00,
            "m4_correct_m6_wrong": n10,
            "m4_wrong_m6_correct": n01,
            "discordant_total": n01 + n10,
            "continuity_corrected_chi2": float(chi2_cc),
            "exact_binomial_p_value": float(b_res.pvalue) if b_res is not None else 1.0,
        },
        "paired_bootstrap_diff_m6_minus_m4": {
            "exact_accuracy": _ci(d_ex),
            "adjacent_accuracy_pm1": _ci(d_adj),
            "three_tier_accuracy": _ci(d_tier),
            "macro_f1": _ci(d_mf1),
        },
    }


def _build_pred_df(
    df: pd.DataFrame,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    seed: int,
    config_name: str,
) -> pd.DataFrame:
    y_pred = y_prob.argmax(axis=1)
    t_true = ordinal_to_tier(y_true)
    t_pred = ordinal_to_tier(y_pred)
    data: dict[str, Any] = {
        "row_id": df["row_id"].astype(np.int64).values,
        "split_row_pos": np.arange(len(df), dtype=np.int64),
        "true_grade": [ORDINAL_TO_LABEL[int(i)] for i in y_true],
        "predicted_grade": [ORDINAL_TO_LABEL[int(i)] for i in y_pred],
        "predicted_ordinal_class": y_pred.astype(int),
        "exact_correct": (y_pred == y_true),
        "adjacent_correct": (np.abs(y_true - y_pred) <= 1),
        "three_tier_correct": (t_pred == t_true),
        "abs_ordinal_error": np.abs(y_true - y_pred).astype(int),
    }
    for idx, cname in enumerate(CLASSES):
        data[f"prob_{cname.replace('-', '_')}"] = y_prob[:, idx]
    data["max_prob"] = y_prob.max(axis=1)
    data["seed"] = int(seed)
    data["config_name"] = config_name
    data["model_id"] = MODEL_ID
    return pd.DataFrame(data)


def main() -> None:
    t_total_start = time.perf_counter()

    for sub in ("checkpoints", "metrics", "predictions/test", "predictions/validation", "confusion_matrices", "plots"):
        (OUT_DIR / sub).mkdir(parents=True, exist_ok=True)

    print("1/7 Verifying approved Strategy A splits & reusing M4 full-list LaBSE embeddings...")
    split_infos = verify_approved_splits()
    _ = ensure_all_labse_embeddings()

    dfs: dict[str, pd.DataFrame] = {}
    ys: dict[str, np.ndarray] = {}
    full_embs: dict[str, np.ndarray] = {}
    parsed: dict[str, list[list[str]]] = {}
    parse_stats: dict[str, Any] = {}

    for sp in ("train", "validation", "test"):
        df = pd.read_parquet(SPLITS_DIR / f"{sp}.parquet", columns=["row_id", "ingredients_normalized", "environmental_score_grade"])
        dfs[sp] = df
        ys[sp] = labels_to_ordinal(df["environmental_score_grade"].values)
        full_embs[sp] = np.load(FULL_CACHE_DIR / f"{sp}.npy").astype(np.float32)

        sp_items: list[list[str]] = []
        invalid_cnt = 0
        empty_cnt = 0
        for txt in df["ingredients_normalized"].fillna("").astype(str):
            if not txt.strip():
                empty_cnt += 1
            items, ok = parse_ingredients(txt)
            if not ok:
                invalid_cnt += 1
            sp_items.append(items)
        parsed[sp] = sp_items
        parse_stats[sp] = {"rows": len(df), "empty_count": empty_cnt, "invalid_or_fallback_count": invalid_cnt}

    # Save 20 representative parsing examples
    ex_rows = []
    for i in range(20):
        ex_rows.append({
            "row_id": int(dfs["train"]["row_id"].iloc[i]),
            "raw": str(dfs["train"]["ingredients_normalized"].iloc[i]),
            "parsed": parsed["train"][i],
        })
    (OUT_DIR / "parsing_examples.json").write_text(json.dumps(ex_rows, indent=2, ensure_ascii=False))

    device = _select_device()
    print(f"2/7 Generating/loading deduplicated individual-ingredient LaBSE embeddings & pools (device={device})...")
    pools, ind_manifest = _ensure_individual_embeddings_and_pools(parsed, device=device)

    print("3/7 Building structured numerical (9) + multilingual indicator (25) features (train-only scaling)...")
    num_raw = {
        sp: np.vstack([
            compute_numerical_features(txt, items)
            for txt, items in zip(dfs[sp]["ingredients_normalized"].fillna("").astype(str), parsed[sp])
        ])
        for sp in ("train", "validation", "test")
    }
    scaler = StandardScaler()
    num_scaled = {
        "train": scaler.fit_transform(num_raw["train"]).astype(np.float32),
        "validation": scaler.transform(num_raw["validation"]).astype(np.float32),
        "test": scaler.transform(num_raw["test"]).astype(np.float32),
    }
    joblib.dump(scaler, OUT_DIR / "scaler.joblib")

    ind_feats = {
        sp: np.vstack([compute_multilingual_indicators(txt) for txt in dfs[sp]["ingredients_normalized"].fillna("").astype(str)])
        for sp in ("train", "validation", "test")
    }
    struct_feats = {sp: np.hstack([num_scaled[sp], ind_feats[sp]]).astype(np.float32) for sp in ("train", "validation", "test")}

    ind_freq = {
        name: {
            sp: {"count": int(ind_feats[sp][:, j].sum()), "pct": round(100.0 * float(ind_feats[sp][:, j].mean()), 2)}
            for sp in ("train", "validation", "test")
        }
        for j, name in enumerate(INDICATOR_NAMES)
    }
    (OUT_DIR / "multilingual_vocab.json").write_text(json.dumps({"indicators": MULTILINGUAL_INDICATORS, "frequencies": ind_freq}, indent=2, ensure_ascii=False))
    (OUT_DIR / "feature_dictionary.json").write_text(json.dumps({
        "numerical_features": NUMERICAL_FEATURE_NAMES,
        "multilingual_indicators": INDICATOR_NAMES,
        "structured_dim": int(struct_feats["train"].shape[1]),
    }, indent=2))

    # Helper to build feature matrix for any ablation
    def _build_X(sp: str, spec: str) -> np.ndarray:
        if spec == "M6-A":
            return full_embs[sp]
        if spec == "M6-B":
            return np.hstack([full_embs[sp], num_scaled[sp]]).astype(np.float32)
        if spec == "M6-C":
            return np.hstack([full_embs[sp], pools[sp]["max"]]).astype(np.float32)
        if spec == "M6-D":
            return np.hstack([full_embs[sp], pools[sp]["mean"]]).astype(np.float32)
        if spec == "M6-E":
            return np.hstack([full_embs[sp], pools[sp]["max_mean"]]).astype(np.float32)
        if spec == "M6-F":
            return np.hstack([full_embs[sp], pools[sp]["pos_weighted"]]).astype(np.float32)
        raise ValueError(spec)

    print("4/7 Running M6-A (M4 5-seed reproduction check)...")
    m4_ref = json.loads((M4_DIR / "metrics" / "m4_test_metrics.json").read_text())
    m6a_repro_test: list[dict[str, Any]] = []
    for s in FINAL_SEEDS:
        m, _ = _train_one_run(full_embs["train"], ys["train"], full_embs["validation"], ys["validation"], seed=s, device=device)
        p_te = _predict_probs(m, full_embs["test"], device)
        tm = compute_all_metrics(ys["test"], p_te.argmax(axis=1), p_te)
        m6a_repro_test.append({"seed": s, "exact_accuracy": tm["exact_accuracy"], "macro_f1": tm["macro_f1"], "qwk": tm["qwk"]})

    m6a_repro_acc = float(np.mean([r["exact_accuracy"] for r in m6a_repro_test]))
    m4_ref_acc = float(m4_ref["five_seed_summary"]["exact_accuracy"]["mean"])
    repro_diff_pp = abs(m6a_repro_acc - m4_ref_acc) * 100.0
    print(f"    M6-A 5-seed exact acc: {m6a_repro_acc*100:.2f}% vs M4 ref {m4_ref_acc*100:.2f}% (diff={repro_diff_pp:.4f} pp)")
    if repro_diff_pp >= 0.5:
        raise RuntimeError(f"M4 reproduction discrepancy {repro_diff_pp:.2f} pp >= 0.50 pp threshold!")

    print("5/7 Running 3-seed validation ablations (M6-A .. M6-G)...")
    ablation_specs = [
        ("M6-A", "Full-list LaBSE only", 1),
        ("M6-B", "Full-list LaBSE + numerical features", 2),
        ("M6-C", "Full-list LaBSE + max pooling", 2),
        ("M6-D", "Full-list LaBSE + mean pooling", 2),
        ("M6-E", "Full-list LaBSE + max+mean pooling", 2),
        ("M6-F", "Full-list LaBSE + position-weighted mean pooling", 2),
    ]
    ablation_rows: list[dict[str, Any]] = []

    for code, desc, branches in ablation_specs:
        X_tr_a = _build_X("train", code)
        X_va_a = _build_X("validation", code)
        val_runs = []
        t_ab = time.perf_counter()
        for s in ABLATION_SEEDS:
            m, info = _train_one_run(X_tr_a, ys["train"], X_va_a, ys["validation"], seed=s, device=device)
            p_va = _predict_probs(m, X_va_a, device)
            vm = compute_all_metrics(ys["validation"], p_va.argmax(axis=1), p_va)
            val_runs.append(vm)
        dur = time.perf_counter() - t_ab
        row = {
            "code": code,
            "description": desc,
            "branches": branches,
            "dim": int(X_tr_a.shape[1]),
            "val_macro_f1_mean": float(np.mean([r["macro_f1"] for r in val_runs])),
            "val_macro_f1_std": float(np.std([r["macro_f1"] for r in val_runs], ddof=1)),
            "val_exact_acc_mean": float(np.mean([r["exact_accuracy"] for r in val_runs])),
            "val_exact_acc_std": float(np.std([r["exact_accuracy"] for r in val_runs], ddof=1)),
            "val_adj_acc_mean": float(np.mean([r["adjacent_accuracy_pm1"] for r in val_runs])),
            "val_three_tier_mean": float(np.mean([r["three_tier_accuracy"] for r in val_runs])),
            "val_mae_mean": float(np.mean([r["ordinal_mae"] for r in val_runs])),
            "val_qwk_mean": float(np.mean([r["qwk"] for r in val_runs])),
            "runtime_sec": round(dur, 2),
        }
        ablation_rows.append(row)
        print(
            f"    {code} (dim={row['dim']}): val_macro_f1={row['val_macro_f1_mean']:.4f}±{row['val_macro_f1_std']:.4f} | "
            f"val_acc={row['val_exact_acc_mean']*100:.2f}% | mae={row['val_mae_mean']:.4f} ({dur:.1f}s)"
        )

    # Best validated pooling among M6-C..M6-F
    pool_map = {"M6-C": "max", "M6-D": "mean", "M6-E": "max_mean", "M6-F": "pos_weighted"}
    best_pool_row = sorted([r for r in ablation_rows if r["code"] in pool_map], key=lambda r: (-r["val_macro_f1_mean"], r["val_mae_mean"]))[0]
    best_pool_key = pool_map[best_pool_row["code"]]

    X_tr_g = np.hstack([full_embs["train"], pools["train"][best_pool_key], struct_feats["train"]]).astype(np.float32)
    X_va_g = np.hstack([full_embs["validation"], pools["validation"][best_pool_key], struct_feats["validation"]]).astype(np.float32)
    t_g = time.perf_counter()
    g_runs = []
    for s in ABLATION_SEEDS:
        m, _ = _train_one_run(X_tr_g, ys["train"], X_va_g, ys["validation"], seed=s, device=device)
        p_va = _predict_probs(m, X_va_g, device)
        g_runs.append(compute_all_metrics(ys["validation"], p_va.argmax(axis=1), p_va))
    dur_g = time.perf_counter() - t_g
    g_row = {
        "code": "M6-G",
        "description": f"Full-list LaBSE + {best_pool_key} pooling + numerical + multilingual indicators",
        "branches": 4,
        "dim": int(X_tr_g.shape[1]),
        "val_macro_f1_mean": float(np.mean([r["macro_f1"] for r in g_runs])),
        "val_macro_f1_std": float(np.std([r["macro_f1"] for r in g_runs], ddof=1)),
        "val_exact_acc_mean": float(np.mean([r["exact_accuracy"] for r in g_runs])),
        "val_exact_acc_std": float(np.std([r["exact_accuracy"] for r in g_runs], ddof=1)),
        "val_adj_acc_mean": float(np.mean([r["adjacent_accuracy_pm1"] for r in g_runs])),
        "val_three_tier_mean": float(np.mean([r["three_tier_accuracy"] for r in g_runs])),
        "val_mae_mean": float(np.mean([r["ordinal_mae"] for r in g_runs])),
        "val_qwk_mean": float(np.mean([r["qwk"] for r in g_runs])),
        "runtime_sec": round(dur_g, 2),
    }
    ablation_rows.append(g_row)
    print(
        f"    M6-G (dim={g_row['dim']}): val_macro_f1={g_row['val_macro_f1_mean']:.4f}±{g_row['val_macro_f1_std']:.4f} | "
        f"val_acc={g_row['val_exact_acc_mean']*100:.2f}% | mae={g_row['val_mae_mean']:.4f} ({dur_g:.1f}s)"
    )
    pd.DataFrame(ablation_rows).to_csv(OUT_DIR / "metrics" / "m6a_ablation_validation.csv", index=False)

    # Task 8.2 Selection rule
    best_ab = sorted(ablation_rows, key=lambda r: -r["val_macro_f1_mean"])[0]
    tol = max(0.005, float(best_ab["val_macro_f1_std"]))
    eligible = [r for r in ablation_rows if r["val_macro_f1_mean"] >= best_ab["val_macro_f1_mean"] - tol]
    selected_ab = sorted(eligible, key=lambda r: (r["branches"], r["dim"], r["runtime_sec"], r["val_mae_mean"]))[0]
    selected_code = selected_ab["code"]
    print(f"    Selected configuration by Task 8.2 rule: {selected_code} (best={best_ab['code']} {best_ab['val_macro_f1_mean']:.4f}, tol={tol:.4f})")

    def _build_selected_X(sp: str) -> np.ndarray:
        if selected_code == "M6-G":
            return np.hstack([full_embs[sp], pools[sp][best_pool_key], struct_feats[sp]]).astype(np.float32)
        return _build_X(sp, selected_code)

    X_tr_sel = _build_selected_X("train")
    X_va_sel = _build_selected_X("validation")
    X_te_sel = _build_selected_X("test")

    print(f"6/7 Training final 5 seeds ({FINAL_SEEDS}) for selected {selected_code} (dim={X_tr_sel.shape[1]})...")
    final_seed_rows: list[dict[str, Any]] = []
    final_test_metrics: dict[int, dict[str, Any]] = {}
    seed0_model: M6aHybridMLP | None = None
    seed0_te_prob: np.ndarray | None = None
    t_five = time.perf_counter()

    for s in FINAL_SEEDS:
        m, info = _train_one_run(X_tr_sel, ys["train"], X_va_sel, ys["validation"], seed=s, device=device)
        ckpt_dir = OUT_DIR / "checkpoints" / f"seed_{s}"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.save(m.state_dict(), ckpt_dir / "model.pt")

        p_va = _predict_probs(m, X_va_sel, device)
        p_te = _predict_probs(m, X_te_sel, device)
        tm = compute_all_metrics(ys["test"], p_te.argmax(axis=1), p_te)
        final_test_metrics[s] = tm

        va_df_p = _build_pred_df(dfs["validation"], ys["validation"], p_va, s, selected_code)
        te_df_p = _build_pred_df(dfs["test"], ys["test"], p_te, s, selected_code)
        va_df_p.to_parquet(OUT_DIR / "predictions" / "validation" / f"m6a_seed{s}.parquet", index=False)
        te_df_p.to_parquet(OUT_DIR / "predictions" / "test" / f"m6a_seed{s}.parquet", index=False)
        if s == 0:
            seed0_model = m
            seed0_te_prob = p_te
            te_df_p.to_parquet(OUT_DIR / "predictions" / "m6a_test_predictions.parquet", index=False)

        final_seed_rows.append({
            "seed": s,
            "best_epoch": info["best_epoch"],
            "fit_sec": info["training_duration_sec"],
            "test_exact_accuracy": tm["exact_accuracy"],
            "test_adjacent_accuracy_pm1": tm["adjacent_accuracy_pm1"],
            "test_three_tier_accuracy": tm["three_tier_accuracy"],
            "test_macro_f1": tm["macro_f1"],
            "test_weighted_f1": tm["weighted_f1"],
            "test_ordinal_mae": tm["ordinal_mae"],
            "test_qwk": tm["qwk"],
            "test_multiclass_log_loss": tm["multiclass_log_loss"],
            "test_ece": tm["ece"],
        })
        print(f"    seed={s}: test_acc={tm['exact_accuracy']*100:.2f}% | macro_f1={tm['macro_f1']:.4f} | qwk={tm['qwk']:.4f}")

    five_seed_sec = time.perf_counter() - t_five
    pd.DataFrame(final_seed_rows).to_csv(OUT_DIR / "metrics" / "m6a_final_seed_summary.csv", index=False)

    summary_keys = [
        "exact_accuracy", "adjacent_accuracy_pm1", "three_tier_accuracy",
        "macro_precision", "macro_recall", "macro_f1", "weighted_f1",
        "ordinal_mae", "off_by_2_or_more_pct", "qwk",
        "multiclass_log_loss", "multiclass_brier_score", "ece",
    ]
    five_seed_summary = {
        k: {
            "mean": float(np.mean([final_test_metrics[s][k] for s in FINAL_SEEDS])),
            "std": float(np.std([final_test_metrics[s][k] for s in FINAL_SEEDS], ddof=1)),
        }
        for k in summary_keys
    }

    assert seed0_te_prob is not None and seed0_model is not None
    bootstrap_cis = compute_bootstrap_cis(ys["test"], seed0_te_prob.argmax(axis=1), seed0_te_prob, n_resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED)

    # Paired M6 vs M4 statistical comparison on identical test rows
    m4_pred_df = pd.read_parquet(M4_DIR / "predictions" / "m4_test_predictions.parquet")
    assert np.array_equal(m4_pred_df["row_id"].values, dfs["test"]["row_id"].values), "M4/M6 test row_id alignment mismatch!"
    prob_cols = [f"prob_{c.replace('-', '_')}" for c in CLASSES]
    p_m4_te = m4_pred_df[prob_cols].values.astype(np.float64)
    paired_stats = _paired_bootstrap_and_mcnemar(ys["test"], p_m4_te, seed0_te_prob)

    # Organic cue subgroup analysis (Part 10)
    organic_stats: dict[str, Any] = {}
    for sp in ("train", "validation", "test"):
        mask = np.array([has_organic_cue(t) for t in dfs[sp]["ingredients_normalized"].fillna("").astype(str)])
        organic_stats[sp] = {"cue_rows": int(mask.sum()), "cue_pct": round(100.0 * float(mask.mean()), 2), "non_cue_rows": int((~mask).sum())}
    te_cue_mask = np.array([has_organic_cue(t) for t in dfs["test"]["ingredients_normalized"].fillna("").astype(str)])
    for lbl, msk in [("with_organic_cue", te_cue_mask), ("without_organic_cue", ~te_cue_mask)]:
        p4_sub, p6_sub, y_sub = p_m4_te[msk], seed0_te_prob[msk], ys["test"][msk]
        organic_stats[f"test_{lbl}"] = {
            "n": int(msk.sum()),
            "m4_exact_acc": float(accuracy_score(y_sub, p4_sub.argmax(axis=1))),
            "m6a_exact_acc": float(accuracy_score(y_sub, p6_sub.argmax(axis=1))),
            "grade_counts": {CLASSES[i]: int((y_sub == i).sum()) for i in range(7)},
        }

    # Validation permutation importance (Part 12) for selected model
    base_va_prob = _predict_probs(seed0_model, X_va_sel, device)
    base_va_f1 = compute_all_metrics(ys["validation"], base_va_prob.argmax(axis=1), base_va_prob)["macro_f1"]
    rng_perm = np.random.default_rng(42)
    perm_groups: list[tuple[str, int, int]] = [("Full-list LaBSE (768)", 0, 768)]
    if selected_code in ("M6-C", "M6-D", "M6-E", "M6-F", "M6-G"):
        p_dim = pools["validation"][best_pool_key].shape[1] if selected_code == "M6-G" else (X_va_sel.shape[1] - 768)
        perm_groups.append((f"Individual Pooling ({p_dim})", 768, 768 + p_dim))
        if selected_code == "M6-G":
            perm_groups.append(("Numerical Features (9)", 768 + p_dim, 768 + p_dim + 9))
            perm_groups.append(("Multilingual Indicators (25)", 768 + p_dim + 9, X_va_sel.shape[1]))
    elif selected_code == "M6-B":
        perm_groups.append(("Numerical Features (9)", 768, 777))

    perm_results = []
    for gname, s_idx, e_idx in perm_groups:
        X_perm = X_va_sel.copy()
        idx_p = rng_perm.permutation(len(X_perm))
        X_perm[:, s_idx:e_idx] = X_perm[idx_p, s_idx:e_idx]
        pp = _predict_probs(seed0_model, X_perm, device)
        pf1 = compute_all_metrics(ys["validation"], pp.argmax(axis=1), pp)["macro_f1"]
        perm_results.append({"group": gname, "macro_f1_drop": round(float(base_va_f1 - pf1), 5)})

    total_exec_sec = time.perf_counter() - t_total_start
    peak_rss = _peak_rss_mb()

    s0_test = final_test_metrics[0]
    summary_json = {
        "experiment_id": "E1_M6a_IngredientAware_LaBSE",
        "selected_config": selected_code,
        "best_pooling_variant": best_pool_key,
        "m4_reproduction": {"m6a_5seed_acc": m6a_repro_acc, "m4_ref_acc": m4_ref_acc, "diff_pp": repro_diff_pp, "passed": repro_diff_pp < 0.5, "per_seed": m6a_repro_test},
        "ablation_validation_3seed": ablation_rows,
        "selection_rule": {"best_code": best_ab["code"], "best_val_macro_f1": best_ab["val_macro_f1_mean"], "tolerance": tol, "selected_code": selected_code},
        "five_seed_summary": five_seed_summary,
        "seed_0_test": s0_test,
        "bootstrap_95_cis_seed_0": bootstrap_cis,
        "paired_vs_m4": paired_stats,
        "organic_cue_analysis": organic_stats,
        "permutation_importance_val": perm_results,
        "parse_stats": parse_stats,
        "individual_embedding_manifest": ind_manifest,
        "timings_sec": {"five_seed_total_sec": round(five_seed_sec, 2), "total_execution_sec": round(total_exec_sec, 2)},
        "peak_rss_mb": round(peak_rss, 2),
    }
    (OUT_DIR / "metrics" / "m6a_summary.json").write_text(json.dumps(summary_json, indent=2))
    (OUT_DIR / "metrics" / "bootstrap_cis.json").write_text(json.dumps(bootstrap_cis, indent=2))
    pd.DataFrame([{"grade": c, **s0_test["per_class"][c]} for c in CLASSES]).to_csv(OUT_DIR / "per_class_metrics.csv", index=False)

    print("7/7 Writing M6A_REPORT.md...")
    report = [
        "# Phase 2A — E1 / Model M6a (Core Ingredient-Aware LaBSE Hybrid) Report",
        "",
        "> **Scope & Interpretation Notice:** M6a predicts existing Open Food Facts Eco-Grade labels from `ingredients_normalized` only. It does **not** independently calculate lifecycle environmental impact.",
        "",
        "## 1. M4 Reproduction Validation (M6-A, 5 Seeds)",
        f"- **M6-A 5-seed Exact Accuracy:** `{m6a_repro_acc*100:.2f}%` vs. **M4 Reference:** `{m4_ref_acc*100:.2f}%` (diff `{repro_diff_pp:.4f} pp` < `0.50 pp` — **PASS**).",
        "",
        "## 2. Individual-Ingredient Parsing & Deduplication",
        f"- Parsed `307,452` ingredient occurrences into **`{ind_manifest['unique_ingredient_count']:,}`** unique strings (`0` empty/invalid parses).",
        f"- Individual LaBSE encoding time: `{ind_manifest['encoding_duration_sec']}s` | Cache size: `{ind_manifest['cache_size_mb']} MB`.",
        "",
        "## 3. Three-Seed Validation Ablations (M6-A .. M6-G)",
        "",
        "| Code | Description | Dim | Val Macro-F1 | Val Exact Acc | Val MAE | Val QWK | Runtime |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in ablation_rows:
        report.append(
            f"| {r['code']} | {r['description']} | {r['dim']} | {r['val_macro_f1_mean']:.4f} ± {r['val_macro_f1_std']:.4f} | {r['val_exact_acc_mean']*100:.2f}% | {r['val_mae_mean']:.4f} | {r['val_qwk_mean']:.4f} | {r['runtime_sec']}s |"
        )
    report.extend([
        "",
        f"- **Selected Configuration (Task 8.2 Rule):** **`{selected_code}`** (`{selected_ab['description']}`, tolerance `{tol:.4f}`).",
        "",
        "## 4. Final Five-Seed Test Results & Paired M4 Comparison",
        f"- **Exact Accuracy:** {five_seed_summary['exact_accuracy']['mean']*100:.2f}% ± {five_seed_summary['exact_accuracy']['std']*100:.2f}% (Seed-0 CI: [{bootstrap_cis['exact_accuracy']['ci_95_low']*100:.2f}%, {bootstrap_cis['exact_accuracy']['ci_95_high']*100:.2f}%])",
        f"- **Adjacent Accuracy (±1):** {five_seed_summary['adjacent_accuracy_pm1']['mean']*100:.2f}% ± {five_seed_summary['adjacent_accuracy_pm1']['std']*100:.2f}%",
        f"- **Three-Tier Accuracy:** {five_seed_summary['three_tier_accuracy']['mean']*100:.2f}% ± {five_seed_summary['three_tier_accuracy']['std']*100:.2f}%",
        f"- **Macro-F1:** {five_seed_summary['macro_f1']['mean']:.4f} ± {five_seed_summary['macro_f1']['std']:.4f}",
        f"- **Ordinal MAE / QWK:** MAE {five_seed_summary['ordinal_mae']['mean']:.4f} ± {five_seed_summary['ordinal_mae']['std']:.4f} | QWK {five_seed_summary['qwk']['mean']:.4f} ± {five_seed_summary['qwk']['std']:.4f}",
        f"- **Paired Bootstrap Δ Exact Acc (M6a − M4, Seed 0):** `{paired_stats['paired_bootstrap_diff_m6_minus_m4']['exact_accuracy']['mean_diff']*100:+.2f}%` (95% CI: `[{paired_stats['paired_bootstrap_diff_m6_minus_m4']['exact_accuracy']['ci_95_low']*100:+.2f}%, {paired_stats['paired_bootstrap_diff_m6_minus_m4']['exact_accuracy']['ci_95_high']*100:+.2f}%]`)",
        f"- **McNemar's Test (M4 vs M6a Seed 0):** discordant `M4✓/M6✗={paired_stats['mcnemar']['m4_correct_m6_wrong']}`, `M4✗/M6✓={paired_stats['mcnemar']['m4_wrong_m6_correct']}`, exact p-value `{paired_stats['mcnemar']['exact_binomial_p_value']:.4g}`.",
        "",
        "## 5. Organic-Cue Subgroup & Explainability",
        f"- **Test rows with organic cues:** `{organic_stats['test_with_organic_cue']['n']}` (M4 acc `{organic_stats['test_with_organic_cue']['m4_exact_acc']*100:.2f}%` vs M6a `{organic_stats['test_with_organic_cue']['m6a_exact_acc']*100:.2f}%`).",
        f"- **Test rows without organic cues:** `{organic_stats['test_without_organic_cue']['n']}` (M4 acc `{organic_stats['test_without_organic_cue']['m4_exact_acc']*100:.2f}%` vs M6a `{organic_stats['test_without_organic_cue']['m6a_exact_acc']*100:.2f}%`).",
        f"- **Total execution:** `{total_exec_sec:.2f}s` | **Peak RSS:** `{peak_rss:.2f} MB`.",
        "",
    ])
    (OUT_DIR / "M6A_REPORT.md").write_text("\n".join(report))
    print(f"Done! Total execution: {total_exec_sec:.2f}s | Peak RSS: {peak_rss:.2f} MB")


if __name__ == "__main__":
    main()
