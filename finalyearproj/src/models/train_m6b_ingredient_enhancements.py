"""Phase 2A — E1 / Model M6b: Ingredient-Aware Enhancements.

Extends the best validated M6a configuration (M6-F: Full-list LaBSE 768-d +
1/i position-weighted individual-ingredient LaBSE pooling 768-d = 1,536-d) with
controlled ablations for:
- M6b-A: M6a control reproduction
- M6b-B: Salient-first ingredient compaction (label-free train IDF)
- M6b-C: Word TF-IDF (1,3) + TruncatedSVD(256)
- M6b-D: Char TF-IDF (3,5) + TruncatedSVD(256)
- M6b-E: Word+Char TF-IDF + TruncatedSVD(256)
- M6b-F: Unsupervised KMeans soft cluster probabilities

Saves all artifacts under `finalyearproj/results/phase2a/e1_m6b_ingredient_enhancements/`.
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
import numpy as np
import pandas as pd
import scipy
import sklearn
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.sparse import hstack
from scipy.stats import binomtest
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, silhouette_score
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
    verify_approved_splits,
)
from src.evaluation.metrics import (  # noqa: E402
    CLASSES,
    ORDINAL_TO_LABEL,
    compute_all_metrics,
    compute_bootstrap_cis,
    labels_to_ordinal,
    ordinal_to_tier,
)
from src.models.m6a_ingredient_features import (  # noqa: E402
    INDICATOR_NAMES,
    MULTILINGUAL_INDICATORS,
    ORGANIC_CUE_TERMS,
    compute_multilingual_indicators,
    has_organic_cue,
)
from src.models.m6b_enhancements import (  # noqa: E402
    ORIGIN_CUE_TERMS,
    compact_ingredient_list,
    compute_text_cache_key,
    distances_to_soft_probs,
    fit_salience_idf,
    has_origin_cue,
)

SPLITS_DIR = BASE_DIR / "data" / "splits"
M4_DIR = BASE_DIR / "results" / "phase2a" / "e1_m4_labse_softmax"
M6A_DIR = BASE_DIR / "results" / "phase2a" / "e1_m6a_ingredient_aware_labse"
M6A_POOLED_DIR = BASE_DIR / "data" / "cache" / "m6a_individual_ingredients_labse" / "pooled"
COMPACT_CACHE_DIR = BASE_DIR / "data" / "cache" / "m6b_compacted_labse"
OUT_DIR = BASE_DIR / "results" / "phase2a" / "e1_m6b_ingredient_enhancements"

MODEL_NAME = "M6b_IngredientAware_Enhancements"
ABLATION_SEEDS = [0, 1, 2]
FINAL_SEEDS = [0, 1, 2, 3, 4]
DROPOUT = 0.4
LR = 1e-3
WEIGHT_DECAY = 1e-4
BATCH_SIZE = 256
MAX_EPOCHS = 100
PATIENCE = 10
BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 42
TOKEN_BUDGET = 180


class M6bHybridMLP(nn.Module):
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
def _predict_probs(model: M6bHybridMLP, X: np.ndarray, device: str) -> np.ndarray:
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
) -> tuple[M6bHybridMLP, dict[str, Any]]:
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

    model = M6bHybridMLP(in_dim=X_tr.shape[1], dropout=DROPOUT, num_classes=7).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    best_val_loss = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    stale = 0

    t0 = time.perf_counter()
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        for xb, yb in tr_loader:
            xb, yb = xb.to(device), yb.to(device)
            loss = F.cross_entropy(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()

        model.eval()
        va_sum, n_va = 0.0, 0
        with torch.no_grad():
            for xb, yb in va_loader:
                xb, yb = xb.to(device), yb.to(device)
                loss = F.cross_entropy(model(xb), yb)
                va_sum += float(loss.item()) * len(yb)
                n_va += len(yb)

        va_loss = va_sum / n_va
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
    return model, {"seed": seed, "best_epoch": best_epoch, "stopped_epoch": epoch, "best_val_loss": round(best_val_loss, 6), "fit_sec": round(dur, 3)}


def _prepare_compacted_embeddings(
    texts_by_split: dict[str, list[str]],
    orig_embs: dict[str, np.ndarray],
    device: str,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    COMPACT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    idf_map = fit_salience_idf(texts_by_split["train"])

    comp_texts: dict[str, list[str]] = {}
    comp_stats: dict[str, Any] = {}
    examples: list[dict[str, Any]] = []
    changed_pairs: list[tuple[str, int, str]] = []

    for sp in ("train", "validation", "test"):
        sp_comp: list[str] = []
        metas: list[dict[str, Any]] = []
        for idx, txt in enumerate(texts_by_split[sp]):
            c_txt, meta = compact_ingredient_list(txt, idf_map, token_budget=TOKEN_BUDGET)
            sp_comp.append(c_txt)
            metas.append(meta)
            if meta["changed"]:
                changed_pairs.append((sp, idx, c_txt))
                if len(examples) < 10:
                    examples.append({"split": sp, "index": idx, "original": txt, "compacted": c_txt, **meta})
        comp_texts[sp] = sp_comp
        n = len(texts_by_split[sp])
        comp_stats[sp] = {
            "rows": n,
            "compacted_changed_count": int(sum(m["changed"] for m in metas)),
            "compacted_changed_pct": round(100.0 * sum(m["changed"] for m in metas) / n, 4),
            "avg_original_tokens": round(float(np.mean([m["orig_tokens"] for m in metas])), 2),
            "avg_compacted_tokens": round(float(np.mean([m["compacted_tokens"] for m in metas])), 2),
            "avg_retained_items": round(float(np.mean([m["retained_items"] for m in metas])), 2),
            "truncation_rate_pct": round(100.0 * sum(m["truncated"] for m in metas) / n, 4),
        }

    comp_embs = {sp: orig_embs[sp].copy() for sp in ("train", "validation", "test")}
    t0 = time.perf_counter()
    if changed_pairs:
        encoder = SentenceTransformer(ENCODER_MODEL_ID, device=device, local_files_only=True)
        encoder.max_seq_length = MAX_SEQ_LENGTH
        encoder.eval()
        with torch.inference_mode():
            encoded = encoder.encode(
                [p[2] for p in changed_pairs],
                batch_size=32,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            ).astype(np.float32)
        for (sp, idx, _), vec in zip(changed_pairs, encoded):
            comp_embs[sp][idx] = vec
    enc_sec = time.perf_counter() - t0

    cache_keys = {}
    for sp in ("train", "validation", "test"):
        ckey = compute_text_cache_key(
            comp_texts[sp],
            variant="compacted",
            encoder_model_id=ENCODER_MODEL_ID,
            pinned_revision=PINNED_REVISION,
            max_seq_length=MAX_SEQ_LENGTH,
            embedding_dim=EMBEDDING_DIM,
            normalize_embeddings=True,
        )
        cache_keys[sp] = ckey
        np.save(COMPACT_CACHE_DIR / f"{sp}_{ckey[:16]}.npy", comp_embs[sp])

    info = {
        "token_budget_whitespace": TOKEN_BUDGET,
        "encoding_changed_rows_sec": round(enc_sec, 3),
        "changed_rows_total": len(changed_pairs),
        "cache_keys": cache_keys,
        "stats": comp_stats,
        "examples": examples,
    }
    return comp_embs, info


def _prepare_tfidf_svd(
    texts_by_split: dict[str, list[str]],
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, Any]]:
    tfidf_dir = OUT_DIR / "tfidf"
    tfidf_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    word_vec = TfidfVectorizer(
        analyzer="word", ngram_range=(1, 3), max_features=15000,
        min_df=2, max_df=1.0, sublinear_tf=True, strip_accents=None, lowercase=True, dtype=np.float64,
    )
    char_vec = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), max_features=15000,
        min_df=2, max_df=1.0, sublinear_tf=True, strip_accents=None, lowercase=True, dtype=np.float64,
    )
    Xw_tr = word_vec.fit_transform(texts_by_split["train"])
    Xw_va = word_vec.transform(texts_by_split["validation"])
    Xw_te = word_vec.transform(texts_by_split["test"])

    Xc_tr = char_vec.fit_transform(texts_by_split["train"])
    Xc_va = char_vec.transform(texts_by_split["validation"])
    Xc_te = char_vec.transform(texts_by_split["test"])

    Xwc_tr = hstack([Xw_tr, Xc_tr], format="csr")
    Xwc_va = hstack([Xw_va, Xc_va], format="csr")
    Xwc_te = hstack([Xw_te, Xc_te], format="csr")

    svd_w = TruncatedSVD(n_components=256, random_state=42)
    svd_c = TruncatedSVD(n_components=256, random_state=42)
    svd_wc = TruncatedSVD(n_components=256, random_state=42)

    out: dict[str, dict[str, np.ndarray]] = {"train": {}, "validation": {}, "test": {}}
    out["train"]["word_svd"] = svd_w.fit_transform(Xw_tr).astype(np.float32)
    out["validation"]["word_svd"] = svd_w.transform(Xw_va).astype(np.float32)
    out["test"]["word_svd"] = svd_w.transform(Xw_te).astype(np.float32)

    out["train"]["char_svd"] = svd_c.fit_transform(Xc_tr).astype(np.float32)
    out["validation"]["char_svd"] = svd_c.transform(Xc_va).astype(np.float32)
    out["test"]["char_svd"] = svd_c.transform(Xc_te).astype(np.float32)

    out["train"]["both_svd"] = svd_wc.fit_transform(Xwc_tr).astype(np.float32)
    out["validation"]["both_svd"] = svd_wc.transform(Xwc_va).astype(np.float32)
    out["test"]["both_svd"] = svd_wc.transform(Xwc_te).astype(np.float32)

    joblib.dump(word_vec, tfidf_dir / "word_tfidf_1_3.joblib")
    joblib.dump(char_vec, tfidf_dir / "char_tfidf_3_5.joblib")
    joblib.dump(svd_w, tfidf_dir / "svd_word_256.joblib")
    joblib.dump(svd_c, tfidf_dir / "svd_char_256.joblib")
    joblib.dump(svd_wc, tfidf_dir / "svd_both_256.joblib")

    meta = {
        "word_vocab_size": int(len(word_vec.vocabulary_)),
        "char_vocab_size": int(len(char_vec.vocabulary_)),
        "svd_components": 256,
        "explained_variance_ratio_sum": {
            "word_svd": round(float(svd_w.explained_variance_ratio_.sum()), 4),
            "char_svd": round(float(svd_c.explained_variance_ratio_.sum()), 4),
            "both_svd": round(float(svd_wc.explained_variance_ratio_.sum()), 4),
        },
        "duration_sec": round(time.perf_counter() - t0, 2),
    }
    return out, meta


def _prepare_soft_clusters(
    full_embs: dict[str, np.ndarray],
    m6a_tr: np.ndarray,
    y_tr: np.ndarray,
    m6a_va: np.ndarray,
    y_va: np.ndarray,
    device: str,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    cl_dir = OUT_DIR / "clustering"
    cl_dir.mkdir(parents=True, exist_ok=True)
    k_candidates = [10, 20, 30, 40]
    temp = 0.1
    t0 = time.perf_counter()

    # Fixed 5k train subsample for fast silhouette calculation
    rng = np.random.default_rng(42)
    sil_idx = rng.choice(len(full_embs["train"]), size=5000, replace=False)

    k_results: list[dict[str, Any]] = []
    best_k = 10
    best_val_f1 = -1.0
    best_km = None
    best_probs: dict[str, np.ndarray] = {}

    for k in k_candidates:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        km.fit(full_embs["train"])
        sil = float(silhouette_score(full_embs["train"][sil_idx], km.predict(full_embs["train"][sil_idx])))
        p_tr = distances_to_soft_probs(km.transform(full_embs["train"]), temperature=temp)
        p_va = distances_to_soft_probs(km.transform(full_embs["validation"]), temperature=temp)
        p_te = distances_to_soft_probs(km.transform(full_embs["test"]), temperature=temp)

        # Quick seed-0 downstream validation check (never touches test)
        m, _ = _train_one_run(
            np.hstack([m6a_tr, p_tr]).astype(np.float32), y_tr,
            np.hstack([m6a_va, p_va]).astype(np.float32), y_va,
            seed=0, device=device,
        )
        pv = _predict_probs(m, np.hstack([m6a_va, p_va]).astype(np.float32), device)
        vf1 = compute_all_metrics(y_va, pv.argmax(axis=1), pv)["macro_f1"]
        k_results.append({"k": k, "inertia": round(float(km.inertia_), 2), "silhouette_5k": round(sil, 4), "val_macro_f1_seed0": round(float(vf1), 4)})
        if vf1 > best_val_f1:
            best_val_f1 = vf1
            best_k = k
            best_km = km
            best_probs = {"train": p_tr, "validation": p_va, "test": p_te}

    assert best_km is not None
    joblib.dump(best_km, cl_dir / f"kmeans_k{best_k}.joblib")
    meta = {
        "k_candidates": k_results,
        "selected_k": best_k,
        "temperature": temp,
        "duration_sec": round(time.perf_counter() - t0, 2),
        "cross_fitting_note": "Unsupervised KMeans uses zero target labels; fitted strictly on train embeddings and applied to val/test.",
    }
    return best_probs, meta


def _paired_bootstrap_and_mcnemar(y_true: np.ndarray, p_ref: np.ndarray, p_new: np.ndarray) -> dict[str, Any]:
    pred_r = p_ref.argmax(axis=1)
    pred_n = p_new.argmax(axis=1)
    cr = (pred_r == y_true)
    cn = (pred_n == y_true)
    n10 = int(np.sum(cr & (~cn)))
    n01 = int(np.sum((~cr) & cn))
    n11 = int(np.sum(cr & cn))
    n00 = int(np.sum((~cr) & (~cn)))
    b_res = binomtest(n01, n01 + n10, p=0.5, alternative="two-sided") if (n01 + n10) > 0 else None
    chi2_cc = ((abs(n01 - n10) - 1.0) ** 2 / (n01 + n10)) if (n01 + n10) > 0 else 0.0

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    n = len(y_true)
    ex_r, ex_n = cr.astype(np.float64), cn.astype(np.float64)
    adj_r = (np.abs(y_true - pred_r) <= 1).astype(np.float64)
    adj_n = (np.abs(y_true - pred_n) <= 1).astype(np.float64)
    t_true = ordinal_to_tier(y_true)
    tr_r = (t_true == ordinal_to_tier(pred_r)).astype(np.float64)
    tr_n = (t_true == ordinal_to_tier(pred_n)).astype(np.float64)
    mae_r = np.abs(y_true - pred_r).astype(np.float64)
    mae_n = np.abs(y_true - pred_n).astype(np.float64)

    d_ex, d_adj, d_tier, d_mae, d_mf1 = [], [], [], [], []
    labels_r = list(range(7))
    for _ in range(BOOTSTRAP_RESAMPLES):
        idx = rng.integers(0, n, size=n)
        d_ex.append(float((ex_n[idx] - ex_r[idx]).mean()))
        d_adj.append(float((adj_n[idx] - adj_r[idx]).mean()))
        d_tier.append(float((tr_n[idx] - tr_r[idx]).mean()))
        d_mae.append(float((mae_n[idx] - mae_r[idx]).mean()))
        _, _, f_r, _ = precision_recall_fscore_support(y_true[idx], pred_r[idx], labels=labels_r, average="macro", zero_division=0)
        _, _, f_n, _ = precision_recall_fscore_support(y_true[idx], pred_n[idx], labels=labels_r, average="macro", zero_division=0)
        d_mf1.append(float(f_n - f_r))

    def _ci(arr: list[float]) -> dict[str, float]:
        a = np.asarray(arr, dtype=np.float64)
        return {"mean_diff": float(a.mean()), "ci_95_low": float(np.percentile(a, 2.5)), "ci_95_high": float(np.percentile(a, 97.5))}

    return {
        "n_bootstrap_replicates": BOOTSTRAP_RESAMPLES,
        "mcnemar": {
            "both_correct": n11, "both_wrong": n00,
            "ref_correct_new_wrong": n10, "ref_wrong_new_correct": n01,
            "continuity_corrected_chi2": float(chi2_cc),
            "exact_binomial_p_value": float(b_res.pvalue) if b_res is not None else 1.0,
        },
        "paired_bootstrap_diff_new_minus_ref": {
            "exact_accuracy": _ci(d_ex),
            "adjacent_accuracy_pm1": _ci(d_adj),
            "three_tier_accuracy": _ci(d_tier),
            "ordinal_mae": _ci(d_mae),
            "macro_f1": _ci(d_mf1),
        },
    }


def _subgroup_metrics(y_true: np.ndarray, p_prob: np.ndarray) -> dict[str, Any]:
    y_pred = p_prob.argmax(axis=1)
    t_true = ordinal_to_tier(y_true)
    t_pred = ordinal_to_tier(y_pred)
    _, _, mf1, _ = precision_recall_fscore_support(y_true, y_pred, labels=list(range(7)), average="macro", zero_division=0)
    return {
        "n": int(len(y_true)),
        "exact_accuracy": float(accuracy_score(y_true, y_pred)),
        "adjacent_accuracy_pm1": float(np.mean(np.abs(y_true - y_pred) <= 1)),
        "three_tier_accuracy": float(accuracy_score(t_true, t_pred)),
        "macro_f1": float(mf1),
        "ordinal_mae": float(np.mean(np.abs(y_true - y_pred))),
    }


def main() -> None:
    t_total = time.perf_counter()
    for sub in ("compaction", "tfidf", "clustering", "explainability", "subgroup_analysis", "final_model/checkpoints", "predictions/test", "predictions/validation", "statistical_comparisons"):
        (OUT_DIR / sub).mkdir(parents=True, exist_ok=True)

    print("1/7 Verifying approved Strategy A splits & M6a/M4 baselines...")
    split_infos = verify_approved_splits()
    _ = ensure_all_labse_embeddings()
    m6a_summary = json.loads((M6A_DIR / "metrics" / "m6a_summary.json").read_text())
    assert m6a_summary["selected_config"] == "M6-F", f"Unexpected M6a config: {m6a_summary['selected_config']}"

    dfs, ys, texts, full_embs, pos_pools, m6a_X = {}, {}, {}, {}, {}, {}
    for sp in ("train", "validation", "test"):
        df = pd.read_parquet(SPLITS_DIR / f"{sp}.parquet", columns=["row_id", "ingredients_normalized", "environmental_score_grade"])
        dfs[sp] = df
        ys[sp] = labels_to_ordinal(df["environmental_score_grade"].values)
        texts[sp] = df["ingredients_normalized"].fillna("").astype(str).tolist()
        full_embs[sp] = np.load(FULL_CACHE_DIR / f"{sp}.npy").astype(np.float32)
        pos_pools[sp] = np.load(M6A_POOLED_DIR / f"{sp}_pos_weighted.npy").astype(np.float32)
        m6a_X[sp] = np.hstack([full_embs[sp], pos_pools[sp]]).astype(np.float32)

    device = _select_device()
    print(f"2/7 Preparing salient-first compaction (device={device})...")
    comp_embs, comp_info = _prepare_compacted_embeddings(texts, full_embs, device=device)
    (OUT_DIR / "compaction" / "compaction_report.json").write_text(json.dumps(comp_info, indent=2, ensure_ascii=False))

    print("3/7 Fitting train-only Word (1,3) & Char (3,5) TF-IDF + TruncatedSVD(256)...")
    svd_feats, tfidf_meta = _prepare_tfidf_svd(texts)
    (OUT_DIR / "tfidf" / "tfidf_svd_metadata.json").write_text(json.dumps(tfidf_meta, indent=2))

    print("4/7 Fitting train-only unsupervised KMeans soft clusters (K=10,20,30,40)...")
    cl_probs, cl_meta = _prepare_soft_clusters(full_embs, m6a_X["train"], ys["train"], m6a_X["validation"], ys["validation"], device=device)
    (OUT_DIR / "clustering" / "cluster_metadata.json").write_text(json.dumps(cl_meta, indent=2))

    print("5/7 Running 3-seed controlled M6b ablations (M6b-A .. M6b-F)...")
    ablation_defs = [
        ("M6b-A", "M6a control (Full-list + 1/i pooling)", 1, lambda sp: m6a_X[sp]),
        ("M6b-B", "M6a + salient-first compaction", 1, lambda sp: np.hstack([comp_embs[sp], pos_pools[sp]]).astype(np.float32)),
        ("M6b-C", "M6a + Word TF-IDF (1,3) SVD-256", 2, lambda sp: np.hstack([m6a_X[sp], svd_feats[sp]["word_svd"]]).astype(np.float32)),
        ("M6b-D", "M6a + Char TF-IDF (3,5) SVD-256", 2, lambda sp: np.hstack([m6a_X[sp], svd_feats[sp]["char_svd"]]).astype(np.float32)),
        ("M6b-E", "M6a + Word+Char TF-IDF SVD-256", 2, lambda sp: np.hstack([m6a_X[sp], svd_feats[sp]["both_svd"]]).astype(np.float32)),
        ("M6b-F", f"M6a + Unsupervised Soft Clusters (K={cl_meta['selected_k']})", 2, lambda sp: np.hstack([m6a_X[sp], cl_probs[sp]]).astype(np.float32)),
    ]

    ablation_rows: list[dict[str, Any]] = []
    for code, desc, n_comp, builder in ablation_defs:
        Xtr_a, Xva_a = builder("train"), builder("validation")
        t_ab = time.perf_counter()
        v_metrics = []
        for s in ABLATION_SEEDS:
            m, _ = _train_one_run(Xtr_a, ys["train"], Xva_a, ys["validation"], seed=s, device=device)
            pv = _predict_probs(m, Xva_a, device)
            v_metrics.append(compute_all_metrics(ys["validation"], pv.argmax(axis=1), pv))
        dur = time.perf_counter() - t_ab
        row = {
            "code": code, "description": desc, "components": n_comp, "dim": int(Xtr_a.shape[1]),
            "val_macro_f1_mean": float(np.mean([r["macro_f1"] for r in v_metrics])),
            "val_macro_f1_std": float(np.std([r["macro_f1"] for r in v_metrics], ddof=1)),
            "val_exact_acc_mean": float(np.mean([r["exact_accuracy"] for r in v_metrics])),
            "val_adj_acc_mean": float(np.mean([r["adjacent_accuracy_pm1"] for r in v_metrics])),
            "val_three_tier_mean": float(np.mean([r["three_tier_accuracy"] for r in v_metrics])),
            "val_mae_mean": float(np.mean([r["ordinal_mae"] for r in v_metrics])),
            "val_qwk_mean": float(np.mean([r["qwk"] for r in v_metrics])),
            "runtime_sec": round(dur, 2),
        }
        ablation_rows.append(row)
        print(f"    {code} (dim={row['dim']}): val_macro_f1={row['val_macro_f1_mean']:.4f}±{row['val_macro_f1_std']:.4f} | val_acc={row['val_exact_acc_mean']*100:.2f}% | mae={row['val_mae_mean']:.4f} ({dur:.1f}s)")

    pd.DataFrame(ablation_rows).to_csv(OUT_DIR / "m6b_ablation_validation.csv", index=False)

    # Task 9.2 Selection rule
    best_ab = sorted(ablation_rows, key=lambda r: -r["val_macro_f1_mean"])[0]
    tol = max(0.005, float(best_ab["val_macro_f1_std"]))
    eligible = [r for r in ablation_rows if r["val_macro_f1_mean"] >= best_ab["val_macro_f1_mean"] - tol]
    selected_ab = sorted(eligible, key=lambda r: (r["components"], r["dim"], r["runtime_sec"], r["val_mae_mean"]))[0]
    selected_code = selected_ab["code"]
    sel_builder = dict((c, b) for c, _, _, b in ablation_defs)[selected_code]
    print(f"    Selected by Task 9.2 rule: {selected_code} (best={best_ab['code']} {best_ab['val_macro_f1_mean']:.4f}, tol={tol:.4f})")

    print(f"6/7 Running final 5-seed evaluation for {selected_code}...")
    Xtr_f, Xva_f, Xte_f = sel_builder("train"), sel_builder("validation"), sel_builder("test")
    final_seed_rows, final_test_m = [], {}
    seed0_model, seed0_te_prob = None, None
    pred_manifest = {"split_hashes": {k: v["sha256"] for k, v in split_infos.items()}, "files": []}

    for s in FINAL_SEEDS:
        m, info = _train_one_run(Xtr_f, ys["train"], Xva_f, ys["validation"], seed=s, device=device)
        torch.save(m.state_dict(), OUT_DIR / "final_model" / "checkpoints" / f"seed_{s}.pt")
        p_te = _predict_probs(m, Xte_f, device)
        tm = compute_all_metrics(ys["test"], p_te.argmax(axis=1), p_te)
        final_test_m[s] = tm

        y_pred = p_te.argmax(axis=1)
        pred_dict = {
            "row_id": dfs["test"]["row_id"].astype(np.int64).values,
            "test_row_pos": np.arange(len(dfs["test"]), dtype=np.int64),
            "true_grade": [ORDINAL_TO_LABEL[int(i)] for i in ys["test"]],
            "predicted_grade": [ORDINAL_TO_LABEL[int(i)] for i in y_pred],
            **{f"prob_{c.replace('-', '_')}": p_te[:, idx] for idx, c in enumerate(CLASSES)},
            "model_name": MODEL_NAME,
            "seed": int(s),
            "config_id": selected_code,
        }
        p_path = OUT_DIR / "predictions" / "test" / f"m6b_seed{s}.parquet"
        pd.DataFrame(pred_dict).to_parquet(p_path, index=False)
        pred_manifest["files"].append(str(p_path.relative_to(OUT_DIR)))
        if s == 0:
            seed0_model, seed0_te_prob = m, p_te
        final_seed_rows.append({
            "seed": s, "best_epoch": info["best_epoch"], "fit_sec": info["fit_sec"],
            "test_exact_accuracy": tm["exact_accuracy"], "test_adjacent_accuracy_pm1": tm["adjacent_accuracy_pm1"],
            "test_three_tier_accuracy": tm["three_tier_accuracy"], "test_macro_f1": tm["macro_f1"],
            "test_weighted_f1": tm["weighted_f1"], "test_ordinal_mae": tm["ordinal_mae"],
            "test_qwk": tm["qwk"], "test_multiclass_log_loss": tm["multiclass_log_loss"], "test_ece": tm["ece"],
        })
        print(f"    seed={s}: test_acc={tm['exact_accuracy']*100:.2f}% | macro_f1={tm['macro_f1']:.4f} | qwk={tm['qwk']:.4f}")

    (OUT_DIR / "predictions" / "prediction_manifest.json").write_text(json.dumps(pred_manifest, indent=2))
    pd.DataFrame(final_seed_rows).to_csv(OUT_DIR / "final_model" / "m6b_final_seed_summary.csv", index=False)

    summary_keys = ["exact_accuracy", "adjacent_accuracy_pm1", "three_tier_accuracy", "macro_f1", "weighted_f1", "ordinal_mae", "off_by_2_or_more_pct", "qwk", "multiclass_log_loss", "multiclass_brier_score", "ece"]
    five_seed_summary = {k: {"mean": float(np.mean([final_test_m[s][k] for s in FINAL_SEEDS])), "std": float(np.std([final_test_m[s][k] for s in FINAL_SEEDS], ddof=1))} for k in summary_keys}

    assert seed0_te_prob is not None and seed0_model is not None
    boot_cis = compute_bootstrap_cis(ys["test"], seed0_te_prob.argmax(axis=1), seed0_te_prob, n_resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED)

    # Paired vs M4 and vs M6a
    prob_cols = [f"prob_{c.replace('-', '_')}" for c in CLASSES]
    p_m4_te = pd.read_parquet(M4_DIR / "predictions" / "m4_test_predictions.parquet")[prob_cols].values.astype(np.float64)
    p_m6a_te = pd.read_parquet(M6A_DIR / "predictions" / "m6a_test_predictions.parquet")[prob_cols].values.astype(np.float64)
    paired_vs_m4 = _paired_bootstrap_and_mcnemar(ys["test"], p_m4_te, seed0_te_prob)
    paired_vs_m6a = _paired_bootstrap_and_mcnemar(ys["test"], p_m6a_te, seed0_te_prob)
    (OUT_DIR / "statistical_comparisons" / "paired_comparisons.json").write_text(json.dumps({"vs_m4": paired_vs_m4, "vs_m6a": paired_vs_m6a}, indent=2))

    # Task 7 & 12: Multilingual indicator audit + Organic/Origin cue subgroup analysis
    org_mask_te = np.array([has_organic_cue(t) for t in texts["test"]])
    ori_mask_te = np.array([has_origin_cue(t) for t in texts["test"]])
    subgroups = {
        "organic_cue_present": _subgroup_metrics(ys["test"][org_mask_te], seed0_te_prob[org_mask_te]),
        "organic_cue_absent": _subgroup_metrics(ys["test"][~org_mask_te], seed0_te_prob[~org_mask_te]),
        "origin_cue_present": _subgroup_metrics(ys["test"][ori_mask_te], seed0_te_prob[ori_mask_te]),
        "origin_cue_absent": _subgroup_metrics(ys["test"][~ori_mask_te], seed0_te_prob[~ori_mask_te]),
        "prevalence": {
            sp: {
                "organic_cue_count": int(sum(has_organic_cue(t) for t in texts[sp])),
                "organic_cue_pct": round(100.0 * sum(has_organic_cue(t) for t in texts[sp]) / len(texts[sp]), 2),
                "origin_cue_count": int(sum(has_origin_cue(t) for t in texts[sp])),
                "origin_cue_pct": round(100.0 * sum(has_origin_cue(t) for t in texts[sp]) / len(texts[sp]), 2),
            }
            for sp in ("train", "validation", "test")
        },
    }
    (OUT_DIR / "subgroup_analysis" / "subgroup_metrics.json").write_text(json.dumps(subgroups, indent=2))

    # Validation permutation importance
    rng_p = np.random.default_rng(42)
    base_va_p = _predict_probs(seed0_model, Xva_f, device)
    base_va_f1 = compute_all_metrics(ys["validation"], base_va_p.argmax(axis=1), base_va_p)["macro_f1"]
    perm_groups = [("Full-list LaBSE (768)", 0, 768), ("Position-Weighted Pooling 1/i (768)", 768, 1536)]
    if Xva_f.shape[1] > 1536:
        perm_groups.append((f"M6b Enhancement ({Xva_f.shape[1]-1536})", 1536, Xva_f.shape[1]))
    perm_rows = []
    for gname, s_i, e_i in perm_groups:
        Xp = Xva_f.copy()
        Xp[:, s_i:e_i] = Xp[rng_p.permutation(len(Xp)), s_i:e_i]
        pp = _predict_probs(seed0_model, Xp, device)
        perm_rows.append({"group": gname, "val_macro_f1_drop": round(float(base_va_f1 - compute_all_metrics(ys["validation"], pp.argmax(axis=1), pp)["macro_f1"]), 5)})
    (OUT_DIR / "explainability" / "permutation_importance.json").write_text(json.dumps(perm_rows, indent=2))

    total_sec = time.perf_counter() - t_total
    peak_rss = _peak_rss_mb()

    summary_json = {
        "experiment_id": "E1_M6b_IngredientEnhancements",
        "reused_m6a_config": "M6-F (Full-list LaBSE 768 + 1/i position-weighted pooling 768 = 1,536-d)",
        "compaction": comp_info,
        "tfidf_svd": tfidf_meta,
        "clustering": cl_meta,
        "ablation_validation_3seed": ablation_rows,
        "selection_rule": {"best_code": best_ab["code"], "best_val_macro_f1": best_ab["val_macro_f1_mean"], "tolerance": tol, "selected_code": selected_code},
        "five_seed_summary": five_seed_summary,
        "seed_0_test": final_test_m[0],
        "bootstrap_95_cis_seed_0": boot_cis,
        "paired_vs_m4": paired_vs_m4,
        "paired_vs_m6a": paired_vs_m6a,
        "subgroup_analysis": subgroups,
        "permutation_importance": perm_rows,
        "timings_sec": {"total_execution_sec": round(total_sec, 2)},
        "peak_rss_mb": round(peak_rss, 2),
    }
    (OUT_DIR / "m6b_summary.json").write_text(json.dumps(summary_json, indent=2))

    print("7/7 Writing M6B_REPORT.md...")
    e_cls = final_test_m[0]["per_class"]["e"]
    f_cls = final_test_m[0]["per_class"]["f"]
    report = [
        "# Phase 2A — E1 / Model M6b (Ingredient-Aware Enhancements) Report",
        "",
        "> **Scope & Interpretation Notice:** M6b predicts existing Open Food Facts Eco-Grade labels from `ingredients_normalized` only. It does **not** independently calculate lifecycle environmental impact.",
        "",
        "## 1. M6a Baseline Reused",
        "- Reused **M6-F** (`Full-list LaBSE 768-d + 1/i position-weighted individual-ingredient pooling 768-d = 1,536-d`), MLP `1536 → 512 → 256 → 7`, Dropout `0.4`, Adam `lr=1e-3`, `weight_decay=1e-4`, `batch_size=256`.",
        "",
        "## 2. Controlled Enhancement Findings",
        f"- **Salient-First Compaction (Task 4):** At `token_budget={TOKEN_BUDGET}` (LaBSE 256-subword limit), only `{comp_info['stats']['train']['compacted_changed_pct']}%` of train, `{comp_info['stats']['validation']['compacted_changed_pct']}%` of validation, and `{comp_info['stats']['test']['compacted_changed_pct']}%` of test lists exceeded the budget (avg `{comp_info['stats']['train']['avg_original_tokens']}` tokens in train, `{comp_info['stats']['validation']['avg_original_tokens']}` in val).",
        f"- **TF-IDF + TruncatedSVD(256) (Task 5):** Word `(1,3)` vocab `{tfidf_meta['word_vocab_size']:,}` (exp. var `{tfidf_meta['explained_variance_ratio_sum']['word_svd']}`), Char `(3,5)` vocab `{tfidf_meta['char_vocab_size']:,}` (exp. var `{tfidf_meta['explained_variance_ratio_sum']['char_svd']}`), Combined exp. var `{tfidf_meta['explained_variance_ratio_sum']['both_svd']}`.",
        f"- **Unsupervised KMeans Soft Clusters (Task 6):** Tested `K in [10, 20, 30, 40]` on train LaBSE embeddings only; selected `K={cl_meta['selected_k']}` (`temperature=0.1`).",
        "",
        "## 3. Three-Seed Validation Ablations (`M6b-A .. M6b-F`)",
        "",
        "| Code | Description | Dim | Val Macro-F1 | Val Exact Acc | Val MAE | Val QWK | Runtime |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in ablation_rows:
        report.append(f"| {r['code']} | {r['description']} | {r['dim']} | {r['val_macro_f1_mean']:.4f} ± {r['val_macro_f1_std']:.4f} | {r['val_exact_acc_mean']*100:.2f}% | {r['val_mae_mean']:.4f} | {r['val_qwk_mean']:.4f} | {r['runtime_sec']}s |")

    report.extend([
        "",
        f"- **Selected Configuration (Task 9.2 Rule):** **`{selected_code}`** (`{selected_ab['description']}`, tolerance `{tol:.4f}`).",
        "",
        "## 4. Final Five-Seed Test Results & Paired M4 Comparison",
        f"- **Exact Accuracy:** {five_seed_summary['exact_accuracy']['mean']*100:.2f}% ± {five_seed_summary['exact_accuracy']['std']*100:.2f}%",
        f"- **Adjacent Accuracy (±1):** {five_seed_summary['adjacent_accuracy_pm1']['mean']*100:.2f}% ± {five_seed_summary['adjacent_accuracy_pm1']['std']*100:.2f}%",
        f"- **Three-Tier Accuracy:** {five_seed_summary['three_tier_accuracy']['mean']*100:.2f}% ± {five_seed_summary['three_tier_accuracy']['std']*100:.2f}%",
        f"- **Macro-F1 / QWK / MAE:** {five_seed_summary['macro_f1']['mean']:.4f} ± {five_seed_summary['macro_f1']['std']:.4f} | QWK {five_seed_summary['qwk']['mean']:.4f} | MAE {five_seed_summary['ordinal_mae']['mean']:.4f}",
        f"- **Grade E (`support={e_cls['support']}`) F1:** `{e_cls['f1']:.4f}` | **Grade F (`support={f_cls['support']}`) F1:** `{f_cls['f1']:.4f}`.",
        f"- **Paired vs M4 (2,000 bootstrap, Seed 0):** Δ Exact Acc `{paired_vs_m4['paired_bootstrap_diff_new_minus_ref']['exact_accuracy']['mean_diff']*100:+.2f}%` (95% CI `[{paired_vs_m4['paired_bootstrap_diff_new_minus_ref']['exact_accuracy']['ci_95_low']*100:+.2f}%, {paired_vs_m4['paired_bootstrap_diff_new_minus_ref']['exact_accuracy']['ci_95_high']*100:+.2f}%]`), McNemar `p={paired_vs_m4['mcnemar']['exact_binomial_p_value']:.4g}`.",
        "",
        "## 5. Subgroup Analysis (Organic & Origin Text Cues)",
        f"- **Test organic-cue rows (`n={subgroups['organic_cue_present']['n']}`):** Exact Acc `{subgroups['organic_cue_present']['exact_accuracy']*100:.2f}%` vs non-cue (`n={subgroups['organic_cue_absent']['n']}`): `{subgroups['organic_cue_absent']['exact_accuracy']*100:.2f}%`.",
        f"- **Test origin-cue rows (`n={subgroups['origin_cue_present']['n']}`):** Exact Acc `{subgroups['origin_cue_present']['exact_accuracy']*100:.2f}%` vs non-cue (`n={subgroups['origin_cue_absent']['n']}`): `{subgroups['origin_cue_absent']['exact_accuracy']*100:.2f}%`.",
        f"- **Total execution:** `{total_sec:.2f}s` | **Peak RSS:** `{peak_rss:.2f} MB`.",
        "",
    ])
    (OUT_DIR / "M6B_REPORT.md").write_text("\n".join(report))
    print(f"Done! Total execution: {total_sec:.2f}s | Peak RSS: {peak_rss:.2f} MB")


if __name__ == "__main__":
    main()
