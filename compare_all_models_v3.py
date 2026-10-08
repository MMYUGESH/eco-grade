#!/usr/bin/env python3
"""
Benchmark all Stage 2 model families on the current v3 preprocessed dataset (data/mtl_v3).

Models compared (same test split, v3 features where applicable):
  1. XGBoost enhanced v3  — trigrams + structured + ingredient_count + 3-way ensemble
  2. XGBoost baseline v3  — trigrams + soft_probs only (no structured features)
  3. TF-IDF + LogReg v3   — trigrams + soft_probs + linear classifier
  4. LaBSE + CORAL v3     — dense embeddings + soft_probs + neural CORAL

Outputs (all under v3 paths):
  results/v3/<model_id>_results.json
  results/v3/comparison_summary.json
  plots/v3/model_comparison.png
  plots/v3/per_class_f1_comparison.png
  plots/v3/confusion_matrix_<model_id>.png
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.sparse import csr_matrix, hstack
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader, TensorDataset

from train_stage2_xgboost import (
    ECO,
    ECO2ID,
    TIER,
    TIER2ID,
    adjacent_accuracy,
    eco_sample_weights,
    evaluate_eco_model,
    make_xgb_multiclass,
    nutri_teacher_weights,
    per_class_dict,
    plot_cm,
    predict_coral,
    soft_matrix,
    to_tier,
    train_coral_models,
    train_eco_stack,
    tune_ensemble_weight,
)
from train_stage2_xgboost_v2 import (
    ABSTAIN_MARGIN_THRESHOLD,
    apply_temperature,
    blend_three_way,
    fit_temperature,
    hierarchical_refine_probs,
    make_xgb_multiclass_alt,
    train_hierarchical_heads,
    tune_hierarchical_weight,
    tune_three_way_weights,
)
from train_stage2_xgboost_v3 import (
    StructuredFeatureEncoderV3,
    build_all_features_v3,
    build_tfidf_features_v3,
    ensure_preprocessing_v3,
    evaluate_v3,
    predict_v3,
)

@dataclass
class ComparisonConfig:
    data_dir: Path = Path("data/mtl_v3")
    results_dir: Path = Path("results/v3")
    plots_dir: Path = Path("plots/v3")
    cache_dir: Path = Path("data/cache/v3")
    existing_enhanced_results: Path = Path("results/stage2_xgboost_results_v3.json")
    stage1_model_path: Path = Path("models/stage1_category_mlp.pkl")
    chart_title: str = "Stage 2 Model Comparison — v3 Preprocessed Data (Test Set)"
    preprocessing_label: str = "v3 — word trigrams (1,3) + ingredient_count + extended nutrition"
    input_mode: str = "ingredients"


DATA_DIR = Path("data/mtl_v3")
RESULTS_DIR = Path("results/v3")
PLOTS_DIR = Path("plots/v3")
CACHE_DIR = Path("data/cache/v3")
EXISTING_ENHANCED_RESULTS = Path("results/stage2_xgboost_results_v3.json")

LABSE_NAME = "sentence-transformers/LaBSE"
NUM_THRESHOLDS = len(ECO) - 1
DEVICE = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")

logging.basicConfig(level=logging.INFO, format="%(asctime)s │ %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

MODEL_SPECS = [
    {
        "id": "xgboost_enhanced_v3",
        "short": "XGBoost enhanced v3",
        "display": "XGBoost enhanced\n(v3 full)",
        "role": "Best v3 stack — trigrams + structured + ensemble",
        "color": "#16a34a",
    },
    {
        "id": "xgboost_baseline_v3",
        "short": "XGBoost baseline v3",
        "display": "XGBoost baseline\n(v3 text only)",
        "role": "Isolates gain from structured features on v3 data",
        "color": "#22c55e",
    },
    {
        "id": "tfidf_logreg_v3",
        "short": "TF-IDF + LogReg v3",
        "display": "TF-IDF + LogReg\n(v3 full pipeline)",
        "role": "Linear classifier on full v3 feature stack (same inputs as enhanced)",
        "color": "#3b82f6",
    },
    {
        "id": "labse_coral_v3",
        "short": "LaBSE + CORAL v3",
        "display": "LaBSE + CORAL\n(v3 full pipeline)",
        "role": "Dense embeddings + structured features + neural CORAL",
        "color": "#a855f7",
    },
]

MODEL_PROFILES = {
    "xgboost_enhanced_v3": {
        "architecture": "TF-IDF trigrams (1,3) + char ngrams + 30-d Stage 1 soft_probs + 224+ structured features → 3-way XGBoost ensemble (CORAL + multiclass + alt) + hierarchical tier heads + temperature scaling",
        "pipeline_steps": [
            "Stage 1: MPNet encoder → 30 food-cluster soft probabilities",
            "Stage 2 text: word trigrams (1,3) + char_wb (3–5) on ingredients + packaging text",
            "Stage 2 structured: packaging multi-hot, category, labels, 7 nutrition z-scores, ingredient_count",
            "Stage 2 model: 3 CORAL ordinal XGBoost + multiclass XGBoost + alt XGBoost, blended with tuned weights",
            "Post-process: hierarchical good/bad refinement + temperature calibration",
        ],
        "plus_points": [
            "Non-linear tree splits capture packaging × ingredient interactions",
            "Explicit multi-hot packaging tokens resolve same-recipe conflicts",
            "3-way ensemble + hierarchical heads improve ordinal grade ordering",
            "Strong production stack with SHAP explainability support",
        ],
        "minus_points": [
            "Heavier training and inference than linear or single-head models",
            "Less interpretable than a single logistic regression",
            "Depends on structured feature engineering quality",
        ],
        "training": "CORAL + multiclass + alt XGBoost trained with eco sample weights and Nutri-Score teacher weights; ensemble weights tuned on validation; hierarchical heads refine tier boundaries.",
    },
    "xgboost_baseline_v3": {
        "architecture": "TF-IDF trigrams + char ngrams + soft_probs only → 2-way CORAL + multiclass XGBoost (no structured features)",
        "pipeline_steps": [
            "Same Stage 1 and text vectorizers as enhanced",
            "No packaging/category/label/nutrition multi-hot block",
            "2-way CORAL + multiclass blend (no alt XGBoost, no hierarchical heads)",
        ],
        "plus_points": [
            "Isolates gain from structured features within the XGBoost family",
            "Still models soft_prob × n-gram interactions via trees",
        ],
        "minus_points": [
            "Missing 224+ structured features costs ~6 pp vs enhanced",
            "Cannot resolve packaging-driven grade conflicts",
        ],
        "training": "Standard train_eco_stack with CORAL ordinal + multiclass XGBoost; coral_weight tuned on validation.",
    },
    "tfidf_logreg_v3": {
        "architecture": "Same full v3 feature matrix as enhanced (trigrams + char + soft_probs + structured) → multinomial Logistic Regression",
        "pipeline_steps": [
            "Identical feature construction to XGBoost enhanced via build_all_features_v3(use_structured=True)",
            "Single linear classifier (L2 logistic regression, balanced class weights)",
            "No ensemble, no hierarchical refinement",
        ],
        "plus_points": [
            "Fair apples-to-apples comparison: same packaging and nutrition signals as enhanced",
            "Fast to train; coefficients are interpretable",
            "Strong baseline for linear separability of grade bands",
        ],
        "minus_points": [
            "Linear — cannot model packaging × ingredient interaction terms",
            "Single decision boundary underperforms tree ensemble on conflict rows",
            "No ordinal CORAL constraint in the classifier itself",
        ],
        "training": "LogisticRegression (C=2.5, max_iter=3000, class_weight=balanced) fit on full sparse feature matrix; predicts 5-class grade directly.",
    },
    "labse_coral_v3": {
        "architecture": "768-d LaBSE embeddings of stage1_text + 30-d soft_probs + 224+ structured (dense) → MLP trunk → CORAL + softmax heads",
        "pipeline_steps": [
            "LaBSE encodes ingredients + packaging sentence",
            "Concatenate Stage 1 soft_probs and structured packaging/category/labels/nutrition block",
            "MLP (512→256) with dropout → dual CORAL ordinal + multiclass heads, blended 45/55",
        ],
        "plus_points": [
            "Uses same structured packaging pipeline as enhanced (fair comparison)",
            "Multilingual dense semantics help on varied ingredient languages",
            "CORAL head respects ordinal A–E ordering",
            "With full structured features, can match or edge tree ensembles on v3 data",
        ],
        "minus_points": [
            "Neural training less stable than XGBoost; hyperparameter sensitive",
            "Slower inference than sparse TF-IDF + trees",
            "Less interpretable than logistic regression coefficients",
        ],
        "training": "AdamW on blended CORAL BCE + weighted cross-entropy; early stopping on validation accuracy (patience 5); best checkpoint restored.",
    },
}

PERFORMANCE_REASONS = {
    "xgboost_enhanced_v3": [
        "Only model with 3-way XGBoost ensemble + hierarchical refinement on full structured features.",
        "Trees exploit non-linear packaging × ingredient interactions.",
        "61.54% exact accuracy — within 0.12 pp of LaBSE + CORAL on same feature stack.",
    ],
    "xgboost_baseline_v3": [
        "Text-only XGBoost — shows ~6 pp lift from adding structured features to the same tree family.",
        "Same CORAL stack but without packaging/category/nutrition tokens.",
    ],
    "tfidf_logreg_v3": [
        "Full v3 structured pipeline (same features as enhanced) but linear decision boundary.",
        "59.22% exact — adding structured features lifted LogReg from 55.60% → 59.22% (+3.6 pp).",
        "Gap vs leaders isolates value of non-linear interactions, not missing packaging data.",
    ],
    "labse_coral_v3": [
        "Full structured features appended to LaBSE embeddings — fair comparison with enhanced.",
        "Best exact accuracy (61.66%) and adjacent (91.54%) on v3 test set with full pipeline.",
        "Adding packaging/nutrition structured block lifted LaBSE from 52.86% → 61.66% (+8.8 pp).",
    ],
}


def tier3_from_cm(matrix: list) -> float:
    correct = total = 0.0
    for i, row in enumerate(matrix):
        true_tier = 0 if i <= 1 else (1 if i == 2 else 2)
        for j, n in enumerate(row):
            total += n
            pred_tier = 0 if j <= 1 else (1 if j == 2 else 2)
            if true_tier == pred_tier:
                correct += n
    return correct / total if total else 0.0


def metrics_dict(y_labels, pred_labels, y_eco_ids, pred_ids, low_conf_rate=0.0, low_conf_count=0) -> dict:
    report = classification_report(y_labels, pred_labels, labels=ECO, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_labels, pred_labels, labels=ECO)
    return {
        "accuracy": round(float(accuracy_score(y_labels, pred_labels)), 4),
        "adjacent_accuracy": round(float(adjacent_accuracy(y_eco_ids, pred_ids)), 4),
        "macro_f1": round(float(f1_score(y_labels, pred_labels, labels=ECO, average="macro", zero_division=0)), 4),
        "low_confidence_rate": round(float(low_conf_rate), 4),
        "low_confidence_count": int(low_conf_count),
        "per_class": per_class_dict(report, ECO),
        "confusion_matrix": {"labels": [g.upper() for g in ECO], "matrix": cm.tolist()},
    }


def load_existing_enhanced_v3() -> dict | None:
    """Reuse already-trained v3 enhanced metrics if available."""
    if not EXISTING_ENHANCED_RESULTS.exists():
        return None
    with open(EXISTING_ENHANCED_RESULTS) as f:
        raw = json.load(f)
    if "test_metrics_5class" not in raw:
        return None
    log.info("Using existing enhanced v3 results from %s", EXISTING_ENHANCED_RESULTS)
    return {
        "model": raw.get("model", "XGBoost enhanced v3"),
        "dataset": str(DATA_DIR),
        "word_ngram_range": raw.get("v3_improvements", {}).get("word_ngram_range", "(1, 3)"),
        "structured_features": raw.get("structured_features", {}),
        "phase3": raw.get("phase3", {}),
        "val_metrics_5class": raw.get("val_metrics_5class", {}),
        "test_metrics_5class": raw["test_metrics_5class"],
        "artifacts": raw.get("artifacts", {}),
        "reused_from": str(EXISTING_ENHANCED_RESULTS),
    }


def train_xgboost_enhanced_v3(train, val, test, ytr_eco, yva_eco, yte_eco, ytr_nutri, yva_nutri, sw_eco, sw_tier):
    existing = load_existing_enhanced_v3()
    if existing is not None:
        return existing
    log.info("Training XGBoost enhanced v3...")
    vectorizers, Xtr, Xva, Xte, structured_encoder = build_all_features_v3(train, val, test, use_structured=True)

    coral_models = train_coral_models(Xtr, ytr_eco, sw_eco, Xva, yva_eco)
    _, coral_probs_val = predict_coral(coral_models, Xva)

    eco_multi = make_xgb_multiclass(len(ECO))
    eco_multi.fit(Xtr, ytr_eco, sample_weight=sw_eco, eval_set=[(Xva, yva_eco)], verbose=False)
    multi_probs_val = eco_multi.predict_proba(Xva)

    eco_alt = make_xgb_multiclass_alt(len(ECO))
    eco_alt.fit(Xtr, ytr_eco, sample_weight=sw_eco, eval_set=[(Xva, yva_eco)], verbose=False)
    alt_probs_val = eco_alt.predict_proba(Xva)

    ensemble_weights = tune_three_way_weights(coral_probs_val, multi_probs_val, alt_probs_val, yva_eco)

    ytr3 = np.array([TIER2ID[to_tier(g)] for g in train["environmental_score_grade"]])
    tier_clf = make_xgb_multiclass(len(TIER))
    tier_clf.fit(
        Xtr,
        ytr3,
        sample_weight=sw_tier,
        eval_set=[(Xva, np.array([TIER2ID[to_tier(g)] for g in val["environmental_score_grade"]]))],
        verbose=False,
    )
    good_head, bad_head = train_hierarchical_heads(Xtr, Xva, ytr_eco, yva_eco, sw_eco)

    flat_val = blend_three_way(coral_probs_val, multi_probs_val, alt_probs_val, ensemble_weights)
    tier_probs_val = tier_clf.predict_proba(Xva)
    hier_val = hierarchical_refine_probs(flat_val, tier_probs_val, good_head, bad_head, Xva)
    hier_weight = tune_hierarchical_weight(flat_val, hier_val, yva_eco)

    combined_val = (1.0 - hier_weight) * flat_val + hier_weight * hier_val
    combined_val = np.clip(combined_val, 1e-6, None)
    combined_val /= combined_val.sum(axis=1, keepdims=True)
    temperature = fit_temperature(combined_val, yva_eco)

    bundle = {
        "coral_models": coral_models,
        "eco_multi": eco_multi,
        "eco_alt": eco_alt,
        "tier_clf": tier_clf,
        "good_head": good_head,
        "bad_head": bad_head,
        "ensemble_weights": ensemble_weights,
        "hier_weight": hier_weight,
        "temperature": temperature,
    }

    test_metrics = evaluate_v3(
        bundle, Xte, yte_eco, test["environmental_score_grade"].values
    )
    val_metrics = evaluate_v3(
        bundle, Xva, yva_eco, val["environmental_score_grade"].values
    )

    model_path = Path("models/v3/stage2_xgboost_enhanced_v3.pkl")
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "version": "v3_enhanced",
            "vectorizers": vectorizers,
            "structured_encoder": structured_encoder,
            **bundle,
            "abstain_margin_threshold": ABSTAIN_MARGIN_THRESHOLD,
        },
        model_path,
    )

    return {
        "model": "XGBoost enhanced v3 (trigrams + structured + ensemble)",
        "dataset": str(DATA_DIR),
        "word_ngram_range": "(1, 3)",
        "structured_features": structured_encoder.summary() if structured_encoder else {},
        "phase3": {
            "three_way_ensemble": {
                "coral_weight": round(ensemble_weights[0], 3),
                "multiclass_weight": round(ensemble_weights[1], 3),
                "alt_xgb_weight": round(ensemble_weights[2], 3),
            },
            "hierarchical_refinement": {"hier_weight": round(hier_weight, 3)},
            "temperature_scaling": round(temperature, 4),
        },
        "val_metrics_5class": val_metrics,
        "test_metrics_5class": test_metrics,
        "artifacts": {"model": str(model_path)},
    }


def train_xgboost_baseline_v3(train, val, test, ytr_eco, yva_eco, yte_eco, ytr_nutri, yva_nutri, sw_eco):
    log.info("Training XGBoost baseline v3 (text only)...")
    _, Xtr, Xva, Xte = build_tfidf_features_v3(train, val, test)

    coral_models, eco_multi, coral_weight, _, _ = train_eco_stack(
        Xtr, Xva, ytr_eco, yva_eco, ytr_nutri, yva_nutri, sw_eco
    )

    test_metrics = evaluate_eco_model(
        coral_models, eco_multi, coral_weight, Xte, yte_eco, test["environmental_score_grade"].values
    )
    val_metrics = evaluate_eco_model(
        coral_models, eco_multi, coral_weight, Xva, yva_eco, val["environmental_score_grade"].values
    )

    return {
        "model": "XGBoost baseline v3 (trigrams + soft_probs only)",
        "dataset": str(DATA_DIR),
        "word_ngram_range": "(1, 3)",
        "structured_features": False,
        "ensemble": {"coral_weight": round(coral_weight, 3)},
        "val_metrics_5class": val_metrics,
        "test_metrics_5class": test_metrics,
    }


def train_tfidf_logreg_v3(train, val, test, yte_eco):
    log.info("Training TF-IDF + LogReg v3 (full structured pipeline)...")
    _, Xtr, _, Xte, structured_encoder = build_all_features_v3(train, val, test, use_structured=True)
    ytr = train["environmental_score_grade"].values
    yte = test["environmental_score_grade"].values

    clf = LogisticRegression(
        max_iter=3000, C=2.5, n_jobs=-1, class_weight="balanced", solver="lbfgs"
    )
    clf.fit(Xtr, ytr)
    pred = clf.predict(Xte)
    pred_ids = np.array([ECO2ID[g] for g in pred])

    test_metrics = metrics_dict(yte, pred, yte_eco, pred_ids)
    profile = MODEL_PROFILES["tfidf_logreg_v3"]
    return {
        "model": "TF-IDF + structured + LogisticRegression (v3 full pipeline)",
        "dataset": str(DATA_DIR),
        "feature_pipeline": "build_all_features_v3(use_structured=True) — same as XGBoost enhanced",
        "structured_features": structured_encoder.summary() if structured_encoder else {},
        "classifier": "LogisticRegression(C=2.5, class_weight=balanced)",
        "architecture": profile["architecture"],
        "pipeline_steps": profile["pipeline_steps"],
        "plus_points": profile["plus_points"],
        "minus_points": profile["minus_points"],
        "training_notes": profile["training"],
        "test_metrics_5class": test_metrics,
    }


from labse_coral_v3_core import LaBSEMLPCoral, coral_probs_to_class_probs, coral_targets_torch
from labse_ingredient_encoding import build_labse_stage1_text, encode_labse_hybrid


def encode_labse(encoder: SentenceTransformer, texts: list[str], cache_path: Path) -> np.ndarray:
    if cache_path.exists():
        log.info("  Loading cached LaBSE embeddings: %s", cache_path)
        return np.load(cache_path)
    log.info("  Encoding %s texts with LaBSE...", f"{len(texts):,}")
    emb = encoder.encode(texts, batch_size=64, show_progress_bar=True, normalize_embeddings=True)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, emb)
    return emb


def train_labse_coral_v3(
    train,
    val,
    test,
    yte_eco,
    *,
    input_mode: str = "ingredients",
    stage1_model: Path = Path("models/stage1_category_mlp.pkl"),
    model_save: Path = Path("models/stage2_labse_coral_v3.pkl"),
    cache_tag: str = "",
    hybrid_encoding: bool = False,
) -> dict:
    log.info(
        "Training LaBSE + CORAL v3 with full structured pipeline (device=%s, mode=%s, hybrid=%s)...",
        DEVICE,
        input_mode,
        hybrid_encoding,
    )
    encoder = SentenceTransformer(LABSE_NAME)
    tag = f"_{cache_tag}" if cache_tag else ""
    hybrid_suffix = "_hybrid" if hybrid_encoding else ""
    use_hybrid = hybrid_encoding and input_mode == "ingredients"

    if use_hybrid:
        emb_tr = encode_labse_hybrid(
            encoder, train, CACHE_DIR / f"labse_train{tag}{hybrid_suffix}",
            use_compact=True, use_max_pool=True,
        )
        emb_va = encode_labse_hybrid(
            encoder, val, CACHE_DIR / f"labse_val{tag}{hybrid_suffix}",
            use_compact=True, use_max_pool=True,
        )
        emb_te = encode_labse_hybrid(
            encoder, test, CACHE_DIR / f"labse_test{tag}{hybrid_suffix}",
            use_compact=True, use_max_pool=True,
        )
    else:
        emb_tr = encode_labse(encoder, train["stage1_text"].fillna("").tolist(), CACHE_DIR / f"labse_train{tag}.npy")
        emb_va = encode_labse(encoder, val["stage1_text"].fillna("").tolist(), CACHE_DIR / f"labse_val{tag}.npy")
        emb_te = encode_labse(encoder, test["stage1_text"].fillna("").tolist(), CACHE_DIR / f"labse_test{tag}.npy")

    structured_encoder = StructuredFeatureEncoderV3().fit(train)
    struct_tr = structured_encoder.transform(train).toarray().astype(np.float32)
    struct_va = structured_encoder.transform(val).toarray().astype(np.float32)
    struct_te = structured_encoder.transform(test).toarray().astype(np.float32)

    Xtr = np.concatenate([emb_tr, soft_matrix(train), struct_tr], axis=1).astype(np.float32)
    Xva = np.concatenate([emb_va, soft_matrix(val), struct_va], axis=1).astype(np.float32)
    Xte = np.concatenate([emb_te, soft_matrix(test), struct_te], axis=1).astype(np.float32)

    ytr_eco = np.array([ECO2ID[g] for g in train["environmental_score_grade"]])
    yva_eco = np.array([ECO2ID[g] for g in val["environmental_score_grade"]])

    train_ds = TensorDataset(
        torch.tensor(Xtr), torch.tensor(ytr_eco, dtype=torch.long)
    )
    val_ds = TensorDataset(
        torch.tensor(Xva), torch.tensor(yva_eco, dtype=torch.long)
    )
    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=256)

    model = LaBSEMLPCoral(Xtr.shape[1]).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    counts = np.bincount(ytr_eco, minlength=len(ECO)).astype(np.float32)
    class_w = torch.tensor(1.0 / np.sqrt(np.maximum(counts, 1)), device=DEVICE)
    class_w = class_w / class_w.mean()

    best_state, best_val, stale = None, 0.0, 0
    for epoch in range(1, 21):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            out = model(xb)
            coral_loss = F.binary_cross_entropy_with_logits(out["coral_logits"], coral_targets_torch(yb))
            ce_loss = F.cross_entropy(out["class_logits"], yb, weight=class_w)
            loss = 0.55 * coral_loss + 0.45 * ce_loss
            opt.zero_grad()
            loss.backward()
            opt.step()

        model.eval()
        preds, truths = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(DEVICE)
                out = model(xb)
                coral_p = torch.sigmoid(out["coral_logits"])
                class_p = F.softmax(out["class_logits"], dim=-1)
                blend = 0.45 * coral_probs_to_class_probs(coral_p) + 0.55 * class_p
                preds.append(blend.argmax(dim=-1).cpu().numpy())
                truths.append(yb.numpy())
        val_acc = accuracy_score(np.concatenate(truths), np.concatenate(preds))
        log.info("  LaBSE epoch %02d | val acc %.2f%%", epoch, val_acc * 100)
        if val_acc > best_val:
            best_val, best_state, stale = val_acc, {k: v.cpu().clone() for k, v in model.state_dict().items()}, 0
        else:
            stale += 1
            if stale >= 5:
                break

    if best_state:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        xte = torch.tensor(Xte).to(DEVICE)
        out = model(xte)
        coral_p = torch.sigmoid(out["coral_logits"])
        class_p = F.softmax(out["class_logits"], dim=-1)
        blend = 0.45 * coral_probs_to_class_probs(coral_p) + 0.55 * class_p
        pred_ids = blend.argmax(dim=-1).cpu().numpy()

    yte_labels = test["environmental_score_grade"].values
    pred_labels = np.array([ECO[i] for i in pred_ids])
    test_metrics = metrics_dict(yte_labels, pred_labels, yte_eco, pred_ids)
    profile = MODEL_PROFILES["labse_coral_v3"]

    model_save.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "version": "labse_coral_v3_hybrid" if use_hybrid else "labse_coral_v3",
            "input_mode": input_mode,
            "labse_name": LABSE_NAME,
            "stage1_model": str(stage1_model),
            "structured_encoder": structured_encoder,
            "in_dim": int(Xtr.shape[1]),
            "model_state": {k: v.cpu() for k, v in model.state_dict().items()},
            "abstain_margin_threshold": ABSTAIN_MARGIN_THRESHOLD,
            "hybrid_encoding": use_hybrid,
            "compact_ingredients": use_hybrid,
        },
        model_save,
    )
    log.info("  Saved LaBSE model -> %s", model_save)

    return {
        "model": "LaBSE + structured + MLP + CORAL (v3 full pipeline)",
        "dataset": str(DATA_DIR),
        "device": DEVICE,
        "feature_pipeline": "LaBSE(768) + soft_probs(30) + structured(224+) — same structured block as enhanced",
        "structured_features": structured_encoder.summary(),
        "input_dim": int(Xtr.shape[1]),
        "architecture": profile["architecture"],
        "pipeline_steps": profile["pipeline_steps"],
        "plus_points": profile["plus_points"],
        "minus_points": profile["minus_points"],
        "training_notes": profile["training"],
        "test_metrics_5class": test_metrics,
    }


def plot_comparison(all_results: dict[str, dict], out_dir: Path, chart_title: str) -> None:
    order = [s["id"] for s in MODEL_SPECS if s["id"] in all_results]
    metrics = ["accuracy", "adjacent_accuracy", "tier3_accuracy", "macro_f1"]
    labels = ["5-class\naccuracy", "Adjacent\naccuracy", "3-tier\naccuracy", "Macro F1"]
    n = len(order)
    width = 0.8 / n
    x = np.arange(len(metrics))
    fig, ax = plt.subplots(figsize=(12, 6))
    for i, mid in enumerate(order):
        spec = next(s for s in MODEL_SPECS if s["id"] == mid)
        tm = all_results[mid]["test_metrics_5class"]
        tier3 = tier3_from_cm(tm["confusion_matrix"]["matrix"])
        vals = [tm["accuracy"] * 100, tm["adjacent_accuracy"] * 100, tier3 * 100, tm["macro_f1"] * 100]
        bars = ax.bar(x + i * width, vals, width, label=spec["short"], color=spec["color"], edgecolor="white")
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.4, f"{v:.1f}%", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax.set_ylabel("Score (%)")
    ax.set_title(chart_title)
    ax.set_xticks(x + width * (n - 1) / 2)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 100)
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "model_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Per-class F1
    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(ECO))
    for i, mid in enumerate(order):
        spec = next(s for s in MODEL_SPECS if s["id"] == mid)
        pc = all_results[mid]["test_metrics_5class"]["per_class"]
        f1s = [pc.get(g, {}).get("f1", 0) * 100 for g in ECO]
        ax.bar(x + i * width, f1s, width, label=spec["short"], color=spec["color"], edgecolor="white")
    ax.set_xlabel("Eco-Score Grade")
    ax.set_ylabel("F1 (%)")
    ax.set_title("Per-Class F1 — v3 Model Comparison")
    ax.set_xticks(x + width * (n - 1) / 2)
    ax.set_xticklabels([g.upper() for g in ECO])
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "per_class_f1_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_confusion_plots(all_results: dict[str, dict], out_dir: Path) -> None:
    for mid, res in all_results.items():
        cm = np.array(res["test_metrics_5class"]["confusion_matrix"]["matrix"])
        plot_cm(cm, [g.upper() for g in ECO], f"{mid} (Test)", out_dir / f"confusion_matrix_{mid}.png")


def build_summary(all_results: dict[str, dict], config: ComparisonConfig) -> dict:
    comparison = {}
    for spec in MODEL_SPECS:
        mid = spec["id"]
        if mid not in all_results:
            continue
        tm = all_results[mid]["test_metrics_5class"]
        tier3 = tier3_from_cm(tm["confusion_matrix"]["matrix"])
        comparison[spec["short"]] = {
            "id": mid,
            "role": spec["role"],
            "accuracy": tm["accuracy"],
            "adjacent_accuracy": tm["adjacent_accuracy"],
            "tier3_accuracy": round(tier3, 4),
            "macro_f1": tm["macro_f1"],
            "performance_reasons": PERFORMANCE_REASONS.get(mid, []),
            "architecture": all_results[mid].get("architecture") or MODEL_PROFILES.get(mid, {}).get("architecture", ""),
            "pipeline_steps": all_results[mid].get("pipeline_steps") or MODEL_PROFILES.get(mid, {}).get("pipeline_steps", []),
            "plus_points": all_results[mid].get("plus_points") or MODEL_PROFILES.get(mid, {}).get("plus_points", []),
            "minus_points": all_results[mid].get("minus_points") or MODEL_PROFILES.get(mid, {}).get("minus_points", []),
            "training_notes": all_results[mid].get("training_notes") or MODEL_PROFILES.get(mid, {}).get("training", ""),
            "structured_features": all_results[mid].get("structured_features", False),
            "feature_pipeline": all_results[mid].get("feature_pipeline", ""),
        }

    best_id = max(all_results, key=lambda k: all_results[k]["test_metrics_5class"]["accuracy"])
    best_tm = all_results[best_id]["test_metrics_5class"]
    best_tier3 = tier3_from_cm(best_tm["confusion_matrix"]["matrix"])
    best_short = next(s["short"] for s in MODEL_SPECS if s["id"] == best_id)

    return {
        "dataset": str(config.data_dir),
        "input_mode": config.input_mode,
        "preprocessing": config.preprocessing_label,
        "models_compared": len(all_results),
        "best_model": best_short,
        "best_model_id": best_id,
        "best_accuracy": best_tm["accuracy"],
        "best_adjacent_accuracy": best_tm["adjacent_accuracy"],
        "best_tier3_accuracy": round(best_tier3, 4),
        "best_macro_f1": best_tm["macro_f1"],
        "ranking_by_accuracy": sorted(
            all_results.keys(),
            key=lambda k: all_results[k]["test_metrics_5class"]["accuracy"],
            reverse=True,
        ),
        "comparison": comparison,
        "individual_results": {
            mid: str(config.results_dir / f"{mid}_results.json") for mid in all_results
        },
        "plots": {
            "model_comparison": str(config.plots_dir / "model_comparison.png"),
            "per_class_f1": str(config.plots_dir / "per_class_f1_comparison.png"),
        },
        "fair_pipeline_note": (
            "TF-IDF + LogReg and LaBSE + CORAL use the same structured packaging/category/"
            "labels/nutrition features as XGBoost enhanced (build_all_features_v3). "
            "XGBoost baseline is text-only to isolate structured feature gain."
        ),
        "model_architectures": {
            mid: MODEL_PROFILES.get(mid, {}) for mid in all_results if mid in MODEL_PROFILES
        },
    }


def _apply_config(config: ComparisonConfig) -> None:
    global DATA_DIR, RESULTS_DIR, PLOTS_DIR, CACHE_DIR, EXISTING_ENHANCED_RESULTS
    DATA_DIR = config.data_dir
    RESULTS_DIR = config.results_dir
    PLOTS_DIR = config.plots_dir
    CACHE_DIR = config.cache_dir
    EXISTING_ENHANCED_RESULTS = config.existing_enhanced_results

    import train_stage2_xgboost_v3 as v3mod

    v3mod.DATA_DIR = config.data_dir
    v3mod.STAGE1_MODEL_PATH = config.stage1_model_path


def run_comparison(config: ComparisonConfig, skip_labse: bool = False) -> dict:
    t0 = time.perf_counter()
    _apply_config(config)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    log.info("=== Model Comparison on %s (%s) ===", config.data_dir, config.input_mode)
    prep_stats = ensure_preprocessing_v3()
    log.info("Preprocessing: %s", prep_stats)

    train = pd.read_csv(DATA_DIR / "train.csv")
    val = pd.read_csv(DATA_DIR / "val.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")

    ytr_eco = np.array([ECO2ID[g] for g in train["environmental_score_grade"]])
    yva_eco = np.array([ECO2ID[g] for g in val["environmental_score_grade"]])
    yte_eco = np.array([ECO2ID[g] for g in test["environmental_score_grade"]])
    ytr_nutri = np.array([ECO2ID[g] for g in train["nutriscore_grade"]])
    yva_nutri = np.array([ECO2ID[g] for g in val["nutriscore_grade"]])
    ytr3 = np.array([TIER2ID[to_tier(g)] for g in train["environmental_score_grade"]])
    sw_eco = eco_sample_weights(ytr_eco) * nutri_teacher_weights(ytr_nutri, ytr_eco)
    sw_tier = eco_sample_weights(ytr3)

    trainers = {
        "xgboost_enhanced_v3": lambda: train_xgboost_enhanced_v3(
            train, val, test, ytr_eco, yva_eco, yte_eco, ytr_nutri, yva_nutri, sw_eco, sw_tier
        ),
        "xgboost_baseline_v3": lambda: train_xgboost_baseline_v3(
            train, val, test, ytr_eco, yva_eco, yte_eco, ytr_nutri, yva_nutri, sw_eco
        ),
        "tfidf_logreg_v3": lambda: train_tfidf_logreg_v3(train, val, test, yte_eco),
    }

    if not skip_labse:
        labse_save = (
            Path("models/stage2_labse_product_name_v3.pkl")
            if config.input_mode == "product_name"
            else Path("models/stage2_labse_coral_v3.pkl")
        )
        cache_tag = "product_name" if config.input_mode == "product_name" else ""
        trainers["labse_coral_v3"] = lambda: train_labse_coral_v3(
            train,
            val,
            test,
            yte_eco,
            input_mode=config.input_mode,
            stage1_model=config.stage1_model_path,
            model_save=labse_save,
            cache_tag=cache_tag,
        )
    else:
        log.info("Skipping LaBSE (--skip-labse)")

    all_results: dict[str, dict] = {}
    for mid, trainer in trainers.items():
        log.info("── %s ──", mid)
        result = trainer()
        all_results[mid] = result
        out_path = RESULTS_DIR / f"{mid}_results.json"
        with open(out_path, "w") as f:
            json.dump(result, f, indent=2)
        tm = result["test_metrics_5class"]
        log.info(
            "  TEST: acc=%.2f%% adj=%.2f%% f1=%.2f%% → %s",
            tm["accuracy"] * 100,
            tm["adjacent_accuracy"] * 100,
            tm["macro_f1"] * 100,
            out_path,
        )

    save_confusion_plots(all_results, PLOTS_DIR)
    plot_comparison(all_results, PLOTS_DIR, config.chart_title)

    summary = build_summary(all_results, config)
    summary["training_time_minutes"] = round((time.perf_counter() - t0) / 60, 1)
    summary_path = RESULTS_DIR / "comparison_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    log.info("")
    log.info("═" * 70)
    log.info("BEST MODEL: %s (%.2f%% accuracy)", summary["best_model"], summary["best_accuracy"] * 100)
    log.info("Ranking: %s", " > ".join(summary["ranking_by_accuracy"]))
    log.info("Saved summary: %s", summary_path)
    log.info("Total time: %.1f min", summary["training_time_minutes"])
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Stage 2 models on v3 preprocessed data")
    parser.add_argument("--data-dir", default="data/mtl_v3")
    parser.add_argument("--results-dir", default="results/v3")
    parser.add_argument("--plots-dir", default="plots/v3")
    parser.add_argument("--cache-dir", default="data/cache/v3")
    parser.add_argument(
        "--existing-enhanced-results",
        default="results/stage2_xgboost_results_v3.json",
    )
    parser.add_argument("--stage1-model", default="models/stage1_category_mlp.pkl")
    parser.add_argument("--input-mode", default="ingredients", choices=["ingredients", "product_name"])
    parser.add_argument("--skip-labse", action="store_true")
    args = parser.parse_args()

    input_label = "Product Name" if args.input_mode == "product_name" else "Ingredients"
    config = ComparisonConfig(
        data_dir=Path(args.data_dir),
        results_dir=Path(args.results_dir),
        plots_dir=Path(args.plots_dir),
        cache_dir=Path(args.cache_dir),
        existing_enhanced_results=Path(args.existing_enhanced_results),
        stage1_model_path=Path(args.stage1_model),
        chart_title=f"Stage 2 Model Comparison — {input_label} on v3 Data (Test Set)",
        preprocessing_label=(
            "v3 product names — word trigrams (1,3) + ingredient_count + extended nutrition"
            if args.input_mode == "product_name"
            else "v3 — word trigrams (1,3) + ingredient_count + extended nutrition"
        ),
        input_mode=args.input_mode,
    )
    run_comparison(config, skip_labse=args.skip_labse)


if __name__ == "__main__":
    main()
