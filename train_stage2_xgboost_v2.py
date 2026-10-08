"""
Stage 2 v2 — isolated experiment pipeline.

Outputs (does NOT overwrite v1):
  - models/stage2_xgboost_eco_v2.pkl
  - results/stage2_xgboost_results_v2.json
  - plots/confusion_matrix_v2.png

Reads:
  - data/mtl_v2/*.csv
  - data/z_stats_v2.json

Improvements over v1:
  - 3 extra nutrition features (sugars, fiber, fruits-vegetables-legumes)
  - 3-way ensemble: CORAL + multiclass XGB + alternate XGB
  - Hierarchical tier→grade refinement (good: A/B, bad: D/E)
  - Temperature scaling on validation
  - Abstain flag when top-2 probability margin < threshold
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.optimize import minimize_scalar
from scipy.sparse import csr_matrix, hstack
from sentence_transformers import SentenceTransformer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.neural_network import MLPClassifier

from train_stage2_xgboost import (
    ECO,
    ECO2ID,
    NUTRI,
    TIER,
    TIER2ID,
    NUM_THRESHOLDS,
    TOP_CATEGORY_BUCKETS,
    TOP_LABEL_TAGS,
    TOP_PACKAGING_TOKENS,
    adjacent_accuracy,
    build_label_vocab,
    build_tfidf_features,
    coral_rank_to_class_probs,
    coral_targets,
    eco_sample_weights,
    ensemble_eco_probs,
    labels_to_multi_hot,
    make_xgb_binary,
    make_xgb_multiclass,
    nutri_teacher_weights,
    per_class_dict,
    plot_cm,
    predict_coral,
    soft_matrix,
    to_tier,
    train_coral_models,
    _split_tokens,
)

DATA_DIR = Path("data/mtl_v2")
MODEL_PATH = Path("models/stage2_xgboost_eco_v2.pkl")
RESULTS_PATH = Path("results/stage2_xgboost_results_v2.json")
STAGE1_MODEL_PATH = Path("models/stage1_category_mlp.pkl")
PLOT_5 = Path("plots/confusion_matrix_v2.png")
PLOT_3 = Path("plots/confusion_matrix_3tier_v2.png")

NUTRITION_COLS_V2 = [
    "energy-kcal_100g",
    "proteins_100g",
    "fat_100g",
    "carbohydrates_100g",
    "sugars_100g",
    "fiber_100g",
    "fruits-vegetables-legumes_100g",
]

ABSTAIN_MARGIN_THRESHOLD = 0.15
GOOD_GRADES = (0, 1)  # A, B
BAD_GRADES = (3, 4)   # D, E


class StructuredFeatureEncoderV2:
    """Same as v1 encoder but with extended nutrition columns."""

    def __init__(self) -> None:
        self.packaging_vocab: list[str] = []
        self.category_vocab: list[str] = []
        self.label_vocab: list[str] = []
        self.nutrition_fill = np.zeros(len(NUTRITION_COLS_V2), dtype=np.float32)

    def fit(self, train_df: pd.DataFrame) -> "StructuredFeatureEncoderV2":
        pkg_counts: dict[str, int] = {}
        for raw in train_df["clean_packaging"].fillna(""):
            for tok in _split_tokens(str(raw)):
                pkg_counts[tok] = pkg_counts.get(tok, 0) + 1
        self.packaging_vocab = [
            t for t, _ in sorted(pkg_counts.items(), key=lambda x: -x[1])[:TOP_PACKAGING_TOKENS]
        ]

        cat_counts = train_df["main_category_en"].fillna("unknown").astype(str).str.lower()
        self.category_vocab = cat_counts.value_counts().head(TOP_CATEGORY_BUCKETS).index.tolist()
        self.label_vocab = build_label_vocab(train_df)
        self.nutrition_fill = (
            train_df[NUTRITION_COLS_V2]
            .apply(pd.to_numeric, errors="coerce")
            .median()
            .fillna(0.0)
            .values.astype(np.float32)
        )
        return self

    def transform(self, df: pd.DataFrame) -> csr_matrix:
        n = len(df)
        blocks: list[np.ndarray] = []

        pkg_mat = np.zeros((n, len(self.packaging_vocab)), dtype=np.float32)
        for i, raw in enumerate(df["clean_packaging"].fillna("")):
            present = set(_split_tokens(str(raw)))
            for j, tok in enumerate(self.packaging_vocab):
                if tok in present:
                    pkg_mat[i, j] = 1.0
        blocks.append(pkg_mat)

        cat_mat = np.zeros((n, len(self.category_vocab)), dtype=np.float32)
        cats = df["main_category_en"].fillna("unknown").astype(str).str.lower()
        cat_index = {c: j for j, c in enumerate(self.category_vocab)}
        for i, cat in enumerate(cats):
            if cat in cat_index:
                cat_mat[i, cat_index[cat]] = 1.0
        blocks.append(cat_mat)

        label_mat = np.stack(
            df["labels_en"].fillna("").apply(lambda x: labels_to_multi_hot(x, self.label_vocab)).values
        ).astype(np.float32)
        blocks.append(label_mat)

        nutrition = df[NUTRITION_COLS_V2].apply(pd.to_numeric, errors="coerce").fillna(
            dict(zip(NUTRITION_COLS_V2, self.nutrition_fill))
        )
        blocks.append(nutrition.values.astype(np.float32))

        return csr_matrix(np.hstack(blocks))

    def summary(self) -> dict:
        return {
            "packaging_tokens": len(self.packaging_vocab),
            "category_buckets": len(self.category_vocab),
            "label_tags": len(self.label_vocab),
            "nutrition_cols": NUTRITION_COLS_V2,
            "total_structured_dim": (
                len(self.packaging_vocab)
                + len(self.category_vocab)
                + len(self.label_vocab)
                + len(NUTRITION_COLS_V2)
            ),
        }


def build_all_features_v2(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    use_structured: bool = True,
) -> tuple[dict, csr_matrix, csr_matrix, csr_matrix, StructuredFeatureEncoderV2 | None]:
    vectorizers, Xtr, Xva, Xte = build_tfidf_features(train, val, test)
    structured_encoder = None
    if use_structured:
        structured_encoder = StructuredFeatureEncoderV2().fit(train)
        Xtr = hstack([Xtr, structured_encoder.transform(train)])
        Xva = hstack([Xva, structured_encoder.transform(val)])
        Xte = hstack([Xte, structured_encoder.transform(test)])
    vectorizers["structured_encoder"] = structured_encoder
    return vectorizers, Xtr, Xva, Xte, structured_encoder


def inject_stage1_soft_probs_v2() -> None:
    if not STAGE1_MODEL_PATH.exists():
        raise FileNotFoundError(f"Stage 1 model not found at {STAGE1_MODEL_PATH}")

    bundle = joblib.load(STAGE1_MODEL_PATH)
    clf: MLPClassifier = bundle["classifier"]
    encoder = SentenceTransformer(bundle["encoder_name"])

    for split in ("train", "val", "test"):
        path = DATA_DIR / f"{split}.csv"
        df = pd.read_csv(path)
        texts = df["stage1_text"].fillna("").tolist()
        X = encoder.encode(texts, batch_size=64, show_progress_bar=True)
        probs = clf.predict_proba(X)
        df["soft_probs"] = [json.dumps(p.tolist()) for p in probs]
        df.to_csv(path, index=False)
        print(f"  Injected soft_probs -> {path} ({len(df):,} rows)")


def ensure_preprocessing_v2() -> dict:
    stats: dict = {}
    for split in ("train", "val", "test"):
        path = DATA_DIR / f"{split}.csv"
        if not path.exists():
            raise FileNotFoundError(
                f"Missing {path}. Run: python3 prepare_mtl_dataset_v2.py"
            )
        df = pd.read_csv(path)
        stats[f"{split}_rows"] = len(df)
        missing = [c for c in NUTRITION_COLS_V2 if c not in df.columns]
        if missing:
            raise ValueError(f"{split} missing columns: {missing}")

    train = pd.read_csv(DATA_DIR / "train.csv")
    if "soft_probs" not in train.columns or train["soft_probs"].isna().any():
        print("soft_probs missing in mtl_v2 — running Stage 1 injection...")
        inject_stage1_soft_probs_v2()
        stats["stage1_injection"] = "ran"
    else:
        stats["stage1_injection"] = "already_present"

    stats["soft_prob_dim"] = len(json.loads(train["soft_probs"].iloc[0]))
    stats["nutrition_cols"] = NUTRITION_COLS_V2
    return stats


def make_xgb_multiclass_alt(num_class: int) -> xgb.XGBClassifier:
    """Third ensemble member — same family, different hyperparameters."""
    return xgb.XGBClassifier(
        objective="multi:softprob",
        num_class=num_class,
        n_estimators=240,
        max_depth=8,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.65,
        reg_lambda=1.5,
        min_child_weight=2,
        tree_method="hist",
        n_jobs=-1,
        random_state=7,
        eval_metric="mlogloss",
        early_stopping_rounds=25,
    )


def softmax_rows(logits: np.ndarray) -> np.ndarray:
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    return exp / np.clip(exp.sum(axis=1, keepdims=True), 1e-12, None)


def apply_temperature(probs: np.ndarray, temperature: float) -> np.ndarray:
    logits = np.log(np.clip(probs, 1e-12, 1.0))
    scaled = softmax_rows(logits / max(temperature, 1e-6))
    return scaled


def fit_temperature(probs: np.ndarray, y: np.ndarray) -> float:
    logits = np.log(np.clip(probs, 1e-12, 1.0))

    def nll(temp: float) -> float:
        p = softmax_rows(logits / temp)
        return float(-np.mean(np.log(p[np.arange(len(y)), y] + 1e-12)))

    result = minimize_scalar(nll, bounds=(0.25, 4.0), method="bounded")
    return float(result.x)


def tune_three_way_weights(
    coral_probs: np.ndarray,
    multi_probs: np.ndarray,
    alt_probs: np.ndarray,
    y_val: np.ndarray,
) -> tuple[float, float, float]:
    best = (0.45, 0.30, 0.25)
    best_acc = 0.0
    for w_c in np.arange(0.30, 0.71, 0.05):
        for w_m in np.arange(0.15, 0.51, 0.05):
            w_a = 1.0 - w_c - w_m
            if w_a < 0.10:
                continue
            blended = w_c * coral_probs + w_m * multi_probs + w_a * alt_probs
            blended = np.clip(blended, 1e-6, None)
            blended /= blended.sum(axis=1, keepdims=True)
            acc = accuracy_score(y_val, blended.argmax(axis=1))
            if acc > best_acc:
                best_acc = acc
                best = (float(w_c), float(w_m), float(w_a))
    return best


def blend_three_way(
    coral_probs: np.ndarray,
    multi_probs: np.ndarray,
    alt_probs: np.ndarray,
    weights: tuple[float, float, float],
) -> np.ndarray:
    w_c, w_m, w_a = weights
    blended = w_c * coral_probs + w_m * multi_probs + w_a * alt_probs
    blended = np.clip(blended, 1e-6, None)
    blended /= blended.sum(axis=1, keepdims=True)
    return blended


def train_hierarchical_heads(
    Xtr,
    Xva,
    ytr_eco: np.ndarray,
    yva_eco: np.ndarray,
    sw_eco: np.ndarray,
) -> tuple[xgb.XGBClassifier | None, xgb.XGBClassifier | None]:
    good_mask = np.isin(ytr_eco, GOOD_GRADES)
    bad_mask = np.isin(ytr_eco, BAD_GRADES)

    good_head = None
    if good_mask.sum() > 100:
        y_good = (ytr_eco[good_mask] == ECO2ID["b"]).astype(int)
        sw_good = sw_eco[good_mask]
        good_head = make_xgb_binary()
        va_mask = np.isin(yva_eco, GOOD_GRADES)
        if va_mask.any():
            y_va_good = (yva_eco[va_mask] == ECO2ID["b"]).astype(int)
            good_head.fit(
                Xtr[good_mask],
                y_good,
                sample_weight=sw_good,
                eval_set=[(Xva[va_mask], y_va_good)],
                verbose=False,
            )
        else:
            good_head.fit(Xtr[good_mask], y_good, sample_weight=sw_good, verbose=False)
        print(f"  good_head (A vs B): trained on {good_mask.sum():,} rows")

    bad_head = None
    if bad_mask.sum() > 100:
        y_bad = (ytr_eco[bad_mask] == ECO2ID["e"]).astype(int)
        sw_bad = sw_eco[bad_mask]
        bad_head = make_xgb_binary()
        va_mask = np.isin(yva_eco, BAD_GRADES)
        if va_mask.any():
            y_va_bad = (yva_eco[va_mask] == ECO2ID["e"]).astype(int)
            bad_head.fit(
                Xtr[bad_mask],
                y_bad,
                sample_weight=sw_bad,
                eval_set=[(Xva[va_mask], y_va_bad)],
                verbose=False,
            )
        else:
            bad_head.fit(Xtr[bad_mask], y_bad, sample_weight=sw_bad, verbose=False)
        print(f"  bad_head (D vs E): trained on {bad_mask.sum():,} rows")

    return good_head, bad_head


def hierarchical_refine_probs(
    flat_probs: np.ndarray,
    tier_probs: np.ndarray,
    good_head: xgb.XGBClassifier | None,
    bad_head: xgb.XGBClassifier | None,
    X,
) -> np.ndarray:
    n = flat_probs.shape[0]
    hier = np.zeros_like(flat_probs)

    p_b_good = np.full(n, 0.5, dtype=np.float32)
    p_e_bad = np.full(n, 0.5, dtype=np.float32)
    if good_head is not None:
        p_b_good = good_head.predict_proba(X)[:, 1]
    if bad_head is not None:
        p_e_bad = bad_head.predict_proba(X)[:, 1]

    for i in range(n):
        tg, tm, tb = tier_probs[i]
        hier[i, 0] = tg * (1.0 - p_b_good[i])
        hier[i, 1] = tg * p_b_good[i]
        hier[i, 2] = tm
        hier[i, 3] = tb * (1.0 - p_e_bad[i])
        hier[i, 4] = tb * p_e_bad[i]
        s = hier[i].sum()
        if s > 0:
            hier[i] /= s
    return hier


def tune_hierarchical_weight(
    flat_probs: np.ndarray,
    hier_probs: np.ndarray,
    y_val: np.ndarray,
) -> float:
    best_w, best_acc = 0.25, 0.0
    for w in np.arange(0.0, 0.55, 0.05):
        blended = (1.0 - w) * flat_probs + w * hier_probs
        blended = np.clip(blended, 1e-6, None)
        blended /= blended.sum(axis=1, keepdims=True)
        acc = accuracy_score(y_val, blended.argmax(axis=1))
        if acc > best_acc:
            best_acc, best_w = acc, float(w)
    return best_w


def predict_v2(
    coral_models,
    eco_multi,
    eco_alt,
    tier_clf,
    good_head,
    bad_head,
    ensemble_weights: tuple[float, float, float],
    hier_weight: float,
    temperature: float,
    X,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    _, coral_probs = predict_coral(coral_models, X)
    multi_probs = eco_multi.predict_proba(X)
    alt_probs = eco_alt.predict_proba(X)
    flat = blend_three_way(coral_probs, multi_probs, alt_probs, ensemble_weights)

    tier_probs = tier_clf.predict_proba(X)
    hier = hierarchical_refine_probs(flat, tier_probs, good_head, bad_head, X)
    combined = (1.0 - hier_weight) * flat + hier_weight * hier
    combined = np.clip(combined, 1e-6, None)
    combined /= combined.sum(axis=1, keepdims=True)

    calibrated = apply_temperature(combined, temperature)
    pred_ids = calibrated.argmax(axis=1)
    margins = np.sort(calibrated, axis=1)[:, -1] - np.sort(calibrated, axis=1)[:, -2]
    low_conf = margins < ABSTAIN_MARGIN_THRESHOLD
    return pred_ids, calibrated, low_conf


def evaluate_v2(
    bundle_parts: dict,
    X,
    y_eco: np.ndarray,
    y_labels: np.ndarray,
) -> dict:
    pred_ids, probs, low_conf = predict_v2(
        bundle_parts["coral_models"],
        bundle_parts["eco_multi"],
        bundle_parts["eco_alt"],
        bundle_parts["tier_clf"],
        bundle_parts.get("good_head"),
        bundle_parts.get("bad_head"),
        bundle_parts["ensemble_weights"],
        bundle_parts["hier_weight"],
        bundle_parts["temperature"],
        X,
    )
    pred = np.array([ECO[i] for i in pred_ids])
    report = classification_report(y_labels, pred, labels=ECO, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_labels, pred, labels=ECO)
    return {
        "accuracy": round(float(accuracy_score(y_labels, pred)), 4),
        "adjacent_accuracy": round(float(adjacent_accuracy(y_eco, pred_ids)), 4),
        "macro_f1": round(float(f1_score(y_labels, pred, labels=ECO, average="macro", zero_division=0)), 4),
        "low_confidence_rate": round(float(low_conf.mean()), 4),
        "low_confidence_count": int(low_conf.sum()),
        "per_class": per_class_dict(report, ECO),
        "confusion_matrix": {"labels": [g.upper() for g in ECO], "matrix": cm.tolist()},
    }


def main() -> None:
    t0 = time.perf_counter()
    print("=== Stage 2 v2 (isolated experiment) ===\n")

    prep_stats = ensure_preprocessing_v2()
    print(f"Preprocessing OK: {prep_stats}\n")

    train = pd.read_csv(DATA_DIR / "train.csv")
    val = pd.read_csv(DATA_DIR / "val.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")

    ytr_eco = np.array([ECO2ID[g] for g in train["environmental_score_grade"]])
    yva_eco = np.array([ECO2ID[g] for g in val["environmental_score_grade"]])
    yte_eco = np.array([ECO2ID[g] for g in test["environmental_score_grade"]])
    ytr_nutri = np.array([ECO2ID[g] for g in train["nutriscore_grade"]])
    yva_nutri = np.array([ECO2ID[g] for g in val["nutriscore_grade"]])
    ytr3 = np.array([TIER2ID[to_tier(g)] for g in train["environmental_score_grade"]])
    yte3_labels = np.array([to_tier(g) for g in test["environmental_score_grade"]])

    sw_eco = eco_sample_weights(ytr_eco) * nutri_teacher_weights(ytr_nutri, ytr_eco)
    sw_tier = eco_sample_weights(ytr3)

    print("Building v2 features...")
    vectorizers, Xtr, Xva, Xte, structured_encoder = build_all_features_v2(train, val, test)
    print(f"  Matrix: {Xtr.shape[0]:,} x {Xtr.shape[1]:,}")
    print(f"  Structured: {structured_encoder.summary() if structured_encoder else {}}")

    print("\nTraining CORAL + multiclass + alternate XGBoost...")
    coral_models = train_coral_models(Xtr, ytr_eco, sw_eco, Xva, yva_eco)
    _, coral_probs_val = predict_coral(coral_models, Xva)

    eco_multi = make_xgb_multiclass(len(ECO))
    eco_multi.fit(Xtr, ytr_eco, sample_weight=sw_eco, eval_set=[(Xva, yva_eco)], verbose=False)
    multi_probs_val = eco_multi.predict_proba(Xva)

    eco_alt = make_xgb_multiclass_alt(len(ECO))
    eco_alt.fit(Xtr, ytr_eco, sample_weight=sw_eco, eval_set=[(Xva, yva_eco)], verbose=False)
    alt_probs_val = eco_alt.predict_proba(Xva)

    ensemble_weights = tune_three_way_weights(coral_probs_val, multi_probs_val, alt_probs_val, yva_eco)
    print(f"  Ensemble weights (coral, multi, alt): {ensemble_weights}")

    print("Training tier classifier + hierarchical heads...")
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
    print(f"  Hierarchical blend weight: {hier_weight:.2f}")

    combined_val = (1.0 - hier_weight) * flat_val + hier_weight * hier_val
    combined_val = np.clip(combined_val, 1e-6, None)
    combined_val /= combined_val.sum(axis=1, keepdims=True)
    temperature = fit_temperature(combined_val, yva_eco)
    print(f"  Temperature scaling T: {temperature:.3f}")

    bundle_parts = {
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

    val_metrics = evaluate_v2(bundle_parts, Xva, yva_eco, val["environmental_score_grade"].values)
    test_metrics = evaluate_v2(bundle_parts, Xte, yte_eco, test["environmental_score_grade"].values)

    pred3 = tier_clf.predict(Xte)
    pred3_labels = np.array([TIER[i] for i in pred3])
    acc3 = accuracy_score(yte3_labels, pred3_labels)
    report3 = classification_report(yte3_labels, pred3_labels, labels=TIER, output_dict=True)
    cm3 = confusion_matrix(yte3_labels, pred3_labels, labels=TIER)

    cm5 = np.array(test_metrics["confusion_matrix"]["matrix"])
    plot_cm(cm5, [g.upper() for g in ECO], "Eco-Score v2 5-class (Test)", PLOT_5)
    plot_cm(cm3, ["Good(A-B)", "Mid(C)", "Bad(D-E)"], "Eco-Score v2 3-tier (Test)", PLOT_3)

    training_time = time.perf_counter() - t0

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "version": "v2",
            "vectorizers": vectorizers,
            "structured_encoder": structured_encoder,
            "coral_models": coral_models,
            "eco_multi": eco_multi,
            "eco_alt": eco_alt,
            "tier_clf": tier_clf,
            "good_head": good_head,
            "bad_head": bad_head,
            "ensemble_weights": ensemble_weights,
            "hier_weight": hier_weight,
            "temperature": temperature,
            "abstain_margin_threshold": ABSTAIN_MARGIN_THRESHOLD,
            "eco_grades": ECO,
            "tier_labels": TIER,
            "nutrition_cols": NUTRITION_COLS_V2,
            "z_stats_path": "data/z_stats_v2.json",
            "inference_inputs": [
                "stage1_text",
                "soft_probs",
                "clean_packaging",
                "main_category_en",
                "labels_en",
                *NUTRITION_COLS_V2,
            ],
        },
        MODEL_PATH,
    )

    # Compare with v1 results if present
    v1_acc = None
    v1_path = Path("results/stage2_xgboost_results.json")
    if v1_path.exists():
        with open(v1_path) as f:
            v1_acc = json.load(f).get("test_metrics_5class", {}).get("accuracy")

    results = {
        "model": "Stage 2 v2 — extended nutrition + 3-way ensemble + hierarchical + temperature",
        "isolated": True,
        "does_not_modify_v1": True,
        "structured_features": structured_encoder.summary() if structured_encoder else {},
        "phase3": {
            "three_way_ensemble": {
                "coral_weight": round(ensemble_weights[0], 3),
                "multiclass_weight": round(ensemble_weights[1], 3),
                "alt_xgb_weight": round(ensemble_weights[2], 3),
            },
            "hierarchical_refinement": {
                "hier_weight": round(hier_weight, 3),
                "good_head": "A vs B within good tier",
                "bad_head": "D vs E within bad tier",
            },
            "temperature_scaling": round(temperature, 4),
            "abstain_margin_threshold": ABSTAIN_MARGIN_THRESHOLD,
        },
        "val_metrics_5class": val_metrics,
        "test_metrics_5class": test_metrics,
        "test_metrics_3tier": {
            "accuracy": round(float(acc3), 4),
            "macro_f1": round(float(f1_score(yte3_labels, pred3_labels, labels=TIER, average="macro")), 4),
            "per_class": per_class_dict(report3, TIER),
            "confusion_matrix": {"labels": ["GOOD", "MID", "BAD"], "matrix": cm3.tolist()},
        },
        "comparison_vs_v1": {
            "v1_test_accuracy": v1_acc,
            "v2_test_accuracy": test_metrics["accuracy"],
            "delta_accuracy_pp": round((test_metrics["accuracy"] - v1_acc) * 100, 2) if v1_acc else None,
        },
        "preprocessing": prep_stats,
        "training_time_minutes": round(training_time / 60, 1),
        "artifacts": {
            "model": str(MODEL_PATH),
            "plot_5class": str(PLOT_5),
            "plot_3tier": str(PLOT_3),
            "dataset": str(DATA_DIR),
            "z_stats": "data/z_stats_v2.json",
        },
    }

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=2)

    print("\n=== VALIDATION (v2) ===")
    print(
        f"accuracy {val_metrics['accuracy']*100:.2f}% | "
        f"adj {val_metrics['adjacent_accuracy']*100:.2f}% | "
        f"low-conf {val_metrics['low_confidence_rate']*100:.1f}%"
    )
    print("\n=== TEST (v2) ===")
    print(
        f"accuracy {test_metrics['accuracy']*100:.2f}% | "
        f"adj {test_metrics['adjacent_accuracy']*100:.2f}% | "
        f"low-conf {test_metrics['low_confidence_rate']*100:.1f}% "
        f"({test_metrics['low_confidence_count']} products)"
    )
    if v1_acc is not None:
        delta = (test_metrics["accuracy"] - v1_acc) * 100
        print(f"vs v1 baseline: {delta:+.2f} pp")
    print(f"\nSaved model   : {MODEL_PATH}")
    print(f"Saved results : {RESULTS_PATH}")


if __name__ == "__main__":
    main()
