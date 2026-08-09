"""
Stage 2: Eco-score prediction (XGBoost + CORAL ordinal + structured features).

Inference inputs:
  - stage1_text  (ingredients + packaging)
  - soft_probs   (30-dim Stage 1 cluster probabilities)
  - clean_packaging, labels_en, nutrition z-scores (structured; labels may be empty)

Train-only teacher:
  - nutriscore_grade (sample-weight boost only; not a prediction-time feature)

Stage 1 connection:
  1. Stage 1 encodes stage1_text -> MPNet embedding -> MLP -> soft_probs
  2. soft_probs are saved in data/mtl/*.csv (or injected before this script runs)
  3. Stage 2 concatenates TF-IDF + soft_probs + structured tabular features -> XGBoost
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
from scipy.sparse import csr_matrix, hstack
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.neural_network import MLPClassifier

ECO = ["a", "b", "c", "d", "e"]
NUTRI = ["a", "b", "c", "d", "e"]
TIER = ["good", "mid", "bad"]
ECO2ID = {g: i for i, g in enumerate(ECO)}
TIER2ID = {t: i for i, t in enumerate(TIER)}

DATA_DIR = Path("data/mtl")
MODEL_PATH = Path("models/stage2_xgboost_eco.pkl")
RESULTS_PATH = Path("results/deberta_mtl_results_final.json")
STAGE1_MODEL_PATH = Path("models/stage1_category_mlp.pkl")
PLOT_5 = Path("plots/confusion_matrix.png")
PLOT_3 = Path("plots/confusion_matrix_3tier.png")

NUTRI_TEACHER_BLEND = 0.12  # sample-weight boost from P(eco|nutri), train only
NUM_THRESHOLDS = len(ECO) - 1
TOP_PACKAGING_TOKENS = 80
TOP_CATEGORY_BUCKETS = 120
TOP_LABEL_TAGS = 20
NUTRITION_COLS = [
    "energy-kcal_100g",
    "proteins_100g",
    "fat_100g",
    "carbohydrates_100g",
]
ECO_RELEVANT_LABEL_HINTS = (
    "organic",
    "bio",
    "palm",
    "vegan",
    "vegetarian",
    "agriculture",
    "french meat",
    "made in france",
    "no preservatives",
    "no colorings",
    "no gluten",
    "no added sugar",
    "fair trade",
    "rainforest",
    "sustainable",
    "recycl",
)


def to_tier(grade: str) -> str:
    if grade in ("a", "b"):
        return "good"
    if grade == "c":
        return "mid"
    return "bad"


def adjacent_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true.astype(int) - y_pred.astype(int)) <= 1))


def soft_matrix(df: pd.DataFrame) -> np.ndarray:
    return np.stack(df["soft_probs"].apply(json.loads).values)


def _split_tokens(text: str) -> list[str]:
    if not isinstance(text, str) or not text.strip():
        return []
    return [t.strip().lower() for t in text.split(",") if t.strip()]


def build_label_vocab(train_df: pd.DataFrame, top_n: int = TOP_LABEL_TAGS) -> list[str]:
    counts: dict[str, int] = {}
    for raw in train_df["labels_en"].fillna(""):
        for tag in _split_tokens(str(raw).replace(";", ",")):
            if len(tag) <= 2:
                continue
            if any(h in tag for h in ECO_RELEVANT_LABEL_HINTS):
                counts[tag] = counts.get(tag, 0) + 1
    if len(counts) < 8:
        counts = {}
        for raw in train_df["labels_en"].fillna(""):
            for tag in _split_tokens(str(raw).replace(";", ",")):
                if len(tag) > 2 and tag not in {"green dot", "triman", "nutriscore"}:
                    counts[tag] = counts.get(tag, 0) + 1
    return [t for t, _ in sorted(counts.items(), key=lambda x: -x[1])[:top_n]]


def labels_to_multi_hot(raw: str, vocab: list[str]) -> list[float]:
    present = set(_split_tokens(str(raw).replace(";", ",")))
    return [1.0 if tag in present else 0.0 for tag in vocab]


class StructuredFeatureEncoder:
    """Fit on train only: packaging tokens, category buckets, label vocab, nutrition fill."""

    def __init__(self) -> None:
        self.packaging_vocab: list[str] = []
        self.category_vocab: list[str] = []
        self.label_vocab: list[str] = []
        self.nutrition_fill: np.ndarray = np.zeros(len(NUTRITION_COLS), dtype=np.float32)

    def fit(self, train_df: pd.DataFrame) -> "StructuredFeatureEncoder":
        pkg_counts: dict[str, int] = {}
        for raw in train_df["clean_packaging"].fillna(""):
            for tok in _split_tokens(str(raw)):
                pkg_counts[tok] = pkg_counts.get(tok, 0) + 1
        self.packaging_vocab = [
            t for t, _ in sorted(pkg_counts.items(), key=lambda x: -x[1])[:TOP_PACKAGING_TOKENS]
        ]

        cat_counts = train_df["main_category_en"].fillna("unknown").astype(str).str.lower()
        cat_counts = cat_counts.value_counts()
        self.category_vocab = cat_counts.head(TOP_CATEGORY_BUCKETS).index.tolist()

        self.label_vocab = build_label_vocab(train_df)
        self.nutrition_fill = (
            train_df[NUTRITION_COLS].apply(pd.to_numeric, errors="coerce").median().fillna(0.0).values.astype(np.float32)
        )
        return self

    def transform(self, df: pd.DataFrame) -> csr_matrix:
        n = len(df)
        blocks: list[np.ndarray | csr_matrix] = []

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

        nutrition = df[NUTRITION_COLS].apply(pd.to_numeric, errors="coerce").fillna(
            dict(zip(NUTRITION_COLS, self.nutrition_fill))
        )
        blocks.append(nutrition.values.astype(np.float32))

        dense = np.hstack(blocks)
        return csr_matrix(dense)

    def feature_dim(self) -> int:
        return (
            len(self.packaging_vocab)
            + len(self.category_vocab)
            + len(self.label_vocab)
            + len(NUTRITION_COLS)
        )

    def summary(self) -> dict:
        return {
            "packaging_tokens": len(self.packaging_vocab),
            "category_buckets": len(self.category_vocab),
            "label_tags": len(self.label_vocab),
            "nutrition_cols": NUTRITION_COLS,
            "total_structured_dim": self.feature_dim(),
        }


def build_tfidf_features(
    train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame
) -> tuple:
    word = TfidfVectorizer(
        max_features=80_000, ngram_range=(1, 2), min_df=2, sublinear_tf=True
    )
    char = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        max_features=40_000,
        min_df=3,
        sublinear_tf=True,
    )

    tr_text = train["stage1_text"].fillna("")
    va_text = val["stage1_text"].fillna("")
    te_text = test["stage1_text"].fillna("")

    Wtr = word.fit_transform(tr_text)
    Wva = word.transform(va_text)
    Wte = word.transform(te_text)
    Ctr = char.fit_transform(tr_text)
    Cva = char.transform(va_text)
    Cte = char.transform(te_text)

    Str, Sva, Ste = (
        csr_matrix(soft_matrix(train)),
        csr_matrix(soft_matrix(val)),
        csr_matrix(soft_matrix(test)),
    )

    Xtr = hstack([Wtr, Ctr, Str])
    Xva = hstack([Wva, Cva, Sva])
    Xte = hstack([Wte, Cte, Ste])
    vectorizers = {"word": word, "char": char}
    return vectorizers, Xtr, Xva, Xte


def build_all_features(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    use_structured: bool = True,
) -> tuple[dict, csr_matrix, csr_matrix, csr_matrix, StructuredFeatureEncoder | None]:
    vectorizers, Xtr, Xva, Xte = build_tfidf_features(train, val, test)
    structured_encoder = None
    if use_structured:
        structured_encoder = StructuredFeatureEncoder().fit(train)
        Str_tr = structured_encoder.transform(train)
        Str_va = structured_encoder.transform(val)
        Str_te = structured_encoder.transform(test)
        Xtr = hstack([Xtr, Str_tr])
        Xva = hstack([Xva, Str_va])
        Xte = hstack([Xte, Str_te])
    vectorizers["structured_encoder"] = structured_encoder
    return vectorizers, Xtr, Xva, Xte, structured_encoder


def inject_stage1_soft_probs() -> None:
    if not STAGE1_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Stage 1 model not found at {STAGE1_MODEL_PATH}. Run train_stage1_category.py first."
        )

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


def ensure_preprocessing() -> dict:
    """Verify / fix Stage 2 prerequisites."""
    stats: dict = {}
    for split in ("train", "val", "test"):
        path = DATA_DIR / f"{split}.csv"
        if not path.exists():
            raise FileNotFoundError(f"Missing {path}. Run prepare_mtl_dataset.py first.")
        df = pd.read_csv(path)
        stats[f"{split}_rows"] = len(df)

    train = pd.read_csv(DATA_DIR / "train.csv")
    needs_soft = "soft_probs" not in train.columns or train["soft_probs"].isna().any()
    if needs_soft:
        print("soft_probs missing — running Stage 1 injection...")
        inject_stage1_soft_probs()
        stats["stage1_injection"] = "ran"
    else:
        stats["stage1_injection"] = "already_present"

    # Basic text sanity
    for split in ("train", "val", "test"):
        df = pd.read_csv(DATA_DIR / f"{split}.csv")
        bad = df["stage1_text"].fillna("").str.len() < 5
        if bad.any():
            print(f"  Dropping {bad.sum()} rows with empty stage1_text in {split}")
            df = df.loc[~bad].reset_index(drop=True)
            df.to_csv(DATA_DIR / f"{split}.csv", index=False)

    train = pd.read_csv(DATA_DIR / "train.csv")
    stats["train_with_nutriscore"] = int(train["nutriscore_grade"].notna().sum())
    stats["soft_prob_dim"] = len(json.loads(train["soft_probs"].iloc[0]))
    return stats


def eco_sample_weights(y_eco: np.ndarray) -> np.ndarray:
    counts = np.bincount(y_eco, minlength=len(ECO))
    counts = np.maximum(counts, 1)
    w = 1.0 / np.sqrt(counts[y_eco])
    return w / w.mean()


def nutri_teacher_weights(
    y_nutri: np.ndarray, y_eco: np.ndarray, blend: float = NUTRI_TEACHER_BLEND
) -> np.ndarray:
    """
    Train-only: upweight rows where eco grade is typical for that nutriscore.
    P(eco|nutri) is computed on train split only.
    """
    cond = np.ones((len(NUTRI), len(ECO)), dtype=np.float32)
    for i, nutri in enumerate(NUTRI):
        mask = y_nutri == i
        if mask.sum() == 0:
            continue
        counts = np.bincount(y_eco[mask], minlength=len(ECO)).astype(np.float32)
        cond[i] = (counts + 1.0) / (counts.sum() + len(ECO))

    nutri_idx = y_nutri.astype(int)
    eco_idx = y_eco.astype(int)
    alignment = cond[nutri_idx, eco_idx]
    return 1.0 + blend * alignment


def coral_targets(y: np.ndarray) -> np.ndarray:
    """y: [N] int 0..4 -> [N, 4] binary thresholds P(y > k)."""
    thresholds = np.arange(NUM_THRESHOLDS)
    return (y[:, None] > thresholds[None, :]).astype(np.float32)


def coral_rank_to_class_probs(rank_probs: np.ndarray) -> np.ndarray:
    """rank_probs: [N, 4] P(y>k) -> [N, 5] class probabilities."""
    ones = np.ones((rank_probs.shape[0], 1), dtype=np.float32)
    zeros = np.zeros((rank_probs.shape[0], 1), dtype=np.float32)
    p_ge = np.concatenate([ones, rank_probs, zeros], axis=1)
    class_probs = p_ge[:, :-1] - p_ge[:, 1:]
    class_probs = np.clip(class_probs, 1e-6, None)
    class_probs /= class_probs.sum(axis=1, keepdims=True)
    return class_probs


def make_xgb_binary() -> xgb.XGBClassifier:
    return xgb.XGBClassifier(
        objective="binary:logistic",
        n_estimators=180,
        max_depth=6,
        learning_rate=0.08,
        subsample=0.85,
        colsample_bytree=0.75,
        reg_lambda=1.0,
        min_child_weight=3,
        tree_method="hist",
        n_jobs=-1,
        random_state=42,
        eval_metric="logloss",
        early_stopping_rounds=25,
    )


def make_xgb_multiclass(num_class: int) -> xgb.XGBClassifier:
    return xgb.XGBClassifier(
        objective="multi:softprob",
        num_class=num_class,
        n_estimators=200,
        max_depth=6,
        learning_rate=0.08,
        subsample=0.85,
        colsample_bytree=0.75,
        reg_lambda=1.0,
        min_child_weight=3,
        tree_method="hist",
        n_jobs=-1,
        random_state=42,
        eval_metric="mlogloss",
        early_stopping_rounds=25,
    )


def train_coral_models(
    Xtr,
    y_eco: np.ndarray,
    sample_weight: np.ndarray,
    Xva=None,
    y_va: np.ndarray | None = None,
) -> list[xgb.XGBClassifier]:
    models: list[xgb.XGBClassifier] = []
    y_bin = coral_targets(y_eco)
    for k in range(NUM_THRESHOLDS):
        print(f"  CORAL threshold {k+1}/{NUM_THRESHOLDS} (y > {k})...")
        clf = make_xgb_binary()
        y_k = y_bin[:, k]
        if Xva is not None and y_va is not None:
            y_va_k = coral_targets(y_va)[:, k]
            clf.fit(
                Xtr,
                y_k,
                sample_weight=sample_weight,
                eval_set=[(Xva, y_va_k)],
                verbose=False,
            )
        else:
            clf.fit(Xtr, y_k, sample_weight=sample_weight, verbose=False)
        models.append(clf)
    return models


def predict_coral(models: list[xgb.XGBClassifier], X) -> tuple[np.ndarray, np.ndarray]:
    rank_probs = np.column_stack([m.predict_proba(X)[:, 1] for m in models])
    class_probs = coral_rank_to_class_probs(rank_probs)
    pred_ids = class_probs.argmax(axis=1)
    return pred_ids, class_probs


def ensemble_eco_probs(
    coral_probs: np.ndarray, multiclass_probs: np.ndarray, coral_weight: float
) -> np.ndarray:
    blended = coral_weight * coral_probs + (1.0 - coral_weight) * multiclass_probs
    blended = np.clip(blended, 1e-6, None)
    blended /= blended.sum(axis=1, keepdims=True)
    return blended


def tune_ensemble_weight(
    coral_probs_val: np.ndarray,
    multi_probs_val: np.ndarray,
    y_val: np.ndarray,
) -> float:
    best_w, best_acc = 0.35, 0.0
    for w in np.arange(0.15, 0.75, 0.05):
        pred = ensemble_eco_probs(coral_probs_val, multi_probs_val, w).argmax(axis=1)
        acc = accuracy_score(y_val, pred)
        if acc > best_acc:
            best_acc, best_w = acc, float(w)
    return best_w


def plot_cm(cm: np.ndarray, labels: list[str], title: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=range(len(labels)),
        yticks=range(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        ylabel="True",
        xlabel="Predicted",
        title=title,
    )
    thresh = cm.max() / 2 if cm.max() else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def per_class_dict(report: dict, labels: list[str]) -> dict:
    return {
        lbl: {
            "precision": round(report[lbl]["precision"], 4),
            "recall": round(report[lbl]["recall"], 4),
            "f1": round(report[lbl]["f1-score"], 4),
            "support": int(report[lbl]["support"]),
        }
        for lbl in labels
    }


def evaluate_eco_model(
    coral_models: list[xgb.XGBClassifier],
    eco_multi: xgb.XGBClassifier,
    coral_weight: float,
    X,
    y_eco: np.ndarray,
    y_labels: np.ndarray,
) -> dict:
    _, coral_probs = predict_coral(coral_models, X)
    multi_probs = eco_multi.predict_proba(X)
    final_probs = ensemble_eco_probs(coral_probs, multi_probs, coral_weight)
    pred_ids = final_probs.argmax(axis=1)
    pred = np.array([ECO[i] for i in pred_ids])
    report = classification_report(y_labels, pred, labels=ECO, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_labels, pred, labels=ECO)
    return {
        "accuracy": round(float(accuracy_score(y_labels, pred)), 4),
        "adjacent_accuracy": round(float(adjacent_accuracy(y_eco, pred_ids)), 4),
        "macro_f1": round(float(f1_score(y_labels, pred, labels=ECO, average="macro", zero_division=0)), 4),
        "weighted_f1": round(
            float(f1_score(y_labels, pred, labels=ECO, average="weighted", zero_division=0)), 4
        ),
        "per_class": per_class_dict(report, ECO),
        "confusion_matrix": {"labels": [g.upper() for g in ECO], "matrix": cm.tolist()},
    }


def train_eco_stack(
    Xtr,
    Xva,
    ytr_eco: np.ndarray,
    yva_eco: np.ndarray,
    ytr_nutri: np.ndarray,
    yva_nutri: np.ndarray,
    sw_eco: np.ndarray,
) -> tuple[list[xgb.XGBClassifier], xgb.XGBClassifier, float, xgb.XGBClassifier, float]:
    print("Training nutriscore teacher (train-only)...")
    nutri_teacher = make_xgb_multiclass(len(NUTRI))
    nutri_teacher.fit(
        Xtr,
        ytr_nutri,
        sample_weight=eco_sample_weights(ytr_nutri),
        eval_set=[(Xva, yva_nutri)],
        verbose=False,
    )
    nutri_val_acc = accuracy_score(yva_nutri, nutri_teacher.predict(Xva))
    print(f"  Nutriscore teacher val accuracy: {nutri_val_acc*100:.2f}% (not used at prediction)")

    print("Training 5-class CORAL ordinal XGBoost...")
    coral_models = train_coral_models(Xtr, ytr_eco, sw_eco, Xva, yva_eco)
    _, coral_probs_val = predict_coral(coral_models, Xva)

    print("Training 5-class multiclass XGBoost (ensemble partner)...")
    eco_multi = make_xgb_multiclass(len(ECO))
    eco_multi.fit(
        Xtr,
        ytr_eco,
        sample_weight=sw_eco,
        eval_set=[(Xva, yva_eco)],
        verbose=False,
    )
    multi_probs_val = eco_multi.predict_proba(Xva)
    coral_weight = tune_ensemble_weight(coral_probs_val, multi_probs_val, yva_eco)
    print(f"  Ensemble weight (CORAL): {coral_weight:.2f}")
    return coral_models, eco_multi, coral_weight, nutri_teacher, nutri_val_acc


def main() -> None:
    t0 = time.perf_counter()
    print("=== Stage 2: XGBoost + CORAL + structured features ===\n")

    prep_stats = ensure_preprocessing()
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
    yte3 = np.array([TIER2ID[to_tier(g)] for g in test["environmental_score_grade"]])
    yte3_labels = np.array([to_tier(g) for g in test["environmental_score_grade"]])

    sw_eco = eco_sample_weights(ytr_eco) * nutri_teacher_weights(ytr_nutri, ytr_eco)
    sw_tier = eco_sample_weights(ytr3)

    print("Building BASELINE features (TF-IDF + soft_probs only)...")
    t_feat = time.perf_counter()
    baseline_vec, Xtr_base, Xva_base, Xte_base, _ = build_all_features(
        train, val, test, use_structured=False
    )
    print(
        f"  Baseline matrix: {Xtr_base.shape[0]:,} x {Xtr_base.shape[1]:,} "
        f"({time.perf_counter()-t_feat:.1f}s)"
    )

    print("\nBuilding ENHANCED features (+ packaging, category, labels, nutrition)...")
    t_feat = time.perf_counter()
    enhanced_vec, Xtr, Xva, Xte, structured_encoder = build_all_features(
        train, val, test, use_structured=True
    )
    print(
        f"  Enhanced matrix: {Xtr.shape[0]:,} x {Xtr.shape[1]:,} "
        f"({time.perf_counter()-t_feat:.1f}s)"
    )
    print(f"  Structured dims: {structured_encoder.summary() if structured_encoder else {}}")

    print("\n--- Training BASELINE stack ---")
    base_coral, base_multi, base_cw, base_nutri, base_nutri_acc = train_eco_stack(
        Xtr_base, Xva_base, ytr_eco, yva_eco, ytr_nutri, yva_nutri, sw_eco
    )
    baseline_val = evaluate_eco_model(
        base_coral, base_multi, base_cw, Xva_base, yva_eco, val["environmental_score_grade"].values
    )
    baseline_test = evaluate_eco_model(
        base_coral, base_multi, base_cw, Xte_base, yte_eco, test["environmental_score_grade"].values
    )

    print("\n--- Training ENHANCED stack ---")
    coral_models, eco_multi, coral_weight, nutri_teacher, nutri_val_acc = train_eco_stack(
        Xtr, Xva, ytr_eco, yva_eco, ytr_nutri, yva_nutri, sw_eco
    )
    enhanced_val = evaluate_eco_model(
        coral_models, eco_multi, coral_weight, Xva, yva_eco, val["environmental_score_grade"].values
    )
    enhanced_test = evaluate_eco_model(
        coral_models, eco_multi, coral_weight, Xte, yte_eco, test["environmental_score_grade"].values
    )

    # Final test predictions for plots / tier model (enhanced features)
    _, coral_probs_te = predict_coral(coral_models, Xte)
    multi_probs_te = eco_multi.predict_proba(Xte)
    final_probs_te = ensemble_eco_probs(coral_probs_te, multi_probs_te, coral_weight)
    pred5_ids = final_probs_te.argmax(axis=1)
    pred5 = np.array([ECO[i] for i in pred5_ids])
    yte_labels = test["environmental_score_grade"].values

    print("Training 3-tier XGBoost (Good/Mid/Bad) on enhanced features...")
    tier_clf = make_xgb_multiclass(len(TIER))
    tier_clf.fit(
        Xtr,
        ytr3,
        sample_weight=sw_tier,
        eval_set=[(Xva, np.array([TIER2ID[to_tier(g)] for g in val["environmental_score_grade"]]))],
        verbose=False,
    )
    pred3_ids = tier_clf.predict(Xte)
    pred3 = np.array([TIER[i] for i in pred3_ids])
    yte3_labels_arr = yte3_labels

    acc3 = accuracy_score(yte3_labels_arr, pred3)
    f13 = f1_score(yte3_labels_arr, pred3, labels=TIER, average="macro")
    report3 = classification_report(yte3_labels_arr, pred3, labels=TIER, output_dict=True)
    cm3 = confusion_matrix(yte3_labels_arr, pred3, labels=TIER)

    cm5 = np.array(enhanced_test["confusion_matrix"]["matrix"])
    plot_cm(cm5, [g.upper() for g in ECO], "Eco-Score 5-class Enhanced XGBoost (Test)", PLOT_5)
    plot_cm(cm3, ["Good(A-B)", "Mid(C)", "Bad(D-E)"], "Eco-Score 3-tier XGBoost (Test)", PLOT_3)

    training_time = time.perf_counter() - t0

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "vectorizers": enhanced_vec,
            "structured_encoder": structured_encoder,
            "coral_models": coral_models,
            "eco_multi": eco_multi,
            "coral_ensemble_weight": coral_weight,
            "tier_clf": tier_clf,
            "nutri_teacher": nutri_teacher,
            "eco_grades": ECO,
            "tier_labels": TIER,
            "inference_inputs": [
                "stage1_text",
                "soft_probs",
                "clean_packaging",
                "main_category_en",
                "labels_en",
                *NUTRITION_COLS,
            ],
            "train_only_teacher": "nutriscore_grade",
        },
        MODEL_PATH,
    )

    delta_acc = enhanced_test["accuracy"] - baseline_test["accuracy"]
    delta_adj = enhanced_test["adjacent_accuracy"] - baseline_test["adjacent_accuracy"]
    delta_f1 = enhanced_test["macro_f1"] - baseline_test["macro_f1"]

    results = {
        "model": "TF-IDF + soft_probs + structured tabular + CORAL XGBoost",
        "structured_features": structured_encoder.summary() if structured_encoder else {},
        "input_at_prediction": {
            "stage1_text": "ingredients + packaging (cleaned)",
            "soft_probs": "30-dim Stage 1 cluster probabilities",
            "clean_packaging": "multi-hot top packaging tokens",
            "main_category_en": "one-hot top category buckets",
            "labels_en": "multi-hot eco-relevant tags (empty vector if missing)",
            "nutrition": NUTRITION_COLS,
            "note": "nutriscore is NEVER an input at prediction time",
        },
        "comparison_baseline_vs_enhanced": {
            "baseline_features": "TF-IDF(word+char) + soft_probs",
            "enhanced_features": "baseline + packaging + category + labels + nutrition z-scores",
            "test_accuracy_gain": round(float(delta_acc), 4),
            "test_adjacent_accuracy_gain": round(float(delta_adj), 4),
            "test_macro_f1_gain": round(float(delta_f1), 4),
        },
        "baseline": {
            "val_metrics_5class": baseline_val,
            "test_metrics_5class": baseline_test,
            "nutriscore_teacher_val_accuracy": round(float(base_nutri_acc), 4),
        },
        "enhanced": {
            "val_metrics_5class": enhanced_val,
            "test_metrics_5class": enhanced_test,
            "test_metrics_3tier": {
                "definition": {"good": "A-B", "mid": "C", "bad": "D-E"},
                "accuracy": round(float(acc3), 4),
                "macro_f1": round(float(f13), 4),
                "per_class": per_class_dict(report3, TIER),
                "confusion_matrix": {"labels": ["GOOD", "MID", "BAD"], "matrix": cm3.tolist()},
            },
            "nutriscore_teacher_val_accuracy": round(float(nutri_val_acc), 4),
        },
        "train_only_teacher": {
            "nutriscore_grade": "sample-weight boost via P(eco|nutri); not a prediction feature",
        },
        "ordinal_loss": "CORAL (4 binary threshold models) + multiclass XGBoost ensemble",
        "ensemble": {
            "coral_weight": round(float(coral_weight), 3),
            "multiclass_weight": round(float(1.0 - coral_weight), 3),
            "tuned_on": "validation split",
        },
        "preprocessing": prep_stats,
        "training_rows": int(len(train)),
        "feature_dims": {
            "baseline": int(Xtr_base.shape[1]),
            "enhanced": int(Xtr.shape[1]),
        },
        "training_time_seconds": round(training_time, 1),
        "training_time_minutes": round(training_time / 60, 1),
        "artifacts": {
            "model": str(MODEL_PATH),
            "plot_5class": str(PLOT_5),
            "plot_3tier": str(PLOT_3),
        },
        # Backward-compatible top-level test metrics (enhanced model)
        "test_metrics_5class": enhanced_test,
        "test_metrics_3tier": {
            "definition": {"good": "A-B", "mid": "C", "bad": "D-E"},
            "accuracy": round(float(acc3), 4),
            "macro_f1": round(float(f13), 4),
            "per_class": per_class_dict(report3, TIER),
        },
        "confusion_matrix_5class": enhanced_test["confusion_matrix"],
        "confusion_matrix_3tier": {
            "labels": ["GOOD", "MID", "BAD"],
            "matrix": cm3.tolist(),
        },
    }

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=2)

    print("\n=== VALIDATION RESULTS (5-class) ===")
    print(f"Baseline  accuracy: {baseline_val['accuracy']*100:.2f}% | adj {baseline_val['adjacent_accuracy']*100:.2f}% | F1 {baseline_val['macro_f1']:.4f}")
    print(f"Enhanced  accuracy: {enhanced_val['accuracy']*100:.2f}% | adj {enhanced_val['adjacent_accuracy']*100:.2f}% | F1 {enhanced_val['macro_f1']:.4f}")

    print("\n=== TEST RESULTS (5-class) ===")
    print(f"Baseline  accuracy: {baseline_test['accuracy']*100:.2f}% | adj {baseline_test['adjacent_accuracy']*100:.2f}% | F1 {baseline_test['macro_f1']:.4f}")
    print(f"Enhanced  accuracy: {enhanced_test['accuracy']*100:.2f}% | adj {enhanced_test['adjacent_accuracy']*100:.2f}% | F1 {enhanced_test['macro_f1']:.4f}")
    print(f"Gain      accuracy: {delta_acc*100:+.2f} pp | adj {delta_adj*100:+.2f} pp | F1 {delta_f1:+.4f}")

    print("\n=== TEST per-class F1 (enhanced) ===")
    for g in ECO:
        pc = enhanced_test["per_class"][g]
        print(f"  {g.upper()}: P={pc['precision']:.3f} R={pc['recall']:.3f} F1={pc['f1']:.3f} (n={pc['support']})")

    print(f"\n3-tier test accuracy: {acc3*100:.2f}% | macro F1: {f13:.4f}")
    print(f"Training time       : {training_time/60:.1f} min")
    print(f"Saved model         : {MODEL_PATH}")
    print(f"Saved results       : {RESULTS_PATH}")


if __name__ == "__main__":
    main()
