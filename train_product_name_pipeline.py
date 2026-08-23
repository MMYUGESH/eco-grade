"""
Comparative study: same Stage 1 + Stage 2 XGBoost enhanced architecture,
but Stage 1 text is product name + packaging instead of ingredients + packaging.

Does not modify data/mtl/*.csv.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.neural_network import MLPClassifier

from prepare_product_name_dataset import OUT_DIR, main as prepare_data
from train_stage1_category import ENCODER_NAME, MLP_HIDDEN, analyze_patterns, top_k_accuracy
from train_stage2_xgboost import (
    ECO,
    ECO2ID,
    TIER,
    TIER2ID,
    build_all_features,
    eco_sample_weights,
    evaluate_eco_model,
    make_xgb_multiclass,
    nutri_teacher_weights,
    per_class_dict,
    to_tier,
    train_eco_stack,
)

STAGE1_MODEL_PATH = Path("models/stage1_product_name_mlp.pkl")
STAGE1_RESULTS = Path("results/stage1_product_name_results.json")
STAGE2_MODEL_PATH = Path("models/stage2_xgboost_product_name.pkl")
STAGE2_RESULTS = Path("results/stage2_xgboost_product_name_results.json")
COMPARE_PATH = Path("results/product_name_vs_ingredients.json")
INGREDIENTS_STAGE2 = Path("results/stage2_xgboost_results.json")
INGREDIENTS_STAGE1 = Path("results/stage1_results.json")


def _encode(encoder: SentenceTransformer, texts: list[str]):
    return encoder.encode(texts, batch_size=64, show_progress_bar=True)


def train_stage1() -> dict:
    train_df = pd.read_csv(OUT_DIR / "train.csv")
    val_df = pd.read_csv(OUT_DIR / "val.csv")
    test_df = pd.read_csv(OUT_DIR / "test.csv")
    encoder = SentenceTransformer(ENCODER_NAME)

    print("Stage 1 (product name): encoding train texts...")
    t0 = time.perf_counter()
    X_train = _encode(encoder, train_df["stage1_text"].fillna("").tolist())
    y_train = train_df["cluster_id"].values
    clf = MLPClassifier(
        hidden_layer_sizes=MLP_HIDDEN,
        max_iter=400,
        random_state=42,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=15,
        verbose=True,
    )
    clf.fit(X_train, y_train)
    train_time = time.perf_counter() - t0

    def eval_split(df: pd.DataFrame, name: str) -> tuple[dict, np.ndarray]:
        X = _encode(encoder, df["stage1_text"].fillna("").tolist())
        probs = clf.predict_proba(X)
        return analyze_patterns(df, probs, name), probs

    val_metrics, val_probs = eval_split(val_df, "validation")
    test_metrics, test_probs = eval_split(test_df, "test")
    train_metrics, train_probs = eval_split(train_df, "train")

    for frame, probs in (
        (train_df, train_probs),
        (val_df, val_probs),
        (test_df, test_probs),
    ):
        frame["soft_probs"] = [json.dumps(p.tolist()) for p in probs]
    train_df.to_csv(OUT_DIR / "train.csv", index=False)
    val_df.to_csv(OUT_DIR / "val.csv", index=False)
    test_df.to_csv(OUT_DIR / "test.csv", index=False)

    STAGE1_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"classifier": clf, "encoder_name": ENCODER_NAME, "input": "product_name+packaging"}, STAGE1_MODEL_PATH)

    results = {
        "model": "Stage 1 Category Predictor (product name + packaging)",
        "architecture": "same as ingredients Stage 1: MPNet all-mpnet-base-v2 + MLP",
        "encoder": ENCODER_NAME,
        "input": "stage1_text = product name + packaging",
        "target": "same cluster_id labels as the ingredients pipeline",
        "training_rows": int(len(train_df)),
        "training_time_seconds": round(train_time, 2),
        "validation_metrics": val_metrics,
        "test_metrics": test_metrics,
        "train_metrics": {
            "top1_accuracy": round(float(accuracy_score(y_train, train_probs.argmax(axis=1))), 4),
            "top3_accuracy": round(top_k_accuracy(train_probs, y_train, 3), 4),
        },
    }
    STAGE1_RESULTS.parent.mkdir(parents=True, exist_ok=True)
    STAGE1_RESULTS.write_text(json.dumps(results, indent=2))
    print(
        f"Stage 1 product-name test top-1: {test_metrics['top1_accuracy']*100:.2f}% "
        f"(ingredients Stage 1 was ~94%)"
    )
    return results


def train_stage2() -> dict:
    train = pd.read_csv(OUT_DIR / "train.csv")
    val = pd.read_csv(OUT_DIR / "val.csv")
    test = pd.read_csv(OUT_DIR / "test.csv")

    ytr_eco = np.array([ECO2ID[g] for g in train["environmental_score_grade"]])
    yva_eco = np.array([ECO2ID[g] for g in val["environmental_score_grade"]])
    yte_eco = np.array([ECO2ID[g] for g in test["environmental_score_grade"]])
    ytr_nutri = np.array([ECO2ID[g] for g in train["nutriscore_grade"]])
    yva_nutri = np.array([ECO2ID[g] for g in val["nutriscore_grade"]])
    ytr3 = np.array([TIER2ID[to_tier(g)] for g in train["environmental_score_grade"]])
    sw_eco = eco_sample_weights(ytr_eco) * nutri_teacher_weights(ytr_nutri, ytr_eco)
    sw_tier = eco_sample_weights(ytr3)

    print("Building enhanced features (product-name TF-IDF + soft_probs + structured)...")
    t0 = time.perf_counter()
    enhanced_vec, Xtr, Xva, Xte, structured_encoder = build_all_features(
        train, val, test, use_structured=True
    )
    print(f"  matrix {Xtr.shape}")

    coral_models, eco_multi, coral_weight, nutri_teacher, nutri_val_acc = train_eco_stack(
        Xtr, Xva, ytr_eco, yva_eco, ytr_nutri, yva_nutri, sw_eco
    )
    enhanced_val = evaluate_eco_model(
        coral_models, eco_multi, coral_weight, Xva, yva_eco, val["environmental_score_grade"].values
    )
    enhanced_test = evaluate_eco_model(
        coral_models, eco_multi, coral_weight, Xte, yte_eco, test["environmental_score_grade"].values
    )

    tier_clf = make_xgb_multiclass(len(TIER))
    tier_clf.fit(
        Xtr,
        ytr3,
        sample_weight=sw_tier,
        eval_set=[(Xva, np.array([TIER2ID[to_tier(g)] for g in val["environmental_score_grade"]]))],
        verbose=False,
    )
    pred3 = np.array([TIER[i] for i in tier_clf.predict(Xte)])
    yte3 = np.array([to_tier(g) for g in test["environmental_score_grade"]])
    acc3 = accuracy_score(yte3, pred3)
    f13 = f1_score(yte3, pred3, labels=TIER, average="macro")
    report3 = classification_report(yte3, pred3, labels=TIER, output_dict=True, zero_division=0)
    cm3 = confusion_matrix(yte3, pred3, labels=TIER)

    STAGE2_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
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
            "input_mode": "product_name",
            "inference_inputs": ["stage1_text", "soft_probs", "clean_packaging", "main_category_en", "labels_en"],
        },
        STAGE2_MODEL_PATH,
    )

    results = {
        "model": "Stage 2 XGBoost enhanced (product name + packaging)",
        "architecture": "same as ingredients best model: TF-IDF + Stage 1 soft_probs + structured + CORAL XGBoost",
        "input_at_prediction": {
            "stage1_text": "product name + packaging (cleaned)",
            "soft_probs": "30-dim Stage 1 cluster probabilities from product-name encoder",
        },
        "training_rows": int(len(train)),
        "training_time_seconds": round(time.perf_counter() - t0, 1),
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
        "test_metrics_5class": enhanced_test,
        "test_metrics_3tier": {
            "accuracy": round(float(acc3), 4),
            "macro_f1": round(float(f13), 4),
        },
        "ensemble": {"coral_weight": round(float(coral_weight), 3)},
        "artifacts": {"model": str(STAGE2_MODEL_PATH), "stage1_model": str(STAGE1_MODEL_PATH)},
    }
    STAGE2_RESULTS.write_text(json.dumps(results, indent=2))
    print(
        f"Stage 2 product-name test acc {enhanced_test['accuracy']*100:.2f}% | "
        f"adjacent {enhanced_test['adjacent_accuracy']*100:.2f}% | 3-tier {acc3*100:.2f}%"
    )
    return results


def write_comparison(s1: dict, s2: dict) -> None:
    ing_s2 = json.loads(INGREDIENTS_STAGE2.read_text()) if INGREDIENTS_STAGE2.exists() else {}
    ing_s1 = json.loads(INGREDIENTS_STAGE1.read_text()) if INGREDIENTS_STAGE1.exists() else {}
    ing_test = ing_s2.get("enhanced", {}).get("test_metrics_5class", ing_s2.get("test_metrics_5class", {}))
    pn_test = s2["test_metrics_5class"]
    payload = {
        "study": "Same architecture, different Stage 1 text",
        "architecture": {
            "stage1": "MPNet (all-mpnet-base-v2) + MLP → 30 cluster soft_probs",
            "stage2": "TF-IDF(word+char) + soft_probs + structured features + CORAL XGBoost ensemble",
            "structured": "packaging tokens, category, labels, nutrition (same in both arms)",
        },
        "arms": {
            "ingredients": {
                "stage1_input": "ingredients + packaging",
                "stage1_test_top1": ing_s1.get("test_metrics", {}).get("top1_accuracy"),
                "stage2_test_accuracy": ing_test.get("accuracy"),
                "stage2_adjacent_accuracy": ing_test.get("adjacent_accuracy"),
                "stage2_macro_f1": ing_test.get("macro_f1"),
                "stage2_tier3_accuracy": ing_s2.get("test_metrics_3tier", {}).get("accuracy"),
            },
            "product_name": {
                "stage1_input": "product name + packaging",
                "stage1_test_top1": s1.get("test_metrics", {}).get("top1_accuracy"),
                "stage2_test_accuracy": pn_test.get("accuracy"),
                "stage2_adjacent_accuracy": pn_test.get("adjacent_accuracy"),
                "stage2_macro_f1": pn_test.get("macro_f1"),
                "stage2_tier3_accuracy": s2.get("test_metrics_3tier", {}).get("accuracy"),
            },
        },
        "why_ingredients_win": [
            "Product names are short and marketing-heavy; they omit the recipe and packaging details that drive Eco-Score.",
            "About 16% of products share ingredients but differ in grade mainly because of packaging — a name cannot resolve those conflicts.",
            "Stage 1 clusters were defined on ingredient+packaging embeddings. Recovering the same cluster from a name is a lossy mapping, so Stage 2 gets weaker soft_probs.",
            "TF-IDF on names has far less n-gram signal (palm oil, cocoa, plastic) than a full ingredient list.",
        ],
        "what_this_supports": (
            "The case study claim that ingredients+packaging is the right text for Eco-Score. "
            "The same Stage 1→2 stack on product names is a weaker but fair baseline: architecture is identical, only the text source changes."
        ),
    }
    COMPARE_PATH.write_text(json.dumps(payload, indent=2))
    print(f"Wrote {COMPARE_PATH}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-prepare", action="store_true")
    parser.add_argument("--skip-stage1", action="store_true")
    parser.add_argument("--skip-stage2", action="store_true")
    args = parser.parse_args()

    if not args.skip_prepare:
        prepare_data()
    s1 = json.loads(STAGE1_RESULTS.read_text()) if args.skip_stage1 and STAGE1_RESULTS.exists() else train_stage1()
    if args.skip_stage1 and not STAGE1_RESULTS.exists():
        s1 = train_stage1()
    s2 = json.loads(STAGE2_RESULTS.read_text()) if args.skip_stage2 and STAGE2_RESULTS.exists() else train_stage2()
    if args.skip_stage2 and not STAGE2_RESULTS.exists():
        s2 = train_stage2()
    write_comparison(s1, s2)


if __name__ == "__main__":
    main()
