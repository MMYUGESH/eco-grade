#!/usr/bin/env python3
"""
Publish v3 benchmark results to main Review 2 paths and build Review 2 comparison bundles.

Outputs:
  results/comparison_summary.json          — final 4-model ingredients benchmark (main / route)
  results/review2/ingredients_baseline.json — XGBoost baseline, TF-IDF, LaBSE on ingredients
  results/review2/product_name_comparison.json — all models on product names (if trained)
  results/review2/cross_comparison.json    — ingredients vs product name side-by-side
"""

from __future__ import annotations

import json
from pathlib import Path

V3_COMPARISON = Path("results/v3/comparison_summary.json")
MAIN_COMPARISON = Path("results/comparison_summary.json")
REVIEW2_DIR = Path("results/review2")
INGREDIENTS_BASELINE = REVIEW2_DIR / "ingredients_baseline.json"
PRODUCT_NAME_BASELINE = REVIEW2_DIR / "product_name_baseline.json"
PRODUCT_NAME_COMPARISON = Path("results/review2/product_name/comparison_summary.json")
CROSS_COMPARISON = REVIEW2_DIR / "cross_comparison.json"
MODELS_DETAIL = REVIEW2_DIR / "models_detail.json"

REVIEW2_MODELS = [
    ("tfidf_logreg_v3", "tfidf_logreg", "TF-IDF + LogReg"),
    ("xgboost_baseline_v3", "xgboost_baseline", "XGBoost baseline"),
    ("labse_coral_v3", "labse_coral", "LaBSE + CORAL"),
]

MODEL_ANALYSIS = {
    "tfidf_logreg": {
        "architecture": "Sparse TF-IDF word trigrams (1,3) + Stage 1 soft probabilities → Logistic Regression",
        "limitations": [
            "Linear decision boundary — cannot learn packaging × ingredient interaction terms.",
            "Relies on explicit token overlap; rare or abbreviated packaging tokens are weakly represented.",
            "No structured category, label, or nutrition features in this baseline stack.",
        ],
        "why_vs_others_ingredients": (
            "Highest exact accuracy among the three baselines on ingredients because high-frequency "
            "trigrams and soft cluster priors already separate many grade bands without needing trees "
            "or dense embeddings."
        ),
        "why_vs_others_product_name": (
            "Still competitive on product names because short marketing titles share frequent words "
            "with packaging tokens, but the linear model cannot recover hidden constituents omitted "
            "from the title."
        ),
        "why_ingredients_won": (
            "Ingredient lists expose palm oil, dairy, beef, and organic markers that product titles "
            "often hide. TF-IDF directly counts those tokens; names compress them into brand language."
        ),
    },
    "xgboost_baseline": {
        "architecture": "TF-IDF trigrams + char n-grams + Stage 1 soft_probs → CORAL + multiclass XGBoost ensemble (text only)",
        "limitations": [
            "No packaging, category, label, or nutrition multi-hot features — same-recipe conflicts remain.",
            "High-dimensional sparse inputs can over-split on noisy n-grams without structural anchors.",
            "Ensemble adds complexity but cannot compensate for missing tabular LCA signals.",
        ],
        "why_vs_others_ingredients": (
            "Slightly below TF-IDF + LogReg on ingredients: trees model soft-prob interactions but "
            "overfit sparse trigrams without the structured features that resolve packaging-driven grade shifts."
        ),
        "why_vs_others_product_name": (
            "Largest accuracy drop when switching to product names (−3.9 pp). Tree splits trained on "
            "ingredient n-gram patterns fail when those patterns are replaced by short product titles."
        ),
        "why_ingredients_won": (
            "Stage 1 soft probabilities align much better with ingredient text (high cluster top-1) than "
            "with product names. Without structured features, the model depends on that alignment."
        ),
    },
    "labse_coral": {
        "architecture": "768-d LaBSE sentence embeddings + soft_probs → MLP with CORAL ordinal heads",
        "limitations": [
            "Dense compression blurs exact constituent tokens needed for fine A–E discrimination.",
            "Cannot represent explicit multi-hot packaging or nutrition fields.",
            "Neural CORAL needs more data and tuning to match sparse TF-IDF on tabular eco signals.",
        ],
        "why_vs_others_ingredients": (
            "Lowest exact accuracy on ingredients: embeddings generalise semantics but lose the sparse "
            "token precision that TF-IDF preserves for regulatory-style ingredient lists."
        ),
        "why_vs_others_product_name": (
            "Embeddings suit short product titles semantically, yet still underperform TF-IDF because "
            "environmental grade depends on omitted hidden ingredients, not title semantics alone."
        ),
        "why_ingredients_won": (
            "Longer ingredient passages give LaBSE more context per product, improving cluster alignment. "
            "Product names are too short and marketing-biased for reliable LCA proxy encoding."
        ),
    },
}

BASELINE_IDS = {"xgboost_baseline_v3", "tfidf_logreg_v3", "labse_coral_v3"}
NAME_MAP = {
    "XGBoost enhanced v3": "XGBoost enhanced",
    "XGBoost baseline v3": "XGBoost baseline",
    "TF-IDF + LogReg v3": "TF-IDF + LogReg",
    "LaBSE + CORAL v3": "LaBSE + CORAL",
}
ID_MAP = {
    "xgboost_enhanced_v3": "xgboost_enhanced",
    "xgboost_baseline_v3": "xgboost_baseline",
    "tfidf_logreg_v3": "tfidf_logreg",
    "labse_coral_v3": "labse_coral",
}


def _load(path: Path) -> dict:
    with open(path) as f:
        return json.load(f)


def _normalize_comparison(raw: dict) -> dict:
    """Map v3 model names to main Review 2 naming convention."""
    out = dict(raw)
    comparison = {}
    for name, metrics in raw.get("comparison", {}).items():
        display = NAME_MAP.get(name, name.replace(" v3", ""))
        entry = dict(metrics)
        entry["id"] = ID_MAP.get(entry.get("id", ""), entry.get("id", "").replace("_v3", ""))
        comparison[display] = entry
    out["comparison"] = comparison
    out["best_model"] = NAME_MAP.get(raw.get("best_model", ""), raw.get("best_model", ""))
    out["best_model_id"] = ID_MAP.get(raw.get("best_model_id", ""), raw.get("best_model_id", ""))
    out["ranking_by_accuracy"] = [
        ID_MAP.get(mid, mid.replace("_v3", "")) for mid in raw.get("ranking_by_accuracy", [])
    ]
    out["source"] = str(V3_COMPARISON)
    out["is_final"] = True
    out["preprocessing"] = raw.get(
        "preprocessing",
        "v3 — word trigrams (1,3) + ingredient_count + extended nutrition",
    )
    return out


def _extract_baseline(raw: dict) -> dict:
    comparison = {}
    for name, metrics in raw.get("comparison", {}).items():
        mid = metrics.get("id", "")
        if mid in BASELINE_IDS:
            display = NAME_MAP.get(name, name.replace(" v3", ""))
            entry = dict(metrics)
            entry["id"] = ID_MAP.get(entry.get("id", ""), entry.get("id", "").replace("_v3", ""))
            comparison[display] = entry
    ranking = [m["id"] for m in sorted(comparison.values(), key=lambda x: x["accuracy"], reverse=True)]
    best = max(comparison.values(), key=lambda x: x["accuracy"]) if comparison else None
    best_name = next((n for n, m in comparison.items() if m is best), None) if best else None
    return {
        "title": "Review 2 — Baseline Model Comparison (Ingredients, v3 data)",
        "input_mode": "ingredients",
        "dataset": raw.get("dataset", "data/mtl_v3"),
        "models_compared": len(comparison),
        "best_model": best_name,
        "best_model_id": best.get("id") if best else None,
        "best_accuracy": best.get("accuracy") if best else 0,
        "best_adjacent_accuracy": best.get("adjacent_accuracy") if best else 0,
        "best_tier3_accuracy": best.get("tier3_accuracy") if best else 0,
        "best_macro_f1": best.get("macro_f1") if best else 0,
        "comparison": comparison,
        "ranking_by_accuracy": ranking,
        "source": str(V3_COMPARISON),
    }


def _model_row(summary: dict, model_key: str) -> dict | None:
    for name, metrics in summary.get("comparison", {}).items():
        if metrics.get("id") == model_key or name == model_key:
            return {
                "name": name,
                "id": metrics.get("id"),
                "accuracy": metrics.get("accuracy"),
                "adjacent_accuracy": metrics.get("adjacent_accuracy"),
                "tier3_accuracy": metrics.get("tier3_accuracy"),
                "macro_f1": metrics.get("macro_f1"),
            }
    return None


def _build_cross(ingredients: dict, product_name: dict) -> dict:
    rows = []
    for mid, short_id, label in REVIEW2_MODELS:
        ing = _model_row(ingredients, mid)
        pn = _model_row(product_name, mid)
        if ing and pn:
            winner = "ingredients" if ing["accuracy"] > pn["accuracy"] else (
                "product_name" if pn["accuracy"] > ing["accuracy"] else "tie"
            )
            analysis = MODEL_ANALYSIS.get(short_id, {})
            rows.append(
                {
                    "model": label,
                    "model_id": short_id,
                    "ingredients": ing,
                    "product_name": pn,
                    "accuracy_delta_pp": round((ing["accuracy"] - pn["accuracy"]) * 100, 2),
                    "adjacent_delta_pp": round(
                        (ing["adjacent_accuracy"] - pn["adjacent_accuracy"]) * 100, 2
                    ),
                    "tier3_delta_pp": round(
                        (ing["tier3_accuracy"] - pn["tier3_accuracy"]) * 100, 2
                    ),
                    "winner": winner,
                    "why_winner": analysis.get("why_ingredients_won", ""),
                }
            )
    best_ing = max(rows, key=lambda r: r["ingredients"]["accuracy"]) if rows else None
    best_pn = max(rows, key=lambda r: r["product_name"]["accuracy"]) if rows else None
    return {
        "title": "Ingredients vs Product Name — Baseline Model Comparison (v3 data)",
        "rows": rows,
        "summary": {
            "best_ingredients_model": best_ing["model"] if best_ing else None,
            "best_product_name_model": best_pn["model"] if best_pn else None,
            "ingredients_wins_count": sum(
                1 for r in rows if r["ingredients"]["accuracy"] > r["product_name"]["accuracy"]
            ),
            "product_name_wins_count": sum(
                1 for r in rows if r["product_name"]["accuracy"] > r["ingredients"]["accuracy"]
            ),
        },
    }


def _extract_product_name_baseline(raw: dict) -> dict:
    comparison = {}
    for name, metrics in raw.get("comparison", {}).items():
        mid = metrics.get("id", "")
        if mid in BASELINE_IDS:
            display = NAME_MAP.get(name, name.replace(" v3", ""))
            entry = dict(metrics)
            entry["id"] = ID_MAP.get(entry.get("id", ""), entry.get("id", "").replace("_v3", ""))
            comparison[display] = entry
    ranking = [m["id"] for m in sorted(comparison.values(), key=lambda x: x["accuracy"], reverse=True)]
    best = max(comparison.values(), key=lambda x: x["accuracy"]) if comparison else None
    best_name = next((n for n, m in comparison.items() if m is best), None) if best else None
    return {
        "title": "Review 2 — Baseline Model Comparison (Product Names, v3 data)",
        "input_mode": "product_name",
        "dataset": raw.get("dataset", "data/product_name_mtl_v3"),
        "models_compared": len(comparison),
        "best_model": best_name,
        "best_model_id": best.get("id") if best else None,
        "best_accuracy": best.get("accuracy") if best else 0,
        "best_adjacent_accuracy": best.get("adjacent_accuracy") if best else 0,
        "best_tier3_accuracy": best.get("tier3_accuracy") if best else 0,
        "best_macro_f1": best.get("macro_f1") if best else 0,
        "comparison": comparison,
        "ranking_by_accuracy": ranking,
        "source": str(PRODUCT_NAME_COMPARISON),
    }


def _metrics_from_result(result: dict) -> dict:
    tm = result.get("test_metrics_5class", {})
    cm = tm.get("confusion_matrix", {})
    return {
        "accuracy": tm.get("accuracy"),
        "adjacent_accuracy": tm.get("adjacent_accuracy"),
        "macro_f1": tm.get("macro_f1"),
        "per_class": tm.get("per_class", {}),
        "confusion_matrix": cm,
    }


def _build_models_detail(v3: dict, pn: dict | None) -> dict:
    ing_dir = Path("results/v3")
    pn_dir = Path("results/review2/product_name")
    models = []
    for mid, short_id, label in REVIEW2_MODELS:
        ing_path = ing_dir / f"{mid}_results.json"
        pn_path = pn_dir / f"{mid}_results.json"
        ing_result = _load(ing_path) if ing_path.exists() else {}
        pn_result = _load(pn_path) if pn_path.exists() else {}
        ing_metrics = _model_row(v3, mid) or {}
        pn_metrics = _model_row(pn, mid) if pn else {}
        analysis = MODEL_ANALYSIS.get(short_id, {})
        cross_row = None
        models.append(
            {
                "id": short_id,
                "name": label,
                "architecture": analysis.get("architecture", ""),
                "limitations": analysis.get("limitations", []),
                "why_vs_others_ingredients": analysis.get("why_vs_others_ingredients", ""),
                "why_vs_others_product_name": analysis.get("why_vs_others_product_name", ""),
                "why_ingredients_won": analysis.get("why_ingredients_won", ""),
                "ingredients": {
                    **ing_metrics,
                    "per_class": _metrics_from_result(ing_result).get("per_class", {}),
                    "confusion_matrix": _metrics_from_result(ing_result).get("confusion_matrix", {}),
                },
                "product_name": {
                    **pn_metrics,
                    "per_class": _metrics_from_result(pn_result).get("per_class", {}),
                    "confusion_matrix": _metrics_from_result(pn_result).get("confusion_matrix", {}),
                },
                "cross_row": cross_row,
            }
        )
    cross = _build_cross(v3, pn) if pn else {"rows": []}
    cross_by_id = {r["model_id"]: r for r in cross.get("rows", [])}
    for m in models:
        m["cross_row"] = cross_by_id.get(m["id"])
    return {
        "title": "Review 2 — All Baseline Models Detail",
        "models_compared": len(models),
        "models": models,
    }


def main() -> None:
    if not V3_COMPARISON.exists():
        raise FileNotFoundError(f"Missing {V3_COMPARISON}. Run compare_all_models_v3.py first.")

    REVIEW2_DIR.mkdir(parents=True, exist_ok=True)
    v3 = _load(V3_COMPARISON)

    main_summary = _normalize_comparison(v3)
    MAIN_COMPARISON.write_text(json.dumps(main_summary, indent=2))
    print(f"Published final comparison -> {MAIN_COMPARISON}")
    print(f"  Best: {main_summary['best_model']} ({main_summary['best_accuracy']*100:.2f}%)")

    baseline = _extract_baseline(v3)
    INGREDIENTS_BASELINE.write_text(json.dumps(baseline, indent=2))
    print(f"Published baseline models -> {INGREDIENTS_BASELINE}")

    detail = _build_models_detail(v3, None)
    MODELS_DETAIL.write_text(json.dumps(detail, indent=2))
    print(f"Published models detail (ingredients only) -> {MODELS_DETAIL}")

    if PRODUCT_NAME_COMPARISON.exists():
        pn = _load(PRODUCT_NAME_COMPARISON)
        pn_baseline = _extract_product_name_baseline(pn)
        PRODUCT_NAME_BASELINE.write_text(json.dumps(pn_baseline, indent=2))
        print(f"Published product-name baseline -> {PRODUCT_NAME_BASELINE}")
        cross = _build_cross(v3, pn)
        CROSS_COMPARISON.write_text(json.dumps(cross, indent=2))
        print(f"Published cross comparison -> {CROSS_COMPARISON}")
        print(f"  Ingredients wins: {cross['summary']['ingredients_wins_count']}/{len(cross['rows'])} models")
        detail = _build_models_detail(v3, pn)
        MODELS_DETAIL.write_text(json.dumps(detail, indent=2))
        print(f"Published models detail -> {MODELS_DETAIL}")
    else:
        print(f"Product-name comparison not found at {PRODUCT_NAME_COMPARISON}")
        print("  Run: python3 prepare_product_name_dataset_v3.py && python3 compare_all_models_product_name_v3.py")


if __name__ == "__main__":
    main()
