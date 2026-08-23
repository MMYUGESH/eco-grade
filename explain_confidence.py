#!/usr/bin/env python3
"""Explain XGBoost eco-score predictions with SHAP + ingredient attributions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from eco_predict import EcoPredictor


def main() -> None:
    parser = argparse.ArgumentParser(description="Explain eco-score prediction (XGBoost)")
    parser.add_argument("--ingredients", required=True, help="Ingredient list text")
    parser.add_argument("--packaging", default="", help="Packaging string (pipe or comma separated)")
    parser.add_argument("--category", default="", help="main_category_en")
    parser.add_argument("--labels", default="", help="labels_en")
    parser.add_argument("--json", action="store_true", help="Output JSON")
    args = parser.parse_args()

    predictor = EcoPredictor()
    pred = predictor.predict(args.ingredients, args.packaging, args.category, args.labels)
    df = predictor._row_df(args.ingredients, args.packaging, args.category, args.labels)
    shap_top = predictor.explain_shap_top_features(df, top_n=12)
    ingredients = predictor.ingredient_attributions(
        args.ingredients, args.packaging, category=args.category, labels=args.labels
    )

    payload = {
        "prediction": {
            "grade": pred.grade,
            "confidence": pred.confidence,
            "tier": pred.tier,
            "probabilities": pred.probabilities,
            "coral_rank_probs": pred.coral_rank_probs,
            "stage1_top_clusters": pred.stage1_top_clusters,
        },
        "shap_top_features": shap_top,
        "ingredient_attributions": ingredients[:15],
        "notes": [
            "Production model: Stage 2 XGBoost enhanced (TF-IDF + soft_probs + structured features).",
            "Ingredient attributions use leave-one-out confidence delta.",
            "SHAP values from multiclass XGBoost head (global feature indices).",
        ],
    }

    if args.json:
        print(json.dumps(payload, indent=2))
        return

    print(f"\nPredicted grade: {pred.grade.upper()} ({pred.confidence * 100:.1f}% confidence, tier={pred.tier})")
    print("\nClass probabilities:")
    for g, p in pred.probabilities.items():
        print(f"  {g.upper()}: {p * 100:.1f}%")

    from eco_predict import narrative_from_shap

    print("\nIn words:")
    print(" ", narrative_from_shap(pred.grade, pred.confidence, pred.tier, shap_top))

    print("\nTop reasons (SHAP):")
    for row in shap_top:
        print(f"  • {row.get('label', row['feature'])}")
        print(f"    {row.get('explanation', '')}")

    print("\nIngredient sensitivity:")
    for row in ingredients[:10]:
        print(f"  • {row['ingredient']}")
        print(f"    {row.get('explanation', '')}")


if __name__ == "__main__":
    main()
