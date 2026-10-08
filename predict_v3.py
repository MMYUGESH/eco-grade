#!/usr/bin/env python3
"""CLI for v3 eco-score prediction (word trigrams + ingredient count)."""

from __future__ import annotations

import argparse
import json

from eco_predict_v3 import EcoPredictorV3


def main() -> None:
    parser = argparse.ArgumentParser(description="V3 eco-score prediction (trigrams + ingredient count)")
    parser.add_argument("--ingredients", required=True, help="Ingredient list text")
    parser.add_argument("--packaging", default="", help="Packaging string (pipe or comma separated)")
    parser.add_argument("--category", default="", help="main_category_en")
    parser.add_argument("--labels", default="", help="labels_en")
    parser.add_argument("--json", action="store_true", help="Output JSON")
    args = parser.parse_args()

    predictor = EcoPredictorV3()
    pred = predictor.predict(args.ingredients, args.packaging, args.category, args.labels)

    if args.json:
        payload = {
            "grade": pred.grade,
            "confidence": pred.confidence,
            "tier": pred.tier,
            "probabilities": pred.probabilities,
            "low_confidence": pred.low_confidence,
            "confidence_margin": pred.confidence_margin,
            "ingredient_count": pred.ingredient_count,
            "model_version": pred.model_version,
            "stage1_top_clusters": pred.stage1_top_clusters,
            "runner_up_grade": pred.runner_up_grade,
        }
        print(json.dumps(payload, indent=2))
        return

    conf_warning = " [LOW CONFIDENCE]" if pred.low_confidence else ""
    print(f"\nPredicted grade: {pred.grade.upper()} ({pred.confidence * 100:.1f}% confidence){conf_warning}")
    print(f"Tier: {pred.tier}")
    print(f"Ingredient count: {pred.ingredient_count}")
    print(f"Confidence margin: {pred.confidence_margin:.3f}")
    print(f"Runner-up: {pred.runner_up_grade.upper()}")
    print("\nClass probabilities:")
    for g, p in pred.probabilities.items():
        marker = " ← predicted" if g == pred.grade else ""
        print(f"  {g.upper()}: {p * 100:.1f}%{marker}")
    print(f"\nModel version: {pred.model_version}")


if __name__ == "__main__":
    main()
