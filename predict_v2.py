#!/usr/bin/env python3
"""CLI for v2 eco-score predictions (does not touch v1 EcoPredictor)."""

from __future__ import annotations

import argparse
import json

from eco_predict_v2 import EcoPredictorV2


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict eco-score with v2 model")
    parser.add_argument("--ingredients", required=True)
    parser.add_argument("--packaging", default="")
    parser.add_argument("--category", default="")
    parser.add_argument("--labels", default="")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    predictor = EcoPredictorV2()
    pred = predictor.predict(args.ingredients, args.packaging, args.category, args.labels)

    payload = {
        "model_version": pred.model_version,
        "grade": pred.grade,
        "confidence": pred.confidence,
        "tier": pred.tier,
        "low_confidence": pred.low_confidence,
        "confidence_margin": pred.confidence_margin,
        "runner_up_grade": pred.runner_up_grade,
        "probabilities": pred.probabilities,
        "stage1_top_clusters": pred.stage1_top_clusters,
        "notes": [
            "v2 pipeline — safe to delete/revert without affecting v1.",
            "low_confidence=True means top-2 grades are very close; review manually.",
        ],
    }

    if args.json:
        print(json.dumps(payload, indent=2))
        return

    flag = " [LOW CONFIDENCE]" if pred.low_confidence else ""
    print(f"Grade: {pred.grade.upper()} ({pred.confidence*100:.1f}%){flag}")
    print(f"Tier: {pred.tier} | margin vs runner-up ({pred.runner_up_grade}): {pred.confidence_margin:.3f}")
    print("Probabilities:", ", ".join(f"{g.upper()}={p*100:.1f}%" for g, p in pred.probabilities.items()))


if __name__ == "__main__":
    main()
