#!/usr/bin/env python3
"""Per-ingredient ablation sensitivity on test samples (or single product)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from eco_predict import EcoPredictor, parse_ingredients

TEST_PATH = Path("data/mtl/test.csv")
OUT_PATH = Path("results/ingredient_sensitivity_sample.json")


def run_single(predictor: EcoPredictor, ingredients: str, packaging: str) -> dict:
    pred = predictor.predict(ingredients, packaging)
    attrs = predictor.ingredient_attributions(ingredients, packaging)
    return {
        "grade": pred.grade,
        "confidence": pred.confidence,
        "ingredient_count": len(parse_ingredients(ingredients)),
        "attributions": attrs,
    }


def run_sample(predictor: EcoPredictor, n: int = 50, seed: int = 42) -> dict:
    df = pd.read_csv(TEST_PATH)
    sample = df.sample(n=min(n, len(df)), random_state=seed)
    rows = []
    flip_count = 0
    for _, r in sample.iterrows():
        ing = str(r.get("clean_ingredients", r.get("ingredients_text", "")))
        pkg = str(r.get("clean_packaging", r.get("packaging", "")))
        true_grade = str(r.get("environmental_score_grade", "")).lower()
        pred = predictor.predict(ing, pkg)
        attrs = predictor.ingredient_attributions(ing, pkg)
        flips = sum(1 for a in attrs if a["grade_flipped"])
        flip_count += min(1, flips)
        rows.append(
            {
                "true_grade": true_grade,
                "predicted_grade": pred.grade,
                "correct": true_grade == pred.grade,
                "top_sensitive_ingredient": attrs[0]["ingredient"] if attrs else None,
                "max_abs_delta": abs(attrs[0]["delta_confidence"]) if attrs else 0,
            }
        )
    return {
        "n_samples": len(rows),
        "accuracy_on_sample": sum(r["correct"] for r in rows) / len(rows),
        "products_with_any_flip": flip_count,
        "samples": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ingredients", default="", help="Single product ingredients")
    parser.add_argument("--packaging", default="")
    parser.add_argument("--sample", type=int, default=0, help="Run on N test rows")
    parser.add_argument("--out", default=str(OUT_PATH))
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    predictor = EcoPredictor()
    if args.ingredients:
        result = run_single(predictor, args.ingredients, args.packaging)
    else:
        result = run_sample(predictor, n=args.sample or 50)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(result, f, indent=2)

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(f"Wrote {out}")


if __name__ == "__main__":
    main()
