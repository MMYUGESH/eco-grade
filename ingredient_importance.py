#!/usr/bin/env python3
"""
Precompute aggregate ingredient sensitivity / importance per eco-grade.
Uses leave-one-out ablation on a stratified test sample.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import pandas as pd

from eco_predict import EcoPredictor

TEST_PATH = Path("data/mtl/test.csv")
OUT_PATH = Path("results/ingredient_importance.json")
GRADES = ["a", "b", "c", "d", "e"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-grade", type=int, default=40, help="Samples per grade")
    parser.add_argument("--out", default=str(OUT_PATH))
    args = parser.parse_args()

    df = pd.read_csv(TEST_PATH)
    predictor = EcoPredictor()

    by_grade: dict[str, dict[str, list[float]]] = {g: defaultdict(list) for g in GRADES}
    global_counts: dict[str, list[float]] = defaultdict(list)

    for grade in GRADES:
        subset = df[df["environmental_score_grade"].str.lower() == grade]
        if subset.empty:
            continue
        n = min(args.per_grade, len(subset))
        for _, r in subset.sample(n=n, random_state=42).iterrows():
            ing = str(r.get("clean_ingredients", ""))
            pkg = str(r.get("clean_packaging", ""))
            for row in predictor.ingredient_attributions(ing, pkg):
                tok = row["ingredient"]
                by_grade[grade][tok].append(row["delta_confidence"])
                global_counts[tok].append(abs(row["delta_confidence"]))

    def top_tokens(d: dict[str, list[float]], k: int = 25) -> list[dict]:
        scored = [
            (tok, sum(vals) / len(vals), len(vals))
            for tok, vals in d.items()
            if len(vals) >= 2
        ]
        scored.sort(key=lambda x: abs(x[1]), reverse=True)
        return [
            {"ingredient": t, "mean_delta_confidence": round(m, 4), "n": n}
            for t, m, n in scored[:k]
        ]

    payload = {
        "method": "leave-one-out confidence delta on test sample",
        "per_grade_top": {g: top_tokens(by_grade[g]) for g in GRADES},
        "global_top_by_abs_impact": [
            {
                "ingredient": t,
                "mean_abs_delta": round(sum(v) / len(v), 4),
                "n": len(v),
            }
            for t, v in sorted(
                global_counts.items(),
                key=lambda x: sum(x[1]) / len(x[1]),
                reverse=True,
            )[:30]
        ],
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
