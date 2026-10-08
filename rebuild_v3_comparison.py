#!/usr/bin/env python3
"""Rebuild results/v3/comparison_summary.json from existing per-model JSON files."""

from __future__ import annotations

import json
from pathlib import Path

from compare_all_models_v3 import (
    ComparisonConfig,
    MODEL_SPECS,
    build_summary,
    plot_comparison,
    save_confusion_plots,
)

RESULTS_DIR = Path("results/v3")
PLOTS_DIR = Path("plots/v3")
MODEL_IDS = [s["id"] for s in MODEL_SPECS]


def main() -> None:
    all_results = {}
    for mid in MODEL_IDS:
        path = RESULTS_DIR / f"{mid}_results.json"
        if path.exists():
            with open(path) as f:
                all_results[mid] = json.load(f)
            acc = all_results[mid]["test_metrics_5class"]["accuracy"]
            print(f"  loaded {mid}: {acc*100:.2f}%")
        else:
            print(f"  missing {path}")

    if not all_results:
        raise SystemExit("No result files found in results/v3/")

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    save_confusion_plots(all_results, PLOTS_DIR)
    plot_comparison(
        all_results,
        PLOTS_DIR,
        "Stage 2 Model Comparison — Full v3 Pipeline (Test Set)",
    )

    config = ComparisonConfig()
    summary = build_summary(all_results, config)
    summary_path = RESULTS_DIR / "comparison_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nBest: {summary['best_model']} ({summary['best_accuracy']*100:.2f}%)")
    print(f"Ranking: {' > '.join(summary['ranking_by_accuracy'])}")
    print(f"Saved {summary_path}")


if __name__ == "__main__":
    main()
