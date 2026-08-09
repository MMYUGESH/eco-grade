#!/usr/bin/env python3
"""
Eco-Score Prediction — Model Performance Comparison
=====================================================

Loads metrics from all trained models and produces a unified
comparison report with tables and publication-quality plots.

Inputs
------
  results/baseline_results.json
  results/deberta_product_name_results.json
  results/deberta_ingredients_text_results.json

Outputs
-------
  results/comparison_summary.json
  plots/model_comparison.png
  plots/per_class_f1_comparison.png

Author : Yugesh
Created: 2026-08-03
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# ──────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────
RESULTS_DIR: str = "results"
PLOTS_DIR:   str = "plots"

# model display name → result filename
RESULT_FILES: dict[str, str] = {
    "TF-IDF + LogReg\n(Baseline)": "baseline_results.json",
    "DeBERTa\n(Product Name)":     "deberta_product_name_results.json",
    "DeBERTa\n(Ingredients)":      "deberta_ingredients_text_results.json",
}

GRADES: list[str] = ["a", "b", "c", "d", "e"]
GRADE_LABELS: list[str] = ["A", "B", "C", "D", "E"]

MODEL_COLORS: list[str] = ["#3498db", "#e74c3c", "#2ecc71"]

# ──────────────────────────────────────────────────────────────
# Logging
# ──────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(levelname)-8s │ %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────
# Load results
# ──────────────────────────────────────────────────────────────
def load_results() -> dict:
    results: dict = {}
    for display_name, filename in RESULT_FILES.items():
        path = Path(RESULTS_DIR) / filename
        if path.exists():
            with open(path) as f:
                results[display_name] = json.load(f)
            log.info("Loaded: %s", filename)
        else:
            log.warning("Not found: %s — skipping", filename)
    return results


# ──────────────────────────────────────────────────────────────
# Console comparison table
# ──────────────────────────────────────────────────────────────
def print_comparison_table(results: dict) -> None:
    log.info("")
    log.info("═" * 80)
    log.info("MODEL COMPARISON — TEST SET METRICS")
    log.info("═" * 80)

    metrics_rows = [
        ("Accuracy",        "accuracy"),
        ("Macro F1",        "macro_f1"),
        ("Weighted F1",     "weighted_f1"),
        ("Macro Precision", "macro_precision"),
        ("Macro Recall",    "macro_recall"),
    ]

    names = list(results.keys())
    short = [n.replace("\n", " ") for n in names]

    # Header
    hdr = f"{'Metric':<20}"
    for s in short:
        hdr += f" │ {s:>22}"
    log.info(hdr)
    log.info("─" * len(hdr))

    for display, key in metrics_rows:
        row = f"{display:<20}"
        vals: list[float] = []
        for name in names:
            v = results[name].get("test_metrics", {}).get(key, 0.0)
            vals.append(v)
            row += f" │ {v * 100:>21.2f}%"
        best = max(range(len(vals)), key=lambda i: vals[i])
        log.info(row + ("  ★" if len(vals) > 1 else ""))

    log.info("─" * len(hdr))

    # Training time
    t_row = f"{'Training Time':<20}"
    for name in names:
        t = results[name].get("training_time_seconds", 0)
        t_str = f"{t / 60:.1f} min" if t > 60 else f"{t:.1f} sec"
        t_row += f" │ {t_str:>22}"
    log.info(t_row)
    log.info("═" * 80)


# ──────────────────────────────────────────────────────────────
# Plot: overall metrics comparison
# ──────────────────────────────────────────────────────────────
def plot_metrics_comparison(results: dict, out: Path) -> None:
    log.info("Plotting overall metrics comparison ...")

    metrics = ["accuracy", "macro_f1", "weighted_f1",
               "macro_precision", "macro_recall"]
    labels  = ["Accuracy", "Macro F1", "Weighted F1",
               "Macro\nPrecision", "Macro\nRecall"]

    names  = list(results.keys())
    n_models = len(names)
    width  = 0.8 / n_models
    x      = np.arange(len(metrics))

    fig, ax = plt.subplots(figsize=(14, 7))

    for i, (name, colour) in enumerate(zip(names, MODEL_COLORS)):
        tm = results[name].get("test_metrics", {})
        vals = [tm.get(m, 0) * 100 for m in metrics]
        bars = ax.bar(
            x + i * width, vals, width,
            label=name.replace("\n", " "),
            color=colour, edgecolor="white", linewidth=0.5,
        )
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.5,
                f"{v:.1f}%",
                ha="center", va="bottom", fontsize=8, fontweight="bold",
            )

    ax.set_xlabel("Metric", fontsize=13, fontweight="bold")
    ax.set_ylabel("Score (%)", fontsize=13, fontweight="bold")
    ax.set_title("Model Performance Comparison — Test Set",
                 fontsize=15, fontweight="bold", pad=15)
    ax.set_xticks(x + width * (n_models - 1) / 2)
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylim(0, 100)
    ax.legend(fontsize=10, loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(out / "model_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("  ✓ model_comparison.png")


# ──────────────────────────────────────────────────────────────
# Plot: per-class F1 comparison
# ──────────────────────────────────────────────────────────────
def plot_per_class_f1(results: dict, out: Path) -> None:
    log.info("Plotting per-class F1 comparison ...")

    names    = list(results.keys())
    n_models = len(names)
    width    = 0.8 / n_models
    x        = np.arange(len(GRADES))

    fig, ax = plt.subplots(figsize=(12, 6))

    for i, (name, colour) in enumerate(zip(names, MODEL_COLORS)):
        pc = results[name].get("test_metrics", {}).get("per_class", {})
        f1s = [pc.get(g, {}).get("f1", 0) * 100 for g in GRADES]
        bars = ax.bar(
            x + i * width, f1s, width,
            label=name.replace("\n", " "),
            color=colour, edgecolor="white", linewidth=0.5,
        )
        for bar, v in zip(bars, f1s):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.5,
                f"{v:.1f}%",
                ha="center", va="bottom", fontsize=8, fontweight="bold",
            )

    ax.set_xlabel("Eco-Score Grade", fontsize=13, fontweight="bold")
    ax.set_ylabel("F1 Score (%)", fontsize=13, fontweight="bold")
    ax.set_title("Per-Class F1 Score Comparison",
                 fontsize=15, fontweight="bold", pad=15)
    ax.set_xticks(x + width * (n_models - 1) / 2)
    ax.set_xticklabels(GRADE_LABELS, fontsize=12)
    ax.set_ylim(0, 100)
    ax.legend(fontsize=10, loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(out / "per_class_f1_comparison.png", dpi=150,
                bbox_inches="tight")
    plt.close(fig)
    log.info("  ✓ per_class_f1_comparison.png")


# ──────────────────────────────────────────────────────────────
# Best model recommendation
# ──────────────────────────────────────────────────────────────
def determine_best(results: dict) -> tuple[str, float]:
    best_name, best_f1 = "", -1.0
    for name, data in results.items():
        f1 = data.get("test_metrics", {}).get("macro_f1", 0)
        if f1 > best_f1:
            best_f1 = f1
            best_name = name
    return best_name.replace("\n", " "), best_f1


# ──────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────
def main() -> None:
    for d in (PLOTS_DIR, RESULTS_DIR):
        Path(d).mkdir(exist_ok=True)

    log.info("=" * 62)
    log.info("Model Performance Comparison — START")
    log.info("=" * 62)

    results = load_results()
    if len(results) < 2:
        log.warning(
            "Need ≥ 2 results for comparison. Found: %s",
            list(results.keys()),
        )
        log.warning("Run the training scripts first.")
        return

    # ── Console table ─────────────────────────────────────────
    print_comparison_table(results)

    # ── Plots ─────────────────────────────────────────────────
    out = Path(PLOTS_DIR)
    plot_metrics_comparison(results, out)
    plot_per_class_f1(results, out)

    # ── Best model ────────────────────────────────────────────
    best_name, best_f1 = determine_best(results)
    log.info("")
    log.info("─" * 50)
    log.info("RECOMMENDATION")
    log.info("─" * 50)
    log.info("  Best model     : %s", best_name)
    log.info("  Test Macro F1  : %.2f%%", best_f1 * 100)

    # ── Save summary JSON ─────────────────────────────────────
    summary = {
        "models_compared": len(results),
        "best_model": best_name,
        "best_macro_f1": round(best_f1, 4),
        "comparison": {
            name.replace("\n", " "): {
                "accuracy":    data.get("test_metrics", {}).get("accuracy", 0),
                "macro_f1":    data.get("test_metrics", {}).get("macro_f1", 0),
                "weighted_f1": data.get("test_metrics", {}).get("weighted_f1", 0),
                "training_time_seconds": data.get("training_time_seconds", 0),
            }
            for name, data in results.items()
        },
    }
    summary_path = Path(RESULTS_DIR) / "comparison_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    log.info("Saved comparison summary → %s", summary_path)

    log.info("")
    log.info("=" * 62)
    log.info("Comparison complete!")
    log.info("=" * 62)


if __name__ == "__main__":
    main()
