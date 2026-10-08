#!/usr/bin/env python3
"""Generate a model-agnostic pipeline architecture diagram for Review 2 documents."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path(__file__).resolve().parent / "review2" / "pipeline_architecture.png"

# Generic pipeline — no specific model names
STAGES = [
    {
        "title": "INPUT",
        "lines": ["Ingredients", "Packaging", "Category & Labels", "Nutrition Facts"],
        "color": "#64748B",
        "y": 0.82,
    },
    {
        "title": "STAGE 1",
        "subtitle": "Food-Type Clustering",
        "lines": ["Text Encoder", "Cluster Classifier", "→ Soft category hints"],
        "color": "#8B5CF6",
        "y": 0.62,
    },
    {
        "title": "STAGE 2a",
        "subtitle": "Text Understanding",
        "lines": ["Ingredient text encoding", "Salient-token processing"],
        "color": "#06B6D4",
        "y": 0.42,
    },
    {
        "title": "STAGE 2b",
        "subtitle": "Structured Features",
        "lines": ["Packaging tokens", "Nutrition signals", "Ingredient count"],
        "color": "#F59E0B",
        "y": 0.22,
    },
    {
        "title": "STAGE 2c",
        "subtitle": "Fusion & Prediction",
        "lines": ["Feature concatenation", "Ordinal grade classifier", "→ Grade A–E"],
        "color": "#10B981",
        "y": 0.02,
    },
    {
        "title": "OUTPUT",
        "lines": ["Eco-Score grade", "Confidence score", "Explainability & What-If"],
        "color": "#059669",
        "y": -0.18,
    },
]


def draw_box(ax, x, y, w, h, title, lines, color, subtitle=None):
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.02",
        linewidth=2,
        edgecolor=color,
        facecolor=color,
        alpha=0.15,
        transform=ax.transAxes,
        zorder=2,
    )
    ax.add_patch(box)
    bar = FancyBboxPatch(
        (x, y + h - 0.045),
        w,
        0.045,
        boxstyle="round,pad=0,rounding_size=0.02",
        linewidth=0,
        facecolor=color,
        alpha=0.9,
        transform=ax.transAxes,
        zorder=3,
    )
    ax.add_patch(bar)
    ax.text(
        x + w / 2,
        y + h - 0.022,
        title,
        ha="center",
        va="center",
        fontsize=11,
        fontweight="bold",
        color="white",
        transform=ax.transAxes,
        zorder=4,
    )
    ty = y + h - 0.07
    if subtitle:
        ax.text(
            x + w / 2,
            ty,
            subtitle,
            ha="center",
            va="top",
            fontsize=9,
            fontweight="bold",
            color=color,
            transform=ax.transAxes,
            zorder=4,
        )
        ty -= 0.04
    for i, line in enumerate(lines):
        ax.text(
            x + w / 2,
            ty - i * 0.035,
            line,
            ha="center",
            va="top",
            fontsize=8.5,
            color="#334155",
            transform=ax.transAxes,
            zorder=4,
        )


def main() -> None:
    fig, ax = plt.subplots(figsize=(14, 9))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("#F8FAFC")
    ax.set_facecolor("#F8FAFC")

    ax.text(
        0.5,
        0.97,
        "Eco-Score Prediction Pipeline — Architecture Overview",
        ha="center",
        va="top",
        fontsize=16,
        fontweight="bold",
        color="#0F172A",
    )
    ax.text(
        0.5,
        0.935,
        "Multi-modal two-stage decision-support framework (model-agnostic)",
        ha="center",
        va="top",
        fontsize=10,
        color="#64748B",
    )

    box_w = 0.88
    box_h = 0.14
    x0 = 0.06

    for i, stage in enumerate(STAGES):
        y = stage["y"]
        draw_box(
            ax,
            x0,
            y,
            box_w,
            box_h,
            stage["title"],
            stage["lines"],
            stage["color"],
            stage.get("subtitle"),
        )
        if i < len(STAGES) - 1:
            arrow = FancyArrowPatch(
                (0.5, y - 0.005),
                (0.5, y - 0.035),
                transform=ax.transAxes,
                arrowstyle="-|>",
                mutation_scale=14,
                linewidth=2,
                color="#94A3B8",
                zorder=1,
            )
            ax.add_patch(arrow)

    # Side annotation — fusion
    fusion = FancyBboxPatch(
        (0.02, 0.18),
        0.03,
        0.28,
        boxstyle="round,pad=0.01",
        linewidth=1.5,
        edgecolor="#10B981",
        facecolor="#10B981",
        alpha=0.2,
        transform=ax.transAxes,
    )
    ax.add_patch(fusion)
    ax.text(
        0.035,
        0.32,
        "All\nsignals\nmerge\nhere",
        ha="center",
        va="center",
        fontsize=7,
        color="#059669",
        fontweight="bold",
        rotation=90,
        transform=ax.transAxes,
    )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
