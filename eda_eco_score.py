#!/usr/bin/env python3
"""
Eco-Score Prediction — Exploratory Data Analysis
=================================================

Generates publication-quality visualizations from the balanced
50 k Eco-Score dataset.  All plots are saved to the ``plots/``
directory as high-resolution PNGs.

Plots
-----
1. class_distribution.png            — Grade frequency bar chart
2. ingredient_length_distribution.png — Text-length histogram by grade
3. top_ingredients.png               — Top 30 most frequent ingredients
4. top_ingredients_per_grade.png     — Top 10 per grade (faceted)
5. ingredient_cooccurrence.png       — Co-occurrence heatmap (top 20)

Author : Yugesh
Created: 2026-08-03
"""

from __future__ import annotations

import logging
import re
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                       # non-interactive backend
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# ──────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────
DATA_DIR: str = "data"
PLOTS_DIR: str = "plots"

LABEL_COL: str = "environmental_score_grade"
GRADES: list[str] = ["a", "b", "c", "d", "e"]

# Eco-Score colour palette (green → red)
GRADE_COLORS: dict[str, str] = {
    "a": "#27ae60",
    "b": "#82e0aa",
    "c": "#f4d03f",
    "d": "#f39c12",
    "e": "#e74c3c",
}

# ──────────────────────────────────────────────────────────────
# Logging
# ──────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(levelname)-8s │ %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# Global style
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "figure.facecolor": "white",
})


# ──────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────
def load_balanced_data() -> pd.DataFrame:
    """Combine the three ingredient split files into one DataFrame."""
    dfs: list[pd.DataFrame] = []
    for split in ("train", "val", "test"):
        path = Path(DATA_DIR) / f"{split}_ingredients.csv"
        if path.exists():
            dfs.append(pd.read_csv(path))
    if not dfs:
        raise FileNotFoundError(
            f"No split files found in {DATA_DIR}/. "
            "Run  split_dataset.py  first."
        )
    df = pd.concat(dfs, ignore_index=True)
    log.info("Loaded %s rows from split files", f"{len(df):,}")
    return df


def parse_ingredients(text: str) -> list[str]:
    """
    Parse individual ingredients from a comma-separated list.

    * Removes parenthetical sub-ingredients
    * Strips percentages like ``27 %``
    * Splits on ``,``, ``;``, ``.``
    * Lowercases and deduplicates whitespace
    """
    text = re.sub(r"\([^)]*\)", "", text)          # remove (...)
    text = re.sub(r"\d+\.?\d*\s*%", "", text)      # remove 27%
    parts = re.split(r"[,;.]", text)
    ingredients: list[str] = []
    for p in parts:
        cleaned = re.sub(r"\s+", " ", p).strip().lower()
        if len(cleaned) >= 2 and not cleaned.isdigit():
            ingredients.append(cleaned)
    return ingredients


# ──────────────────────────────────────────────────────────────
# Plot 1 — Class distribution
# ──────────────────────────────────────────────────────────────
def plot_class_distribution(df: pd.DataFrame, out: Path) -> None:
    log.info("Plotting class distribution ...")
    counts = df[LABEL_COL].value_counts().reindex(GRADES)
    colors = [GRADE_COLORS[g] for g in GRADES]
    total = counts.sum()

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(
        [g.upper() for g in GRADES], counts.values,
        color=colors, edgecolor="white", linewidth=1.5, width=0.6,
    )
    for bar, cnt in zip(bars, counts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + total * 0.005,
            f"{cnt:,}\n({100*cnt/total:.1f}%)",
            ha="center", va="bottom", fontsize=11, fontweight="bold",
        )

    ax.set_xlabel("Eco-Score Grade", fontweight="bold")
    ax.set_ylabel("Number of Samples", fontweight="bold")
    ax.set_title("Eco-Score Class Distribution (Balanced Dataset)",
                 fontweight="bold", pad=15)
    ax.set_ylim(0, counts.max() * 1.18)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(out / "class_distribution.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("  ✓ class_distribution.png")


# ──────────────────────────────────────────────────────────────
# Plot 2 — Ingredient text-length distribution
# ──────────────────────────────────────────────────────────────
def plot_text_length_distribution(df: pd.DataFrame, out: Path) -> None:
    log.info("Plotting text length distribution ...")
    df = df.copy()
    df["text_length"] = df["ingredients_text"].str.len()

    fig, ax = plt.subplots(figsize=(12, 6))
    for grade in GRADES:
        subset = df.loc[df[LABEL_COL] == grade, "text_length"]
        ax.hist(
            subset, bins=80, alpha=0.45, density=True,
            label=f"Grade {grade.upper()} (μ={subset.mean():.0f})",
            color=GRADE_COLORS[grade],
        )

    ax.set_xlabel("Ingredient Text Length (characters)", fontweight="bold")
    ax.set_ylabel("Density", fontweight="bold")
    ax.set_title(
        "Ingredient Text Length Distribution by Eco-Score Grade",
        fontweight="bold", pad=15,
    )
    ax.legend(fontsize=10, loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(out / "ingredient_length_distribution.png", dpi=150,
                bbox_inches="tight")
    plt.close(fig)
    log.info("  ✓ ingredient_length_distribution.png")


# ──────────────────────────────────────────────────────────────
# Plot 3 — Top 30 most frequent ingredients
# ──────────────────────────────────────────────────────────────
def plot_top_ingredients(df: pd.DataFrame, out: Path, top_n: int = 30) -> None:
    log.info("Plotting top %d ingredients ...", top_n)

    all_ingredients: list[str] = []
    for text in df["ingredients_text"]:
        all_ingredients.extend(parse_ingredients(str(text)))

    counter = Counter(all_ingredients)
    top = counter.most_common(top_n)
    ingredients, counts = zip(*top)

    fig, ax = plt.subplots(figsize=(12, 10))
    palette = sns.color_palette("viridis", len(ingredients))
    bars = ax.barh(range(len(ingredients)), counts, color=palette,
                   edgecolor="white", linewidth=0.5)
    ax.set_yticks(range(len(ingredients)))
    ax.set_yticklabels(ingredients, fontsize=10)
    ax.invert_yaxis()
    ax.set_xlabel("Frequency", fontweight="bold")
    ax.set_title(f"Top {top_n} Most Frequent Ingredients",
                 fontweight="bold", pad=15)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=0.3)

    for bar, cnt in zip(bars, counts):
        ax.text(bar.get_width() + max(counts) * 0.01,
                bar.get_y() + bar.get_height() / 2,
                f"{cnt:,}", va="center", fontsize=9)

    plt.tight_layout()
    fig.savefig(out / "top_ingredients.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("  ✓ top_ingredients.png")


# ──────────────────────────────────────────────────────────────
# Plot 4 — Top 10 ingredients per grade (faceted)
# ──────────────────────────────────────────────────────────────
def plot_top_ingredients_per_grade(
    df: pd.DataFrame, out: Path, top_n: int = 10,
) -> None:
    log.info("Plotting top ingredients per grade ...")

    fig, axes = plt.subplots(1, 5, figsize=(26, 8), sharey=False)

    for idx, grade in enumerate(GRADES):
        ax = axes[idx]
        grade_df = df[df[LABEL_COL] == grade]

        ingredients: list[str] = []
        for text in grade_df["ingredients_text"]:
            ingredients.extend(parse_ingredients(str(text)))

        counter = Counter(ingredients)
        top = counter.most_common(top_n)

        if top:
            names, counts = zip(*top)
            y_pos = range(len(names))
            ax.barh(y_pos, counts, color=GRADE_COLORS[grade],
                    edgecolor="white", linewidth=0.5)
            ax.set_yticks(y_pos)
            ax.set_yticklabels(names, fontsize=9)
            ax.invert_yaxis()

        ax.set_title(f"Grade {grade.upper()}", fontsize=13,
                     fontweight="bold", color=GRADE_COLORS[grade])
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", alpha=0.3)

    fig.suptitle("Top 10 Ingredients per Eco-Score Grade",
                 fontsize=16, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(out / "top_ingredients_per_grade.png", dpi=150,
                bbox_inches="tight")
    plt.close(fig)
    log.info("  ✓ top_ingredients_per_grade.png")


# ──────────────────────────────────────────────────────────────
# Plot 5 — Ingredient co-occurrence heatmap
# ──────────────────────────────────────────────────────────────
def plot_ingredient_cooccurrence(
    df: pd.DataFrame, out: Path, top_n: int = 20,
) -> None:
    log.info("Plotting ingredient co-occurrence heatmap ...")

    # Identify top-N ingredients
    all_ings: list[str] = []
    for text in df["ingredients_text"]:
        all_ings.extend(parse_ingredients(str(text)))
    counter = Counter(all_ings)
    top_names = [name for name, _ in counter.most_common(top_n)]

    # Build co-occurrence matrix
    cooc = pd.DataFrame(
        np.zeros((top_n, top_n), dtype=int),
        index=top_names, columns=top_names,
    )
    for text in df["ingredients_text"]:
        present = set(parse_ingredients(str(text)))
        matched = [ing for ing in top_names if ing in present]
        for i, a in enumerate(matched):
            for b in matched[i + 1:]:
                cooc.loc[a, b] += 1
                cooc.loc[b, a] += 1

    # Diagonal = individual counts
    for ing in top_names:
        cooc.loc[ing, ing] = counter[ing]

    fig, ax = plt.subplots(figsize=(14, 12))
    sns.heatmap(
        cooc, annot=True, fmt="d", cmap="YlOrRd",
        linewidths=0.5, linecolor="white", square=True,
        annot_kws={"fontsize": 7}, ax=ax,
    )
    ax.set_title("Ingredient Co-occurrence Matrix (Top 20)",
                 fontsize=15, fontweight="bold", pad=15)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45,
                       ha="right", fontsize=9)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=9)
    plt.tight_layout()
    fig.savefig(out / "ingredient_cooccurrence.png", dpi=150,
                bbox_inches="tight")
    plt.close(fig)
    log.info("  ✓ ingredient_cooccurrence.png")


# ──────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────
def main() -> None:
    output_dir = Path(PLOTS_DIR)
    output_dir.mkdir(exist_ok=True)

    log.info("=" * 62)
    log.info("Exploratory Data Analysis — START")
    log.info("=" * 62)

    df = load_balanced_data()

    # ── Overview ──────────────────────────────────────────────
    log.info("")
    log.info("─" * 50)
    log.info("DATASET OVERVIEW")
    log.info("─" * 50)
    log.info("Total rows : %s", f"{len(df):,}")
    log.info("Columns    : %s", list(df.columns))

    tl = df["ingredients_text"].str.len()
    log.info(
        "Text length — Mean: %.0f, Median: %.0f, Min: %d, Max: %d",
        tl.mean(), tl.median(), tl.min(), tl.max(),
    )
    for grade in GRADES:
        cnt = int((df[LABEL_COL] == grade).sum())
        log.info("  Grade %s : %s (%.1f%%)", grade.upper(),
                 f"{cnt:,}", 100 * cnt / len(df))

    # ── Generate plots ────────────────────────────────────────
    log.info("")
    log.info("─" * 50)
    log.info("GENERATING PLOTS")
    log.info("─" * 50)

    plot_class_distribution(df, output_dir)
    plot_text_length_distribution(df, output_dir)
    plot_top_ingredients(df, output_dir)
    plot_top_ingredients_per_grade(df, output_dir)
    plot_ingredient_cooccurrence(df, output_dir)

    log.info("")
    log.info("=" * 62)
    log.info("EDA complete! All plots saved to %s/", PLOTS_DIR)
    log.info("=" * 62)


if __name__ == "__main__":
    main()
