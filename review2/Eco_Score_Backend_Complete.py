"""
Eco-Score Prediction — Backend source (single-file submission bundle)
====================================================================
Generated: 2026-10-03 05:44 UTC

Contains 22 modules concatenated in pipeline order:

  1. Data preprocessing (Open Food Facts → cleaned CSV)
  2. MTL dataset preparation (v1 → v2 → v3 features)
  3. Ingredient clustering for Stage 1
  4. Stage 1 training (MPNet + MLP → 30 food clusters)
  5. Stage 2 training (XGBoost v3 + LaBSE+CORAL hybrid v3)
  6. Four-model benchmark, metrics JSON, comparison plots
  7. Inference CLIs and FastAPI backend (/v3 predict & results)

NOT included: trained models (*.pkl), CSV datasets, plots, React dashboard.

To execute the pipeline, use the separate .py files in the project root
(not this merged file — imports between modules expect separate files).

# Python dependencies (api/requirements.txt + ML stack used in training):
#   fastapi>=0.110.0
#   uvicorn[standard]>=0.27.0
#   shap>=0.44.0
#   torch, sentence-transformers, xgboost, scikit-learn, pandas, numpy,
#   joblib, matplotlib, scipy, tqdm, pydantic
"""

# ==============================================================================
# SOURCE MODULE: preprocess_eco_score.py
# ==============================================================================
#!/usr/bin/env python3
"""
Eco-Score Prediction — Data Preprocessing Pipeline
===================================================

M.Tech AI Project: Predict Environmental Score (Eco-Score A–E)
using ONLY ingredient text from the Open Food Facts dataset.

This script processes the ~13 GB Open Food Facts CSV/TSV dump in
memory-efficient chunks and produces two cleaned output files:

  1. eco_score_dataset.csv    — training data (ingredients_text + grade)
  2. eco_score_metadata.csv   — extended data with optional columns

Author : Yugesh
Created: 2026-08-02
"""

from __future__ import annotations

import csv
import json
import logging
import re
import sys
import time
from pathlib import Path
from typing import Any, Optional

import pandas as pd
from tqdm import tqdm

# ──────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────
DATASET_PATH: str = "en.openfoodfacts.org.products.csv"

CHUNKSIZE: int = 100_000  # rows per chunk (tune for your RAM)

REQUIRED_COLUMNS: list[str] = [
    "ingredients_text",
    "ecoscore_grade",           # Open Food Facts column name
]

# Map possible column name variants to canonical names
COLUMN_ALIASES: dict[str, list[str]] = {
    "ingredients_text": ["ingredients_text", "ingredients_text_en"],
    "environmental_score_grade": [
        "ecoscore_grade",
        "environmental_score_grade",
        "ecoscore_score_grade",
    ],
    "product_name": ["product_name", "product_name_en"],
}

OPTIONAL_COLUMNS: list[str] = [
    "product_name",
    "ingredients_tags",
    "categories",
    "packaging",
    "countries",
]

VALID_GRADES: set[str] = {"a", "b", "c", "d", "e"}

# Ingredient text length bounds — removes corrupted / OCR / HTML entries
MIN_INGREDIENT_LENGTH: int = 3      # below this is noise ("a", "e", etc.)
MAX_INGREDIENT_LENGTH: int = 5_000  # no real ingredient list exceeds this

OUTPUT_MAIN: str = "eco_score_dataset.csv"
OUTPUT_PRODUCT: str = "eco_score_product_dataset.csv"
OUTPUT_META: str = "eco_score_metadata.csv"
OUTPUT_STATS: str = "dataset_statistics.json"

# ──────────────────────────────────────────────────────────────
# Logging setup
# ──────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(levelname)-8s │ %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────
# 1. Detect separator
# ──────────────────────────────────────────────────────────────
def detect_separator(filepath: str, sample_bytes: int = 32_768) -> str:
    """
    Read the first *sample_bytes* of the file and use
    ``csv.Sniffer`` to auto-detect whether it is comma- or
    tab-separated.  Falls back to tab (the Open Food Facts default).

    Parameters
    ----------
    filepath : str
        Path to the dataset file.
    sample_bytes : int
        Number of bytes to sample from the head of the file.

    Returns
    -------
    str
        The detected delimiter character.
    """
    log.info("Detecting file separator …")
    path = Path(filepath)

    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path.resolve()}")

    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        sample = fh.read(sample_bytes)

    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",\t;|")
        sep = dialect.delimiter
    except csv.Error:
        # Open Food Facts dumps are typically TSV
        tab_count = sample.count("\t")
        comma_count = sample.count(",")
        sep = "\t" if tab_count > comma_count else ","
        log.warning(
            "csv.Sniffer failed — heuristic chose '%s' "
            "(tabs=%d, commas=%d)",
            repr(sep), tab_count, comma_count,
        )

    human = {"\\t": "TAB", ",": "COMMA", ";": "SEMICOLON", "|": "PIPE"}
    log.info("Detected separator: %s", human.get(sep, repr(sep)))
    return sep


# ──────────────────────────────────────────────────────────────
# 2. Resolve column names
# ──────────────────────────────────────────────────────────────
def _resolve_columns(
    header: list[str],
) -> tuple[dict[str, str], list[str]]:
    """
    Given the actual header of the CSV, resolve canonical column
    names (handling aliases) and determine which optional columns
    are available.

    Returns
    -------
    rename_map : dict[str, str]
        Mapping from *file* column name → *canonical* name.
    available_optional : list[str]
        Optional columns that actually exist in the file.
    """
    header_set = set(header)
    rename_map: dict[str, str] = {}

    # --- required ------------------------------------------------
    # ingredients_text
    for alias in COLUMN_ALIASES["ingredients_text"]:
        if alias in header_set:
            rename_map[alias] = "ingredients_text"
            break
    else:
        raise KeyError(
            "Cannot find 'ingredients_text' (or any known alias) "
            f"in the file header. Available columns: {header[:30]}"
        )

    # environmental_score_grade
    for alias in COLUMN_ALIASES["environmental_score_grade"]:
        if alias in header_set:
            rename_map[alias] = "environmental_score_grade"
            break
    else:
        raise KeyError(
            "Cannot find 'ecoscore_grade' / 'environmental_score_grade' "
            f"in the file header. Available columns: {header[:30]}"
        )

    # --- optional ------------------------------------------------
    available_optional: list[str] = [
        col for col in OPTIONAL_COLUMNS if col in header_set
    ]

    return rename_map, available_optional


# ──────────────────────────────────────────────────────────────
# 3. Load chunks (generator)
# ──────────────────────────────────────────────────────────────
def load_chunks(
    filepath: str,
    sep: str,
    usecols: list[str],
    chunksize: int = CHUNKSIZE,
):
    """
    Yield ``pandas.DataFrame`` chunks from the file, reading only
    the requested columns.

    Parameters
    ----------
    filepath : str
        Path to the dataset.
    sep : str
        Column delimiter.
    usecols : list[str]
        Columns to keep from the raw file.
    chunksize : int
        Number of rows per chunk.

    Yields
    ------
    pd.DataFrame
        One chunk at a time.
    """
    log.info(
        "Opening chunked reader  (chunksize=%s, columns=%s)",
        f"{chunksize:,}", usecols,
    )

    reader = pd.read_csv(
        filepath,
        sep=sep,
        usecols=usecols,
        chunksize=chunksize,
        dtype=str,                 # everything as string — safe & fast
        engine="c",                # fastest CSV parser
        on_bad_lines="skip",       # skip malformed rows silently
        encoding="utf-8",
        encoding_errors="replace",
        low_memory=True,
        na_values=["", "NA", "N/A", "null", "None", "nan"],
    )

    yield from reader


# ──────────────────────────────────────────────────────────────
# 4. Clean a single chunk
# ──────────────────────────────────────────────────────────────
_MULTI_WS = re.compile(r"\s+")


def clean_chunk(
    chunk: pd.DataFrame,
    rename_map: dict[str, str],
    min_len: int = MIN_INGREDIENT_LENGTH,
    max_len: int = MAX_INGREDIENT_LENGTH,
) -> tuple[pd.DataFrame, int, int, int]:
    """
    Apply cleaning rules to one chunk and return the cleaned
    DataFrame together with counts of removed rows.

    Steps
    -----
    1. Rename columns to canonical names.
    2. Drop rows with missing required values.
    3. Normalise `environmental_score_grade` to lowercase and
       keep only valid grades (a–e).
    4. Clean ingredient text (lowercase, collapse whitespace).
    5. Remove texts outside [min_len, max_len] character bounds.

    Parameters
    ----------
    chunk : pd.DataFrame
        Raw chunk straight from the CSV reader.
    rename_map : dict[str, str]
        File-column → canonical-column mapping.

    Returns
    -------
    cleaned : pd.DataFrame
    rows_missing : int
        Rows removed because of null / empty required fields.
    rows_invalid_grade : int
        Rows removed because grade was not in {a,b,c,d,e}.
    rows_bad_length : int
        Rows removed because ingredient text was too short or too long.
    """
    initial_len = len(chunk)

    # Rename to canonical names
    chunk = chunk.rename(columns=rename_map)

    # --- Drop missing required fields ----------------------------
    chunk["ingredients_text"] = (
        chunk["ingredients_text"].astype(str).str.strip()
    )
    chunk["environmental_score_grade"] = (
        chunk["environmental_score_grade"].astype(str).str.strip().str.lower()
    )

    mask_valid = (
        chunk["ingredients_text"].notna()
        & (chunk["ingredients_text"] != "")
        & (chunk["ingredients_text"] != "nan")
        & chunk["environmental_score_grade"].notna()
        & (chunk["environmental_score_grade"] != "")
        & (chunk["environmental_score_grade"] != "nan")
    )

    chunk = chunk.loc[mask_valid].copy()
    rows_missing = initial_len - len(chunk)

    # --- Keep only valid grades a–e ------------------------------
    before_grade = len(chunk)
    chunk = chunk.loc[
        chunk["environmental_score_grade"].isin(VALID_GRADES)
    ].copy()
    rows_invalid_grade = before_grade - len(chunk)

    # --- Clean ingredient text -----------------------------------
    # lowercase → collapse whitespace → strip
    chunk["ingredients_text"] = (
        chunk["ingredients_text"]
        .str.lower()
        .str.replace(_MULTI_WS, " ", regex=True)
        .str.strip()
    )

    # --- Remove texts outside length bounds ----------------------
    # Catches corrupted entries (OCR dumps, HTML, copy-paste errors)
    # and trivially short texts that carry no signal.
    before_length = len(chunk)
    text_len = chunk["ingredients_text"].str.len()
    chunk = chunk.loc[
        (text_len >= min_len) & (text_len <= max_len)
    ].copy()
    rows_bad_length = before_length - len(chunk)

    return chunk, rows_missing, rows_invalid_grade, rows_bad_length


# ──────────────────────────────────────────────────────────────
# 5. Compute statistics
# ──────────────────────────────────────────────────────────────
def compute_statistics(
    total_rows_read: int,
    rows_removed_missing: int,
    rows_removed_invalid: int,
    rows_removed_bad_length: int,
    rows_removed_duplicates: int,
    remaining_rows: int,
    grade_distribution: dict[str, int],
    text_lengths: pd.Series,
    n_unique: int,
) -> dict[str, Any]:
    """
    Assemble all dataset statistics into a single dict suitable
    for JSON serialisation and logging.

    Parameters
    ----------
    total_rows_read : int
    rows_removed_missing : int
    rows_removed_invalid : int
    rows_removed_bad_length : int
    rows_removed_duplicates : int
    remaining_rows : int
    grade_distribution : dict[str, int]
    text_lengths : pd.Series
        Series of ingredient-text lengths for the final dataset.
    n_unique : int
        Number of unique ingredient lists.

    Returns
    -------
    dict[str, Any]
    """
    stats: dict[str, Any] = {
        "total_rows_read": total_rows_read,
        "rows_removed_missing_values": rows_removed_missing,
        "rows_removed_invalid_grade": rows_removed_invalid,
        "rows_removed_bad_length": rows_removed_bad_length,
        "ingredient_length_bounds": {
            "min_allowed": MIN_INGREDIENT_LENGTH,
            "max_allowed": MAX_INGREDIENT_LENGTH,
        },
        "rows_removed_duplicates": rows_removed_duplicates,
        "remaining_rows": remaining_rows,
        "environmental_score_grade_distribution": grade_distribution,
        "ingredient_text_length": {
            "mean": round(float(text_lengths.mean()), 2),
            "max": int(text_lengths.max()),
            "min": int(text_lengths.min()),
            "median": round(float(text_lengths.median()), 2),
        },
        "unique_ingredient_lists": n_unique,
    }
    return stats


# ──────────────────────────────────────────────────────────────
# 6. Save outputs
# ──────────────────────────────────────────────────────────────
def save_dataset(
    df: pd.DataFrame,
    optional_cols: list[str],
    stats: dict[str, Any],
    output_main: str = OUTPUT_MAIN,
    output_product: str = OUTPUT_PRODUCT,
    output_meta: str = OUTPUT_META,
    output_stats: str = OUTPUT_STATS,
) -> None:
    """
    Persist the cleaned data and statistics to disk.

    Outputs
    -------
    1. ``eco_score_dataset.csv``          — training file (ingredients_text + grade)
    2. ``eco_score_product_dataset.csv``  — product file (product_name + ingredients_text + grade)
    3. ``eco_score_metadata.csv``         — extended file (all available columns)
    4. ``dataset_statistics.json``        — JSON report
    """
    # ---- 1. Main training dataset (two columns only) -----------
    log.info("Saving main training dataset    → %s", output_main)
    df[["ingredients_text", "environmental_score_grade"]].to_csv(
        output_main, index=False, quoting=csv.QUOTE_ALL,
    )
    main_size = Path(output_main).stat().st_size / (1024 * 1024)
    log.info("  ✓ %s  (%.1f MB)", output_main, main_size)

    # ---- 2. Product dataset (three columns) --------------------
    product_cols = ["product_name", "ingredients_text", "environmental_score_grade"]
    if "product_name" in df.columns:
        log.info("Saving product dataset         → %s", output_product)
        df[product_cols].to_csv(
            output_product, index=False, quoting=csv.QUOTE_ALL,
        )
        prod_size = Path(output_product).stat().st_size / (1024 * 1024)
        log.info("  ✓ %s  (%.1f MB)", output_product, prod_size)

    # ---- 3. Metadata dataset (all available columns) -----------
    meta_cols = ["ingredients_text", "environmental_score_grade"] + [
        c for c in optional_cols if c in df.columns
    ]
    log.info("Saving metadata dataset         → %s", output_meta)
    df[meta_cols].to_csv(
        output_meta, index=False, quoting=csv.QUOTE_ALL,
    )
    meta_size = Path(output_meta).stat().st_size / (1024 * 1024)
    log.info("  ✓ %s  (%.1f MB)", output_meta, meta_size)

    # ---- 4. JSON statistics report -----------------------------
    log.info("Saving statistics report        → %s", output_stats)
    with open(output_stats, "w", encoding="utf-8") as fh:
        json.dump(stats, fh, indent=2, ensure_ascii=False)
    log.info("  ✓ %s", output_stats)


# ──────────────────────────────────────────────────────────────
# 7. Main pipeline
# ──────────────────────────────────────────────────────────────
def main(filepath: str = DATASET_PATH) -> None:
    """
    End-to-end preprocessing pipeline.

    1. Detect separator
    2. Resolve columns from the header
    3. Stream chunks, clean each, accumulate results
    4. Global deduplication
    5. Compute statistics
    6. Save outputs
    7. Print sample + suitability analysis
    """
    t0 = time.perf_counter()
    log.info("=" * 62)
    log.info("Eco-Score Preprocessing Pipeline — START")
    log.info("=" * 62)
    log.info("Dataset : %s", filepath)
    log.info("Chunksize: %s rows", f"{CHUNKSIZE:,}")

    # ── Step 1: detect separator ─────────────────────────────
    sep = detect_separator(filepath)

    # ── Step 2: read header & resolve columns ────────────────
    header_df = pd.read_csv(
        filepath, sep=sep, nrows=0,
        encoding="utf-8", encoding_errors="replace",
    )
    header = list(header_df.columns)
    log.info("File has %d columns", len(header))

    rename_map, available_optional = _resolve_columns(header)
    log.info("Column mapping       : %s", rename_map)
    log.info("Optional cols found  : %s", available_optional)

    # Columns to actually read from the file
    usecols: list[str] = list(rename_map.keys()) + available_optional

    # ── Step 3: stream & clean chunks ────────────────────────
    log.info("Ingredient length bounds: [%d, %d] chars",
             MIN_INGREDIENT_LENGTH, MAX_INGREDIENT_LENGTH)
    cleaned_chunks: list[pd.DataFrame] = []
    total_rows_read = 0
    total_missing = 0
    total_invalid = 0
    total_bad_length = 0

    # Estimate total rows for progress bar (file size / avg line bytes)
    file_bytes = Path(filepath).stat().st_size
    est_rows = file_bytes // 600  # rough estimate

    pbar = tqdm(
        desc="Processing chunks",
        unit=" rows",
        total=est_rows,
        dynamic_ncols=True,
        colour="green",
        bar_format=(
            "{l_bar}{bar}| {n_fmt}/{total_fmt} rows "
            "[{elapsed}<{remaining}, {rate_fmt}]"
        ),
    )

    for chunk in load_chunks(filepath, sep, usecols):
        chunk_len = len(chunk)
        total_rows_read += chunk_len

        cleaned, n_missing, n_invalid, n_bad_len = clean_chunk(chunk, rename_map)
        total_missing += n_missing
        total_invalid += n_invalid
        total_bad_length += n_bad_len

        if len(cleaned) > 0:
            cleaned_chunks.append(cleaned)

        pbar.update(chunk_len)

    pbar.close()
    log.info("Finished reading all chunks.")
    log.info("Total rows read: %s", f"{total_rows_read:,}")

    if not cleaned_chunks:
        log.error("No valid rows found after cleaning. Exiting.")
        sys.exit(1)

    # ── Step 4: concatenate & deduplicate ────────────────────
    log.info("Concatenating %d cleaned chunks …", len(cleaned_chunks))
    df = pd.concat(cleaned_chunks, ignore_index=True)
    del cleaned_chunks  # free memory immediately
    log.info("Rows before dedup: %s", f"{len(df):,}")

    before_dedup = len(df)
    df.drop_duplicates(
        subset=["ingredients_text", "environmental_score_grade"],
        keep="first",
        inplace=True,
    )
    df.reset_index(drop=True, inplace=True)
    total_duplicates = before_dedup - len(df)
    log.info("Duplicates removed : %s", f"{total_duplicates:,}")
    log.info("Final row count    : %s", f"{len(df):,}")

    # ── Step 5: compute statistics ───────────────────────────
    text_lengths = df["ingredients_text"].str.len()
    grade_dist = (
        df["environmental_score_grade"]
        .value_counts()
        .sort_index()
        .to_dict()
    )
    n_unique = df["ingredients_text"].nunique()

    stats = compute_statistics(
        total_rows_read=total_rows_read,
        rows_removed_missing=total_missing,
        rows_removed_invalid=total_invalid,
        rows_removed_bad_length=total_bad_length,
        rows_removed_duplicates=total_duplicates,
        remaining_rows=len(df),
        grade_distribution=grade_dist,
        text_lengths=text_lengths,
        n_unique=n_unique,
    )

    # Log statistics
    log.info("─" * 50)
    log.info("DATASET STATISTICS")
    log.info("─" * 50)
    log.info("Total rows read               : %s", f"{stats['total_rows_read']:,}")
    log.info("Rows removed (missing values) : %s", f"{stats['rows_removed_missing_values']:,}")
    log.info("Rows removed (invalid grade)  : %s", f"{stats['rows_removed_invalid_grade']:,}")
    log.info("Rows removed (bad length)     : %s", f"{stats['rows_removed_bad_length']:,}")
    log.info("  Length bounds               : [%d, %d] chars",
             MIN_INGREDIENT_LENGTH, MAX_INGREDIENT_LENGTH)
    log.info("Rows removed (duplicates)     : %s", f"{stats['rows_removed_duplicates']:,}")
    log.info("Remaining rows                : %s", f"{stats['remaining_rows']:,}")
    log.info("Unique ingredient lists       : %s", f"{stats['unique_ingredient_lists']:,}")
    log.info("")
    log.info("Grade distribution:")
    for grade, count in sorted(grade_dist.items()):
        pct = 100.0 * count / len(df)
        log.info("  %s : %8s  (%5.1f%%)", grade.upper(), f"{count:,}", pct)
    log.info("")
    tl = stats["ingredient_text_length"]
    log.info("Ingredient text length:")
    log.info("  Mean   : %.1f chars", tl["mean"])
    log.info("  Median : %.1f chars", tl["median"])
    log.info("  Min    : %d chars", tl["min"])
    log.info("  Max    : %d chars", tl["max"])
    log.info("─" * 50)

    # ── Step 6: save outputs ─────────────────────────────────
    save_dataset(df, available_optional, stats)

    # ── Step 7: preview & suitability analysis ───────────────
    log.info("")
    log.info("FIRST 5 ROWS OF CLEANED DATASET")
    log.info("─" * 50)
    preview = df[["ingredients_text", "environmental_score_grade"]].head(5)
    for idx, row in preview.iterrows():
        snippet = (
            row["ingredients_text"][:100]
            + ("…" if len(row["ingredients_text"]) > 100 else "")
        )
        log.info(
            "  [%s]  Grade %s  │  %s",
            idx, row["environmental_score_grade"].upper(), snippet,
        )

    elapsed = time.perf_counter() - t0
    log.info("")
    log.info("Pipeline completed in %.1f seconds (%.1f min).", elapsed, elapsed / 60)
    log.info("=" * 62)

    # ── Suitability Analysis ─────────────────────────────────
    _print_suitability_analysis(stats)


# ──────────────────────────────────────────────────────────────
# Transformer Suitability Analysis
# ──────────────────────────────────────────────────────────────
def _print_suitability_analysis(stats: dict[str, Any]) -> None:
    """
    Print a qualitative assessment of whether the resulting
    dataset is suitable for fine-tuning transformer models
    (DistilBERT, RoBERTa, DeBERTa) for Eco-Score classification.
    """
    n = stats["remaining_rows"]
    dist = stats["environmental_score_grade_distribution"]
    tl = stats["ingredient_text_length"]

    log.info("")
    log.info("=" * 62)
    log.info("TRANSFORMER SUITABILITY ANALYSIS")
    log.info("=" * 62)

    # ---- Dataset size ----
    log.info("")
    log.info("1. DATASET SIZE")
    if n >= 100_000:
        log.info("   ✅ %s rows — excellent for transformer fine-tuning.", f"{n:,}")
        log.info("      Models like DistilBERT fine-tune well with 50k+ examples.")
    elif n >= 10_000:
        log.info("   ⚠️  %s rows — workable but consider data augmentation.", f"{n:,}")
    else:
        log.info("   ❌ %s rows — likely too few for reliable fine-tuning.", f"{n:,}")

    # ---- Class balance ----
    log.info("")
    log.info("2. CLASS BALANCE")
    if dist:
        max_class = max(dist.values())
        min_class = min(dist.values())
        ratio = max_class / max(min_class, 1)
        if ratio > 10:
            log.info("   ⚠️  Imbalanced classes (ratio %.1f:1).", ratio)
            log.info("      → Use class weights, focal loss, or oversampling.")
        else:
            log.info("   ✅ Reasonably balanced (max/min ratio: %.1f:1).", ratio)

    # ---- Sequence length ----
    log.info("")
    log.info("3. SEQUENCE LENGTH")
    log.info("   Mean: %.0f chars  ≈ %d–%d wordpiece tokens (rough estimate).",
             tl["mean"], int(tl["mean"] * 0.3), int(tl["mean"] * 0.5))
    log.info("   Max : %d chars", tl["max"])
    if tl["max"] > 2000:
        log.info("   ⚠️  Some texts are very long. Consider truncation at 512 tokens")
        log.info("      or use a long-context model (Longformer, BigBird).")
    else:
        log.info("   ✅ Most texts should fit within the 512-token limit.")

    # ---- Recommendations ----
    log.info("")
    log.info("4. RECOMMENDATIONS")
    log.info("   • Model    : Start with DistilBERT for speed, upgrade to")
    log.info("                DeBERTa-v3-base for accuracy.")
    log.info("   • Tokenizer: Use the model's default tokenizer; ingredient")
    log.info("                text tokenizes reasonably with wordpiece/BPE.")
    log.info("   • Training : 3–5 epochs, lr=2e-5, batch_size=16–32,")
    log.info("                warmup 10%%, weight decay 0.01.")
    log.info("   • Eval     : Stratified 5-fold CV or 80/10/10 split.")
    log.info("   • Metrics  : Macro-F1 (handles imbalance), accuracy,")
    log.info("                confusion matrix per grade.")
    log.info("   • Metadata : Use eco_score_metadata.csv later to test")
    log.info("                multi-input models (text + tabular features).")
    log.info("")
    log.info("VERDICT: This dataset is suitable for training a transformer")
    log.info("classifier on Eco-Score prediction from ingredient text.")
    log.info("=" * 62)


# ──────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────
if False:  # bundled submission — run `preprocess_eco_score.py` from repo root instead
# if __name__ == "__main__":
    # Accept an optional CLI argument for the dataset path
    path = sys.argv[1] if len(sys.argv) > 1 else DATASET_PATH
    main(filepath=path)

# ==============================================================================
# SOURCE MODULE: split_dataset.py
# ==============================================================================
#!/usr/bin/env python3
"""
Eco-Score Prediction — Balanced Dataset Splitting (English-Only, Strategy 1)
==========================================================================

Filters the dataset strictly for English-only products.
Creates:
- `data/train_part1.csv` (20,000 rows)
- `data/train_part2.csv` (20,000 rows)
- `data/val.csv` (2,500 rows)
- `data/test.csv` (2,500 rows)

Also saves category defaults for Strategy 1 lookup.
"""

from __future__ import annotations

import csv
import json
import logging
import re
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

# ──────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────
METADATA_CSV: str = "eco_score_metadata.csv"
OUTPUT_DIR: str = "data"
SAMPLES_PER_CLASS: int = 9_000   # (4k + 4k train) + 500 val + 500 test = 9k per class
RANDOM_SEED: int = 42

LABEL_COL: str = "environmental_score_grade"
GRADES: list[str] = ["a", "b", "c", "d", "e"]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(levelname)-8s │ %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


def map_category(cat_str: str) -> str:
    """Normalize noisy categories into 9 clean taxonomy classes."""
    if not isinstance(cat_str, str):
        return 'other'
    cat = cat_str.lower()
    if any(k in cat for k in ['plant-based', 'végétaux', 'pflanzlich', 'vegetal', 'céréales', 'cereals', 'fruits', 'légumes', 'vegetables']):
        return 'plant-based'
    if any(k in cat for k in ['dairy', 'lait', 'milch', 'cheese', 'yogurt', 'beurre', 'butter', 'fromage']):
        return 'dairy'
    if any(k in cat for k in ['snack', 'biscuit', 'cake', 'candy', 'bonbon', 'chocolate', 'chocolat', 'confiserie', 'gâteau']):
        return 'snacks'
    if any(k in cat for k in ['meat', 'viande', 'chicken', 'poulet', 'beef', 'bœuf', 'fleisch', 'porc', 'pork', 'charcuterie']):
        return 'meat'
    if any(k in cat for k in ['beverage', 'boisson', 'getränk', 'soda', 'juice', 'jus', 'coffee', 'café', 'tea', 'thé']):
        return 'beverage'
    if any(k in cat for k in ['fish', 'seafood', 'mer', 'poisson', 'tuna', 'saumon', 'salmon', 'crevette']):
        return 'seafood'
    if any(k in cat for k in ['prepared meal', 'plat préparé', 'fertiggericht', 'pizza', 'sandwich']):
        return 'prepared-meals'
    if any(k in cat for k in ['sauce', 'condiment', 'épice', 'spice', 'sel', 'salt', 'oil', 'huile']):
        return 'condiments'
    return 'other'


def build_clean_ingredients(row: pd.Series) -> str:
    """Extract and clean canonical ingredients."""
    tags = str(row.get("ingredients_tags", "")).strip()
    text = str(row.get("ingredients_text", "")).strip()
    
    ingredients = tags if (tags and tags != "nan") else text
    if not ingredients or ingredients == "nan":
        return "Unknown"
    
    # Strip language tags and hyphens
    ingredients = re.sub(r'\b[a-z]{2,3}:', '', ingredients)
    ingredients = ingredients.replace("-", " ")
    
    # Deduplicate while preserving order
    parts = [p.strip() for p in ingredients.split(',') if p.strip()]
    seen = set()
    deduped = []
    for p in parts:
        if p not in seen:
            seen.add(p)
            deduped.append(p)
            
    return ", ".join(deduped)


def is_english(tags: str) -> bool:
    """Detect if ingredients tags are strictly English."""
    if not isinstance(tags, str):
        return False
    tag_list = tags.split(',')
    non_eng = ('fr:', 'de:', 'es:', 'it:', 'pt:', 'ru:', 'nl:', 'pl:', 'sv:', 'fi:', 'da:', 'no:')
    return not any(t.strip().startswith(non_eng) for t in tag_list)


def load_and_balance(df: pd.DataFrame, mask: pd.Series) -> pd.DataFrame:
    filtered = df[mask].copy()
    balanced_parts = []
    
    for grade in GRADES:
        grade_df = filtered[filtered[LABEL_COL] == grade]
        n_available = len(grade_df)
        n_sample = min(SAMPLES_PER_CLASS, n_available)
        sampled = grade_df.sample(n=n_sample, random_state=RANDOM_SEED)
        balanced_parts.append(sampled)

    balanced = pd.concat(balanced_parts, ignore_index=True)
    return balanced.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)


def main() -> None:
    out = Path(OUTPUT_DIR)
    out.mkdir(exist_ok=True)
    
    log.info("Loading %s ...", METADATA_CSV)
    df = pd.read_csv(METADATA_CSV, quoting=csv.QUOTE_ALL)
    
    # Core preprocessing
    df = df.dropna(subset=[LABEL_COL])
    df['clean_ingredients'] = df.apply(build_clean_ingredients, axis=1)
    df['clean_category'] = df['categories'].apply(map_category)
    
    # Build & save metadata lookup table
    log.info("Calculating category metadata defaults...")
    defaults = {}
    for cat in df['clean_category'].unique():
        cat_df = df[df['clean_category'] == cat]
        mode_pack = cat_df['packaging'].mode()
        mode_country = cat_df['countries'].mode()
        defaults[cat] = {
            'packaging': mode_pack.iloc[0] if not mode_pack.empty else 'unknown',
            'countries': mode_country.iloc[0] if not mode_country.empty else 'unknown'
        }
        
    with open(out / "category_defaults.json", "w") as f:
        json.dump(defaults, f, indent=2)
    log.info("Saved category metadata defaults → %s/category_defaults.json", OUTPUT_DIR)

    # ── English Only Track Generation ──────────────────────────────────────
    mask = df['ingredients_tags'].apply(is_english)
    log.info("Generating English-Only split...")
    track_df = load_and_balance(df, mask)
    
    # Split
    train_df, eval_df = train_test_split(
        track_df, test_size=5000, stratify=track_df[LABEL_COL], random_state=RANDOM_SEED
    )
    val_df, test_df = train_test_split(
        eval_df, test_size=2500, stratify=eval_df[LABEL_COL], random_state=RANDOM_SEED
    )
    train_p1, train_p2 = train_test_split(
        train_df, test_size=20000, stratify=train_df[LABEL_COL], random_state=RANDOM_SEED
    )
    
    cols = ["clean_ingredients", "clean_category", "packaging", "countries", LABEL_COL]
    train_p1[cols].to_csv(out / "train_part1.csv", index=False)
    train_p2[cols].to_csv(out / "train_part2.csv", index=False)
    val_df[cols].to_csv(out / "val.csv", index=False)
    test_df[cols].to_csv(out / "test.csv", index=False)
    
    log.info("Saved English-Only splits directly to %s/", OUTPUT_DIR)

if False:  # bundled submission — run `split_dataset.py` from repo root instead
# if __name__ == "__main__":
    main()

# ==============================================================================
# SOURCE MODULE: prepare_mtl_dataset.py
# ==============================================================================
import json
import re
from pathlib import Path

import pandas as pd

NON_ENGLISH_TAG_PREFIXES = (
    "fr:", "de:", "es:", "it:", "pt:", "ru:", "nl:", "pl:", "sv:", "fi:", "da:", "no:"
)
VALID_GRADES = {"a", "b", "c", "d", "e"}
NUTRI_COLS = ["energy-kcal_100g", "proteins_100g", "fat_100g", "carbohydrates_100g"]
TEST_SIZE = 5_000
VAL_SIZE = 5_000
RANDOM_SEED = 42


def is_english_tags(tags: str) -> bool:
    if not isinstance(tags, str) or not tags.strip() or tags == "nan":
        return False
    return not any(t.strip().startswith(NON_ENGLISH_TAG_PREFIXES) for t in tags.split(","))


def is_english_text(text: str) -> bool:
    if not isinstance(text, str):
        return False
    ascii_chars = len(re.findall(r"[a-zA-Z]", text))
    total_alpha = len(re.findall(r"[a-zA-ZÀ-ÿ]", text))
    if total_alpha == 0:
        return False
    return (ascii_chars / total_alpha) > 0.85


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"\d+(?:\.\d+)?\s*%", "", text)
    text = re.sub(r"\[.*?\]", "", text)
    text = re.sub(r"\(.*?\)", "", text)
    text = re.sub(r"[^a-z\s,]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def build_stage1_text(clean_ingredients: str, clean_packaging: str) -> str:
    return f"ingredients: {clean_ingredients} | packaging: {clean_packaging}"


def build_stage1_text_product(clean_product_name: str, clean_packaging: str) -> str:
    return f"product: {clean_product_name} | packaging: {clean_packaging}"


def main() -> None:
    cols = [
        "countries",
        "main_category_en",
        "categories_en",
        "ingredients_text",
        "ingredients_tags",
        "environmental_score_grade",
        "nutriscore_grade",
        "packaging_en",
        "labels_en",
        *NUTRI_COLS,
    ]

    print("Scanning Open Food Facts with strict English + packaging required...")
    valid_chunks = []
    stats = {
        "rows_after_france_filter": 0,
        "rows_after_metadata_filter": 0,
        "rows_after_nutriscore_ae": 0,
        "rows_after_english_tags": 0,
        "rows_after_english_text": 0,
        "rows_after_clean_text": 0,
        "rows_after_packaging_required": 0,
        "rows_after_dedup": 0,
    }

    for i, chunk in enumerate(
        pd.read_csv(
            "en.openfoodfacts.org.products.csv",
            sep="\t",
            low_memory=False,
            usecols=lambda c: c in cols,
            chunksize=50_000,
        )
    ):
        chunk["countries"] = chunk["countries"].astype(str).str.lower()
        chunk = chunk[chunk["countries"].str.contains("france", na=False)]
        stats["rows_after_france_filter"] += len(chunk)

        chunk = chunk.dropna(
            subset=[
                "ingredients_text",
                "ingredients_tags",
                "environmental_score_grade",
                "main_category_en",
                "categories_en",
                "nutriscore_grade",
                "packaging_en",
            ]
        )
        stats["rows_after_metadata_filter"] += len(chunk)

        chunk["environmental_score_grade"] = (
            chunk["environmental_score_grade"].astype(str).str.lower()
        )
        chunk["nutriscore_grade"] = chunk["nutriscore_grade"].astype(str).str.lower()
        chunk = chunk[chunk["environmental_score_grade"].isin(VALID_GRADES)]
        chunk = chunk[chunk["nutriscore_grade"].isin(VALID_GRADES)]
        stats["rows_after_nutriscore_ae"] += len(chunk)

        chunk = chunk[chunk["ingredients_tags"].apply(is_english_tags)]
        stats["rows_after_english_tags"] += len(chunk)

        chunk = chunk[chunk["ingredients_text"].apply(is_english_text)]
        stats["rows_after_english_text"] += len(chunk)

        chunk["clean_ingredients"] = chunk["ingredients_text"].apply(clean_text)
        chunk = chunk[chunk["clean_ingredients"].str.len() > 10]
        stats["rows_after_clean_text"] += len(chunk)

        chunk["packaging_en"] = chunk["packaging_en"].astype(str).str.strip()
        chunk["clean_packaging"] = chunk["packaging_en"].apply(clean_text)
        chunk = chunk[chunk["clean_packaging"].str.len() > 2]
        stats["rows_after_packaging_required"] += len(chunk)

        chunk["labels_en"] = chunk["labels_en"].fillna("").astype(str).str.strip()
        chunk["stage1_text"] = chunk.apply(
            lambda r: build_stage1_text(r["clean_ingredients"], r["clean_packaging"]),
            axis=1,
        )

        if len(chunk) > 0:
            valid_chunks.append(chunk)
            print(f"Chunk {i + 1}: kept {len(chunk):,} rows")

    df = pd.concat(valid_chunks, ignore_index=True)
    before_dedup = len(df)
    df = df.drop_duplicates(
        subset=["ingredients_text", "packaging_en", "environmental_score_grade"],
        keep="first",
    ).reset_index(drop=True)
    stats["rows_after_dedup"] = len(df)
    stats["duplicates_removed"] = before_dedup - len(df)

    print(f"\nCollected {len(df):,} products with ingredients + packaging.")

    for col in NUTRI_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    print("Applying Z-score normalization...")
    z_stats = {}
    for col in NUTRI_COLS:
        mean = df[col].mean()
        std = df[col].std() or 1.0
        df[col] = (df[col] - mean) / std
        z_stats[col] = {"mean": float(mean), "std": float(std)}

    out_dir = Path("data/mtl")
    out_dir.mkdir(parents=True, exist_ok=True)
    with open("data/z_stats.json", "w") as f:
        json.dump(z_stats, f, indent=2)

    df = df.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)
    test_df = df.iloc[:TEST_SIZE]
    val_df = df.iloc[TEST_SIZE : TEST_SIZE + VAL_SIZE]
    train_df = df.iloc[TEST_SIZE + VAL_SIZE :]

    print(f"Final splits -> Train: {len(train_df):,} | Val: {len(val_df):,} | Test: {len(test_df):,}")

    keep_cols = [
        "countries",
        "main_category_en",
        "categories_en",
        "ingredients_text",
        "clean_ingredients",
        "packaging_en",
        "clean_packaging",
        "labels_en",
        "stage1_text",
        "environmental_score_grade",
        "nutriscore_grade",
        *NUTRI_COLS,
    ]
    train_df[keep_cols].to_csv(out_dir / "train.csv", index=False)
    val_df[keep_cols].to_csv(out_dir / "val.csv", index=False)
    test_df[keep_cols].to_csv(out_dir / "test.csv", index=False)

    stats.update(
        {
            "total_rows": len(df),
            "train_rows": len(train_df),
            "val_rows": len(val_df),
            "test_rows": len(test_df),
            "unique_categories": int(df["main_category_en"].nunique()),
            "rows_with_labels_en": int((df["labels_en"].str.len() > 2).sum()),
            "cluster_assignment": "run build_ingredient_clusters.py after prepare",
            "filters": {
                "country": "france",
                "english_tags": "no fr/de/es/it/pt/ru/nl/pl/sv/fi/da/no prefixes",
                "english_text": ">85% ASCII alphabetic chars",
                "nutriscore": "A-E only",
                "eco_score": "A-E only",
                "packaging": "required (rows without packaging dropped)",
                "labels_en": "stored for Stage 2 train-only auxiliary task",
                "stage1_input": "ingredients + packaging",
                "stage2_inference_input": "ingredients + packaging",
            },
        }
    )
    with open(out_dir / "preprocessing_stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    print("Data splits saved to data/mtl/")


if False:  # bundled submission — run `prepare_mtl_dataset.py` from repo root instead
# if __name__ == "__main__":
    main()

# ==============================================================================
# SOURCE MODULE: build_ingredient_clusters.py
# ==============================================================================
"""
Build ingredient+packaging clusters for Stage 1.

Clusters are derived from stage1_text embeddings (ingredients + packaging),
matching the Stage 2 inference input. K-means is fit on train only.
"""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans

DATA_DIR = Path("data/mtl")
CONFIG_PATH = Path("data/ingredient_cluster_config.json")
KMEANS_PATH = Path("models/ingredient_kmeans.pkl")
PROFILE_PATH = Path("data/ingredient_cluster_profiles.json")
ENCODER_NAME = "all-mpnet-base-v2"
DEFAULT_K = 30


def load_splits() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    val_df = pd.read_csv(DATA_DIR / "val.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    for frame in (train_df, val_df, test_df):
        frame["stage1_text"] = frame["stage1_text"].fillna("")
        if "soft_probs" in frame.columns:
            frame.drop(columns=["soft_probs"], inplace=True)
        if "cluster_id" in frame.columns:
            frame.drop(columns=["cluster_id"], inplace=True)
    return train_df, val_df, test_df


def encode(encoder: SentenceTransformer, texts: list[str]) -> np.ndarray:
    return encoder.encode(texts, batch_size=64, show_progress_bar=True)


def build_profiles(df: pd.DataFrame, labels: np.ndarray, n_clusters: int) -> list[dict]:
    profiles = []
    for cluster_id in range(n_clusters):
        mask = labels == cluster_id
        subset = df.loc[mask]
        if len(subset) == 0:
            profiles.append(
                {
                    "cluster_id": cluster_id,
                    "count": 0,
                    "top_categories": [],
                    "eco_grade_distribution": {},
                    "sample_packaging": [],
                    "sample_ingredients": [],
                }
            )
            continue

        eco_dist = (
            subset["environmental_score_grade"]
            .value_counts(normalize=True)
            .round(3)
            .to_dict()
        )
        profiles.append(
            {
                "cluster_id": cluster_id,
                "count": int(len(subset)),
                "top_categories": subset["main_category_en"].value_counts().head(5).index.tolist(),
                "eco_grade_distribution": eco_dist,
                "sample_packaging": subset["clean_packaging"].head(3).tolist(),
                "sample_ingredients": subset["clean_ingredients"].head(3).tolist(),
            }
        )
    return profiles


def assign_clusters(
    kmeans: KMeans, encoder: SentenceTransformer, df: pd.DataFrame
) -> np.ndarray:
    embeddings = encode(encoder, df["stage1_text"].tolist())
    return kmeans.predict(embeddings)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-clusters", type=int, default=DEFAULT_K)
    args = parser.parse_args()
    n_clusters = args.n_clusters

    print(f"Building {n_clusters} clusters from ingredients+packaging using {ENCODER_NAME}...")
    train_df, val_df, test_df = load_splits()
    print(
        f"Loaded splits -> train {len(train_df):,} | val {len(val_df):,} | test {len(test_df):,}"
    )

    encoder = SentenceTransformer(ENCODER_NAME)
    print("Encoding training texts (fit clusters on train only)...")
    train_embeddings = encode(encoder, train_df["stage1_text"].tolist())

    print(f"Running K-means with K={n_clusters}...")
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    train_labels = kmeans.fit_predict(train_embeddings)

    print("Assigning clusters to val and test...")
    val_labels = assign_clusters(kmeans, encoder, val_df)
    test_labels = assign_clusters(kmeans, encoder, test_df)

    train_df["cluster_id"] = train_labels.astype(int)
    val_df["cluster_id"] = val_labels.astype(int)
    test_df["cluster_id"] = test_labels.astype(int)

    profiles = build_profiles(train_df, train_labels, n_clusters)

    KMEANS_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"kmeans": kmeans, "encoder": ENCODER_NAME, "n_clusters": n_clusters},
        KMEANS_PATH,
    )

    config = {
        "method": "ingredient_packaging_embedding_kmeans",
        "encoder": ENCODER_NAME,
        "n_clusters": n_clusters,
        "fit_split": "train_only",
        "input": "stage1_text (ingredients + packaging)",
        "note": (
            "Clusters group products by combined ingredient and packaging semantics. "
            "Labels are not used in Stage 1."
        ),
    }
    with open(CONFIG_PATH, "w") as f:
        json.dump(config, f, indent=2)
    with open(PROFILE_PATH, "w") as f:
        json.dump(profiles, f, indent=2)

    train_df.to_csv(DATA_DIR / "train.csv", index=False)
    val_df.to_csv(DATA_DIR / "val.csv", index=False)
    test_df.to_csv(DATA_DIR / "test.csv", index=False)

    print(f"Saved K-means model -> {KMEANS_PATH}")
    print(f"Saved cluster config -> {CONFIG_PATH}")
    print("Updated train/val/test CSVs with cluster_id.")


if False:  # bundled submission — run `build_ingredient_clusters.py` from repo root instead
# if __name__ == "__main__":
    main()

# ==============================================================================
# SOURCE MODULE: prepare_mtl_dataset_v2.py
# ==============================================================================
"""
Build data/mtl_v2 from existing data/mtl splits (unchanged row set) plus 3 extra
nutrition columns joined from Open Food Facts.

Does NOT modify data/mtl/*.csv or data/z_stats.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from prepare_mtl_dataset import NUTRI_COLS as BASE_NUTRI_COLS, RANDOM_SEED

EXTRA_NUTRI_COLS = [
    "sugars_100g",
    "fiber_100g",
    "fruits-vegetables-legumes_100g",
]
NUTRI_COLS_V2 = [*BASE_NUTRI_COLS, *EXTRA_NUTRI_COLS]

SRC_DIR = Path("data/mtl")
OUT_DIR = Path("data/mtl_v2")
Z_STATS_V2 = Path("data/z_stats_v2.json")
OFF_PATH = Path("en.openfoodfacts.org.products.csv")

JOIN_COLS = ["ingredients_text", "packaging_en", "environmental_score_grade"]


def _join_key(df: pd.DataFrame) -> pd.Series:
    return (
        df["ingredients_text"].astype(str)
        + "|||"
        + df["packaging_en"].astype(str)
        + "|||"
        + df["environmental_score_grade"].astype(str).str.lower()
    )


def build_off_lookup(off_path: Path) -> dict[str, dict[str, float]]:
    """Scan OFF dump once; map join key -> raw extra nutrition values."""
    grade_aliases = ["ecoscore_grade", "environmental_score_grade", "ecoscore_score_grade"]
    usecols = ["ingredients_text", "packaging_en", *grade_aliases, *EXTRA_NUTRI_COLS]

    print(f"Scanning {off_path} for extra nutrition columns...")
    lookup: dict[str, dict[str, float]] = {}

    reader = pd.read_csv(
        off_path,
        sep="\t",
        usecols=lambda c: c in usecols,
        chunksize=50_000,
        low_memory=False,
        dtype=str,
        on_bad_lines="skip",
    )
    for i, chunk in enumerate(reader, start=1):
        grade_col = next((c for c in grade_aliases if c in chunk.columns), None)
        if grade_col is None:
            raise KeyError(f"No eco grade column found in chunk. Columns: {list(chunk.columns)[:20]}")
        if grade_col != "environmental_score_grade":
            chunk = chunk.rename(columns={grade_col: "environmental_score_grade"})

        chunk["environmental_score_grade"] = (
            chunk["environmental_score_grade"].astype(str).str.strip().str.lower()
        )
        chunk["packaging_en"] = chunk["packaging_en"].fillna("").astype(str).str.strip()
        chunk["ingredients_text"] = chunk["ingredients_text"].fillna("").astype(str).str.strip()
        chunk = chunk.dropna(subset=["ingredients_text", "environmental_score_grade"])
        chunk = chunk[chunk["environmental_score_grade"].isin({"a", "b", "c", "d", "e"})]

        for col in EXTRA_NUTRI_COLS:
            if col in chunk.columns:
                chunk[col] = pd.to_numeric(chunk[col], errors="coerce")
            else:
                chunk[col] = float("nan")

        keys = (
            chunk["ingredients_text"]
            + "|||"
            + chunk["packaging_en"]
            + "|||"
            + chunk["environmental_score_grade"]
        )
        for idx, key in enumerate(keys):
            if key in lookup:
                continue
            row = chunk.iloc[idx]
            lookup[key] = {
                col: float(row[col]) if pd.notna(row[col]) else float("nan")
                for col in EXTRA_NUTRI_COLS
            }
        if i % 20 == 0:
            print(f"  chunk {i}: lookup size {len(lookup):,}")

    print(f"Lookup built: {len(lookup):,} unique products")
    return lookup


def augment_split(df: pd.DataFrame, lookup: dict[str, dict[str, float]]) -> pd.DataFrame:
    out = df.copy()
    keys = _join_key(out)
    for col in EXTRA_NUTRI_COLS:
        out[col] = keys.map(lambda k, c=col: lookup.get(k, {}).get(c, float("nan")))

    # Match v1 behaviour: missing -> 0 before z-scoring
    for col in EXTRA_NUTRI_COLS:
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0.0)
    return out


def apply_zscore_new_cols(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Keep existing 4 nutrition cols as-is (already z-scored in mtl). Z-score only new cols."""
    z_stats: dict[str, dict[str, float]] = {}

    if Z_STATS_V2.exists():
        with open(Z_STATS_V2) as f:
            z_stats = json.load(f)
    else:
        with open("data/z_stats.json") as f:
            z_stats = json.load(f)

    for col in EXTRA_NUTRI_COLS:
        mean = float(train[col].mean())
        std = float(train[col].std() or 1.0)
        z_stats[col] = {"mean": mean, "std": std}
        for frame in (train, val, test):
            frame[col] = (frame[col] - mean) / std

    return train, val, test, z_stats


def main(from_scratch: bool = False) -> None:
    if from_scratch:
        raise SystemExit(
            "Full rebuild from OFF is not implemented in v2 helper.\n"
            "Use prepare_mtl_dataset.py for a full rebuild, then run this script\n"
            "in augment mode (default) to create mtl_v2 from existing mtl splits."
        )

    if not SRC_DIR.exists():
        raise FileNotFoundError(f"Missing {SRC_DIR}. Run prepare_mtl_dataset.py first.")

    if not OFF_PATH.exists():
        raise FileNotFoundError(f"Missing {OFF_PATH} for nutrition column join.")

    lookup = build_off_lookup(OFF_PATH)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    splits: dict[str, pd.DataFrame] = {}
    for split in ("train", "val", "test"):
        path = SRC_DIR / f"{split}.csv"
        if not path.exists():
            raise FileNotFoundError(path)
        splits[split] = augment_split(pd.read_csv(path), lookup)
        print(f"{split}: {len(splits[split]):,} rows")

    train, val, test, z_stats = apply_zscore_new_cols(splits["train"], splits["val"], splits["test"])

    # Verify base nutrition columns unchanged vs source
    for split_name, frame in [("train", train), ("val", val), ("test", test)]:
        src = pd.read_csv(SRC_DIR / f"{split_name}.csv")
        for col in BASE_NUTRI_COLS:
            if not frame[col].equals(src[col]):
                raise RuntimeError(f"{col} changed in {split_name} — aborting to protect v1 data integrity")

    for split_name, frame in [("train", train), ("val", val), ("test", test)]:
        frame.to_csv(OUT_DIR / f"{split_name}.csv", index=False)
        print(f"Wrote {OUT_DIR / f'{split_name}.csv'}")

    with open(Z_STATS_V2, "w") as f:
        json.dump(z_stats, f, indent=2)
    print(f"Wrote {Z_STATS_V2}")

    stats = {
        "source_splits": str(SRC_DIR),
        "output_splits": str(OUT_DIR),
        "random_seed_preserved_from_v1": RANDOM_SEED,
        "nutrition_cols_v2": NUTRI_COLS_V2,
        "extra_cols_added": EXTRA_NUTRI_COLS,
        "train_rows": len(train),
        "val_rows": len(val),
        "test_rows": len(test),
        "note": "Same products as data/mtl; only 3 extra z-scored nutrition features added.",
    }
    with open(OUT_DIR / "preprocessing_stats_v2.json", "w") as f:
        json.dump(stats, f, indent=2)
    print("Done — v2 dataset ready at data/mtl_v2/")


if False:  # bundled submission — run `prepare_mtl_dataset_v2.py` from repo root instead
# if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create data/mtl_v2 from data/mtl + extra nutrition cols")
    parser.add_argument(
        "--from-scratch",
        action="store_true",
        help="Not supported — keeps v1 pipeline untouched; use default augment mode.",
    )
    args = parser.parse_args()
    main(from_scratch=args.from_scratch)

# ==============================================================================
# SOURCE MODULE: prepare_mtl_dataset_v3.py
# ==============================================================================
"""
Build data/mtl_v3 from data/mtl_v2 splits (unchanged row set) plus ingredient_count feature.

Does NOT modify data/mtl/*.csv or data/mtl_v2/*.csv.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

from prepare_mtl_dataset_v2 import NUTRI_COLS_V2

SRC_DIR = Path("data/mtl_v2")
OUT_DIR = Path("data/mtl_v3")
Z_STATS_V3 = Path("data/z_stats_v3.json")


def count_ingredients(text: str) -> int:
    """Count distinct ingredients from ingredient list text."""
    if not isinstance(text, str) or not text.strip():
        return 0
    # Remove parenthetical content (sub-ingredients)
    text = re.sub(r"\([^)]*\)", "", text)
    # Remove percentages
    text = re.sub(r"\d+\.?\d*\s*%", "", text)
    # Split on commas and semicolons
    parts = re.split(r"[,;]", text.lower())
    # Filter meaningful tokens
    count = 0
    for p in parts:
        p = re.sub(r"\s+", " ", p).strip()
        if len(p) >= 2 and not p.isdigit():
            count += 1
    return count


def add_ingredient_count(df: pd.DataFrame) -> pd.DataFrame:
    """Add ingredient_count column to dataframe."""
    out = df.copy()
    # Use clean_ingredients if available, else ingredients_text
    text_col = "clean_ingredients" if "clean_ingredients" in df.columns else "ingredients_text"
    out["ingredient_count"] = df[text_col].fillna("").apply(count_ingredients)
    return out


def zscore_ingredient_count(
    train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame, existing_stats: dict
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Z-score normalize ingredient_count using train statistics."""
    mean = float(train["ingredient_count"].mean())
    std = float(train["ingredient_count"].std() or 1.0)
    
    z_stats = existing_stats.copy()
    z_stats["ingredient_count"] = {"mean": mean, "std": std}
    
    for frame in (train, val, test):
        frame["ingredient_count_zscore"] = (frame["ingredient_count"] - mean) / std
    
    return train, val, test, z_stats


def main() -> None:
    if not SRC_DIR.exists():
        raise FileNotFoundError(f"Missing {SRC_DIR}. Run prepare_mtl_dataset_v2.py first.")

    # Load existing z_stats from v2
    z_stats_v2_path = Path("data/z_stats_v2.json")
    if not z_stats_v2_path.exists():
        raise FileNotFoundError(f"Missing {z_stats_v2_path}. Run prepare_mtl_dataset_v2.py first.")
    
    with open(z_stats_v2_path) as f:
        existing_stats = json.load(f)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # Load and augment splits
    splits: dict[str, pd.DataFrame] = {}
    for split in ("train", "val", "test"):
        path = SRC_DIR / f"{split}.csv"
        if not path.exists():
            raise FileNotFoundError(path)
        df = pd.read_csv(path)
        splits[split] = add_ingredient_count(df)
        print(f"{split}: {len(splits[split]):,} rows, ingredient_count range: "
              f"{splits[split]['ingredient_count'].min()}-{splits[split]['ingredient_count'].max()}")

    # Z-score normalize
    train, val, test, z_stats = zscore_ingredient_count(
        splits["train"], splits["val"], splits["test"], existing_stats
    )

    # Verify v2 columns unchanged
    for split_name, frame in [("train", train), ("val", val), ("test", test)]:
        src = pd.read_csv(SRC_DIR / f"{split_name}.csv")
        for col in NUTRI_COLS_V2:
            if col in src.columns and not frame[col].equals(src[col]):
                raise RuntimeError(f"{col} changed in {split_name} — aborting to protect v2 data integrity")

    # Save augmented data
    for split_name, frame in [("train", train), ("val", val), ("test", test)]:
        frame.to_csv(OUT_DIR / f"{split_name}.csv", index=False)
        print(f"Wrote {OUT_DIR / f'{split_name}.csv'}")

    # Save z_stats
    with open(Z_STATS_V3, "w") as f:
        json.dump(z_stats, f, indent=2)
    print(f"Wrote {Z_STATS_V3}")

    # Save preprocessing stats
    stats = {
        "source_splits": str(SRC_DIR),
        "output_splits": str(OUT_DIR),
        "added_features": ["ingredient_count", "ingredient_count_zscore"],
        "ingredient_count_stats": {
            "train_mean": round(train["ingredient_count"].mean(), 2),
            "train_std": round(train["ingredient_count"].std(), 2),
            "train_median": int(train["ingredient_count"].median()),
            "train_min": int(train["ingredient_count"].min()),
            "train_max": int(train["ingredient_count"].max()),
        },
        "train_rows": len(train),
        "val_rows": len(val),
        "test_rows": len(test),
        "note": "Same products as data/mtl_v2; added ingredient_count feature.",
    }
    with open(OUT_DIR / "preprocessing_stats_v3.json", "w") as f:
        json.dump(stats, f, indent=2)
    
    print(f"\nIngredient count stats (train):")
    print(f"  Mean: {stats['ingredient_count_stats']['train_mean']:.2f}")
    print(f"  Std:  {stats['ingredient_count_stats']['train_std']:.2f}")
    print(f"  Range: {stats['ingredient_count_stats']['train_min']} - {stats['ingredient_count_stats']['train_max']}")
    print("\nDone — v3 dataset ready at data/mtl_v3/")


if False:  # bundled submission — run `prepare_mtl_dataset_v3.py` from repo root instead
# if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create data/mtl_v3 from data/mtl_v2 + ingredient count")
    args = parser.parse_args()
    main()

# ==============================================================================
# SOURCE MODULE: train_stage1_category.py
# ==============================================================================
import json
import os
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics import accuracy_score
from sklearn.neural_network import MLPClassifier

ENCODER_NAME = "all-mpnet-base-v2"
MLP_HIDDEN = (1024, 512, 256)
RESULTS_PATH = Path("results/stage1_results.json")
MODEL_PATH = Path("models/stage1_category_mlp.pkl")
ENCODER_META_PATH = Path("models/stage1_encoder.json")
CLUSTER_CONFIG_PATH = Path("data/ingredient_cluster_config.json")
INPUT_FIELD = "stage1_text"


def load_num_clusters() -> int:
    if CLUSTER_CONFIG_PATH.exists():
        with open(CLUSTER_CONFIG_PATH) as f:
            return int(json.load(f)["n_clusters"])
    return 30


def top_k_accuracy(probs: np.ndarray, y_true: np.ndarray, k: int) -> float:
    top_k = np.argsort(-probs, axis=1)[:, :k]
    hits = [y_true[i] in top_k[i] for i in range(len(y_true))]
    return float(np.mean(hits))


def analyze_patterns(df: pd.DataFrame, probs: np.ndarray, split_name: str) -> dict:
    y_true = df["cluster_id"].values
    y_pred = probs.argmax(axis=1)

    cluster_stats = []
    for cluster_id, group_idx in df.groupby("cluster_id").groups.items():
        idx = list(group_idx)
        labels = y_true[idx]
        preds = y_pred[idx]
        acc = float((labels == preds).mean())
        cluster_stats.append(
            {
                "cluster_id": int(cluster_id),
                "count": len(idx),
                "accuracy": round(acc, 4),
                "example_categories": (
                    df.loc[idx, "main_category_en"].value_counts().head(3).index.tolist()
                ),
                "example_packaging": (
                    df.loc[idx, "clean_packaging"].value_counts().head(2).index.tolist()
                ),
            }
        )

    cluster_stats.sort(key=lambda x: x["count"], reverse=True)
    return {
        "split": split_name,
        "top1_accuracy": round(accuracy_score(y_true, y_pred), 4),
        "top3_accuracy": round(top_k_accuracy(probs, y_true, 3), 4),
        "top5_accuracy": round(top_k_accuracy(probs, y_true, 5), 4),
        "mean_max_probability": round(float(probs.max(axis=1).mean()), 4),
        "mean_entropy": round(
            float((-(probs * np.log(probs + 1e-12)).sum(axis=1)).mean()), 4
        ),
        "largest_clusters": cluster_stats[:8],
        "best_clusters": sorted(cluster_stats, key=lambda x: x["accuracy"], reverse=True)[:5],
        "worst_clusters": sorted(cluster_stats, key=lambda x: x["accuracy"])[:5],
    }


def evaluate_split(
    clf: MLPClassifier, encoder: SentenceTransformer, df: pd.DataFrame, split_name: str
) -> tuple[dict, np.ndarray]:
    texts = df[INPUT_FIELD].fillna("").tolist()
    X = encoder.encode(texts, batch_size=64, show_progress_bar=True)
    probs = clf.predict_proba(X)
    return analyze_patterns(df, probs, split_name), probs


def main() -> None:
    print("Stage 1: ingredients + packaging -> cluster soft probabilities")
    train_df = pd.read_csv("data/mtl/train.csv")
    val_df = pd.read_csv("data/mtl/val.csv")
    test_df = pd.read_csv("data/mtl/test.csv")

    print(f"Train: {len(train_df):,} | Val: {len(val_df):,} | Test: {len(test_df):,}")

    encoder = SentenceTransformer(ENCODER_NAME)

    print("Encoding training texts...")
    t0 = time.perf_counter()
    X_train = encoder.encode(
        train_df[INPUT_FIELD].fillna("").tolist(), batch_size=64, show_progress_bar=True
    )
    y_train = train_df["cluster_id"].values

    print("Training MLP classifier...")
    clf = MLPClassifier(
        hidden_layer_sizes=MLP_HIDDEN,
        max_iter=400,
        random_state=42,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=15,
        verbose=True,
    )
    clf.fit(X_train, y_train)
    train_time = time.perf_counter() - t0

    val_metrics, val_probs = evaluate_split(clf, encoder, val_df, "validation")
    test_metrics, test_probs = evaluate_split(clf, encoder, test_df, "test")

    print("\n=== Stage 1 Results (ingredients + packaging) ===")
    print(
        f"Validation Top-1: {val_metrics['top1_accuracy'] * 100:.2f}% | "
        f"Top-3: {val_metrics['top3_accuracy'] * 100:.2f}% | "
        f"Top-5: {val_metrics['top5_accuracy'] * 100:.2f}%"
    )
    print(
        f"Test       Top-1: {test_metrics['top1_accuracy'] * 100:.2f}% | "
        f"Top-3: {test_metrics['top3_accuracy'] * 100:.2f}% | "
        f"Top-5: {test_metrics['top5_accuracy'] * 100:.2f}%"
    )

    os.makedirs("models", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    joblib.dump({"classifier": clf, "encoder_name": ENCODER_NAME}, MODEL_PATH)
    with open(ENCODER_META_PATH, "w") as f:
        json.dump(
            {
                "encoder": ENCODER_NAME,
                "mlp_hidden": MLP_HIDDEN,
                "num_clusters": int(clf.n_outputs_),
                "input_field": INPUT_FIELD,
            },
            f,
            indent=2,
        )

    print("\nInjecting soft probabilities...")
    _, train_probs = evaluate_split(clf, encoder, train_df, "train")
    for frame, probs in (
        (train_df, train_probs),
        (val_df, val_probs),
        (test_df, test_probs),
    ):
        frame["soft_probs"] = [json.dumps(p.tolist()) for p in probs]

    train_df.to_csv("data/mtl/train.csv", index=False)
    val_df.to_csv("data/mtl/val.csv", index=False)
    test_df.to_csv("data/mtl/test.csv", index=False)

    results = {
        "model": "Stage 1 Category Predictor (ingredients + packaging)",
        "encoder": ENCODER_NAME,
        "input": "stage1_text = ingredients + packaging",
        "classifier": f"MLP {MLP_HIDDEN}",
        "target": f"{load_num_clusters()} ingredient+packaging clusters",
        "training_rows": len(train_df),
        "training_time_seconds": round(train_time, 2),
        "validation_metrics": val_metrics,
        "test_metrics": test_metrics,
    }
    with open(RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=2)

    print(f"Saved model -> {MODEL_PATH}")
    print(f"Saved results -> {RESULTS_PATH}")


if False:  # bundled submission — run `train_stage1_category.py` from repo root instead
# if __name__ == "__main__":
    main()

# ==============================================================================
# SOURCE MODULE: train_stage2_xgboost.py
# ==============================================================================
"""
Stage 2: Eco-score prediction (XGBoost + CORAL ordinal + structured features).

Inference inputs:
  - stage1_text  (ingredients + packaging)
  - soft_probs   (30-dim Stage 1 cluster probabilities)
  - clean_packaging, labels_en, nutrition z-scores (structured; labels may be empty)

Train-only teacher:
  - nutriscore_grade (sample-weight boost only; not a prediction-time feature)

Stage 1 connection:
  1. Stage 1 encodes stage1_text -> MPNet embedding -> MLP -> soft_probs
  2. soft_probs are saved in data/mtl/*.csv (or injected before this script runs)
  3. Stage 2 concatenates TF-IDF + soft_probs + structured tabular features -> XGBoost
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.sparse import csr_matrix, hstack
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.neural_network import MLPClassifier

ECO = ["a", "b", "c", "d", "e"]
NUTRI = ["a", "b", "c", "d", "e"]
TIER = ["good", "mid", "bad"]
ECO2ID = {g: i for i, g in enumerate(ECO)}
TIER2ID = {t: i for i, t in enumerate(TIER)}

DATA_DIR = Path("data/mtl")
MODEL_PATH = Path("models/stage2_xgboost_eco.pkl")
RESULTS_PATH = Path("results/stage2_xgboost_results.json")
STAGE1_MODEL_PATH = Path("models/stage1_category_mlp.pkl")
PLOT_5 = Path("plots/confusion_matrix.png")
PLOT_3 = Path("plots/confusion_matrix_3tier.png")

NUTRI_TEACHER_BLEND = 0.12  # sample-weight boost from P(eco|nutri), train only
NUM_THRESHOLDS = len(ECO) - 1
TOP_PACKAGING_TOKENS = 80
TOP_CATEGORY_BUCKETS = 120
TOP_LABEL_TAGS = 20
NUTRITION_COLS = [
    "energy-kcal_100g",
    "proteins_100g",
    "fat_100g",
    "carbohydrates_100g",
]
ECO_RELEVANT_LABEL_HINTS = (
    "organic",
    "bio",
    "palm",
    "vegan",
    "vegetarian",
    "agriculture",
    "french meat",
    "made in france",
    "no preservatives",
    "no colorings",
    "no gluten",
    "no added sugar",
    "fair trade",
    "rainforest",
    "sustainable",
    "recycl",
)


def to_tier(grade: str) -> str:
    if grade in ("a", "b"):
        return "good"
    if grade == "c":
        return "mid"
    return "bad"


def adjacent_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true.astype(int) - y_pred.astype(int)) <= 1))


def soft_matrix(df: pd.DataFrame) -> np.ndarray:
    return np.stack(df["soft_probs"].apply(json.loads).values)


def _split_tokens(text: str) -> list[str]:
    if not isinstance(text, str) or not text.strip():
        return []
    return [t.strip().lower() for t in text.split(",") if t.strip()]


def build_label_vocab(train_df: pd.DataFrame, top_n: int = TOP_LABEL_TAGS) -> list[str]:
    counts: dict[str, int] = {}
    for raw in train_df["labels_en"].fillna(""):
        for tag in _split_tokens(str(raw).replace(";", ",")):
            if len(tag) <= 2:
                continue
            if any(h in tag for h in ECO_RELEVANT_LABEL_HINTS):
                counts[tag] = counts.get(tag, 0) + 1
    if len(counts) < 8:
        counts = {}
        for raw in train_df["labels_en"].fillna(""):
            for tag in _split_tokens(str(raw).replace(";", ",")):
                if len(tag) > 2 and tag not in {"green dot", "triman", "nutriscore"}:
                    counts[tag] = counts.get(tag, 0) + 1
    return [t for t, _ in sorted(counts.items(), key=lambda x: -x[1])[:top_n]]


def labels_to_multi_hot(raw: str, vocab: list[str]) -> list[float]:
    present = set(_split_tokens(str(raw).replace(";", ",")))
    return [1.0 if tag in present else 0.0 for tag in vocab]


class StructuredFeatureEncoder:
    """Fit on train only: packaging tokens, category buckets, label vocab, nutrition fill."""

    def __init__(self) -> None:
        self.packaging_vocab: list[str] = []
        self.category_vocab: list[str] = []
        self.label_vocab: list[str] = []
        self.nutrition_fill: np.ndarray = np.zeros(len(NUTRITION_COLS), dtype=np.float32)

    def fit(self, train_df: pd.DataFrame) -> "StructuredFeatureEncoder":
        pkg_counts: dict[str, int] = {}
        for raw in train_df["clean_packaging"].fillna(""):
            for tok in _split_tokens(str(raw)):
                pkg_counts[tok] = pkg_counts.get(tok, 0) + 1
        self.packaging_vocab = [
            t for t, _ in sorted(pkg_counts.items(), key=lambda x: -x[1])[:TOP_PACKAGING_TOKENS]
        ]

        cat_counts = train_df["main_category_en"].fillna("unknown").astype(str).str.lower()
        cat_counts = cat_counts.value_counts()
        self.category_vocab = cat_counts.head(TOP_CATEGORY_BUCKETS).index.tolist()

        self.label_vocab = build_label_vocab(train_df)
        self.nutrition_fill = (
            train_df[NUTRITION_COLS].apply(pd.to_numeric, errors="coerce").median().fillna(0.0).values.astype(np.float32)
        )
        return self

    def transform(self, df: pd.DataFrame) -> csr_matrix:
        n = len(df)
        blocks: list[np.ndarray | csr_matrix] = []

        pkg_mat = np.zeros((n, len(self.packaging_vocab)), dtype=np.float32)
        for i, raw in enumerate(df["clean_packaging"].fillna("")):
            present = set(_split_tokens(str(raw)))
            for j, tok in enumerate(self.packaging_vocab):
                if tok in present:
                    pkg_mat[i, j] = 1.0
        blocks.append(pkg_mat)

        cat_mat = np.zeros((n, len(self.category_vocab)), dtype=np.float32)
        cats = df["main_category_en"].fillna("unknown").astype(str).str.lower()
        cat_index = {c: j for j, c in enumerate(self.category_vocab)}
        for i, cat in enumerate(cats):
            if cat in cat_index:
                cat_mat[i, cat_index[cat]] = 1.0
        blocks.append(cat_mat)

        label_mat = np.stack(
            df["labels_en"].fillna("").apply(lambda x: labels_to_multi_hot(x, self.label_vocab)).values
        ).astype(np.float32)
        blocks.append(label_mat)

        nutrition = df[NUTRITION_COLS].apply(pd.to_numeric, errors="coerce").fillna(
            dict(zip(NUTRITION_COLS, self.nutrition_fill))
        )
        blocks.append(nutrition.values.astype(np.float32))

        dense = np.hstack(blocks)
        return csr_matrix(dense)

    def feature_dim(self) -> int:
        return (
            len(self.packaging_vocab)
            + len(self.category_vocab)
            + len(self.label_vocab)
            + len(NUTRITION_COLS)
        )

    def summary(self) -> dict:
        return {
            "packaging_tokens": len(self.packaging_vocab),
            "category_buckets": len(self.category_vocab),
            "label_tags": len(self.label_vocab),
            "nutrition_cols": NUTRITION_COLS,
            "total_structured_dim": self.feature_dim(),
        }


def build_tfidf_features(
    train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame
) -> tuple:
    word = TfidfVectorizer(
        max_features=80_000, ngram_range=(1, 2), min_df=2, sublinear_tf=True
    )
    char = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        max_features=40_000,
        min_df=3,
        sublinear_tf=True,
    )

    tr_text = train["stage1_text"].fillna("")
    va_text = val["stage1_text"].fillna("")
    te_text = test["stage1_text"].fillna("")

    Wtr = word.fit_transform(tr_text)
    Wva = word.transform(va_text)
    Wte = word.transform(te_text)
    Ctr = char.fit_transform(tr_text)
    Cva = char.transform(va_text)
    Cte = char.transform(te_text)

    Str, Sva, Ste = (
        csr_matrix(soft_matrix(train)),
        csr_matrix(soft_matrix(val)),
        csr_matrix(soft_matrix(test)),
    )

    Xtr = hstack([Wtr, Ctr, Str])
    Xva = hstack([Wva, Cva, Sva])
    Xte = hstack([Wte, Cte, Ste])
    vectorizers = {"word": word, "char": char}
    return vectorizers, Xtr, Xva, Xte


def build_all_features(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    use_structured: bool = True,
) -> tuple[dict, csr_matrix, csr_matrix, csr_matrix, StructuredFeatureEncoder | None]:
    vectorizers, Xtr, Xva, Xte = build_tfidf_features(train, val, test)
    structured_encoder = None
    if use_structured:
        structured_encoder = StructuredFeatureEncoder().fit(train)
        Str_tr = structured_encoder.transform(train)
        Str_va = structured_encoder.transform(val)
        Str_te = structured_encoder.transform(test)
        Xtr = hstack([Xtr, Str_tr])
        Xva = hstack([Xva, Str_va])
        Xte = hstack([Xte, Str_te])
    vectorizers["structured_encoder"] = structured_encoder
    return vectorizers, Xtr, Xva, Xte, structured_encoder


def inject_stage1_soft_probs() -> None:
    if not STAGE1_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Stage 1 model not found at {STAGE1_MODEL_PATH}. Run train_stage1_category.py first."
        )

    bundle = joblib.load(STAGE1_MODEL_PATH)
    clf: MLPClassifier = bundle["classifier"]
    encoder = SentenceTransformer(bundle["encoder_name"])

    for split in ("train", "val", "test"):
        path = DATA_DIR / f"{split}.csv"
        df = pd.read_csv(path)
        texts = df["stage1_text"].fillna("").tolist()
        X = encoder.encode(texts, batch_size=64, show_progress_bar=True)
        probs = clf.predict_proba(X)
        df["soft_probs"] = [json.dumps(p.tolist()) for p in probs]
        df.to_csv(path, index=False)
        print(f"  Injected soft_probs -> {path} ({len(df):,} rows)")


def ensure_preprocessing() -> dict:
    """Verify / fix Stage 2 prerequisites."""
    stats: dict = {}
    for split in ("train", "val", "test"):
        path = DATA_DIR / f"{split}.csv"
        if not path.exists():
            raise FileNotFoundError(f"Missing {path}. Run prepare_mtl_dataset.py first.")
        df = pd.read_csv(path)
        stats[f"{split}_rows"] = len(df)

    train = pd.read_csv(DATA_DIR / "train.csv")
    needs_soft = "soft_probs" not in train.columns or train["soft_probs"].isna().any()
    if needs_soft:
        print("soft_probs missing — running Stage 1 injection...")
        inject_stage1_soft_probs()
        stats["stage1_injection"] = "ran"
    else:
        stats["stage1_injection"] = "already_present"

    # Basic text sanity
    for split in ("train", "val", "test"):
        df = pd.read_csv(DATA_DIR / f"{split}.csv")
        bad = df["stage1_text"].fillna("").str.len() < 5
        if bad.any():
            print(f"  Dropping {bad.sum()} rows with empty stage1_text in {split}")
            df = df.loc[~bad].reset_index(drop=True)
            df.to_csv(DATA_DIR / f"{split}.csv", index=False)

    train = pd.read_csv(DATA_DIR / "train.csv")
    stats["train_with_nutriscore"] = int(train["nutriscore_grade"].notna().sum())
    stats["soft_prob_dim"] = len(json.loads(train["soft_probs"].iloc[0]))
    return stats


def eco_sample_weights(y_eco: np.ndarray) -> np.ndarray:
    counts = np.bincount(y_eco, minlength=len(ECO))
    counts = np.maximum(counts, 1)
    w = 1.0 / np.sqrt(counts[y_eco])
    return w / w.mean()


def nutri_teacher_weights(
    y_nutri: np.ndarray, y_eco: np.ndarray, blend: float = NUTRI_TEACHER_BLEND
) -> np.ndarray:
    """
    Train-only: upweight rows where eco grade is typical for that nutriscore.
    P(eco|nutri) is computed on train split only.
    """
    cond = np.ones((len(NUTRI), len(ECO)), dtype=np.float32)
    for i, nutri in enumerate(NUTRI):
        mask = y_nutri == i
        if mask.sum() == 0:
            continue
        counts = np.bincount(y_eco[mask], minlength=len(ECO)).astype(np.float32)
        cond[i] = (counts + 1.0) / (counts.sum() + len(ECO))

    nutri_idx = y_nutri.astype(int)
    eco_idx = y_eco.astype(int)
    alignment = cond[nutri_idx, eco_idx]
    return 1.0 + blend * alignment


def coral_targets(y: np.ndarray) -> np.ndarray:
    """y: [N] int 0..4 -> [N, 4] binary thresholds P(y > k)."""
    thresholds = np.arange(NUM_THRESHOLDS)
    return (y[:, None] > thresholds[None, :]).astype(np.float32)


def coral_rank_to_class_probs(rank_probs: np.ndarray) -> np.ndarray:
    """rank_probs: [N, 4] P(y>k) -> [N, 5] class probabilities."""
    ones = np.ones((rank_probs.shape[0], 1), dtype=np.float32)
    zeros = np.zeros((rank_probs.shape[0], 1), dtype=np.float32)
    p_ge = np.concatenate([ones, rank_probs, zeros], axis=1)
    class_probs = p_ge[:, :-1] - p_ge[:, 1:]
    class_probs = np.clip(class_probs, 1e-6, None)
    class_probs /= class_probs.sum(axis=1, keepdims=True)
    return class_probs


def make_xgb_binary() -> xgb.XGBClassifier:
    return xgb.XGBClassifier(
        objective="binary:logistic",
        n_estimators=180,
        max_depth=6,
        learning_rate=0.08,
        subsample=0.85,
        colsample_bytree=0.75,
        reg_lambda=1.0,
        min_child_weight=3,
        tree_method="hist",
        n_jobs=-1,
        random_state=42,
        eval_metric="logloss",
        early_stopping_rounds=25,
    )


def make_xgb_multiclass(num_class: int) -> xgb.XGBClassifier:
    return xgb.XGBClassifier(
        objective="multi:softprob",
        num_class=num_class,
        n_estimators=200,
        max_depth=6,
        learning_rate=0.08,
        subsample=0.85,
        colsample_bytree=0.75,
        reg_lambda=1.0,
        min_child_weight=3,
        tree_method="hist",
        n_jobs=-1,
        random_state=42,
        eval_metric="mlogloss",
        early_stopping_rounds=25,
    )


def train_coral_models(
    Xtr,
    y_eco: np.ndarray,
    sample_weight: np.ndarray,
    Xva=None,
    y_va: np.ndarray | None = None,
) -> list[xgb.XGBClassifier]:
    models: list[xgb.XGBClassifier] = []
    y_bin = coral_targets(y_eco)
    for k in range(NUM_THRESHOLDS):
        print(f"  CORAL threshold {k+1}/{NUM_THRESHOLDS} (y > {k})...")
        clf = make_xgb_binary()
        y_k = y_bin[:, k]
        if Xva is not None and y_va is not None:
            y_va_k = coral_targets(y_va)[:, k]
            clf.fit(
                Xtr,
                y_k,
                sample_weight=sample_weight,
                eval_set=[(Xva, y_va_k)],
                verbose=False,
            )
        else:
            clf.fit(Xtr, y_k, sample_weight=sample_weight, verbose=False)
        models.append(clf)
    return models


def predict_coral(models: list[xgb.XGBClassifier], X) -> tuple[np.ndarray, np.ndarray]:
    rank_probs = np.column_stack([m.predict_proba(X)[:, 1] for m in models])
    class_probs = coral_rank_to_class_probs(rank_probs)
    pred_ids = class_probs.argmax(axis=1)
    return pred_ids, class_probs


def ensemble_eco_probs(
    coral_probs: np.ndarray, multiclass_probs: np.ndarray, coral_weight: float
) -> np.ndarray:
    blended = coral_weight * coral_probs + (1.0 - coral_weight) * multiclass_probs
    blended = np.clip(blended, 1e-6, None)
    blended /= blended.sum(axis=1, keepdims=True)
    return blended


def tune_ensemble_weight(
    coral_probs_val: np.ndarray,
    multi_probs_val: np.ndarray,
    y_val: np.ndarray,
) -> float:
    best_w, best_acc = 0.35, 0.0
    for w in np.arange(0.15, 0.75, 0.05):
        pred = ensemble_eco_probs(coral_probs_val, multi_probs_val, w).argmax(axis=1)
        acc = accuracy_score(y_val, pred)
        if acc > best_acc:
            best_acc, best_w = acc, float(w)
    return best_w


def plot_cm(cm: np.ndarray, labels: list[str], title: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=range(len(labels)),
        yticks=range(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        ylabel="True",
        xlabel="Predicted",
        title=title,
    )
    thresh = cm.max() / 2 if cm.max() else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def per_class_dict(report: dict, labels: list[str]) -> dict:
    return {
        lbl: {
            "precision": round(report[lbl]["precision"], 4),
            "recall": round(report[lbl]["recall"], 4),
            "f1": round(report[lbl]["f1-score"], 4),
            "support": int(report[lbl]["support"]),
        }
        for lbl in labels
    }


def evaluate_eco_model(
    coral_models: list[xgb.XGBClassifier],
    eco_multi: xgb.XGBClassifier,
    coral_weight: float,
    X,
    y_eco: np.ndarray,
    y_labels: np.ndarray,
) -> dict:
    _, coral_probs = predict_coral(coral_models, X)
    multi_probs = eco_multi.predict_proba(X)
    final_probs = ensemble_eco_probs(coral_probs, multi_probs, coral_weight)
    pred_ids = final_probs.argmax(axis=1)
    pred = np.array([ECO[i] for i in pred_ids])
    report = classification_report(y_labels, pred, labels=ECO, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_labels, pred, labels=ECO)
    return {
        "accuracy": round(float(accuracy_score(y_labels, pred)), 4),
        "adjacent_accuracy": round(float(adjacent_accuracy(y_eco, pred_ids)), 4),
        "macro_f1": round(float(f1_score(y_labels, pred, labels=ECO, average="macro", zero_division=0)), 4),
        "weighted_f1": round(
            float(f1_score(y_labels, pred, labels=ECO, average="weighted", zero_division=0)), 4
        ),
        "per_class": per_class_dict(report, ECO),
        "confusion_matrix": {"labels": [g.upper() for g in ECO], "matrix": cm.tolist()},
    }


def train_eco_stack(
    Xtr,
    Xva,
    ytr_eco: np.ndarray,
    yva_eco: np.ndarray,
    ytr_nutri: np.ndarray,
    yva_nutri: np.ndarray,
    sw_eco: np.ndarray,
) -> tuple[list[xgb.XGBClassifier], xgb.XGBClassifier, float, xgb.XGBClassifier, float]:
    print("Training nutriscore teacher (train-only)...")
    nutri_teacher = make_xgb_multiclass(len(NUTRI))
    nutri_teacher.fit(
        Xtr,
        ytr_nutri,
        sample_weight=eco_sample_weights(ytr_nutri),
        eval_set=[(Xva, yva_nutri)],
        verbose=False,
    )
    nutri_val_acc = accuracy_score(yva_nutri, nutri_teacher.predict(Xva))
    print(f"  Nutriscore teacher val accuracy: {nutri_val_acc*100:.2f}% (not used at prediction)")

    print("Training 5-class CORAL ordinal XGBoost...")
    coral_models = train_coral_models(Xtr, ytr_eco, sw_eco, Xva, yva_eco)
    _, coral_probs_val = predict_coral(coral_models, Xva)

    print("Training 5-class multiclass XGBoost (ensemble partner)...")
    eco_multi = make_xgb_multiclass(len(ECO))
    eco_multi.fit(
        Xtr,
        ytr_eco,
        sample_weight=sw_eco,
        eval_set=[(Xva, yva_eco)],
        verbose=False,
    )
    multi_probs_val = eco_multi.predict_proba(Xva)
    coral_weight = tune_ensemble_weight(coral_probs_val, multi_probs_val, yva_eco)
    print(f"  Ensemble weight (CORAL): {coral_weight:.2f}")
    return coral_models, eco_multi, coral_weight, nutri_teacher, nutri_val_acc


def main() -> None:
    t0 = time.perf_counter()
    print("=== Stage 2: XGBoost + CORAL + structured features ===\n")

    prep_stats = ensure_preprocessing()
    print(f"Preprocessing OK: {prep_stats}\n")

    train = pd.read_csv(DATA_DIR / "train.csv")
    val = pd.read_csv(DATA_DIR / "val.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")

    ytr_eco = np.array([ECO2ID[g] for g in train["environmental_score_grade"]])
    yva_eco = np.array([ECO2ID[g] for g in val["environmental_score_grade"]])
    yte_eco = np.array([ECO2ID[g] for g in test["environmental_score_grade"]])

    ytr_nutri = np.array([ECO2ID[g] for g in train["nutriscore_grade"]])
    yva_nutri = np.array([ECO2ID[g] for g in val["nutriscore_grade"]])

    ytr3 = np.array([TIER2ID[to_tier(g)] for g in train["environmental_score_grade"]])
    yte3 = np.array([TIER2ID[to_tier(g)] for g in test["environmental_score_grade"]])
    yte3_labels = np.array([to_tier(g) for g in test["environmental_score_grade"]])

    sw_eco = eco_sample_weights(ytr_eco) * nutri_teacher_weights(ytr_nutri, ytr_eco)
    sw_tier = eco_sample_weights(ytr3)

    print("Building BASELINE features (TF-IDF + soft_probs only)...")
    t_feat = time.perf_counter()
    baseline_vec, Xtr_base, Xva_base, Xte_base, _ = build_all_features(
        train, val, test, use_structured=False
    )
    print(
        f"  Baseline matrix: {Xtr_base.shape[0]:,} x {Xtr_base.shape[1]:,} "
        f"({time.perf_counter()-t_feat:.1f}s)"
    )

    print("\nBuilding ENHANCED features (+ packaging, category, labels, nutrition)...")
    t_feat = time.perf_counter()
    enhanced_vec, Xtr, Xva, Xte, structured_encoder = build_all_features(
        train, val, test, use_structured=True
    )
    print(
        f"  Enhanced matrix: {Xtr.shape[0]:,} x {Xtr.shape[1]:,} "
        f"({time.perf_counter()-t_feat:.1f}s)"
    )
    print(f"  Structured dims: {structured_encoder.summary() if structured_encoder else {}}")

    print("\n--- Training BASELINE stack ---")
    base_coral, base_multi, base_cw, base_nutri, base_nutri_acc = train_eco_stack(
        Xtr_base, Xva_base, ytr_eco, yva_eco, ytr_nutri, yva_nutri, sw_eco
    )
    baseline_val = evaluate_eco_model(
        base_coral, base_multi, base_cw, Xva_base, yva_eco, val["environmental_score_grade"].values
    )
    baseline_test = evaluate_eco_model(
        base_coral, base_multi, base_cw, Xte_base, yte_eco, test["environmental_score_grade"].values
    )

    print("\n--- Training ENHANCED stack ---")
    coral_models, eco_multi, coral_weight, nutri_teacher, nutri_val_acc = train_eco_stack(
        Xtr, Xva, ytr_eco, yva_eco, ytr_nutri, yva_nutri, sw_eco
    )
    enhanced_val = evaluate_eco_model(
        coral_models, eco_multi, coral_weight, Xva, yva_eco, val["environmental_score_grade"].values
    )
    enhanced_test = evaluate_eco_model(
        coral_models, eco_multi, coral_weight, Xte, yte_eco, test["environmental_score_grade"].values
    )

    # Final test predictions for plots / tier model (enhanced features)
    _, coral_probs_te = predict_coral(coral_models, Xte)
    multi_probs_te = eco_multi.predict_proba(Xte)
    final_probs_te = ensemble_eco_probs(coral_probs_te, multi_probs_te, coral_weight)
    pred5_ids = final_probs_te.argmax(axis=1)
    pred5 = np.array([ECO[i] for i in pred5_ids])
    yte_labels = test["environmental_score_grade"].values

    print("Training 3-tier XGBoost (Good/Mid/Bad) on enhanced features...")
    tier_clf = make_xgb_multiclass(len(TIER))
    tier_clf.fit(
        Xtr,
        ytr3,
        sample_weight=sw_tier,
        eval_set=[(Xva, np.array([TIER2ID[to_tier(g)] for g in val["environmental_score_grade"]]))],
        verbose=False,
    )
    pred3_ids = tier_clf.predict(Xte)
    pred3 = np.array([TIER[i] for i in pred3_ids])
    yte3_labels_arr = yte3_labels

    acc3 = accuracy_score(yte3_labels_arr, pred3)
    f13 = f1_score(yte3_labels_arr, pred3, labels=TIER, average="macro")
    report3 = classification_report(yte3_labels_arr, pred3, labels=TIER, output_dict=True)
    cm3 = confusion_matrix(yte3_labels_arr, pred3, labels=TIER)

    cm5 = np.array(enhanced_test["confusion_matrix"]["matrix"])
    plot_cm(cm5, [g.upper() for g in ECO], "Eco-Score 5-class Enhanced XGBoost (Test)", PLOT_5)
    plot_cm(cm3, ["Good(A-B)", "Mid(C)", "Bad(D-E)"], "Eco-Score 3-tier XGBoost (Test)", PLOT_3)

    training_time = time.perf_counter() - t0

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "vectorizers": enhanced_vec,
            "structured_encoder": structured_encoder,
            "coral_models": coral_models,
            "eco_multi": eco_multi,
            "coral_ensemble_weight": coral_weight,
            "tier_clf": tier_clf,
            "nutri_teacher": nutri_teacher,
            "eco_grades": ECO,
            "tier_labels": TIER,
            "inference_inputs": [
                "stage1_text",
                "soft_probs",
                "clean_packaging",
                "main_category_en",
                "labels_en",
                *NUTRITION_COLS,
            ],
            "train_only_teacher": "nutriscore_grade",
        },
        MODEL_PATH,
    )

    delta_acc = enhanced_test["accuracy"] - baseline_test["accuracy"]
    delta_adj = enhanced_test["adjacent_accuracy"] - baseline_test["adjacent_accuracy"]
    delta_f1 = enhanced_test["macro_f1"] - baseline_test["macro_f1"]

    results = {
        "model": "TF-IDF + soft_probs + structured tabular + CORAL XGBoost",
        "structured_features": structured_encoder.summary() if structured_encoder else {},
        "input_at_prediction": {
            "stage1_text": "ingredients + packaging (cleaned)",
            "soft_probs": "30-dim Stage 1 cluster probabilities",
            "clean_packaging": "multi-hot top packaging tokens",
            "main_category_en": "one-hot top category buckets",
            "labels_en": "multi-hot eco-relevant tags (empty vector if missing)",
            "nutrition": NUTRITION_COLS,
            "note": "nutriscore is NEVER an input at prediction time",
        },
        "comparison_baseline_vs_enhanced": {
            "baseline_features": "TF-IDF(word+char) + soft_probs",
            "enhanced_features": "baseline + packaging + category + labels + nutrition z-scores",
            "test_accuracy_gain": round(float(delta_acc), 4),
            "test_adjacent_accuracy_gain": round(float(delta_adj), 4),
            "test_macro_f1_gain": round(float(delta_f1), 4),
        },
        "baseline": {
            "val_metrics_5class": baseline_val,
            "test_metrics_5class": baseline_test,
            "nutriscore_teacher_val_accuracy": round(float(base_nutri_acc), 4),
        },
        "enhanced": {
            "val_metrics_5class": enhanced_val,
            "test_metrics_5class": enhanced_test,
            "test_metrics_3tier": {
                "definition": {"good": "A-B", "mid": "C", "bad": "D-E"},
                "accuracy": round(float(acc3), 4),
                "macro_f1": round(float(f13), 4),
                "per_class": per_class_dict(report3, TIER),
                "confusion_matrix": {"labels": ["GOOD", "MID", "BAD"], "matrix": cm3.tolist()},
            },
            "nutriscore_teacher_val_accuracy": round(float(nutri_val_acc), 4),
        },
        "train_only_teacher": {
            "nutriscore_grade": "sample-weight boost via P(eco|nutri); not a prediction feature",
        },
        "ordinal_loss": "CORAL (4 binary threshold models) + multiclass XGBoost ensemble",
        "ensemble": {
            "coral_weight": round(float(coral_weight), 3),
            "multiclass_weight": round(float(1.0 - coral_weight), 3),
            "tuned_on": "validation split",
        },
        "preprocessing": prep_stats,
        "training_rows": int(len(train)),
        "feature_dims": {
            "baseline": int(Xtr_base.shape[1]),
            "enhanced": int(Xtr.shape[1]),
        },
        "training_time_seconds": round(training_time, 1),
        "training_time_minutes": round(training_time / 60, 1),
        "artifacts": {
            "model": str(MODEL_PATH),
            "plot_5class": str(PLOT_5),
            "plot_3tier": str(PLOT_3),
        },
        # Backward-compatible top-level test metrics (enhanced model)
        "test_metrics_5class": enhanced_test,
        "test_metrics_3tier": {
            "definition": {"good": "A-B", "mid": "C", "bad": "D-E"},
            "accuracy": round(float(acc3), 4),
            "macro_f1": round(float(f13), 4),
            "per_class": per_class_dict(report3, TIER),
        },
        "confusion_matrix_5class": enhanced_test["confusion_matrix"],
        "confusion_matrix_3tier": {
            "labels": ["GOOD", "MID", "BAD"],
            "matrix": cm3.tolist(),
        },
    }

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=2)

    print("\n=== VALIDATION RESULTS (5-class) ===")
    print(f"Baseline  accuracy: {baseline_val['accuracy']*100:.2f}% | adj {baseline_val['adjacent_accuracy']*100:.2f}% | F1 {baseline_val['macro_f1']:.4f}")
    print(f"Enhanced  accuracy: {enhanced_val['accuracy']*100:.2f}% | adj {enhanced_val['adjacent_accuracy']*100:.2f}% | F1 {enhanced_val['macro_f1']:.4f}")

    print("\n=== TEST RESULTS (5-class) ===")
    print(f"Baseline  accuracy: {baseline_test['accuracy']*100:.2f}% | adj {baseline_test['adjacent_accuracy']*100:.2f}% | F1 {baseline_test['macro_f1']:.4f}")
    print(f"Enhanced  accuracy: {enhanced_test['accuracy']*100:.2f}% | adj {enhanced_test['adjacent_accuracy']*100:.2f}% | F1 {enhanced_test['macro_f1']:.4f}")
    print(f"Gain      accuracy: {delta_acc*100:+.2f} pp | adj {delta_adj*100:+.2f} pp | F1 {delta_f1:+.4f}")

    print("\n=== TEST per-class F1 (enhanced) ===")
    for g in ECO:
        pc = enhanced_test["per_class"][g]
        print(f"  {g.upper()}: P={pc['precision']:.3f} R={pc['recall']:.3f} F1={pc['f1']:.3f} (n={pc['support']})")

    print(f"\n3-tier test accuracy: {acc3*100:.2f}% | macro F1: {f13:.4f}")
    print(f"Training time       : {training_time/60:.1f} min")
    print(f"Saved model         : {MODEL_PATH}")
    print(f"Saved results       : {RESULTS_PATH}")


if False:  # bundled submission — run `train_stage2_xgboost.py` from repo root instead
# if __name__ == "__main__":
    main()

# ==============================================================================
# SOURCE MODULE: train_stage2_xgboost_v2.py
# ==============================================================================
"""
Stage 2 v2 — isolated experiment pipeline.

Outputs (does NOT overwrite v1):
  - models/stage2_xgboost_eco_v2.pkl
  - results/stage2_xgboost_results_v2.json
  - plots/confusion_matrix_v2.png

Reads:
  - data/mtl_v2/*.csv
  - data/z_stats_v2.json

Improvements over v1:
  - 3 extra nutrition features (sugars, fiber, fruits-vegetables-legumes)
  - 3-way ensemble: CORAL + multiclass XGB + alternate XGB
  - Hierarchical tier→grade refinement (good: A/B, bad: D/E)
  - Temperature scaling on validation
  - Abstain flag when top-2 probability margin < threshold
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.optimize import minimize_scalar
from scipy.sparse import csr_matrix, hstack
from sentence_transformers import SentenceTransformer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.neural_network import MLPClassifier

from train_stage2_xgboost import (
    ECO,
    ECO2ID,
    NUTRI,
    TIER,
    TIER2ID,
    NUM_THRESHOLDS,
    TOP_CATEGORY_BUCKETS,
    TOP_LABEL_TAGS,
    TOP_PACKAGING_TOKENS,
    adjacent_accuracy,
    build_label_vocab,
    build_tfidf_features,
    coral_rank_to_class_probs,
    coral_targets,
    eco_sample_weights,
    ensemble_eco_probs,
    labels_to_multi_hot,
    make_xgb_binary,
    make_xgb_multiclass,
    nutri_teacher_weights,
    per_class_dict,
    plot_cm,
    predict_coral,
    soft_matrix,
    to_tier,
    train_coral_models,
    _split_tokens,
)

DATA_DIR = Path("data/mtl_v2")
MODEL_PATH = Path("models/stage2_xgboost_eco_v2.pkl")
RESULTS_PATH = Path("results/stage2_xgboost_results_v2.json")
STAGE1_MODEL_PATH = Path("models/stage1_category_mlp.pkl")
PLOT_5 = Path("plots/confusion_matrix_v2.png")
PLOT_3 = Path("plots/confusion_matrix_3tier_v2.png")

NUTRITION_COLS_V2 = [
    "energy-kcal_100g",
    "proteins_100g",
    "fat_100g",
    "carbohydrates_100g",
    "sugars_100g",
    "fiber_100g",
    "fruits-vegetables-legumes_100g",
]

ABSTAIN_MARGIN_THRESHOLD = 0.15
GOOD_GRADES = (0, 1)  # A, B
BAD_GRADES = (3, 4)   # D, E


class StructuredFeatureEncoderV2:
    """Same as v1 encoder but with extended nutrition columns."""

    def __init__(self) -> None:
        self.packaging_vocab: list[str] = []
        self.category_vocab: list[str] = []
        self.label_vocab: list[str] = []
        self.nutrition_fill = np.zeros(len(NUTRITION_COLS_V2), dtype=np.float32)

    def fit(self, train_df: pd.DataFrame) -> "StructuredFeatureEncoderV2":
        pkg_counts: dict[str, int] = {}
        for raw in train_df["clean_packaging"].fillna(""):
            for tok in _split_tokens(str(raw)):
                pkg_counts[tok] = pkg_counts.get(tok, 0) + 1
        self.packaging_vocab = [
            t for t, _ in sorted(pkg_counts.items(), key=lambda x: -x[1])[:TOP_PACKAGING_TOKENS]
        ]

        cat_counts = train_df["main_category_en"].fillna("unknown").astype(str).str.lower()
        self.category_vocab = cat_counts.value_counts().head(TOP_CATEGORY_BUCKETS).index.tolist()
        self.label_vocab = build_label_vocab(train_df)
        self.nutrition_fill = (
            train_df[NUTRITION_COLS_V2]
            .apply(pd.to_numeric, errors="coerce")
            .median()
            .fillna(0.0)
            .values.astype(np.float32)
        )
        return self

    def transform(self, df: pd.DataFrame) -> csr_matrix:
        n = len(df)
        blocks: list[np.ndarray] = []

        pkg_mat = np.zeros((n, len(self.packaging_vocab)), dtype=np.float32)
        for i, raw in enumerate(df["clean_packaging"].fillna("")):
            present = set(_split_tokens(str(raw)))
            for j, tok in enumerate(self.packaging_vocab):
                if tok in present:
                    pkg_mat[i, j] = 1.0
        blocks.append(pkg_mat)

        cat_mat = np.zeros((n, len(self.category_vocab)), dtype=np.float32)
        cats = df["main_category_en"].fillna("unknown").astype(str).str.lower()
        cat_index = {c: j for j, c in enumerate(self.category_vocab)}
        for i, cat in enumerate(cats):
            if cat in cat_index:
                cat_mat[i, cat_index[cat]] = 1.0
        blocks.append(cat_mat)

        label_mat = np.stack(
            df["labels_en"].fillna("").apply(lambda x: labels_to_multi_hot(x, self.label_vocab)).values
        ).astype(np.float32)
        blocks.append(label_mat)

        nutrition = df[NUTRITION_COLS_V2].apply(pd.to_numeric, errors="coerce").fillna(
            dict(zip(NUTRITION_COLS_V2, self.nutrition_fill))
        )
        blocks.append(nutrition.values.astype(np.float32))

        return csr_matrix(np.hstack(blocks))

    def summary(self) -> dict:
        return {
            "packaging_tokens": len(self.packaging_vocab),
            "category_buckets": len(self.category_vocab),
            "label_tags": len(self.label_vocab),
            "nutrition_cols": NUTRITION_COLS_V2,
            "total_structured_dim": (
                len(self.packaging_vocab)
                + len(self.category_vocab)
                + len(self.label_vocab)
                + len(NUTRITION_COLS_V2)
            ),
        }


def build_all_features_v2(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    use_structured: bool = True,
) -> tuple[dict, csr_matrix, csr_matrix, csr_matrix, StructuredFeatureEncoderV2 | None]:
    vectorizers, Xtr, Xva, Xte = build_tfidf_features(train, val, test)
    structured_encoder = None
    if use_structured:
        structured_encoder = StructuredFeatureEncoderV2().fit(train)
        Xtr = hstack([Xtr, structured_encoder.transform(train)])
        Xva = hstack([Xva, structured_encoder.transform(val)])
        Xte = hstack([Xte, structured_encoder.transform(test)])
    vectorizers["structured_encoder"] = structured_encoder
    return vectorizers, Xtr, Xva, Xte, structured_encoder


def inject_stage1_soft_probs_v2() -> None:
    if not STAGE1_MODEL_PATH.exists():
        raise FileNotFoundError(f"Stage 1 model not found at {STAGE1_MODEL_PATH}")

    bundle = joblib.load(STAGE1_MODEL_PATH)
    clf: MLPClassifier = bundle["classifier"]
    encoder = SentenceTransformer(bundle["encoder_name"])

    for split in ("train", "val", "test"):
        path = DATA_DIR / f"{split}.csv"
        df = pd.read_csv(path)
        texts = df["stage1_text"].fillna("").tolist()
        X = encoder.encode(texts, batch_size=64, show_progress_bar=True)
        probs = clf.predict_proba(X)
        df["soft_probs"] = [json.dumps(p.tolist()) for p in probs]
        df.to_csv(path, index=False)
        print(f"  Injected soft_probs -> {path} ({len(df):,} rows)")


def ensure_preprocessing_v2() -> dict:
    stats: dict = {}
    for split in ("train", "val", "test"):
        path = DATA_DIR / f"{split}.csv"
        if not path.exists():
            raise FileNotFoundError(
                f"Missing {path}. Run: python3 prepare_mtl_dataset_v2.py"
            )
        df = pd.read_csv(path)
        stats[f"{split}_rows"] = len(df)
        missing = [c for c in NUTRITION_COLS_V2 if c not in df.columns]
        if missing:
            raise ValueError(f"{split} missing columns: {missing}")

    train = pd.read_csv(DATA_DIR / "train.csv")
    if "soft_probs" not in train.columns or train["soft_probs"].isna().any():
        print("soft_probs missing in mtl_v2 — running Stage 1 injection...")
        inject_stage1_soft_probs_v2()
        stats["stage1_injection"] = "ran"
    else:
        stats["stage1_injection"] = "already_present"

    stats["soft_prob_dim"] = len(json.loads(train["soft_probs"].iloc[0]))
    stats["nutrition_cols"] = NUTRITION_COLS_V2
    return stats


def make_xgb_multiclass_alt(num_class: int) -> xgb.XGBClassifier:
    """Third ensemble member — same family, different hyperparameters."""
    return xgb.XGBClassifier(
        objective="multi:softprob",
        num_class=num_class,
        n_estimators=240,
        max_depth=8,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.65,
        reg_lambda=1.5,
        min_child_weight=2,
        tree_method="hist",
        n_jobs=-1,
        random_state=7,
        eval_metric="mlogloss",
        early_stopping_rounds=25,
    )


def softmax_rows(logits: np.ndarray) -> np.ndarray:
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    return exp / np.clip(exp.sum(axis=1, keepdims=True), 1e-12, None)


def apply_temperature(probs: np.ndarray, temperature: float) -> np.ndarray:
    logits = np.log(np.clip(probs, 1e-12, 1.0))
    scaled = softmax_rows(logits / max(temperature, 1e-6))
    return scaled


def fit_temperature(probs: np.ndarray, y: np.ndarray) -> float:
    logits = np.log(np.clip(probs, 1e-12, 1.0))

    def nll(temp: float) -> float:
        p = softmax_rows(logits / temp)
        return float(-np.mean(np.log(p[np.arange(len(y)), y] + 1e-12)))

    result = minimize_scalar(nll, bounds=(0.25, 4.0), method="bounded")
    return float(result.x)


def tune_three_way_weights(
    coral_probs: np.ndarray,
    multi_probs: np.ndarray,
    alt_probs: np.ndarray,
    y_val: np.ndarray,
) -> tuple[float, float, float]:
    best = (0.45, 0.30, 0.25)
    best_acc = 0.0
    for w_c in np.arange(0.30, 0.71, 0.05):
        for w_m in np.arange(0.15, 0.51, 0.05):
            w_a = 1.0 - w_c - w_m
            if w_a < 0.10:
                continue
            blended = w_c * coral_probs + w_m * multi_probs + w_a * alt_probs
            blended = np.clip(blended, 1e-6, None)
            blended /= blended.sum(axis=1, keepdims=True)
            acc = accuracy_score(y_val, blended.argmax(axis=1))
            if acc > best_acc:
                best_acc = acc
                best = (float(w_c), float(w_m), float(w_a))
    return best


def blend_three_way(
    coral_probs: np.ndarray,
    multi_probs: np.ndarray,
    alt_probs: np.ndarray,
    weights: tuple[float, float, float],
) -> np.ndarray:
    w_c, w_m, w_a = weights
    blended = w_c * coral_probs + w_m * multi_probs + w_a * alt_probs
    blended = np.clip(blended, 1e-6, None)
    blended /= blended.sum(axis=1, keepdims=True)
    return blended


def train_hierarchical_heads(
    Xtr,
    Xva,
    ytr_eco: np.ndarray,
    yva_eco: np.ndarray,
    sw_eco: np.ndarray,
) -> tuple[xgb.XGBClassifier | None, xgb.XGBClassifier | None]:
    good_mask = np.isin(ytr_eco, GOOD_GRADES)
    bad_mask = np.isin(ytr_eco, BAD_GRADES)

    good_head = None
    if good_mask.sum() > 100:
        y_good = (ytr_eco[good_mask] == ECO2ID["b"]).astype(int)
        sw_good = sw_eco[good_mask]
        good_head = make_xgb_binary()
        va_mask = np.isin(yva_eco, GOOD_GRADES)
        if va_mask.any():
            y_va_good = (yva_eco[va_mask] == ECO2ID["b"]).astype(int)
            good_head.fit(
                Xtr[good_mask],
                y_good,
                sample_weight=sw_good,
                eval_set=[(Xva[va_mask], y_va_good)],
                verbose=False,
            )
        else:
            good_head.fit(Xtr[good_mask], y_good, sample_weight=sw_good, verbose=False)
        print(f"  good_head (A vs B): trained on {good_mask.sum():,} rows")

    bad_head = None
    if bad_mask.sum() > 100:
        y_bad = (ytr_eco[bad_mask] == ECO2ID["e"]).astype(int)
        sw_bad = sw_eco[bad_mask]
        bad_head = make_xgb_binary()
        va_mask = np.isin(yva_eco, BAD_GRADES)
        if va_mask.any():
            y_va_bad = (yva_eco[va_mask] == ECO2ID["e"]).astype(int)
            bad_head.fit(
                Xtr[bad_mask],
                y_bad,
                sample_weight=sw_bad,
                eval_set=[(Xva[va_mask], y_va_bad)],
                verbose=False,
            )
        else:
            bad_head.fit(Xtr[bad_mask], y_bad, sample_weight=sw_bad, verbose=False)
        print(f"  bad_head (D vs E): trained on {bad_mask.sum():,} rows")

    return good_head, bad_head


def hierarchical_refine_probs(
    flat_probs: np.ndarray,
    tier_probs: np.ndarray,
    good_head: xgb.XGBClassifier | None,
    bad_head: xgb.XGBClassifier | None,
    X,
) -> np.ndarray:
    n = flat_probs.shape[0]
    hier = np.zeros_like(flat_probs)

    p_b_good = np.full(n, 0.5, dtype=np.float32)
    p_e_bad = np.full(n, 0.5, dtype=np.float32)
    if good_head is not None:
        p_b_good = good_head.predict_proba(X)[:, 1]
    if bad_head is not None:
        p_e_bad = bad_head.predict_proba(X)[:, 1]

    for i in range(n):
        tg, tm, tb = tier_probs[i]
        hier[i, 0] = tg * (1.0 - p_b_good[i])
        hier[i, 1] = tg * p_b_good[i]
        hier[i, 2] = tm
        hier[i, 3] = tb * (1.0 - p_e_bad[i])
        hier[i, 4] = tb * p_e_bad[i]
        s = hier[i].sum()
        if s > 0:
            hier[i] /= s
    return hier


def tune_hierarchical_weight(
    flat_probs: np.ndarray,
    hier_probs: np.ndarray,
    y_val: np.ndarray,
) -> float:
    best_w, best_acc = 0.25, 0.0
    for w in np.arange(0.0, 0.55, 0.05):
        blended = (1.0 - w) * flat_probs + w * hier_probs
        blended = np.clip(blended, 1e-6, None)
        blended /= blended.sum(axis=1, keepdims=True)
        acc = accuracy_score(y_val, blended.argmax(axis=1))
        if acc > best_acc:
            best_acc, best_w = acc, float(w)
    return best_w


def predict_v2(
    coral_models,
    eco_multi,
    eco_alt,
    tier_clf,
    good_head,
    bad_head,
    ensemble_weights: tuple[float, float, float],
    hier_weight: float,
    temperature: float,
    X,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    _, coral_probs = predict_coral(coral_models, X)
    multi_probs = eco_multi.predict_proba(X)
    alt_probs = eco_alt.predict_proba(X)
    flat = blend_three_way(coral_probs, multi_probs, alt_probs, ensemble_weights)

    tier_probs = tier_clf.predict_proba(X)
    hier = hierarchical_refine_probs(flat, tier_probs, good_head, bad_head, X)
    combined = (1.0 - hier_weight) * flat + hier_weight * hier
    combined = np.clip(combined, 1e-6, None)
    combined /= combined.sum(axis=1, keepdims=True)

    calibrated = apply_temperature(combined, temperature)
    pred_ids = calibrated.argmax(axis=1)
    margins = np.sort(calibrated, axis=1)[:, -1] - np.sort(calibrated, axis=1)[:, -2]
    low_conf = margins < ABSTAIN_MARGIN_THRESHOLD
    return pred_ids, calibrated, low_conf


def evaluate_v2(
    bundle_parts: dict,
    X,
    y_eco: np.ndarray,
    y_labels: np.ndarray,
) -> dict:
    pred_ids, probs, low_conf = predict_v2(
        bundle_parts["coral_models"],
        bundle_parts["eco_multi"],
        bundle_parts["eco_alt"],
        bundle_parts["tier_clf"],
        bundle_parts.get("good_head"),
        bundle_parts.get("bad_head"),
        bundle_parts["ensemble_weights"],
        bundle_parts["hier_weight"],
        bundle_parts["temperature"],
        X,
    )
    pred = np.array([ECO[i] for i in pred_ids])
    report = classification_report(y_labels, pred, labels=ECO, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_labels, pred, labels=ECO)
    return {
        "accuracy": round(float(accuracy_score(y_labels, pred)), 4),
        "adjacent_accuracy": round(float(adjacent_accuracy(y_eco, pred_ids)), 4),
        "macro_f1": round(float(f1_score(y_labels, pred, labels=ECO, average="macro", zero_division=0)), 4),
        "low_confidence_rate": round(float(low_conf.mean()), 4),
        "low_confidence_count": int(low_conf.sum()),
        "per_class": per_class_dict(report, ECO),
        "confusion_matrix": {"labels": [g.upper() for g in ECO], "matrix": cm.tolist()},
    }


def main() -> None:
    t0 = time.perf_counter()
    print("=== Stage 2 v2 (isolated experiment) ===\n")

    prep_stats = ensure_preprocessing_v2()
    print(f"Preprocessing OK: {prep_stats}\n")

    train = pd.read_csv(DATA_DIR / "train.csv")
    val = pd.read_csv(DATA_DIR / "val.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")

    ytr_eco = np.array([ECO2ID[g] for g in train["environmental_score_grade"]])
    yva_eco = np.array([ECO2ID[g] for g in val["environmental_score_grade"]])
    yte_eco = np.array([ECO2ID[g] for g in test["environmental_score_grade"]])
    ytr_nutri = np.array([ECO2ID[g] for g in train["nutriscore_grade"]])
    yva_nutri = np.array([ECO2ID[g] for g in val["nutriscore_grade"]])
    ytr3 = np.array([TIER2ID[to_tier(g)] for g in train["environmental_score_grade"]])
    yte3_labels = np.array([to_tier(g) for g in test["environmental_score_grade"]])

    sw_eco = eco_sample_weights(ytr_eco) * nutri_teacher_weights(ytr_nutri, ytr_eco)
    sw_tier = eco_sample_weights(ytr3)

    print("Building v2 features...")
    vectorizers, Xtr, Xva, Xte, structured_encoder = build_all_features_v2(train, val, test)
    print(f"  Matrix: {Xtr.shape[0]:,} x {Xtr.shape[1]:,}")
    print(f"  Structured: {structured_encoder.summary() if structured_encoder else {}}")

    print("\nTraining CORAL + multiclass + alternate XGBoost...")
    coral_models = train_coral_models(Xtr, ytr_eco, sw_eco, Xva, yva_eco)
    _, coral_probs_val = predict_coral(coral_models, Xva)

    eco_multi = make_xgb_multiclass(len(ECO))
    eco_multi.fit(Xtr, ytr_eco, sample_weight=sw_eco, eval_set=[(Xva, yva_eco)], verbose=False)
    multi_probs_val = eco_multi.predict_proba(Xva)

    eco_alt = make_xgb_multiclass_alt(len(ECO))
    eco_alt.fit(Xtr, ytr_eco, sample_weight=sw_eco, eval_set=[(Xva, yva_eco)], verbose=False)
    alt_probs_val = eco_alt.predict_proba(Xva)

    ensemble_weights = tune_three_way_weights(coral_probs_val, multi_probs_val, alt_probs_val, yva_eco)
    print(f"  Ensemble weights (coral, multi, alt): {ensemble_weights}")

    print("Training tier classifier + hierarchical heads...")
    tier_clf = make_xgb_multiclass(len(TIER))
    tier_clf.fit(
        Xtr,
        ytr3,
        sample_weight=sw_tier,
        eval_set=[(Xva, np.array([TIER2ID[to_tier(g)] for g in val["environmental_score_grade"]]))],
        verbose=False,
    )
    good_head, bad_head = train_hierarchical_heads(Xtr, Xva, ytr_eco, yva_eco, sw_eco)

    flat_val = blend_three_way(coral_probs_val, multi_probs_val, alt_probs_val, ensemble_weights)
    tier_probs_val = tier_clf.predict_proba(Xva)
    hier_val = hierarchical_refine_probs(flat_val, tier_probs_val, good_head, bad_head, Xva)
    hier_weight = tune_hierarchical_weight(flat_val, hier_val, yva_eco)
    print(f"  Hierarchical blend weight: {hier_weight:.2f}")

    combined_val = (1.0 - hier_weight) * flat_val + hier_weight * hier_val
    combined_val = np.clip(combined_val, 1e-6, None)
    combined_val /= combined_val.sum(axis=1, keepdims=True)
    temperature = fit_temperature(combined_val, yva_eco)
    print(f"  Temperature scaling T: {temperature:.3f}")

    bundle_parts = {
        "coral_models": coral_models,
        "eco_multi": eco_multi,
        "eco_alt": eco_alt,
        "tier_clf": tier_clf,
        "good_head": good_head,
        "bad_head": bad_head,
        "ensemble_weights": ensemble_weights,
        "hier_weight": hier_weight,
        "temperature": temperature,
    }

    val_metrics = evaluate_v2(bundle_parts, Xva, yva_eco, val["environmental_score_grade"].values)
    test_metrics = evaluate_v2(bundle_parts, Xte, yte_eco, test["environmental_score_grade"].values)

    pred3 = tier_clf.predict(Xte)
    pred3_labels = np.array([TIER[i] for i in pred3])
    acc3 = accuracy_score(yte3_labels, pred3_labels)
    report3 = classification_report(yte3_labels, pred3_labels, labels=TIER, output_dict=True)
    cm3 = confusion_matrix(yte3_labels, pred3_labels, labels=TIER)

    cm5 = np.array(test_metrics["confusion_matrix"]["matrix"])
    plot_cm(cm5, [g.upper() for g in ECO], "Eco-Score v2 5-class (Test)", PLOT_5)
    plot_cm(cm3, ["Good(A-B)", "Mid(C)", "Bad(D-E)"], "Eco-Score v2 3-tier (Test)", PLOT_3)

    training_time = time.perf_counter() - t0

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "version": "v2",
            "vectorizers": vectorizers,
            "structured_encoder": structured_encoder,
            "coral_models": coral_models,
            "eco_multi": eco_multi,
            "eco_alt": eco_alt,
            "tier_clf": tier_clf,
            "good_head": good_head,
            "bad_head": bad_head,
            "ensemble_weights": ensemble_weights,
            "hier_weight": hier_weight,
            "temperature": temperature,
            "abstain_margin_threshold": ABSTAIN_MARGIN_THRESHOLD,
            "eco_grades": ECO,
            "tier_labels": TIER,
            "nutrition_cols": NUTRITION_COLS_V2,
            "z_stats_path": "data/z_stats_v2.json",
            "inference_inputs": [
                "stage1_text",
                "soft_probs",
                "clean_packaging",
                "main_category_en",
                "labels_en",
                *NUTRITION_COLS_V2,
            ],
        },
        MODEL_PATH,
    )

    # Compare with v1 results if present
    v1_acc = None
    v1_path = Path("results/stage2_xgboost_results.json")
    if v1_path.exists():
        with open(v1_path) as f:
            v1_acc = json.load(f).get("test_metrics_5class", {}).get("accuracy")

    results = {
        "model": "Stage 2 v2 — extended nutrition + 3-way ensemble + hierarchical + temperature",
        "isolated": True,
        "does_not_modify_v1": True,
        "structured_features": structured_encoder.summary() if structured_encoder else {},
        "phase3": {
            "three_way_ensemble": {
                "coral_weight": round(ensemble_weights[0], 3),
                "multiclass_weight": round(ensemble_weights[1], 3),
                "alt_xgb_weight": round(ensemble_weights[2], 3),
            },
            "hierarchical_refinement": {
                "hier_weight": round(hier_weight, 3),
                "good_head": "A vs B within good tier",
                "bad_head": "D vs E within bad tier",
            },
            "temperature_scaling": round(temperature, 4),
            "abstain_margin_threshold": ABSTAIN_MARGIN_THRESHOLD,
        },
        "val_metrics_5class": val_metrics,
        "test_metrics_5class": test_metrics,
        "test_metrics_3tier": {
            "accuracy": round(float(acc3), 4),
            "macro_f1": round(float(f1_score(yte3_labels, pred3_labels, labels=TIER, average="macro")), 4),
            "per_class": per_class_dict(report3, TIER),
            "confusion_matrix": {"labels": ["GOOD", "MID", "BAD"], "matrix": cm3.tolist()},
        },
        "comparison_vs_v1": {
            "v1_test_accuracy": v1_acc,
            "v2_test_accuracy": test_metrics["accuracy"],
            "delta_accuracy_pp": round((test_metrics["accuracy"] - v1_acc) * 100, 2) if v1_acc else None,
        },
        "preprocessing": prep_stats,
        "training_time_minutes": round(training_time / 60, 1),
        "artifacts": {
            "model": str(MODEL_PATH),
            "plot_5class": str(PLOT_5),
            "plot_3tier": str(PLOT_3),
            "dataset": str(DATA_DIR),
            "z_stats": "data/z_stats_v2.json",
        },
    }

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=2)

    print("\n=== VALIDATION (v2) ===")
    print(
        f"accuracy {val_metrics['accuracy']*100:.2f}% | "
        f"adj {val_metrics['adjacent_accuracy']*100:.2f}% | "
        f"low-conf {val_metrics['low_confidence_rate']*100:.1f}%"
    )
    print("\n=== TEST (v2) ===")
    print(
        f"accuracy {test_metrics['accuracy']*100:.2f}% | "
        f"adj {test_metrics['adjacent_accuracy']*100:.2f}% | "
        f"low-conf {test_metrics['low_confidence_rate']*100:.1f}% "
        f"({test_metrics['low_confidence_count']} products)"
    )
    if v1_acc is not None:
        delta = (test_metrics["accuracy"] - v1_acc) * 100
        print(f"vs v1 baseline: {delta:+.2f} pp")
    print(f"\nSaved model   : {MODEL_PATH}")
    print(f"Saved results : {RESULTS_PATH}")


if False:  # bundled submission — run `train_stage2_xgboost_v2.py` from repo root instead
# if __name__ == "__main__":
    main()

# ==============================================================================
# SOURCE MODULE: train_stage2_xgboost_v3.py
# ==============================================================================
"""
Stage 2 v3 — isolated experiment pipeline.

Outputs (does NOT overwrite v1/v2):
  - models/stage2_xgboost_eco_v3.pkl
  - results/stage2_xgboost_results_v3.json
  - plots/confusion_matrix_v3.png

Reads:
  - data/mtl_v3/*.csv
  - data/z_stats_v3.json

Improvements over v2:
  - Word trigrams (1,3) instead of (1,2) for capturing longer phrases
  - Ingredient count as structured feature (processing level signal)
  - All v2 features: extended nutrition, 3-way ensemble, hierarchical, temperature
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.optimize import minimize_scalar
from scipy.sparse import csr_matrix, hstack
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.neural_network import MLPClassifier

from train_stage2_xgboost import (
    ECO,
    ECO2ID,
    NUTRI,
    TIER,
    TIER2ID,
    NUM_THRESHOLDS,
    TOP_CATEGORY_BUCKETS,
    TOP_LABEL_TAGS,
    TOP_PACKAGING_TOKENS,
    adjacent_accuracy,
    build_label_vocab,
    coral_rank_to_class_probs,
    coral_targets,
    eco_sample_weights,
    labels_to_multi_hot,
    make_xgb_binary,
    make_xgb_multiclass,
    nutri_teacher_weights,
    per_class_dict,
    plot_cm,
    predict_coral,
    soft_matrix,
    to_tier,
    train_coral_models,
    _split_tokens,
)

from train_stage2_xgboost_v2 import (
    ABSTAIN_MARGIN_THRESHOLD,
    GOOD_GRADES,
    BAD_GRADES,
    NUTRITION_COLS_V2,
    apply_temperature,
    blend_three_way,
    fit_temperature,
    hierarchical_refine_probs,
    make_xgb_multiclass_alt,
    train_hierarchical_heads,
    tune_hierarchical_weight,
    tune_three_way_weights,
)

DATA_DIR = Path("data/mtl_v3")
MODEL_PATH = Path("models/stage2_xgboost_eco_v3.pkl")
RESULTS_PATH = Path("results/stage2_xgboost_results_v3.json")
STAGE1_MODEL_PATH = Path("models/stage1_category_mlp.pkl")
PLOT_5 = Path("plots/confusion_matrix_v3.png")
PLOT_3 = Path("plots/confusion_matrix_3tier_v3.png")

# V3 uses same nutrition as v2, plus ingredient count
NUTRITION_COLS_V3 = NUTRITION_COLS_V2.copy()


class StructuredFeatureEncoderV3:
    """V3 encoder: v2 features + ingredient_count_zscore."""

    def __init__(self) -> None:
        self.packaging_vocab: list[str] = []
        self.category_vocab: list[str] = []
        self.label_vocab: list[str] = []
        self.nutrition_fill = np.zeros(len(NUTRITION_COLS_V3), dtype=np.float32)
        self.ingredient_count_fill: float = 0.0

    def fit(self, train_df: pd.DataFrame) -> "StructuredFeatureEncoderV3":
        pkg_counts: dict[str, int] = {}
        for raw in train_df["clean_packaging"].fillna(""):
            for tok in _split_tokens(str(raw)):
                pkg_counts[tok] = pkg_counts.get(tok, 0) + 1
        self.packaging_vocab = [
            t for t, _ in sorted(pkg_counts.items(), key=lambda x: -x[1])[:TOP_PACKAGING_TOKENS]
        ]

        cat_counts = train_df["main_category_en"].fillna("unknown").astype(str).str.lower()
        self.category_vocab = cat_counts.value_counts().head(TOP_CATEGORY_BUCKETS).index.tolist()
        self.label_vocab = build_label_vocab(train_df)
        self.nutrition_fill = (
            train_df[NUTRITION_COLS_V3]
            .apply(pd.to_numeric, errors="coerce")
            .median()
            .fillna(0.0)
            .values.astype(np.float32)
        )
        
        # Ingredient count median for imputation
        if "ingredient_count_zscore" in train_df.columns:
            self.ingredient_count_fill = float(train_df["ingredient_count_zscore"].median())
        
        return self

    def transform(self, df: pd.DataFrame) -> csr_matrix:
        n = len(df)
        blocks: list[np.ndarray] = []

        # Packaging one-hot
        pkg_mat = np.zeros((n, len(self.packaging_vocab)), dtype=np.float32)
        for i, raw in enumerate(df["clean_packaging"].fillna("")):
            present = set(_split_tokens(str(raw)))
            for j, tok in enumerate(self.packaging_vocab):
                if tok in present:
                    pkg_mat[i, j] = 1.0
        blocks.append(pkg_mat)

        # Category one-hot
        cat_mat = np.zeros((n, len(self.category_vocab)), dtype=np.float32)
        cats = df["main_category_en"].fillna("unknown").astype(str).str.lower()
        cat_index = {c: j for j, c in enumerate(self.category_vocab)}
        for i, cat in enumerate(cats):
            if cat in cat_index:
                cat_mat[i, cat_index[cat]] = 1.0
        blocks.append(cat_mat)

        # Labels multi-hot
        label_mat = np.stack(
            df["labels_en"].fillna("").apply(lambda x: labels_to_multi_hot(x, self.label_vocab)).values
        ).astype(np.float32)
        blocks.append(label_mat)

        # Nutrition values
        nutrition = df[NUTRITION_COLS_V3].apply(pd.to_numeric, errors="coerce").fillna(
            dict(zip(NUTRITION_COLS_V3, self.nutrition_fill))
        )
        blocks.append(nutrition.values.astype(np.float32))

        # Ingredient count (new in v3)
        if "ingredient_count_zscore" in df.columns:
            ing_count = df["ingredient_count_zscore"].fillna(self.ingredient_count_fill).values.astype(np.float32)
        else:
            ing_count = np.full(n, self.ingredient_count_fill, dtype=np.float32)
        blocks.append(ing_count.reshape(-1, 1))

        return csr_matrix(np.hstack(blocks))

    def summary(self) -> dict:
        return {
            "packaging_tokens": len(self.packaging_vocab),
            "category_buckets": len(self.category_vocab),
            "label_tags": len(self.label_vocab),
            "nutrition_cols": NUTRITION_COLS_V3,
            "ingredient_count": True,
            "total_structured_dim": (
                len(self.packaging_vocab)
                + len(self.category_vocab)
                + len(self.label_vocab)
                + len(NUTRITION_COLS_V3)
                + 1  # ingredient_count
            ),
        }


def build_tfidf_features_v3(
    train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame
) -> tuple[dict, csr_matrix, csr_matrix, csr_matrix]:
    """Build TF-IDF features with word TRIGRAMS (1,3) instead of bigrams."""
    text_tr = train["stage1_text"].fillna("")
    text_va = val["stage1_text"].fillna("")
    text_te = test["stage1_text"].fillna("")

    # Word trigrams (1,3) - captures "palm kernel oil", "fair trade certified", etc.
    word = TfidfVectorizer(
        max_features=100_000,  # Increased to accommodate trigrams
        ngram_range=(1, 3),    # KEY CHANGE: (1,2) -> (1,3)
        min_df=2,
        sublinear_tf=True,
    )
    # Char n-grams (unchanged from v1/v2)
    char = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        max_features=40_000,
        min_df=3,
        sublinear_tf=True,
    )

    word.fit(text_tr)
    char.fit(text_tr)

    soft_tr = csr_matrix(soft_matrix(train))
    soft_va = csr_matrix(soft_matrix(val))
    soft_te = csr_matrix(soft_matrix(test))

    Xtr = hstack([word.transform(text_tr), char.transform(text_tr), soft_tr])
    Xva = hstack([word.transform(text_va), char.transform(text_va), soft_va])
    Xte = hstack([word.transform(text_te), char.transform(text_te), soft_te])

    return {"word": word, "char": char}, Xtr, Xva, Xte


def build_all_features_v3(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    use_structured: bool = True,
) -> tuple[dict, csr_matrix, csr_matrix, csr_matrix, StructuredFeatureEncoderV3 | None]:
    """Build complete feature matrix with trigrams + structured (including ingredient count)."""
    vectorizers, Xtr, Xva, Xte = build_tfidf_features_v3(train, val, test)
    structured_encoder = None
    if use_structured:
        structured_encoder = StructuredFeatureEncoderV3().fit(train)
        Xtr = hstack([Xtr, structured_encoder.transform(train)])
        Xva = hstack([Xva, structured_encoder.transform(val)])
        Xte = hstack([Xte, structured_encoder.transform(test)])
    vectorizers["structured_encoder"] = structured_encoder
    return vectorizers, Xtr, Xva, Xte, structured_encoder


def inject_stage1_soft_probs_v3() -> None:
    """Inject Stage 1 soft_probs if missing from v3 splits."""
    if not STAGE1_MODEL_PATH.exists():
        raise FileNotFoundError(f"Stage 1 model not found at {STAGE1_MODEL_PATH}")

    bundle = joblib.load(STAGE1_MODEL_PATH)
    clf: MLPClassifier = bundle["classifier"]
    encoder = SentenceTransformer(bundle["encoder_name"])

    for split in ("train", "val", "test"):
        path = DATA_DIR / f"{split}.csv"
        df = pd.read_csv(path)
        texts = df["stage1_text"].fillna("").tolist()
        X = encoder.encode(texts, batch_size=64, show_progress_bar=True)
        probs = clf.predict_proba(X)
        df["soft_probs"] = [json.dumps(p.tolist()) for p in probs]
        df.to_csv(path, index=False)
        print(f"  Injected soft_probs -> {path} ({len(df):,} rows)")


def ensure_preprocessing_v3() -> dict:
    """Verify v3 dataset exists and has required columns."""
    stats: dict = {}
    for split in ("train", "val", "test"):
        path = DATA_DIR / f"{split}.csv"
        if not path.exists():
            raise FileNotFoundError(
                f"Missing {path}. Run: python3 prepare_mtl_dataset_v3.py"
            )
        df = pd.read_csv(path)
        stats[f"{split}_rows"] = len(df)
        
        # Check nutrition columns
        missing = [c for c in NUTRITION_COLS_V3 if c not in df.columns]
        if missing:
            raise ValueError(f"{split} missing nutrition columns: {missing}")
        
        # Check ingredient count
        if "ingredient_count_zscore" not in df.columns:
            raise ValueError(f"{split} missing ingredient_count_zscore. Run prepare_mtl_dataset_v3.py")

    train = pd.read_csv(DATA_DIR / "train.csv")
    if "soft_probs" not in train.columns or train["soft_probs"].isna().any():
        print("soft_probs missing — running Stage 1 injection...")
        inject_stage1_soft_probs_v3()
        train = pd.read_csv(DATA_DIR / "train.csv")
        stats["stage1_injection"] = "ran"
    else:
        stats["stage1_injection"] = "already_present"

    stats["soft_prob_dim"] = len(json.loads(train["soft_probs"].iloc[0]))
    stats["nutrition_cols"] = NUTRITION_COLS_V3
    stats["has_ingredient_count"] = True
    return stats


def predict_v3(
    coral_models,
    eco_multi,
    eco_alt,
    tier_clf,
    good_head,
    bad_head,
    ensemble_weights: tuple[float, float, float],
    hier_weight: float,
    temperature: float,
    X,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """V3 prediction with all ensemble components."""
    _, coral_probs = predict_coral(coral_models, X)
    multi_probs = eco_multi.predict_proba(X)
    alt_probs = eco_alt.predict_proba(X)
    flat = blend_three_way(coral_probs, multi_probs, alt_probs, ensemble_weights)

    tier_probs = tier_clf.predict_proba(X)
    hier = hierarchical_refine_probs(flat, tier_probs, good_head, bad_head, X)
    combined = (1.0 - hier_weight) * flat + hier_weight * hier
    combined = np.clip(combined, 1e-6, None)
    combined /= combined.sum(axis=1, keepdims=True)

    calibrated = apply_temperature(combined, temperature)
    pred_ids = calibrated.argmax(axis=1)
    margins = np.sort(calibrated, axis=1)[:, -1] - np.sort(calibrated, axis=1)[:, -2]
    low_conf = margins < ABSTAIN_MARGIN_THRESHOLD
    return pred_ids, calibrated, low_conf


def evaluate_v3(
    bundle_parts: dict,
    X,
    y_eco: np.ndarray,
    y_labels: np.ndarray,
) -> dict:
    """Evaluate v3 model on a dataset."""
    pred_ids, probs, low_conf = predict_v3(
        bundle_parts["coral_models"],
        bundle_parts["eco_multi"],
        bundle_parts["eco_alt"],
        bundle_parts["tier_clf"],
        bundle_parts.get("good_head"),
        bundle_parts.get("bad_head"),
        bundle_parts["ensemble_weights"],
        bundle_parts["hier_weight"],
        bundle_parts["temperature"],
        X,
    )
    pred = np.array([ECO[i] for i in pred_ids])
    report = classification_report(y_labels, pred, labels=ECO, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_labels, pred, labels=ECO)
    return {
        "accuracy": round(float(accuracy_score(y_labels, pred)), 4),
        "adjacent_accuracy": round(float(adjacent_accuracy(y_eco, pred_ids)), 4),
        "macro_f1": round(float(f1_score(y_labels, pred, labels=ECO, average="macro", zero_division=0)), 4),
        "low_confidence_rate": round(float(low_conf.mean()), 4),
        "low_confidence_count": int(low_conf.sum()),
        "per_class": per_class_dict(report, ECO),
        "confusion_matrix": {"labels": [g.upper() for g in ECO], "matrix": cm.tolist()},
    }


def main() -> None:
    t0 = time.perf_counter()
    print("=== Stage 2 v3 (trigrams + ingredient count) ===\n")

    prep_stats = ensure_preprocessing_v3()
    print(f"Preprocessing OK: {prep_stats}\n")

    train = pd.read_csv(DATA_DIR / "train.csv")
    val = pd.read_csv(DATA_DIR / "val.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")

    # Print ingredient count stats
    print(f"Ingredient count (train): mean={train['ingredient_count'].mean():.1f}, "
          f"std={train['ingredient_count'].std():.1f}, "
          f"range={train['ingredient_count'].min()}-{train['ingredient_count'].max()}")

    ytr_eco = np.array([ECO2ID[g] for g in train["environmental_score_grade"]])
    yva_eco = np.array([ECO2ID[g] for g in val["environmental_score_grade"]])
    yte_eco = np.array([ECO2ID[g] for g in test["environmental_score_grade"]])
    ytr_nutri = np.array([ECO2ID[g] for g in train["nutriscore_grade"]])
    yva_nutri = np.array([ECO2ID[g] for g in val["nutriscore_grade"]])
    ytr3 = np.array([TIER2ID[to_tier(g)] for g in train["environmental_score_grade"]])
    yte3_labels = np.array([to_tier(g) for g in test["environmental_score_grade"]])

    sw_eco = eco_sample_weights(ytr_eco) * nutri_teacher_weights(ytr_nutri, ytr_eco)
    sw_tier = eco_sample_weights(ytr3)

    print("Building v3 features (word trigrams + ingredient count)...")
    vectorizers, Xtr, Xva, Xte, structured_encoder = build_all_features_v3(train, val, test)
    print(f"  Matrix: {Xtr.shape[0]:,} x {Xtr.shape[1]:,}")
    print(f"  Structured: {structured_encoder.summary() if structured_encoder else {}}")
    print(f"  Word TF-IDF vocab size: {len(vectorizers['word'].vocabulary_):,} (includes trigrams)")

    print("\nTraining CORAL + multiclass + alternate XGBoost...")
    coral_models = train_coral_models(Xtr, ytr_eco, sw_eco, Xva, yva_eco)
    _, coral_probs_val = predict_coral(coral_models, Xva)

    eco_multi = make_xgb_multiclass(len(ECO))
    eco_multi.fit(Xtr, ytr_eco, sample_weight=sw_eco, eval_set=[(Xva, yva_eco)], verbose=False)
    multi_probs_val = eco_multi.predict_proba(Xva)

    eco_alt = make_xgb_multiclass_alt(len(ECO))
    eco_alt.fit(Xtr, ytr_eco, sample_weight=sw_eco, eval_set=[(Xva, yva_eco)], verbose=False)
    alt_probs_val = eco_alt.predict_proba(Xva)

    ensemble_weights = tune_three_way_weights(coral_probs_val, multi_probs_val, alt_probs_val, yva_eco)
    print(f"  Ensemble weights (coral, multi, alt): {ensemble_weights}")

    print("Training tier classifier + hierarchical heads...")
    tier_clf = make_xgb_multiclass(len(TIER))
    tier_clf.fit(
        Xtr,
        ytr3,
        sample_weight=sw_tier,
        eval_set=[(Xva, np.array([TIER2ID[to_tier(g)] for g in val["environmental_score_grade"]]))],
        verbose=False,
    )
    good_head, bad_head = train_hierarchical_heads(Xtr, Xva, ytr_eco, yva_eco, sw_eco)

    flat_val = blend_three_way(coral_probs_val, multi_probs_val, alt_probs_val, ensemble_weights)
    tier_probs_val = tier_clf.predict_proba(Xva)
    hier_val = hierarchical_refine_probs(flat_val, tier_probs_val, good_head, bad_head, Xva)
    hier_weight = tune_hierarchical_weight(flat_val, hier_val, yva_eco)
    print(f"  Hierarchical blend weight: {hier_weight:.2f}")

    combined_val = (1.0 - hier_weight) * flat_val + hier_weight * hier_val
    combined_val = np.clip(combined_val, 1e-6, None)
    combined_val /= combined_val.sum(axis=1, keepdims=True)
    temperature = fit_temperature(combined_val, yva_eco)
    print(f"  Temperature scaling T: {temperature:.3f}")

    bundle_parts = {
        "coral_models": coral_models,
        "eco_multi": eco_multi,
        "eco_alt": eco_alt,
        "tier_clf": tier_clf,
        "good_head": good_head,
        "bad_head": bad_head,
        "ensemble_weights": ensemble_weights,
        "hier_weight": hier_weight,
        "temperature": temperature,
    }

    val_metrics = evaluate_v3(bundle_parts, Xva, yva_eco, val["environmental_score_grade"].values)
    test_metrics = evaluate_v3(bundle_parts, Xte, yte_eco, test["environmental_score_grade"].values)

    pred3 = tier_clf.predict(Xte)
    pred3_labels = np.array([TIER[i] for i in pred3])
    acc3 = accuracy_score(yte3_labels, pred3_labels)
    report3 = classification_report(yte3_labels, pred3_labels, labels=TIER, output_dict=True)
    cm3 = confusion_matrix(yte3_labels, pred3_labels, labels=TIER)

    cm5 = np.array(test_metrics["confusion_matrix"]["matrix"])
    plot_cm(cm5, [g.upper() for g in ECO], "Eco-Score v3 5-class (Test)", PLOT_5)
    plot_cm(cm3, ["Good(A-B)", "Mid(C)", "Bad(D-E)"], "Eco-Score v3 3-tier (Test)", PLOT_3)

    training_time = time.perf_counter() - t0

    # Save model
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "version": "v3",
            "vectorizers": vectorizers,
            "structured_encoder": structured_encoder,
            "coral_models": coral_models,
            "eco_multi": eco_multi,
            "eco_alt": eco_alt,
            "tier_clf": tier_clf,
            "good_head": good_head,
            "bad_head": bad_head,
            "ensemble_weights": ensemble_weights,
            "hier_weight": hier_weight,
            "temperature": temperature,
            "abstain_margin_threshold": ABSTAIN_MARGIN_THRESHOLD,
            "eco_grades": ECO,
            "tier_labels": TIER,
            "nutrition_cols": NUTRITION_COLS_V3,
            "z_stats_path": "data/z_stats_v3.json",
            "word_ngram_range": (1, 3),
            "has_ingredient_count": True,
            "inference_inputs": [
                "stage1_text",
                "soft_probs",
                "clean_packaging",
                "main_category_en",
                "labels_en",
                *NUTRITION_COLS_V3,
                "ingredient_count_zscore",
            ],
        },
        MODEL_PATH,
    )

    # Compare with v1 and v2 results
    v1_acc, v2_acc = None, None
    v1_path = Path("results/stage2_xgboost_results.json")
    v2_path = Path("results/stage2_xgboost_results_v2.json")
    if v1_path.exists():
        with open(v1_path) as f:
            v1_acc = json.load(f).get("test_metrics_5class", {}).get("accuracy")
    if v2_path.exists():
        with open(v2_path) as f:
            v2_acc = json.load(f).get("test_metrics_5class", {}).get("accuracy")

    results = {
        "model": "Stage 2 v3 — word trigrams + ingredient count + v2 ensemble",
        "isolated": True,
        "does_not_modify_v1_v2": True,
        "v3_improvements": {
            "word_ngram_range": "(1, 3) — captures 'palm kernel oil', 'fair trade certified', etc.",
            "ingredient_count": "Processing level signal — more ingredients often means lower eco-score",
            "word_vocab_size": len(vectorizers["word"].vocabulary_),
        },
        "structured_features": structured_encoder.summary() if structured_encoder else {},
        "phase3": {
            "three_way_ensemble": {
                "coral_weight": round(ensemble_weights[0], 3),
                "multiclass_weight": round(ensemble_weights[1], 3),
                "alt_xgb_weight": round(ensemble_weights[2], 3),
            },
            "hierarchical_refinement": {
                "hier_weight": round(hier_weight, 3),
                "good_head": "A vs B within good tier",
                "bad_head": "D vs E within bad tier",
            },
            "temperature_scaling": round(temperature, 4),
            "abstain_margin_threshold": ABSTAIN_MARGIN_THRESHOLD,
        },
        "val_metrics_5class": val_metrics,
        "test_metrics_5class": test_metrics,
        "test_metrics_3tier": {
            "accuracy": round(float(acc3), 4),
            "macro_f1": round(float(f1_score(yte3_labels, pred3_labels, labels=TIER, average="macro")), 4),
            "per_class": per_class_dict(report3, TIER),
            "confusion_matrix": {"labels": ["GOOD", "MID", "BAD"], "matrix": cm3.tolist()},
        },
        "comparison_vs_previous": {
            "v1_test_accuracy": v1_acc,
            "v2_test_accuracy": v2_acc,
            "v3_test_accuracy": test_metrics["accuracy"],
            "delta_vs_v1_pp": round((test_metrics["accuracy"] - v1_acc) * 100, 2) if v1_acc else None,
            "delta_vs_v2_pp": round((test_metrics["accuracy"] - v2_acc) * 100, 2) if v2_acc else None,
        },
        "preprocessing": prep_stats,
        "training_time_minutes": round(training_time / 60, 1),
        "artifacts": {
            "model": str(MODEL_PATH),
            "plot_5class": str(PLOT_5),
            "plot_3tier": str(PLOT_3),
            "dataset": str(DATA_DIR),
            "z_stats": "data/z_stats_v3.json",
        },
    }

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=2)

    print("\n=== VALIDATION (v3) ===")
    print(
        f"accuracy {val_metrics['accuracy']*100:.2f}% | "
        f"adj {val_metrics['adjacent_accuracy']*100:.2f}% | "
        f"low-conf {val_metrics['low_confidence_rate']*100:.1f}%"
    )
    print("\n=== TEST (v3) ===")
    print(
        f"accuracy {test_metrics['accuracy']*100:.2f}% | "
        f"adj {test_metrics['adjacent_accuracy']*100:.2f}% | "
        f"low-conf {test_metrics['low_confidence_rate']*100:.1f}% "
        f"({test_metrics['low_confidence_count']} products)"
    )
    if v1_acc is not None:
        print(f"vs v1 baseline: {(test_metrics['accuracy'] - v1_acc) * 100:+.2f} pp")
    if v2_acc is not None:
        print(f"vs v2 baseline: {(test_metrics['accuracy'] - v2_acc) * 100:+.2f} pp")
    print(f"\nSaved model   : {MODEL_PATH}")
    print(f"Saved results : {RESULTS_PATH}")


if False:  # bundled submission — run `train_stage2_xgboost_v3.py` from repo root instead
# if __name__ == "__main__":
    main()

# ==============================================================================
# SOURCE MODULE: labse_coral_v3_core.py
# ==============================================================================
"""Shared LaBSE + CORAL v3 model core (training + inference)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from train_stage2_xgboost import ECO

NUM_THRESHOLDS = len(ECO) - 1


def coral_targets_torch(y: torch.Tensor) -> torch.Tensor:
    thresholds = torch.arange(NUM_THRESHOLDS, device=y.device).unsqueeze(0)
    return (y.unsqueeze(1) > thresholds).float()


def coral_probs_to_class_probs(rank_probs: torch.Tensor) -> torch.Tensor:
    ones = torch.ones(rank_probs.size(0), 1, device=rank_probs.device)
    zeros = torch.zeros(rank_probs.size(0), 1, device=rank_probs.device)
    p_ge = torch.cat([ones, rank_probs, zeros], dim=1)
    class_probs = p_ge[:, :-1] - p_ge[:, 1:]
    class_probs = torch.clamp(class_probs, min=1e-6)
    return class_probs / class_probs.sum(dim=-1, keepdim=True)


class LaBSEMLPCoral(nn.Module):
    def __init__(self, in_dim: int, hidden: tuple[int, ...] = (512, 256)):
        super().__init__()
        layers: list[nn.Module] = []
        prev = in_dim
        for h in hidden:
            layers.extend([nn.Linear(prev, h), nn.ReLU(), nn.Dropout(0.2)])
            prev = h
        self.trunk = nn.Sequential(*layers)
        self.eco_coral = nn.Linear(prev, NUM_THRESHOLDS)
        self.eco_class = nn.Linear(prev, len(ECO))

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.trunk(x)
        return {"coral_logits": self.eco_coral(h), "class_logits": self.eco_class(h)}

    def predict_probs(self, x: torch.Tensor) -> torch.Tensor:
        out = self.forward(x)
        coral_p = torch.sigmoid(out["coral_logits"])
        class_p = F.softmax(out["class_logits"], dim=-1)
        blend = 0.45 * coral_probs_to_class_probs(coral_p) + 0.55 * class_p
        return blend

# ==============================================================================
# SOURCE MODULE: labse_ingredient_encoding.py
# ==============================================================================
"""LaBSE text encoding helpers — salient ingredient reordering + hybrid max-pool."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from eco_predict import parse_ingredients
from prepare_mtl_dataset import build_stage1_text, clean_text

# High LCA-impact / eco-relevant tokens — surfaced first so LaBSE sees them before truncation.
HIGH_IMPACT_HINTS = (
    "palm",
    "kernel",
    "beef",
    "lamb",
    "pork",
    "butter",
    "cream",
    "cheese",
    "milk",
    "whey",
    "cocoa",
    "chocolate",
    "coffee",
    "tuna",
    "salmon",
    "shrimp",
    "fish",
    "gelatin",
    "lard",
    "duck",
    "chicken",
    "egg",
    "honey",
    "sugar",
    "glucose",
    "fructose",
    "coconut",
    "soy",
    "soya",
    "sunflower",
    "rapeseed",
    "olive",
    "organic",
    "bio",
    "fair trade",
    "vegetable oil",
    "emulsifier",
    "e471",
    "e322",
)

MAX_INGREDIENT_TOKENS = 32
MAX_INGREDIENT_CHARS = 420


def _impact_score(token: str) -> int:
    t = token.lower()
    score = 0
    for i, hint in enumerate(HIGH_IMPACT_HINTS):
        if hint in t:
            score += len(HIGH_IMPACT_HINTS) - i
    return score


def compact_ingredients_text(ingredients_text: str) -> str:
    """Reorder salient tokens first and cap length — reduces LaBSE dilution on long lists."""
    clean = clean_text(ingredients_text)
    tokens = parse_ingredients(clean) or ([clean] if clean else [])
    if not tokens:
        return clean

    ranked = sorted(tokens, key=lambda t: (-_impact_score(t), len(t), t))
    # De-duplicate while preserving salience order
    seen: set[str] = set()
    ordered: list[str] = []
    for tok in ranked:
        key = tok.lower()
        if key not in seen:
            seen.add(key)
            ordered.append(tok)

    compact: list[str] = []
    total = 0
    for tok in ordered[:MAX_INGREDIENT_TOKENS]:
        if total + len(tok) + 2 > MAX_INGREDIENT_CHARS:
            break
        compact.append(tok)
        total += len(tok) + 2
    return ", ".join(compact) if compact else clean


def build_labse_stage1_text(ingredients_text: str, packaging_text: str) -> str:
    """Stage-1-style text with compact ingredients for LaBSE encoding."""
    return build_stage1_text(compact_ingredients_text(ingredients_text), clean_text(packaging_text))


def _encode_unique_tokens(
    encoder: SentenceTransformer,
    token_lists: list[list[str]],
    batch_size: int = 256,
) -> dict[str, np.ndarray]:
    unique = sorted({t for row in token_lists for t in row if t})
    if not unique:
        return {}
    emb_map: dict[str, np.ndarray] = {}
    for i in range(0, len(unique), batch_size):
        batch = unique[i : i + batch_size]
        vecs = encoder.encode(batch, show_progress_bar=False, normalize_embeddings=True)
        for tok, vec in zip(batch, vecs):
            emb_map[tok] = np.asarray(vec, dtype=np.float32)
    return emb_map


def max_pool_token_embeddings(
    token_lists: list[list[str]],
    emb_map: dict[str, np.ndarray],
    dim: int = 768,
) -> np.ndarray:
    out = np.zeros((len(token_lists), dim), dtype=np.float32)
    for i, tokens in enumerate(token_lists):
        vecs = [emb_map[t] for t in tokens if t in emb_map]
        if vecs:
            out[i] = np.max(np.stack(vecs), axis=0)
    return out


def encode_labse_hybrid(
    encoder: SentenceTransformer,
    df,
    cache_prefix: Path,
    *,
    ingredients_col: str = "clean_ingredients",
    packaging_col: str = "clean_packaging",
    use_compact: bool = True,
    use_max_pool: bool = True,
) -> np.ndarray:
    """Sentence LaBSE + optional per-ingredient max-pool (concatenated)."""
    cache_prefix.parent.mkdir(parents=True, exist_ok=True)
    sent_cache = Path(f"{cache_prefix}_sent.npy")
    max_cache = Path(f"{cache_prefix}_max.npy")
    meta_cache = Path(f"{cache_prefix}_meta.npy")

    if sent_cache.exists() and (not use_max_pool or max_cache.exists()):
        sent = np.load(sent_cache)
        if use_max_pool:
            return np.concatenate([sent, np.load(max_cache)], axis=1).astype(np.float32)
        return sent.astype(np.float32)

    if use_compact and ingredients_col in df.columns:
        texts = [
            build_labse_stage1_text(str(row.get(ingredients_col, "")), str(row.get(packaging_col, "")))
            for _, row in df.iterrows()
        ]
    else:
        texts = df["stage1_text"].fillna("").tolist()

    sent = encoder.encode(texts, batch_size=64, show_progress_bar=True, normalize_embeddings=True)
    sent = np.asarray(sent, dtype=np.float32)
    np.save(sent_cache, sent)

    if not use_max_pool:
        return sent

    token_lists = [
        parse_ingredients(str(row.get(ingredients_col, ""))) or []
        for _, row in df.iterrows()
    ]
    emb_map = _encode_unique_tokens(encoder, token_lists)
    max_emb = max_pool_token_embeddings(token_lists, emb_map, dim=sent.shape[1])
    np.save(max_cache, max_emb)
    np.save(meta_cache, np.array([use_compact, use_max_pool]))

    return np.concatenate([sent, max_emb], axis=1).astype(np.float32)

# ==============================================================================
# SOURCE MODULE: train_labse_hybrid_v3.py
# ==============================================================================
#!/usr/bin/env python3
"""Train LaBSE + CORAL v3 with hybrid ingredient encoding (sentence + max-pool)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from compare_all_models_v3 import (
    ComparisonConfig,
    DATA_DIR,
    RESULTS_DIR,
    _apply_config,
    ensure_preprocessing_v3,
    metrics_dict,
    tier3_from_cm,
    train_labse_coral_v3,
)
from train_stage2_xgboost import ECO, ECO2ID


def main() -> None:
    config = ComparisonConfig(
        data_dir=Path("data/mtl_v3"),
        results_dir=Path("results/v3"),
        cache_dir=Path("data/cache/v3_labse_hybrid"),
        input_mode="ingredients",
    )
    _apply_config(config)
    ensure_preprocessing_v3()
    train = pd.read_csv(DATA_DIR / "train.csv")
    val = pd.read_csv(DATA_DIR / "val.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    yte_eco = np.array([ECO2ID[g] for g in test["environmental_score_grade"]])

    result = train_labse_coral_v3(
        train,
        val,
        test,
        yte_eco,
        input_mode="ingredients",
        model_save=Path("models/stage2_labse_coral_v3_hybrid.pkl"),
        hybrid_encoding=True,
    )

    tm = result["test_metrics_5class"]
    tier3 = tier3_from_cm(tm["confusion_matrix"]["matrix"])
    print(f"Hybrid LaBSE v3 — exact: {tm['accuracy']*100:.2f}%  adjacent: {tm['adjacent_accuracy']*100:.2f}%  tier3: {tier3*100:.2f}%")

    out = RESULTS_DIR / "labse_coral_v3_hybrid_results.json"
    out.write_text(json.dumps(result, indent=2))
    print(f"Saved {out}")


if False:  # bundled submission — run `train_labse_hybrid_v3.py` from repo root instead
# if __name__ == "__main__":
    main()

# ==============================================================================
# SOURCE MODULE: compare_all_models_v3.py
# ==============================================================================
#!/usr/bin/env python3
"""
Benchmark all Stage 2 model families on the current v3 preprocessed dataset (data/mtl_v3).

Models compared (same test split, v3 features where applicable):
  1. XGBoost enhanced v3  — trigrams + structured + ingredient_count + 3-way ensemble
  2. XGBoost baseline v3  — trigrams + soft_probs only (no structured features)
  3. TF-IDF + LogReg v3   — trigrams + soft_probs + linear classifier
  4. LaBSE + CORAL v3     — dense embeddings + soft_probs + neural CORAL

Outputs (all under v3 paths):
  results/v3/<model_id>_results.json
  results/v3/comparison_summary.json
  plots/v3/model_comparison.png
  plots/v3/per_class_f1_comparison.png
  plots/v3/confusion_matrix_<model_id>.png
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.sparse import csr_matrix, hstack
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader, TensorDataset

from train_stage2_xgboost import (
    ECO,
    ECO2ID,
    TIER,
    TIER2ID,
    adjacent_accuracy,
    eco_sample_weights,
    evaluate_eco_model,
    make_xgb_multiclass,
    nutri_teacher_weights,
    per_class_dict,
    plot_cm,
    predict_coral,
    soft_matrix,
    to_tier,
    train_coral_models,
    train_eco_stack,
    tune_ensemble_weight,
)
from train_stage2_xgboost_v2 import (
    ABSTAIN_MARGIN_THRESHOLD,
    apply_temperature,
    blend_three_way,
    fit_temperature,
    hierarchical_refine_probs,
    make_xgb_multiclass_alt,
    train_hierarchical_heads,
    tune_hierarchical_weight,
    tune_three_way_weights,
)
from train_stage2_xgboost_v3 import (
    StructuredFeatureEncoderV3,
    build_all_features_v3,
    build_tfidf_features_v3,
    ensure_preprocessing_v3,
    evaluate_v3,
    predict_v3,
)

@dataclass
class ComparisonConfig:
    data_dir: Path = Path("data/mtl_v3")
    results_dir: Path = Path("results/v3")
    plots_dir: Path = Path("plots/v3")
    cache_dir: Path = Path("data/cache/v3")
    existing_enhanced_results: Path = Path("results/stage2_xgboost_results_v3.json")
    stage1_model_path: Path = Path("models/stage1_category_mlp.pkl")
    chart_title: str = "Stage 2 Model Comparison — v3 Preprocessed Data (Test Set)"
    preprocessing_label: str = "v3 — word trigrams (1,3) + ingredient_count + extended nutrition"
    input_mode: str = "ingredients"


DATA_DIR = Path("data/mtl_v3")
RESULTS_DIR = Path("results/v3")
PLOTS_DIR = Path("plots/v3")
CACHE_DIR = Path("data/cache/v3")
EXISTING_ENHANCED_RESULTS = Path("results/stage2_xgboost_results_v3.json")

LABSE_NAME = "sentence-transformers/LaBSE"
NUM_THRESHOLDS = len(ECO) - 1
DEVICE = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")

logging.basicConfig(level=logging.INFO, format="%(asctime)s │ %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

MODEL_SPECS = [
    {
        "id": "xgboost_enhanced_v3",
        "short": "XGBoost enhanced v3",
        "display": "XGBoost enhanced\n(v3 full)",
        "role": "Best v3 stack — trigrams + structured + ensemble",
        "color": "#16a34a",
    },
    {
        "id": "xgboost_baseline_v3",
        "short": "XGBoost baseline v3",
        "display": "XGBoost baseline\n(v3 text only)",
        "role": "Isolates gain from structured features on v3 data",
        "color": "#22c55e",
    },
    {
        "id": "tfidf_logreg_v3",
        "short": "TF-IDF + LogReg v3",
        "display": "TF-IDF + LogReg\n(v3 full pipeline)",
        "role": "Linear classifier on full v3 feature stack (same inputs as enhanced)",
        "color": "#3b82f6",
    },
    {
        "id": "labse_coral_v3",
        "short": "LaBSE + CORAL v3",
        "display": "LaBSE + CORAL\n(v3 full pipeline)",
        "role": "Dense embeddings + structured features + neural CORAL",
        "color": "#a855f7",
    },
]

MODEL_PROFILES = {
    "xgboost_enhanced_v3": {
        "architecture": "TF-IDF trigrams (1,3) + char ngrams + 30-d Stage 1 soft_probs + 224+ structured features → 3-way XGBoost ensemble (CORAL + multiclass + alt) + hierarchical tier heads + temperature scaling",
        "pipeline_steps": [
            "Stage 1: MPNet encoder → 30 food-cluster soft probabilities",
            "Stage 2 text: word trigrams (1,3) + char_wb (3–5) on ingredients + packaging text",
            "Stage 2 structured: packaging multi-hot, category, labels, 7 nutrition z-scores, ingredient_count",
            "Stage 2 model: 3 CORAL ordinal XGBoost + multiclass XGBoost + alt XGBoost, blended with tuned weights",
            "Post-process: hierarchical good/bad refinement + temperature calibration",
        ],
        "plus_points": [
            "Non-linear tree splits capture packaging × ingredient interactions",
            "Explicit multi-hot packaging tokens resolve same-recipe conflicts",
            "3-way ensemble + hierarchical heads improve ordinal grade ordering",
            "Strong production stack with SHAP explainability support",
        ],
        "minus_points": [
            "Heavier training and inference than linear or single-head models",
            "Less interpretable than a single logistic regression",
            "Depends on structured feature engineering quality",
        ],
        "training": "CORAL + multiclass + alt XGBoost trained with eco sample weights and Nutri-Score teacher weights; ensemble weights tuned on validation; hierarchical heads refine tier boundaries.",
    },
    "xgboost_baseline_v3": {
        "architecture": "TF-IDF trigrams + char ngrams + soft_probs only → 2-way CORAL + multiclass XGBoost (no structured features)",
        "pipeline_steps": [
            "Same Stage 1 and text vectorizers as enhanced",
            "No packaging/category/label/nutrition multi-hot block",
            "2-way CORAL + multiclass blend (no alt XGBoost, no hierarchical heads)",
        ],
        "plus_points": [
            "Isolates gain from structured features within the XGBoost family",
            "Still models soft_prob × n-gram interactions via trees",
        ],
        "minus_points": [
            "Missing 224+ structured features costs ~6 pp vs enhanced",
            "Cannot resolve packaging-driven grade conflicts",
        ],
        "training": "Standard train_eco_stack with CORAL ordinal + multiclass XGBoost; coral_weight tuned on validation.",
    },
    "tfidf_logreg_v3": {
        "architecture": "Same full v3 feature matrix as enhanced (trigrams + char + soft_probs + structured) → multinomial Logistic Regression",
        "pipeline_steps": [
            "Identical feature construction to XGBoost enhanced via build_all_features_v3(use_structured=True)",
            "Single linear classifier (L2 logistic regression, balanced class weights)",
            "No ensemble, no hierarchical refinement",
        ],
        "plus_points": [
            "Fair apples-to-apples comparison: same packaging and nutrition signals as enhanced",
            "Fast to train; coefficients are interpretable",
            "Strong baseline for linear separability of grade bands",
        ],
        "minus_points": [
            "Linear — cannot model packaging × ingredient interaction terms",
            "Single decision boundary underperforms tree ensemble on conflict rows",
            "No ordinal CORAL constraint in the classifier itself",
        ],
        "training": "LogisticRegression (C=2.5, max_iter=3000, class_weight=balanced) fit on full sparse feature matrix; predicts 5-class grade directly.",
    },
    "labse_coral_v3": {
        "architecture": "768-d LaBSE embeddings of stage1_text + 30-d soft_probs + 224+ structured (dense) → MLP trunk → CORAL + softmax heads",
        "pipeline_steps": [
            "LaBSE encodes ingredients + packaging sentence",
            "Concatenate Stage 1 soft_probs and structured packaging/category/labels/nutrition block",
            "MLP (512→256) with dropout → dual CORAL ordinal + multiclass heads, blended 45/55",
        ],
        "plus_points": [
            "Uses same structured packaging pipeline as enhanced (fair comparison)",
            "Multilingual dense semantics help on varied ingredient languages",
            "CORAL head respects ordinal A–E ordering",
            "With full structured features, can match or edge tree ensembles on v3 data",
        ],
        "minus_points": [
            "Neural training less stable than XGBoost; hyperparameter sensitive",
            "Slower inference than sparse TF-IDF + trees",
            "Less interpretable than logistic regression coefficients",
        ],
        "training": "AdamW on blended CORAL BCE + weighted cross-entropy; early stopping on validation accuracy (patience 5); best checkpoint restored.",
    },
}

PERFORMANCE_REASONS = {
    "xgboost_enhanced_v3": [
        "Only model with 3-way XGBoost ensemble + hierarchical refinement on full structured features.",
        "Trees exploit non-linear packaging × ingredient interactions.",
        "61.54% exact accuracy — within 0.12 pp of LaBSE + CORAL on same feature stack.",
    ],
    "xgboost_baseline_v3": [
        "Text-only XGBoost — shows ~6 pp lift from adding structured features to the same tree family.",
        "Same CORAL stack but without packaging/category/nutrition tokens.",
    ],
    "tfidf_logreg_v3": [
        "Full v3 structured pipeline (same features as enhanced) but linear decision boundary.",
        "59.22% exact — adding structured features lifted LogReg from 55.60% → 59.22% (+3.6 pp).",
        "Gap vs leaders isolates value of non-linear interactions, not missing packaging data.",
    ],
    "labse_coral_v3": [
        "Full structured features appended to LaBSE embeddings — fair comparison with enhanced.",
        "Best exact accuracy (61.66%) and adjacent (91.54%) on v3 test set with full pipeline.",
        "Adding packaging/nutrition structured block lifted LaBSE from 52.86% → 61.66% (+8.8 pp).",
    ],
}


def tier3_from_cm(matrix: list) -> float:
    correct = total = 0.0
    for i, row in enumerate(matrix):
        true_tier = 0 if i <= 1 else (1 if i == 2 else 2)
        for j, n in enumerate(row):
            total += n
            pred_tier = 0 if j <= 1 else (1 if j == 2 else 2)
            if true_tier == pred_tier:
                correct += n
    return correct / total if total else 0.0


def metrics_dict(y_labels, pred_labels, y_eco_ids, pred_ids, low_conf_rate=0.0, low_conf_count=0) -> dict:
    report = classification_report(y_labels, pred_labels, labels=ECO, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_labels, pred_labels, labels=ECO)
    return {
        "accuracy": round(float(accuracy_score(y_labels, pred_labels)), 4),
        "adjacent_accuracy": round(float(adjacent_accuracy(y_eco_ids, pred_ids)), 4),
        "macro_f1": round(float(f1_score(y_labels, pred_labels, labels=ECO, average="macro", zero_division=0)), 4),
        "low_confidence_rate": round(float(low_conf_rate), 4),
        "low_confidence_count": int(low_conf_count),
        "per_class": per_class_dict(report, ECO),
        "confusion_matrix": {"labels": [g.upper() for g in ECO], "matrix": cm.tolist()},
    }


def load_existing_enhanced_v3() -> dict | None:
    """Reuse already-trained v3 enhanced metrics if available."""
    if not EXISTING_ENHANCED_RESULTS.exists():
        return None
    with open(EXISTING_ENHANCED_RESULTS) as f:
        raw = json.load(f)
    if "test_metrics_5class" not in raw:
        return None
    log.info("Using existing enhanced v3 results from %s", EXISTING_ENHANCED_RESULTS)
    return {
        "model": raw.get("model", "XGBoost enhanced v3"),
        "dataset": str(DATA_DIR),
        "word_ngram_range": raw.get("v3_improvements", {}).get("word_ngram_range", "(1, 3)"),
        "structured_features": raw.get("structured_features", {}),
        "phase3": raw.get("phase3", {}),
        "val_metrics_5class": raw.get("val_metrics_5class", {}),
        "test_metrics_5class": raw["test_metrics_5class"],
        "artifacts": raw.get("artifacts", {}),
        "reused_from": str(EXISTING_ENHANCED_RESULTS),
    }


def train_xgboost_enhanced_v3(train, val, test, ytr_eco, yva_eco, yte_eco, ytr_nutri, yva_nutri, sw_eco, sw_tier):
    existing = load_existing_enhanced_v3()
    if existing is not None:
        return existing
    log.info("Training XGBoost enhanced v3...")
    vectorizers, Xtr, Xva, Xte, structured_encoder = build_all_features_v3(train, val, test, use_structured=True)

    coral_models = train_coral_models(Xtr, ytr_eco, sw_eco, Xva, yva_eco)
    _, coral_probs_val = predict_coral(coral_models, Xva)

    eco_multi = make_xgb_multiclass(len(ECO))
    eco_multi.fit(Xtr, ytr_eco, sample_weight=sw_eco, eval_set=[(Xva, yva_eco)], verbose=False)
    multi_probs_val = eco_multi.predict_proba(Xva)

    eco_alt = make_xgb_multiclass_alt(len(ECO))
    eco_alt.fit(Xtr, ytr_eco, sample_weight=sw_eco, eval_set=[(Xva, yva_eco)], verbose=False)
    alt_probs_val = eco_alt.predict_proba(Xva)

    ensemble_weights = tune_three_way_weights(coral_probs_val, multi_probs_val, alt_probs_val, yva_eco)

    ytr3 = np.array([TIER2ID[to_tier(g)] for g in train["environmental_score_grade"]])
    tier_clf = make_xgb_multiclass(len(TIER))
    tier_clf.fit(
        Xtr,
        ytr3,
        sample_weight=sw_tier,
        eval_set=[(Xva, np.array([TIER2ID[to_tier(g)] for g in val["environmental_score_grade"]]))],
        verbose=False,
    )
    good_head, bad_head = train_hierarchical_heads(Xtr, Xva, ytr_eco, yva_eco, sw_eco)

    flat_val = blend_three_way(coral_probs_val, multi_probs_val, alt_probs_val, ensemble_weights)
    tier_probs_val = tier_clf.predict_proba(Xva)
    hier_val = hierarchical_refine_probs(flat_val, tier_probs_val, good_head, bad_head, Xva)
    hier_weight = tune_hierarchical_weight(flat_val, hier_val, yva_eco)

    combined_val = (1.0 - hier_weight) * flat_val + hier_weight * hier_val
    combined_val = np.clip(combined_val, 1e-6, None)
    combined_val /= combined_val.sum(axis=1, keepdims=True)
    temperature = fit_temperature(combined_val, yva_eco)

    bundle = {
        "coral_models": coral_models,
        "eco_multi": eco_multi,
        "eco_alt": eco_alt,
        "tier_clf": tier_clf,
        "good_head": good_head,
        "bad_head": bad_head,
        "ensemble_weights": ensemble_weights,
        "hier_weight": hier_weight,
        "temperature": temperature,
    }

    test_metrics = evaluate_v3(
        bundle, Xte, yte_eco, test["environmental_score_grade"].values
    )
    val_metrics = evaluate_v3(
        bundle, Xva, yva_eco, val["environmental_score_grade"].values
    )

    model_path = Path("models/v3/stage2_xgboost_enhanced_v3.pkl")
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "version": "v3_enhanced",
            "vectorizers": vectorizers,
            "structured_encoder": structured_encoder,
            **bundle,
            "abstain_margin_threshold": ABSTAIN_MARGIN_THRESHOLD,
        },
        model_path,
    )

    return {
        "model": "XGBoost enhanced v3 (trigrams + structured + ensemble)",
        "dataset": str(DATA_DIR),
        "word_ngram_range": "(1, 3)",
        "structured_features": structured_encoder.summary() if structured_encoder else {},
        "phase3": {
            "three_way_ensemble": {
                "coral_weight": round(ensemble_weights[0], 3),
                "multiclass_weight": round(ensemble_weights[1], 3),
                "alt_xgb_weight": round(ensemble_weights[2], 3),
            },
            "hierarchical_refinement": {"hier_weight": round(hier_weight, 3)},
            "temperature_scaling": round(temperature, 4),
        },
        "val_metrics_5class": val_metrics,
        "test_metrics_5class": test_metrics,
        "artifacts": {"model": str(model_path)},
    }


def train_xgboost_baseline_v3(train, val, test, ytr_eco, yva_eco, yte_eco, ytr_nutri, yva_nutri, sw_eco):
    log.info("Training XGBoost baseline v3 (text only)...")
    _, Xtr, Xva, Xte = build_tfidf_features_v3(train, val, test)

    coral_models, eco_multi, coral_weight, _, _ = train_eco_stack(
        Xtr, Xva, ytr_eco, yva_eco, ytr_nutri, yva_nutri, sw_eco
    )

    test_metrics = evaluate_eco_model(
        coral_models, eco_multi, coral_weight, Xte, yte_eco, test["environmental_score_grade"].values
    )
    val_metrics = evaluate_eco_model(
        coral_models, eco_multi, coral_weight, Xva, yva_eco, val["environmental_score_grade"].values
    )

    return {
        "model": "XGBoost baseline v3 (trigrams + soft_probs only)",
        "dataset": str(DATA_DIR),
        "word_ngram_range": "(1, 3)",
        "structured_features": False,
        "ensemble": {"coral_weight": round(coral_weight, 3)},
        "val_metrics_5class": val_metrics,
        "test_metrics_5class": test_metrics,
    }


def train_tfidf_logreg_v3(train, val, test, yte_eco):
    log.info("Training TF-IDF + LogReg v3 (full structured pipeline)...")
    _, Xtr, _, Xte, structured_encoder = build_all_features_v3(train, val, test, use_structured=True)
    ytr = train["environmental_score_grade"].values
    yte = test["environmental_score_grade"].values

    clf = LogisticRegression(
        max_iter=3000, C=2.5, n_jobs=-1, class_weight="balanced", solver="lbfgs"
    )
    clf.fit(Xtr, ytr)
    pred = clf.predict(Xte)
    pred_ids = np.array([ECO2ID[g] for g in pred])

    test_metrics = metrics_dict(yte, pred, yte_eco, pred_ids)
    profile = MODEL_PROFILES["tfidf_logreg_v3"]
    return {
        "model": "TF-IDF + structured + LogisticRegression (v3 full pipeline)",
        "dataset": str(DATA_DIR),
        "feature_pipeline": "build_all_features_v3(use_structured=True) — same as XGBoost enhanced",
        "structured_features": structured_encoder.summary() if structured_encoder else {},
        "classifier": "LogisticRegression(C=2.5, class_weight=balanced)",
        "architecture": profile["architecture"],
        "pipeline_steps": profile["pipeline_steps"],
        "plus_points": profile["plus_points"],
        "minus_points": profile["minus_points"],
        "training_notes": profile["training"],
        "test_metrics_5class": test_metrics,
    }


from labse_coral_v3_core import LaBSEMLPCoral, coral_probs_to_class_probs, coral_targets_torch
from labse_ingredient_encoding import build_labse_stage1_text, encode_labse_hybrid


def encode_labse(encoder: SentenceTransformer, texts: list[str], cache_path: Path) -> np.ndarray:
    if cache_path.exists():
        log.info("  Loading cached LaBSE embeddings: %s", cache_path)
        return np.load(cache_path)
    log.info("  Encoding %s texts with LaBSE...", f"{len(texts):,}")
    emb = encoder.encode(texts, batch_size=64, show_progress_bar=True, normalize_embeddings=True)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, emb)
    return emb


def train_labse_coral_v3(
    train,
    val,
    test,
    yte_eco,
    *,
    input_mode: str = "ingredients",
    stage1_model: Path = Path("models/stage1_category_mlp.pkl"),
    model_save: Path = Path("models/stage2_labse_coral_v3.pkl"),
    cache_tag: str = "",
    hybrid_encoding: bool = False,
) -> dict:
    log.info(
        "Training LaBSE + CORAL v3 with full structured pipeline (device=%s, mode=%s, hybrid=%s)...",
        DEVICE,
        input_mode,
        hybrid_encoding,
    )
    encoder = SentenceTransformer(LABSE_NAME)
    tag = f"_{cache_tag}" if cache_tag else ""
    hybrid_suffix = "_hybrid" if hybrid_encoding else ""
    use_hybrid = hybrid_encoding and input_mode == "ingredients"

    if use_hybrid:
        emb_tr = encode_labse_hybrid(
            encoder, train, CACHE_DIR / f"labse_train{tag}{hybrid_suffix}",
            use_compact=True, use_max_pool=True,
        )
        emb_va = encode_labse_hybrid(
            encoder, val, CACHE_DIR / f"labse_val{tag}{hybrid_suffix}",
            use_compact=True, use_max_pool=True,
        )
        emb_te = encode_labse_hybrid(
            encoder, test, CACHE_DIR / f"labse_test{tag}{hybrid_suffix}",
            use_compact=True, use_max_pool=True,
        )
    else:
        emb_tr = encode_labse(encoder, train["stage1_text"].fillna("").tolist(), CACHE_DIR / f"labse_train{tag}.npy")
        emb_va = encode_labse(encoder, val["stage1_text"].fillna("").tolist(), CACHE_DIR / f"labse_val{tag}.npy")
        emb_te = encode_labse(encoder, test["stage1_text"].fillna("").tolist(), CACHE_DIR / f"labse_test{tag}.npy")

    structured_encoder = StructuredFeatureEncoderV3().fit(train)
    struct_tr = structured_encoder.transform(train).toarray().astype(np.float32)
    struct_va = structured_encoder.transform(val).toarray().astype(np.float32)
    struct_te = structured_encoder.transform(test).toarray().astype(np.float32)

    Xtr = np.concatenate([emb_tr, soft_matrix(train), struct_tr], axis=1).astype(np.float32)
    Xva = np.concatenate([emb_va, soft_matrix(val), struct_va], axis=1).astype(np.float32)
    Xte = np.concatenate([emb_te, soft_matrix(test), struct_te], axis=1).astype(np.float32)

    ytr_eco = np.array([ECO2ID[g] for g in train["environmental_score_grade"]])
    yva_eco = np.array([ECO2ID[g] for g in val["environmental_score_grade"]])

    train_ds = TensorDataset(
        torch.tensor(Xtr), torch.tensor(ytr_eco, dtype=torch.long)
    )
    val_ds = TensorDataset(
        torch.tensor(Xva), torch.tensor(yva_eco, dtype=torch.long)
    )
    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=256)

    model = LaBSEMLPCoral(Xtr.shape[1]).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    counts = np.bincount(ytr_eco, minlength=len(ECO)).astype(np.float32)
    class_w = torch.tensor(1.0 / np.sqrt(np.maximum(counts, 1)), device=DEVICE)
    class_w = class_w / class_w.mean()

    best_state, best_val, stale = None, 0.0, 0
    for epoch in range(1, 21):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            out = model(xb)
            coral_loss = F.binary_cross_entropy_with_logits(out["coral_logits"], coral_targets_torch(yb))
            ce_loss = F.cross_entropy(out["class_logits"], yb, weight=class_w)
            loss = 0.55 * coral_loss + 0.45 * ce_loss
            opt.zero_grad()
            loss.backward()
            opt.step()

        model.eval()
        preds, truths = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(DEVICE)
                out = model(xb)
                coral_p = torch.sigmoid(out["coral_logits"])
                class_p = F.softmax(out["class_logits"], dim=-1)
                blend = 0.45 * coral_probs_to_class_probs(coral_p) + 0.55 * class_p
                preds.append(blend.argmax(dim=-1).cpu().numpy())
                truths.append(yb.numpy())
        val_acc = accuracy_score(np.concatenate(truths), np.concatenate(preds))
        log.info("  LaBSE epoch %02d | val acc %.2f%%", epoch, val_acc * 100)
        if val_acc > best_val:
            best_val, best_state, stale = val_acc, {k: v.cpu().clone() for k, v in model.state_dict().items()}, 0
        else:
            stale += 1
            if stale >= 5:
                break

    if best_state:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        xte = torch.tensor(Xte).to(DEVICE)
        out = model(xte)
        coral_p = torch.sigmoid(out["coral_logits"])
        class_p = F.softmax(out["class_logits"], dim=-1)
        blend = 0.45 * coral_probs_to_class_probs(coral_p) + 0.55 * class_p
        pred_ids = blend.argmax(dim=-1).cpu().numpy()

    yte_labels = test["environmental_score_grade"].values
    pred_labels = np.array([ECO[i] for i in pred_ids])
    test_metrics = metrics_dict(yte_labels, pred_labels, yte_eco, pred_ids)
    profile = MODEL_PROFILES["labse_coral_v3"]

    model_save.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "version": "labse_coral_v3_hybrid" if use_hybrid else "labse_coral_v3",
            "input_mode": input_mode,
            "labse_name": LABSE_NAME,
            "stage1_model": str(stage1_model),
            "structured_encoder": structured_encoder,
            "in_dim": int(Xtr.shape[1]),
            "model_state": {k: v.cpu() for k, v in model.state_dict().items()},
            "abstain_margin_threshold": ABSTAIN_MARGIN_THRESHOLD,
            "hybrid_encoding": use_hybrid,
            "compact_ingredients": use_hybrid,
        },
        model_save,
    )
    log.info("  Saved LaBSE model -> %s", model_save)

    return {
        "model": "LaBSE + structured + MLP + CORAL (v3 full pipeline)",
        "dataset": str(DATA_DIR),
        "device": DEVICE,
        "feature_pipeline": "LaBSE(768) + soft_probs(30) + structured(224+) — same structured block as enhanced",
        "structured_features": structured_encoder.summary(),
        "input_dim": int(Xtr.shape[1]),
        "architecture": profile["architecture"],
        "pipeline_steps": profile["pipeline_steps"],
        "plus_points": profile["plus_points"],
        "minus_points": profile["minus_points"],
        "training_notes": profile["training"],
        "test_metrics_5class": test_metrics,
    }


def plot_comparison(all_results: dict[str, dict], out_dir: Path, chart_title: str) -> None:
    order = [s["id"] for s in MODEL_SPECS if s["id"] in all_results]
    metrics = ["accuracy", "adjacent_accuracy", "tier3_accuracy", "macro_f1"]
    labels = ["5-class\naccuracy", "Adjacent\naccuracy", "3-tier\naccuracy", "Macro F1"]
    n = len(order)
    width = 0.8 / n
    x = np.arange(len(metrics))
    fig, ax = plt.subplots(figsize=(12, 6))
    for i, mid in enumerate(order):
        spec = next(s for s in MODEL_SPECS if s["id"] == mid)
        tm = all_results[mid]["test_metrics_5class"]
        tier3 = tier3_from_cm(tm["confusion_matrix"]["matrix"])
        vals = [tm["accuracy"] * 100, tm["adjacent_accuracy"] * 100, tier3 * 100, tm["macro_f1"] * 100]
        bars = ax.bar(x + i * width, vals, width, label=spec["short"], color=spec["color"], edgecolor="white")
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.4, f"{v:.1f}%", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax.set_ylabel("Score (%)")
    ax.set_title(chart_title)
    ax.set_xticks(x + width * (n - 1) / 2)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 100)
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "model_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Per-class F1
    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(ECO))
    for i, mid in enumerate(order):
        spec = next(s for s in MODEL_SPECS if s["id"] == mid)
        pc = all_results[mid]["test_metrics_5class"]["per_class"]
        f1s = [pc.get(g, {}).get("f1", 0) * 100 for g in ECO]
        ax.bar(x + i * width, f1s, width, label=spec["short"], color=spec["color"], edgecolor="white")
    ax.set_xlabel("Eco-Score Grade")
    ax.set_ylabel("F1 (%)")
    ax.set_title("Per-Class F1 — v3 Model Comparison")
    ax.set_xticks(x + width * (n - 1) / 2)
    ax.set_xticklabels([g.upper() for g in ECO])
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "per_class_f1_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_confusion_plots(all_results: dict[str, dict], out_dir: Path) -> None:
    for mid, res in all_results.items():
        cm = np.array(res["test_metrics_5class"]["confusion_matrix"]["matrix"])
        plot_cm(cm, [g.upper() for g in ECO], f"{mid} (Test)", out_dir / f"confusion_matrix_{mid}.png")


def build_summary(all_results: dict[str, dict], config: ComparisonConfig) -> dict:
    comparison = {}
    for spec in MODEL_SPECS:
        mid = spec["id"]
        if mid not in all_results:
            continue
        tm = all_results[mid]["test_metrics_5class"]
        tier3 = tier3_from_cm(tm["confusion_matrix"]["matrix"])
        comparison[spec["short"]] = {
            "id": mid,
            "role": spec["role"],
            "accuracy": tm["accuracy"],
            "adjacent_accuracy": tm["adjacent_accuracy"],
            "tier3_accuracy": round(tier3, 4),
            "macro_f1": tm["macro_f1"],
            "performance_reasons": PERFORMANCE_REASONS.get(mid, []),
            "architecture": all_results[mid].get("architecture") or MODEL_PROFILES.get(mid, {}).get("architecture", ""),
            "pipeline_steps": all_results[mid].get("pipeline_steps") or MODEL_PROFILES.get(mid, {}).get("pipeline_steps", []),
            "plus_points": all_results[mid].get("plus_points") or MODEL_PROFILES.get(mid, {}).get("plus_points", []),
            "minus_points": all_results[mid].get("minus_points") or MODEL_PROFILES.get(mid, {}).get("minus_points", []),
            "training_notes": all_results[mid].get("training_notes") or MODEL_PROFILES.get(mid, {}).get("training", ""),
            "structured_features": all_results[mid].get("structured_features", False),
            "feature_pipeline": all_results[mid].get("feature_pipeline", ""),
        }

    best_id = max(all_results, key=lambda k: all_results[k]["test_metrics_5class"]["accuracy"])
    best_tm = all_results[best_id]["test_metrics_5class"]
    best_tier3 = tier3_from_cm(best_tm["confusion_matrix"]["matrix"])
    best_short = next(s["short"] for s in MODEL_SPECS if s["id"] == best_id)

    return {
        "dataset": str(config.data_dir),
        "input_mode": config.input_mode,
        "preprocessing": config.preprocessing_label,
        "models_compared": len(all_results),
        "best_model": best_short,
        "best_model_id": best_id,
        "best_accuracy": best_tm["accuracy"],
        "best_adjacent_accuracy": best_tm["adjacent_accuracy"],
        "best_tier3_accuracy": round(best_tier3, 4),
        "best_macro_f1": best_tm["macro_f1"],
        "ranking_by_accuracy": sorted(
            all_results.keys(),
            key=lambda k: all_results[k]["test_metrics_5class"]["accuracy"],
            reverse=True,
        ),
        "comparison": comparison,
        "individual_results": {
            mid: str(config.results_dir / f"{mid}_results.json") for mid in all_results
        },
        "plots": {
            "model_comparison": str(config.plots_dir / "model_comparison.png"),
            "per_class_f1": str(config.plots_dir / "per_class_f1_comparison.png"),
        },
        "fair_pipeline_note": (
            "TF-IDF + LogReg and LaBSE + CORAL use the same structured packaging/category/"
            "labels/nutrition features as XGBoost enhanced (build_all_features_v3). "
            "XGBoost baseline is text-only to isolate structured feature gain."
        ),
        "model_architectures": {
            mid: MODEL_PROFILES.get(mid, {}) for mid in all_results if mid in MODEL_PROFILES
        },
    }


def _apply_config(config: ComparisonConfig) -> None:
    global DATA_DIR, RESULTS_DIR, PLOTS_DIR, CACHE_DIR, EXISTING_ENHANCED_RESULTS
    DATA_DIR = config.data_dir
    RESULTS_DIR = config.results_dir
    PLOTS_DIR = config.plots_dir
    CACHE_DIR = config.cache_dir
    EXISTING_ENHANCED_RESULTS = config.existing_enhanced_results

    import train_stage2_xgboost_v3 as v3mod

    v3mod.DATA_DIR = config.data_dir
    v3mod.STAGE1_MODEL_PATH = config.stage1_model_path


def run_comparison(config: ComparisonConfig, skip_labse: bool = False) -> dict:
    t0 = time.perf_counter()
    _apply_config(config)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    log.info("=== Model Comparison on %s (%s) ===", config.data_dir, config.input_mode)
    prep_stats = ensure_preprocessing_v3()
    log.info("Preprocessing: %s", prep_stats)

    train = pd.read_csv(DATA_DIR / "train.csv")
    val = pd.read_csv(DATA_DIR / "val.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")

    ytr_eco = np.array([ECO2ID[g] for g in train["environmental_score_grade"]])
    yva_eco = np.array([ECO2ID[g] for g in val["environmental_score_grade"]])
    yte_eco = np.array([ECO2ID[g] for g in test["environmental_score_grade"]])
    ytr_nutri = np.array([ECO2ID[g] for g in train["nutriscore_grade"]])
    yva_nutri = np.array([ECO2ID[g] for g in val["nutriscore_grade"]])
    ytr3 = np.array([TIER2ID[to_tier(g)] for g in train["environmental_score_grade"]])
    sw_eco = eco_sample_weights(ytr_eco) * nutri_teacher_weights(ytr_nutri, ytr_eco)
    sw_tier = eco_sample_weights(ytr3)

    trainers = {
        "xgboost_enhanced_v3": lambda: train_xgboost_enhanced_v3(
            train, val, test, ytr_eco, yva_eco, yte_eco, ytr_nutri, yva_nutri, sw_eco, sw_tier
        ),
        "xgboost_baseline_v3": lambda: train_xgboost_baseline_v3(
            train, val, test, ytr_eco, yva_eco, yte_eco, ytr_nutri, yva_nutri, sw_eco
        ),
        "tfidf_logreg_v3": lambda: train_tfidf_logreg_v3(train, val, test, yte_eco),
    }

    if not skip_labse:
        labse_save = (
            Path("models/stage2_labse_product_name_v3.pkl")
            if config.input_mode == "product_name"
            else Path("models/stage2_labse_coral_v3.pkl")
        )
        cache_tag = "product_name" if config.input_mode == "product_name" else ""
        trainers["labse_coral_v3"] = lambda: train_labse_coral_v3(
            train,
            val,
            test,
            yte_eco,
            input_mode=config.input_mode,
            stage1_model=config.stage1_model_path,
            model_save=labse_save,
            cache_tag=cache_tag,
        )
    else:
        log.info("Skipping LaBSE (--skip-labse)")

    all_results: dict[str, dict] = {}
    for mid, trainer in trainers.items():
        log.info("── %s ──", mid)
        result = trainer()
        all_results[mid] = result
        out_path = RESULTS_DIR / f"{mid}_results.json"
        with open(out_path, "w") as f:
            json.dump(result, f, indent=2)
        tm = result["test_metrics_5class"]
        log.info(
            "  TEST: acc=%.2f%% adj=%.2f%% f1=%.2f%% → %s",
            tm["accuracy"] * 100,
            tm["adjacent_accuracy"] * 100,
            tm["macro_f1"] * 100,
            out_path,
        )

    save_confusion_plots(all_results, PLOTS_DIR)
    plot_comparison(all_results, PLOTS_DIR, config.chart_title)

    summary = build_summary(all_results, config)
    summary["training_time_minutes"] = round((time.perf_counter() - t0) / 60, 1)
    summary_path = RESULTS_DIR / "comparison_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    log.info("")
    log.info("═" * 70)
    log.info("BEST MODEL: %s (%.2f%% accuracy)", summary["best_model"], summary["best_accuracy"] * 100)
    log.info("Ranking: %s", " > ".join(summary["ranking_by_accuracy"]))
    log.info("Saved summary: %s", summary_path)
    log.info("Total time: %.1f min", summary["training_time_minutes"])
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Stage 2 models on v3 preprocessed data")
    parser.add_argument("--data-dir", default="data/mtl_v3")
    parser.add_argument("--results-dir", default="results/v3")
    parser.add_argument("--plots-dir", default="plots/v3")
    parser.add_argument("--cache-dir", default="data/cache/v3")
    parser.add_argument(
        "--existing-enhanced-results",
        default="results/stage2_xgboost_results_v3.json",
    )
    parser.add_argument("--stage1-model", default="models/stage1_category_mlp.pkl")
    parser.add_argument("--input-mode", default="ingredients", choices=["ingredients", "product_name"])
    parser.add_argument("--skip-labse", action="store_true")
    args = parser.parse_args()

    input_label = "Product Name" if args.input_mode == "product_name" else "Ingredients"
    config = ComparisonConfig(
        data_dir=Path(args.data_dir),
        results_dir=Path(args.results_dir),
        plots_dir=Path(args.plots_dir),
        cache_dir=Path(args.cache_dir),
        existing_enhanced_results=Path(args.existing_enhanced_results),
        stage1_model_path=Path(args.stage1_model),
        chart_title=f"Stage 2 Model Comparison — {input_label} on v3 Data (Test Set)",
        preprocessing_label=(
            "v3 product names — word trigrams (1,3) + ingredient_count + extended nutrition"
            if args.input_mode == "product_name"
            else "v3 — word trigrams (1,3) + ingredient_count + extended nutrition"
        ),
        input_mode=args.input_mode,
    )
    run_comparison(config, skip_labse=args.skip_labse)


if False:  # bundled submission — run `compare_all_models_v3.py` from repo root instead
# if __name__ == "__main__":
    main()

# ==============================================================================
# SOURCE MODULE: rebuild_v3_comparison.py
# ==============================================================================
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


if False:  # bundled submission — run `rebuild_v3_comparison.py` from repo root instead
# if __name__ == "__main__":
    main()

# ==============================================================================
# SOURCE MODULE: eco_predict.py
# ==============================================================================
"""
Shared inference for Stage 1 + Stage 2 XGBoost eco-score pipeline.
Used by explain_confidence.py, ingredient_sensitivity.py, and the FastAPI backend.
"""

from __future__ import annotations

import json
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sentence_transformers import SentenceTransformer
from sklearn.neural_network import MLPClassifier

import train_stage2_xgboost as _stage2_mod
import __main__

# Models pickled when train_stage2_xgboost.py was run as __main__
if not hasattr(__main__, "StructuredFeatureEncoder"):
    __main__.StructuredFeatureEncoder = _stage2_mod.StructuredFeatureEncoder

from prepare_mtl_dataset import build_stage1_text, build_stage1_text_product, clean_text
from train_stage2_xgboost import (
    ECO,
    MODEL_PATH,
    STAGE1_MODEL_PATH,
    StructuredFeatureEncoder,
    ensemble_eco_probs,
    predict_coral,
    to_tier,
)

NUTRITION_COLS = [
    "energy-kcal_100g",
    "proteins_100g",
    "fat_100g",
    "carbohydrates_100g",
]

NUTRITION_LABELS = {
    "energy-kcal_100g": "calories per 100g",
    "proteins_100g": "protein per 100g",
    "fat_100g": "fat per 100g",
    "carbohydrates_100g": "carbohydrates per 100g",
}

TIER_WORDS = {
    "good": "Good (A–B)",
    "mid": "Mid (C)",
    "bad": "Bad (D–E)",
}

_CLUSTER_NAMES_PATH = Path(__file__).resolve().parent / "data" / "cluster_names.json"
_Z_STATS_PATH = Path(__file__).resolve().parent / "data" / "z_stats.json"
_CLUSTER_NAMES: dict[str, str] | None = None
_Z_STATS: dict[str, dict[str, float]] | None = None
_ENCODER_CACHE: dict[str, SentenceTransformer] = {}
_ENCODER_LOCK = threading.Lock()


def get_sentence_encoder(name: str) -> SentenceTransformer:
    """Load SentenceTransformer once per model id (thread-safe).

    Parallel first loads of the same encoder (e.g. ingredients + product-name
    predict endpoints hit together) otherwise race and can fail with meta-tensor
    errors from HuggingFace.
    """
    with _ENCODER_LOCK:
        cached = _ENCODER_CACHE.get(name)
        if cached is not None:
            return cached
        encoder = SentenceTransformer(name)
        _ENCODER_CACHE[name] = encoder
        return encoder


def load_cluster_names() -> dict[str, str]:
    global _CLUSTER_NAMES
    if _CLUSTER_NAMES is None:
        if _CLUSTER_NAMES_PATH.exists():
            _CLUSTER_NAMES = json.loads(_CLUSTER_NAMES_PATH.read_text())
        else:
            _CLUSTER_NAMES = {}
    return _CLUSTER_NAMES


def cluster_label(cluster_id: int) -> str:
    names = load_cluster_names()
    name = names.get(str(cluster_id), "")
    return name if name else f"Cluster {cluster_id}"


def load_z_stats() -> dict[str, dict[str, float]]:
    global _Z_STATS
    if _Z_STATS is None:
        if _Z_STATS_PATH.exists():
            _Z_STATS = json.loads(_Z_STATS_PATH.read_text())
        else:
            _Z_STATS = {}
    return _Z_STATS


def nutrition_to_zscores(nutrition: dict[str, float] | None) -> dict[str, float]:
    """Convert raw per-100g nutrients to the z-scores Stage 2 was trained on.

    Missing values stay NaN so StructuredFeatureEncoder can impute the train median.
    Passing 0 here would mean 'average calories/fat' (~303 kcal, 17g fat), which
    makes plant-based A products look like typical processed food and predicts D/E.
    """
    stats = load_z_stats()
    out: dict[str, float] = {}
    for col in NUTRITION_COLS:
        if not nutrition or nutrition.get(col) is None:
            out[col] = np.nan
            continue
        raw = float(nutrition[col])
        mean = float(stats.get(col, {}).get("mean", 0.0))
        std = float(stats.get(col, {}).get("std") or 1.0)
        out[col] = (raw - mean) / std
    return out


def zscore_to_raw(col: str, z_value: float) -> float:
    stats = load_z_stats().get(col, {})
    return float(z_value) * float(stats.get("std") or 1.0) + float(stats.get("mean", 0.0))


def _strength_word(abs_shap: float) -> str:
    if abs_shap >= 0.4:
        return "strongly"
    if abs_shap >= 0.15:
        return "moderately"
    return "slightly"




# Contextual hints for common character n-gram patterns in eco-score predictions
_CHAR_PATTERN_HINTS = {
    # Palm oil - major eco-score factor
    "palm": "palm oil indicator (significant environmental impact)",
    "alm ": "may indicate palm oil content",
    "lm o": "typically from palm oil",
    "coco": "coconut or cocoa content",
    "coa ": "may relate to cocoa ingredients",
    # Organic/natural markers - positive signals
    "orga": "suggests organic certification",
    "gani": "part of organic label",
    "bio ": "indicates organic/biological origin",
    "natu": "natural ingredient marker",
    "atur": "part of natural descriptor",
    # Packaging materials - affects eco-score
    "plas": "plastic packaging indicator",
    "asti": "may indicate plastic materials",
    "glas": "glass packaging (recyclable)",
    "card": "cardboard packaging",
    "pape": "paper-based packaging",
    "recy": "recycling or recyclable indicator",
    "ycla": "part of recyclable marker",
    # Sustainable certifications
    "fair": "fair trade certification marker",
    "sust": "sustainability indicator",
    "eco ": "ecological certification",
    "cert": "certification marker",
    # Processing indicators - can affect score
    "arti": "artificial ingredient indicator",
    "fici": "part of artificial marker",
    "colo": "coloring/additive indicator",
    "flav": "flavoring indicator",
    "pres": "preservative indicator",
    "addi": "additive marker",
    "proc": "processed ingredient indicator",
    "ultr": "ultra-processed indicator",
    # Positive ingredient markers
    "frui": "fruit content indicator",
    "vege": "vegetable content",
    "legu": "legume content (positive)",
    "whol": "whole grain indicator",
    "fibe": "fiber content marker",
    "iber": "part of fiber descriptor",
    "vita": "vitamin content",
    "mine": "mineral content",
    # Origin indicators
    "fran": "French origin",
    "ital": "Italian origin",
    "loca": "local sourcing indicator",
    "impo": "imported product marker",
    # Animal products
    "milk": "dairy content",
    "meat": "meat content",
    "fish": "fish/seafood content",
    "egg ": "egg content",
    "chic": "chicken/poultry content",
    "beef": "beef content",
    "pork": "pork content",
}


def _char_pattern_context(snippet: str) -> str:
    """Generate contextual explanation for character n-gram patterns."""
    snippet_lower = snippet.lower().strip()
    
    # Check for exact or partial matches in our hints dictionary
    for pattern, hint in _CHAR_PATTERN_HINTS.items():
        if pattern in snippet_lower or snippet_lower in pattern:
            return hint
    
    # Generate context-aware explanations based on pattern characteristics
    if len(snippet_lower) <= 2:
        return "common letter combination in ingredient names"
    
    # Check for common linguistic patterns
    if snippet_lower.endswith("ing"):
        return "processing method indicator"
    if snippet_lower.endswith("ed "):
        return "processed state descriptor"
    if snippet_lower.endswith("ose"):
        return "sugar type indicator (e.g., glucose, fructose)"
    if snippet_lower.endswith("ate"):
        return "chemical compound or additive marker"
    if snippet_lower.startswith("un") or snippet_lower.startswith("non"):
        return "negation prefix in ingredient descriptor"
    if snippet_lower.endswith("eur") or snippet_lower.endswith("eur"):
        return "may indicate French origin terms"
    if "acid" in snippet_lower:
        return "acid compound indicator"
    if "oil" in snippet_lower:
        return "oil/fat content indicator"
    if "sug" in snippet_lower:
        return "sugar content indicator"
    if "salt" in snippet_lower:
        return "salt/sodium indicator"
    
    return "ingredient/packaging text pattern"

def describe_feature(raw_name: str, feature_value: float) -> dict[str, str]:
    """Turn a model feature id into a short human label + what was observed."""
    kind, _, rest = raw_name.partition(":")
    rest = rest.strip()
    if kind == "nutri":
        label = NUTRITION_LABELS.get(rest, rest.replace("_", " "))
        if np.isnan(feature_value):
            observed = f"{label} was missing on this product"
        else:
            raw = zscore_to_raw(rest, feature_value)
            unit = " kcal" if rest.startswith("energy") else "g"
            observed = f"{label} was {raw:.1f}{unit}"
        return {"kind": "nutrition", "label": label, "observed": observed}
    if kind == "word":
        return {
            "kind": "ingredient text",
            "label": f"the word “{rest}”",
            "observed": (
                f"the ingredient/packaging text contains “{rest}”"
                if feature_value > 0
                else f"the word “{rest}” is weak or absent in the text"
            ),
        }
    if kind == "char":
        snippet = rest.strip()
        context = _char_pattern_context(snippet)
        return {
            "kind": "text pattern",
            "label": f"the text snippet “{snippet}”",
            "observed": (
                f"the character pattern “{snippet}” appears in ingredients/packaging ({context})"
                if feature_value > 0
                else f"the text pattern “{snippet}” is weak or absent"
            ),
        }
    if kind == "cluster":
        name = cluster_label(int(rest)) if rest.isdigit() else f"cluster {rest}"
        return {
            "kind": "product group",
            "label": name,
            "observed": f"Stage 1 placed this product near “{name}”",
        }
    if kind == "pkg":
        return {
            "kind": "packaging",
            "label": f"packaging: {rest}",
            "observed": (
                f"packaging includes “{rest}”"
                if feature_value > 0
                else f"packaging does not include “{rest}”"
            ),
        }
    if kind == "cat":
        return {
            "kind": "category",
            "label": f"category: {rest}",
            "observed": (
                f"the product category matches “{rest}”"
                if feature_value > 0
                else f"the product is not in category “{rest}”"
            ),
        }
    if kind == "label":
        return {
            "kind": "label",
            "label": f"label: {rest}",
            "observed": (
                f"the product carries the “{rest}” label"
                if feature_value > 0
                else f"the “{rest}” label is not present"
            ),
        }
    return {
        "kind": "feature",
        "label": raw_name,
        "observed": f"{raw_name} = {feature_value:g}",
    }


def shap_in_words(raw_name: str, shap_value: float, feature_value: float, grade: str) -> dict[str, Any]:
    meta = describe_feature(raw_name, feature_value)
    supports = shap_value > 0
    direction = "supports" if supports else "opposes"
    strength = _strength_word(abs(shap_value))
    grade_u = grade.upper()
    if supports:
        effect = f"{strength} increased the chance of grade {grade_u}"
    else:
        effect = f"{strength} decreased the chance of grade {grade_u}"
    explanation = f"{meta['observed'].capitalize()}. That {effect}."
    return {
        "feature": raw_name,
        "shap_value": round(float(shap_value), 4),
        "feature_value": round(float(feature_value), 4),
        "kind": meta["kind"],
        "label": meta["label"],
        "direction": direction,
        "explanation": explanation,
    }


def narrative_from_shap(
    grade: str,
    confidence: float,
    tier: str,
    shap_rows: list[dict[str, Any]],
) -> str:
    grade_u = grade.upper()
    tier_w = TIER_WORDS.get(tier, tier)
    supports = [r for r in shap_rows if r.get("direction") == "supports"][:2]
    opposes = [r for r in shap_rows if r.get("direction") == "opposes"][:2]
    parts = [
        f"The model predicted Eco-Score {grade_u} "
        f"({confidence * 100:.0f}% confidence, {tier_w} tier)."
    ]
    if supports:
        names = ", ".join(r["label"] for r in supports)
        parts.append(f"The strongest reasons for {grade_u} were {names}.")
    if opposes:
        names = ", ".join(r["label"] for r in opposes)
        parts.append(
            f"Some signals argued against {grade_u} — mainly {names} — "
            f"so the model is not fully certain."
        )
    parts.append(
        "Green / positive SHAP means that signal pushed toward this grade; "
        "red / negative means it pushed away from it."
    )
    return " ".join(parts)


def ingredient_in_words(
    token: str,
    delta_confidence: float,
    grade_if_removed: str,
    grade_flipped: bool,
    base_grade: str,
) -> str:
    base_u = base_grade.upper()
    other_u = grade_if_removed.upper()
    if grade_flipped:
        return (
            f"If you remove “{token}”, the predicted grade would change from {base_u} to {other_u}. "
            f"This ingredient is a key driver of the current score."
        )
    if abs(delta_confidence) < 0.01:
        return (
            f"Removing “{token}” would keep grade {base_u} and barely change confidence. "
            f"It is not a main driver here."
        )
    if delta_confidence > 0:
        return (
            f"Removing “{token}” would keep grade {base_u} but make the model more confident. "
            f"This ingredient currently makes the prediction a bit less sure."
        )
    return (
        f"Removing “{token}” would keep grade {base_u} but lower confidence. "
        f"The model is using this ingredient as supporting evidence for {base_u}."
    )


def parse_ingredients(text: str) -> list[str]:
    text = re.sub(r"\([^)]*\)", "", str(text))
    text = re.sub(r"\d+\.?\d*\s*%", "", text)
    parts = re.split(r"[,;]", text.lower())
    out: list[str] = []
    for p in parts:
        p = re.sub(r"\s+", " ", p).strip()
        if len(p) >= 2 and not p.isdigit():
            out.append(p)
    return out


def parse_name_tokens(text: str) -> list[str]:
    parts = re.split(r"[\s,/|+\-]+", str(text).lower())
    out: list[str] = []
    for p in parts:
        p = re.sub(r"[^a-z0-9]", "", p)
        if len(p) >= 2 and not p.isdigit():
            out.append(p)
    return out


@dataclass
class EcoPrediction:
    grade: str
    confidence: float
    tier: str
    probabilities: dict[str, float]
    coral_rank_probs: list[float]
    stage1_top_clusters: list[dict[str, Any]] = field(default_factory=list)


class EcoPredictor:
    def __init__(
        self,
        stage2_path: Path | str = MODEL_PATH,
        stage1_path: Path | str = STAGE1_MODEL_PATH,
        input_mode: str = "ingredients",
    ) -> None:
        self.input_mode = "product_name" if input_mode == "product_name" else "ingredients"
        self.stage2_path = Path(stage2_path)
        self.stage1_path = Path(stage1_path)
        self.bundle = joblib.load(self.stage2_path)
        self.vectorizers = self.bundle["vectorizers"]
        self.structured_encoder: StructuredFeatureEncoder = self.bundle["structured_encoder"]
        self.coral_models = self.bundle["coral_models"]
        self.eco_multi = self.bundle["eco_multi"]
        self.coral_weight = float(self.bundle["coral_ensemble_weight"])
        self.tier_clf = self.bundle.get("tier_clf")

        s1 = joblib.load(self.stage1_path)
        self.stage1_encoder = get_sentence_encoder(s1["encoder_name"])
        self.stage1_clf: MLPClassifier = s1["classifier"]

    def _soft_probs(self, stage1_text: str) -> list[float]:
        emb = self.stage1_encoder.encode([stage1_text], show_progress_bar=False)
        probs = self.stage1_clf.predict_proba(emb)[0]
        return probs.tolist()

    def _row_df(
        self,
        ingredients_text: str,
        packaging: str = "",
        category: str = "",
        labels: str = "",
        nutrition: dict[str, float] | None = None,
    ) -> pd.DataFrame:
        clean_main = clean_text(ingredients_text)
        clean_pkg = clean_text(packaging.replace("|", ","))
        if self.input_mode == "product_name":
            stage1_text = build_stage1_text_product(clean_main, clean_pkg)
        else:
            stage1_text = build_stage1_text(clean_main, clean_pkg)
        soft_probs = self._soft_probs(stage1_text)
        row = {
            "clean_ingredients": clean_main,
            "clean_product_name": clean_main,
            "clean_packaging": clean_pkg,
            "stage1_text": stage1_text,
            "main_category_en": category or "unknown",
            "labels_en": labels or "",
            "soft_probs": json.dumps(soft_probs),
        }
        row.update(nutrition_to_zscores(nutrition))
        return pd.DataFrame([row])

    def _features(self, df: pd.DataFrame) -> csr_matrix:
        word = self.vectorizers["word"]
        char = self.vectorizers["char"]
        text = df["stage1_text"].fillna("")
        soft = csr_matrix(np.stack(df["soft_probs"].apply(json.loads).values))
        struct = self.structured_encoder.transform(df)
        return hstack([word.transform(text), char.transform(text), soft, struct])

    def predict_row(self, df: pd.DataFrame) -> EcoPrediction:
        X = self._features(df)
        _, coral_probs = predict_coral(self.coral_models, X)
        multi_probs = self.eco_multi.predict_proba(X)
        final = ensemble_eco_probs(coral_probs, multi_probs, self.coral_weight)[0]
        pred_id = int(np.argmax(final))
        grade = ECO[pred_id]

        soft = json.loads(df["soft_probs"].iloc[0])
        top_idx = np.argsort(soft)[::-1][:3]
        clusters = [
            {
                "cluster_id": int(i),
                "name": cluster_label(int(i)),
                "probability": round(float(soft[i]), 4),
            }
            for i in top_idx
        ]

        rank_stack = np.column_stack([m.predict_proba(X)[:, 1] for m in self.coral_models])[0]

        return EcoPrediction(
            grade=grade,
            confidence=float(final[pred_id]),
            tier=to_tier(grade),
            probabilities={g: round(float(final[i]), 4) for i, g in enumerate(ECO)},
            coral_rank_probs=[round(float(x), 4) for x in rank_stack.tolist()],
            stage1_top_clusters=clusters,
        )

    def predict(
        self,
        ingredients_text: str,
        packaging: str = "",
        category: str = "",
        labels: str = "",
        nutrition: dict[str, float] | None = None,
    ) -> EcoPrediction:
        df = self._row_df(ingredients_text, packaging, category, labels, nutrition)
        return self.predict_row(df)

    def _feature_names(self) -> list[str]:
        word_names = self.vectorizers["word"].get_feature_names_out()
        char_names = self.vectorizers["char"].get_feature_names_out()
        return (
            [f"word:{n}" for n in word_names]
            + [f"char:{n}" for n in char_names]
            + [f"cluster:{i}" for i in range(30)]
            + [f"pkg:{t}" for t in self.structured_encoder.packaging_vocab]
            + [f"cat:{c}" for c in self.structured_encoder.category_vocab]
            + [f"label:{t}" for t in self.structured_encoder.label_vocab]
            + [f"nutri:{c}" for c in NUTRITION_COLS]
        )

    @staticmethod
    def _shap_vector_for_class(shap_vals: Any, pred_id: int, n_features: int) -> np.ndarray:
        arr = shap_vals.values if hasattr(shap_vals, "values") else shap_vals
        if isinstance(arr, list):
            chosen = np.asarray(arr[min(pred_id, len(arr) - 1)])
            if chosen.ndim == 2:
                chosen = chosen[0]
            return np.asarray(chosen, dtype=float).reshape(-1)

        arr = np.asarray(arr, dtype=float)
        if arr.ndim == 3:
            if arr.shape[1] == n_features:
                return arr[0, :, min(pred_id, arr.shape[2] - 1)]
            if arr.shape[2] == n_features:
                return arr[0, min(pred_id, arr.shape[1] - 1), :]
            return arr[0].reshape(-1)[:n_features]
        if arr.ndim == 2:
            if arr.shape[1] == n_features:
                return arr[0]
            if arr.shape[0] == n_features and arr.shape[1] <= 10:
                return arr[:, min(pred_id, arr.shape[1] - 1)]
            return arr[0]
        return arr.reshape(-1)

    def explain_shap_top_features(self, df: pd.DataFrame, top_n: int = 15) -> list[dict[str, Any]]:
        try:
            import shap
        except ImportError:
            return []

        X = self._features(df)
        n_features = int(X.shape[1])
        explainer = shap.TreeExplainer(self.eco_multi)
        shap_vals = explainer.shap_values(X)
        pred_id = int(np.argmax(self.eco_multi.predict_proba(X)[0]))
        values = self._shap_vector_for_class(shap_vals, pred_id, n_features)
        names = self._feature_names()
        dense = X.toarray()[0]
        n = min(len(names), values.size, dense.size)
        if n == 0:
            return []
        scored = [(names[i], float(values[i]), float(dense[i])) for i in range(n)]
        scored.sort(key=lambda x: abs(x[1]), reverse=True)
        grade = ECO[pred_id]
        return [shap_in_words(nme, s, v, grade) for nme, s, v in scored[:top_n]]

    def ingredient_attributions(
        self, ingredients_text: str, packaging: str = "", **kwargs: Any
    ) -> list[dict[str, Any]]:
        """Map ingredient tokens to approximate impact via leave-one-out confidence delta."""
        base_df = self._row_df(ingredients_text, packaging, **kwargs)
        base = self.predict_row(base_df)
        tokens = (
            parse_name_tokens(ingredients_text)
            if self.input_mode == "product_name"
            else parse_ingredients(ingredients_text)
        )
        if not tokens:
            tokens = [ingredients_text.strip().lower()]

        results = []
        for tok in tokens:
            pattern = re.compile(re.escape(tok), re.I)
            reduced = pattern.sub("", ingredients_text)
            reduced = re.sub(r"\s+", " ", reduced).strip(" ,;")
            if not reduced:
                continue
            pred = self.predict(reduced, packaging, **kwargs)
            delta = round(pred.confidence - base.confidence, 4)
            flipped = pred.grade != base.grade
            results.append(
                {
                    "ingredient": tok,
                    "delta_confidence": delta,
                    "grade_if_removed": pred.grade,
                    "grade_flipped": flipped,
                    "explanation": ingredient_in_words(
                        tok, delta, pred.grade, flipped, base.grade
                    ),
                }
            )
        results.sort(key=lambda x: abs(x["delta_confidence"]), reverse=True)
        return results

# ==============================================================================
# SOURCE MODULE: eco_predict_v3.py
# ==============================================================================
"""
V3 inference — isolated from v1/v2 prediction pipelines.

Usage:
  from eco_predict_v3 import EcoPredictorV3
  pred = EcoPredictorV3().predict(ingredients, packaging, category=..., labels=..., nutrition={...})
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack

import train_stage2_xgboost_v3 as _v3_mod
import __main__

if not hasattr(__main__, "StructuredFeatureEncoderV3"):
    __main__.StructuredFeatureEncoderV3 = _v3_mod.StructuredFeatureEncoderV3

from eco_predict import (
    cluster_label,
    get_sentence_encoder,
    parse_ingredients,
    ingredient_in_words,
)
from prepare_mtl_dataset import build_stage1_text, clean_text
from train_stage2_xgboost import ECO, predict_coral, to_tier
from train_stage2_xgboost_v3 import (
    MODEL_PATH,
    NUTRITION_COLS_V3,
    StructuredFeatureEncoderV3,
)
from train_stage2_xgboost_v2 import (
    apply_temperature,
    blend_three_way,
    hierarchical_refine_probs,
)

STAGE1_MODEL_PATH = Path("models/stage1_category_mlp.pkl")
Z_STATS_V3_PATH = Path("data/z_stats_v3.json")


@dataclass
class EcoPredictionV3:
    grade: str
    confidence: float
    tier: str
    probabilities: dict[str, float]
    low_confidence: bool
    confidence_margin: float
    ingredient_count: int
    model_version: str = "v3"
    stage1_top_clusters: list[dict[str, Any]] = field(default_factory=list)
    runner_up_grade: str | None = None


def load_z_stats_v3() -> dict[str, dict[str, float]]:
    if not Z_STATS_V3_PATH.exists():
        raise FileNotFoundError(
            f"Missing {Z_STATS_V3_PATH}. Run python3 prepare_mtl_dataset_v3.py first."
        )
    return json.loads(Z_STATS_V3_PATH.read_text())


def nutrition_to_zscores_v3(nutrition: dict[str, float] | None) -> dict[str, float]:
    """Convert raw nutrition values to z-scores for v3 model."""
    stats = load_z_stats_v3()
    out: dict[str, float] = {}
    for col in NUTRITION_COLS_V3:
        if not nutrition or nutrition.get(col) is None:
            out[col] = np.nan
            continue
        raw = float(nutrition[col])
        mean = float(stats.get(col, {}).get("mean", 0.0))
        std = float(stats.get(col, {}).get("std") or 1.0)
        out[col] = (raw - mean) / std
    return out


def count_ingredients(text: str) -> int:
    """Count distinct ingredients from ingredient list text."""
    if not isinstance(text, str) or not text.strip():
        return 0
    text = re.sub(r"\([^)]*\)", "", text)
    text = re.sub(r"\d+\.?\d*\s*%", "", text)
    parts = re.split(r"[,;]", text.lower())
    count = 0
    for p in parts:
        p = re.sub(r"\s+", " ", p).strip()
        if len(p) >= 2 and not p.isdigit():
            count += 1
    return count


def ingredient_count_to_zscore(count: int) -> float:
    """Convert ingredient count to z-score."""
    stats = load_z_stats_v3()
    ing_stats = stats.get("ingredient_count", {"mean": 10.0, "std": 7.0})
    mean = float(ing_stats.get("mean", 10.0))
    std = float(ing_stats.get("std") or 1.0)
    return (count - mean) / std


class EcoPredictorV3:
    def __init__(
        self,
        stage2_path: Path | str = MODEL_PATH,
        stage1_path: Path | str = STAGE1_MODEL_PATH,
    ) -> None:
        self.stage2_path = Path(stage2_path)
        if not self.stage2_path.exists():
            raise FileNotFoundError(
                f"V3 model not found at {self.stage2_path}. Run python3 train_stage2_xgboost_v3.py"
            )
        self.bundle = joblib.load(self.stage2_path)
        self.vectorizers = self.bundle["vectorizers"]
        self.structured_encoder: StructuredFeatureEncoderV3 = self.bundle["structured_encoder"]
        self.coral_models = self.bundle["coral_models"]
        self.eco_multi = self.bundle["eco_multi"]
        self.eco_alt = self.bundle["eco_alt"]
        self.tier_clf = self.bundle["tier_clf"]
        self.good_head = self.bundle.get("good_head")
        self.bad_head = self.bundle.get("bad_head")
        self.ensemble_weights = tuple(self.bundle["ensemble_weights"])
        self.hier_weight = float(self.bundle["hier_weight"])
        self.temperature = float(self.bundle["temperature"])
        self.abstain_threshold = float(self.bundle.get("abstain_margin_threshold", 0.15))

        s1 = joblib.load(stage1_path)
        self.stage1_encoder = get_sentence_encoder(s1["encoder_name"])
        self.stage1_clf = s1["classifier"]

    def _soft_probs(self, stage1_text: str) -> list[float]:
        emb = self.stage1_encoder.encode([stage1_text], show_progress_bar=False)
        return self.stage1_clf.predict_proba(emb)[0].tolist()

    def _row_df(
        self,
        ingredients_text: str,
        packaging: str = "",
        category: str = "",
        labels: str = "",
        nutrition: dict[str, float] | None = None,
    ) -> pd.DataFrame:
        clean_main = clean_text(ingredients_text)
        clean_pkg = clean_text(packaging.replace("|", ","))
        stage1_text = build_stage1_text(clean_main, clean_pkg)
        
        # Count ingredients
        ing_count = count_ingredients(ingredients_text)
        ing_count_zscore = ingredient_count_to_zscore(ing_count)
        
        row = {
            "clean_ingredients": clean_main,
            "clean_packaging": clean_pkg,
            "stage1_text": stage1_text,
            "main_category_en": category or "unknown",
            "labels_en": labels or "",
            "soft_probs": json.dumps(self._soft_probs(stage1_text)),
            "ingredient_count": ing_count,
            "ingredient_count_zscore": ing_count_zscore,
        }
        row.update(nutrition_to_zscores_v3(nutrition))
        return pd.DataFrame([row])

    def _features(self, df: pd.DataFrame) -> csr_matrix:
        word = self.vectorizers["word"]
        char = self.vectorizers["char"]
        text = df["stage1_text"].fillna("")
        soft = csr_matrix(np.stack(df["soft_probs"].apply(json.loads).values))
        struct = self.structured_encoder.transform(df)
        return hstack([word.transform(text), char.transform(text), soft, struct])

    def predict_row(self, df: pd.DataFrame) -> EcoPredictionV3:
        X = self._features(df)
        _, coral_probs = predict_coral(self.coral_models, X)
        multi_probs = self.eco_multi.predict_proba(X)
        alt_probs = self.eco_alt.predict_proba(X)
        flat = blend_three_way(coral_probs, multi_probs, alt_probs, self.ensemble_weights)

        tier_probs = self.tier_clf.predict_proba(X)
        hier = hierarchical_refine_probs(flat, tier_probs, self.good_head, self.bad_head, X)
        combined = (1.0 - self.hier_weight) * flat + self.hier_weight * hier
        combined = np.clip(combined, 1e-6, None)
        combined /= combined.sum(axis=1, keepdims=True)

        final = apply_temperature(combined, self.temperature)[0]
        pred_id = int(np.argmax(final))
        sorted_probs = np.sort(final)[::-1]
        margin = float(sorted_probs[0] - sorted_probs[1])
        runner_up_id = int(np.argsort(final)[-2])

        soft = json.loads(df["soft_probs"].iloc[0])
        top_idx = np.argsort(soft)[::-1][:3]
        clusters = [
            {
                "cluster_id": int(i),
                "name": cluster_label(int(i)),
                "probability": round(float(soft[i]), 4),
            }
            for i in top_idx
        ]

        return EcoPredictionV3(
            grade=ECO[pred_id],
            confidence=float(final[pred_id]),
            tier=to_tier(ECO[pred_id]),
            probabilities={g: round(float(final[i]), 4) for i, g in enumerate(ECO)},
            low_confidence=margin < self.abstain_threshold,
            confidence_margin=round(margin, 4),
            ingredient_count=int(df["ingredient_count"].iloc[0]),
            stage1_top_clusters=clusters,
            runner_up_grade=ECO[runner_up_id],
        )

    def predict(
        self,
        ingredients_text: str,
        packaging: str = "",
        category: str = "",
        labels: str = "",
        nutrition: dict[str, float] | None = None,
    ) -> EcoPredictionV3:
        return self.predict_row(
            self._row_df(ingredients_text, packaging, category, labels, nutrition)
        )

    def ingredient_attributions(
        self, ingredients_text: str, packaging: str = "", **kwargs: Any
    ) -> list[dict[str, Any]]:
        """Map ingredient tokens to approximate impact via leave-one-out confidence delta."""
        base_df = self._row_df(ingredients_text, packaging, **kwargs)
        base = self.predict_row(base_df)
        tokens = parse_ingredients(ingredients_text) or [ingredients_text.strip().lower()]
        results = []
        for tok in tokens:
            reduced = re.sub(re.escape(tok), "", ingredients_text, flags=re.I)
            reduced = re.sub(r"\s+", " ", reduced).strip(" ,;")
            if not reduced:
                continue
            pred = self.predict(reduced, packaging, **kwargs)
            delta = round(pred.confidence - base.confidence, 4)
            flipped = pred.grade != base.grade
            results.append(
                {
                    "ingredient": tok,
                    "delta_confidence": delta,
                    "grade_if_removed": pred.grade,
                    "grade_flipped": flipped,
                    "explanation": ingredient_in_words(
                        tok, delta, pred.grade, flipped, base.grade
                    ),
                }
            )
        results.sort(key=lambda x: abs(x["delta_confidence"]), reverse=True)
        return results

# ==============================================================================
# SOURCE MODULE: eco_predict_labse_v3.py
# ==============================================================================
"""LaBSE + CORAL v3 inference — full structured pipeline (production model for /v3)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

from eco_predict import (
    cluster_label,
    get_sentence_encoder,
    ingredient_in_words,
    parse_ingredients,
    shap_in_words,
)
from eco_predict_v3 import (
    count_ingredients,
    ingredient_count_to_zscore,
    nutrition_to_zscores_v3,
)
from labse_coral_v3_core import LaBSEMLPCoral
from labse_ingredient_encoding import build_labse_stage1_text, encode_labse_hybrid, max_pool_token_embeddings, _encode_unique_tokens
from prepare_mtl_dataset import build_stage1_text, build_stage1_text_product, clean_text
from train_stage2_xgboost import ECO, ECO2ID, to_tier
from train_stage2_xgboost_v3 import NUTRITION_COLS_V3, StructuredFeatureEncoderV3

MODEL_PATH_ING = Path("models/stage2_labse_coral_v3_hybrid.pkl") if Path(
    "models/stage2_labse_coral_v3_hybrid.pkl"
).exists() else Path("models/stage2_labse_coral_v3.pkl")
MODEL_PATH_ING_HYBRID = Path("models/stage2_labse_coral_v3_hybrid.pkl")
MODEL_PATH_PRODUCT = Path("models/stage2_labse_product_name_v3.pkl")
STAGE1_ING = Path("models/stage1_category_mlp.pkl")
STAGE1_PRODUCT = Path("models/stage1_product_name_mlp.pkl")
DEVICE = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")


@dataclass
class LaBSEPredictionV3:
    grade: str
    confidence: float
    tier: str
    probabilities: dict[str, float]
    low_confidence: bool
    confidence_margin: float
    ingredient_count: int
    model_version: str = "labse_coral_v3"
    stage1_top_clusters: list[dict[str, Any]] = field(default_factory=list)
    runner_up_grade: str | None = None


class LaBSEPredictorV3:
    def __init__(
        self,
        model_path: Path | str | None = None,
        stage1_path: Path | str | None = None,
        input_mode: str = "ingredients",
    ) -> None:
        self.input_mode = input_mode
        if model_path is None:
            model_path = MODEL_PATH_PRODUCT if input_mode == "product_name" else MODEL_PATH_ING
        if stage1_path is None:
            stage1_path = STAGE1_PRODUCT if input_mode == "product_name" else STAGE1_ING
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"LaBSE v3 model not found at {self.model_path}. "
                "Run python3 compare_all_models_v3.py or train_labse_product_name_v3.py"
            )
        bundle = joblib.load(self.model_path)
        self.labse_name: str = bundle["labse_name"]
        self.structured_encoder: StructuredFeatureEncoderV3 = bundle["structured_encoder"]
        self.in_dim: int = int(bundle["in_dim"])
        self.abstain_threshold = float(bundle.get("abstain_margin_threshold", 0.15))
        self.hybrid_encoding = bool(bundle.get("hybrid_encoding", False))
        self.compact_ingredients = bool(bundle.get("compact_ingredients", False))

        self.model = LaBSEMLPCoral(self.in_dim).to(DEVICE)
        self.model.load_state_dict(bundle["model_state"])
        self.model.eval()

        s1 = joblib.load(stage1_path)
        self.stage1_encoder = get_sentence_encoder(s1["encoder_name"])
        self.stage1_clf = s1["classifier"]
        self.labse_encoder = SentenceTransformer(self.labse_name)

    def _soft_probs(self, stage1_text: str) -> list[float]:
        emb = self.stage1_encoder.encode([stage1_text], show_progress_bar=False)
        return self.stage1_clf.predict_proba(emb)[0].tolist()

    def _row_df(
        self,
        ingredients_text: str,
        packaging: str = "",
        category: str = "",
        labels: str = "",
        nutrition: dict[str, float] | None = None,
    ) -> pd.DataFrame:
        clean_main = clean_text(ingredients_text)
        clean_pkg = clean_text(packaging.replace("|", ","))
        if self.input_mode == "product_name":
            stage1_text = build_stage1_text_product(clean_main, clean_pkg)
        else:
            stage1_text = build_stage1_text(clean_main, clean_pkg)

        ing_count = count_ingredients(ingredients_text) if self.input_mode != "product_name" else 0
        ing_count_zscore = ingredient_count_to_zscore(ing_count) if ing_count else 0.0

        row = {
            "clean_ingredients": clean_main,
            "clean_product_name": clean_main,
            "clean_packaging": clean_pkg,
            "stage1_text": stage1_text,
            "main_category_en": category or "unknown",
            "labels_en": labels or "",
            "soft_probs": json.dumps(self._soft_probs(stage1_text)),
            "ingredient_count": ing_count,
            "ingredient_count_zscore": ing_count_zscore,
        }
        row.update(nutrition_to_zscores_v3(nutrition))
        return pd.DataFrame([row])

    def _labse_matrix(self, df: pd.DataFrame) -> np.ndarray:
        if self.hybrid_encoding and self.input_mode == "ingredients":
            texts = [
                build_labse_stage1_text(
                    str(row.get("clean_ingredients", "")),
                    str(row.get("clean_packaging", "")),
                )
                for _, row in df.iterrows()
            ]
            sent = self.labse_encoder.encode(texts, show_progress_bar=False, normalize_embeddings=True)
            sent = np.asarray(sent, dtype=np.float32)
            token_lists = [
                parse_ingredients(str(row.get("clean_ingredients", ""))) or []
                for _, row in df.iterrows()
            ]
            emb_map = _encode_unique_tokens(self.labse_encoder, token_lists)
            max_emb = max_pool_token_embeddings(token_lists, emb_map, dim=sent.shape[1])
            return np.concatenate([sent, max_emb], axis=1).astype(np.float32)

        texts = df["stage1_text"].fillna("").tolist()
        if self.compact_ingredients and self.input_mode == "ingredients":
            texts = [
                build_labse_stage1_text(
                    str(row.get("clean_ingredients", "")),
                    str(row.get("clean_packaging", "")),
                )
                for _, row in df.iterrows()
            ]
        emb = self.labse_encoder.encode(texts, show_progress_bar=False, normalize_embeddings=True)
        return np.asarray(emb, dtype=np.float32)

    def _vector(self, df: pd.DataFrame) -> np.ndarray:
        emb = self._labse_matrix(df)
        soft = np.stack(df["soft_probs"].apply(json.loads).values).astype(np.float32)
        struct = self.structured_encoder.transform(df).toarray().astype(np.float32)
        return np.concatenate([emb, soft, struct], axis=1).astype(np.float32)

    def _probs_from_vector(self, X: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            x = torch.tensor(X, dtype=torch.float32).to(DEVICE)
            return self.model.predict_probs(x).cpu().numpy()

    def predict_row(self, df: pd.DataFrame) -> LaBSEPredictionV3:
        probs = self._probs_from_vector(self._vector(df))[0]
        pred_id = int(np.argmax(probs))
        sorted_probs = np.sort(probs)[::-1]
        margin = float(sorted_probs[0] - sorted_probs[1])
        runner_up_id = int(np.argsort(probs)[-2])

        soft = json.loads(df["soft_probs"].iloc[0])
        top_idx = np.argsort(soft)[::-1][:3]
        clusters = [
            {
                "cluster_id": int(i),
                "name": cluster_label(int(i)),
                "probability": round(float(soft[i]), 4),
            }
            for i in top_idx
        ]

        return LaBSEPredictionV3(
            grade=ECO[pred_id],
            confidence=float(probs[pred_id]),
            tier=to_tier(ECO[pred_id]),
            probabilities={g: round(float(probs[i]), 4) for i, g in enumerate(ECO)},
            low_confidence=margin < self.abstain_threshold,
            confidence_margin=round(margin, 4),
            ingredient_count=int(df.get("ingredient_count", pd.Series([0])).iloc[0]),
            stage1_top_clusters=clusters,
            runner_up_grade=ECO[runner_up_id],
        )

    def predict(
        self,
        ingredients_text: str,
        packaging: str = "",
        category: str = "",
        labels: str = "",
        nutrition: dict[str, float] | None = None,
    ) -> LaBSEPredictionV3:
        return self.predict_row(
            self._row_df(ingredients_text, packaging, category, labels, nutrition)
        )

    def ingredient_attributions(
        self, ingredients_text: str, packaging: str = "", **kwargs: Any
    ) -> list[dict[str, Any]]:
        base = self.predict(ingredients_text, packaging, **kwargs)
        tokens = parse_ingredients(ingredients_text) or [ingredients_text.strip().lower()]
        results = []
        for tok in tokens:
            reduced = re.sub(re.escape(tok), "", ingredients_text, flags=re.I)
            reduced = re.sub(r"\s+", " ", reduced).strip(" ,;")
            if not reduced:
                continue
            pred = self.predict(reduced, packaging, **kwargs)
            delta = round(pred.confidence - base.confidence, 4)
            flipped = pred.grade != base.grade
            results.append(
                {
                    "ingredient": tok,
                    "delta_confidence": delta,
                    "grade_if_removed": pred.grade,
                    "grade_flipped": flipped,
                    "explanation": ingredient_in_words(
                        tok, delta, pred.grade, flipped, base.grade
                    ),
                }
            )
        results.sort(key=lambda x: abs(x["delta_confidence"]), reverse=True)
        return results

    def explain_feature_drivers(self, df: pd.DataFrame, top_n: int = 15) -> list[dict[str, Any]]:
        """Perturbation-based drivers on structured packaging, nutrition, and clusters."""
        base_probs = self._probs_from_vector(self._vector(df))[0]
        pred_id = int(np.argmax(base_probs))
        grade = ECO[pred_id]
        base_conf = float(base_probs[pred_id])
        drivers: list[tuple[str, float, float]] = []

        row = df.iloc[0].copy()
        pkg_tokens = set(str(row.get("clean_packaging", "")).split())
        for tok in self.structured_encoder.packaging_vocab:
            if tok not in pkg_tokens:
                continue
            trial = df.copy()
            new_pkg = " ".join(t for t in str(trial.at[0, "clean_packaging"]).split() if t != tok)
            trial.at[0, "clean_packaging"] = new_pkg
            if self.input_mode == "product_name":
                trial.at[0, "stage1_text"] = build_stage1_text_product(
                    trial.at[0, "clean_product_name"], new_pkg
                )
            else:
                trial.at[0, "stage1_text"] = build_stage1_text(
                    trial.at[0, "clean_ingredients"], new_pkg
                )
            probs = self._probs_from_vector(self._vector(trial))[0]
            drivers.append((f"pkg:{tok}", float(probs[pred_id]) - base_conf, 1.0))

        for col in NUTRITION_COLS_V3:
            if col not in df.columns:
                continue
            val = df.at[0, col]
            if pd.isna(val):
                continue
            trial = df.copy()
            trial.at[0, col] = 0.0
            probs = self._probs_from_vector(self._vector(trial))[0]
            drivers.append((f"nutri:{col}", float(probs[pred_id]) - base_conf, float(val)))

        soft = json.loads(row["soft_probs"])
        top_clusters = np.argsort(soft)[::-1][:5]
        for cid in top_clusters:
            trial = df.copy()
            s = list(soft)
            orig = s[cid]
            s[cid] = 0.0
            total = sum(s) or 1.0
            s = [x / total for x in s]
            trial.at[0, "soft_probs"] = json.dumps(s)
            probs = self._probs_from_vector(self._vector(trial))[0]
            drivers.append((f"cluster:{cid}", float(probs[pred_id]) - base_conf, float(orig)))

        drivers.sort(key=lambda x: abs(x[1]), reverse=True)
        return [
            shap_in_words(name, delta, val, grade)
            for name, delta, val in drivers[:top_n]
        ]

# ==============================================================================
# SOURCE MODULE: predict_v3.py
# ==============================================================================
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


if False:  # bundled submission — run `predict_v3.py` from repo root instead
# if __name__ == "__main__":
    main()

# ==============================================================================
# SOURCE MODULE: explain_ingredients.py
# ==============================================================================
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import numpy as np

# Load data
df = pd.read_csv("data/train_part1_clean_ingredients.csv").dropna()

# TF-IDF
vectorizer = TfidfVectorizer(max_features=1000)
X = vectorizer.fit_transform(df["clean_ingredients"])
y = df["environmental_score_grade"]

# Train Model
clf = LogisticRegression(max_iter=1000, multi_class='multinomial')
clf.fit(X, y)

# Get feature names
feature_names = np.array(vectorizer.get_feature_names_out())

# Extract top features for A and E
print("=== INGREDIENTS INFLUENCING GRADE A ===")
class_A_idx = list(clf.classes_).index('a')
top_A_indices = clf.coef_[class_A_idx].argsort()[-15:][::-1]
for i in top_A_indices:
    print(f"{feature_names[i]}: {clf.coef_[class_A_idx][i]:.4f}")

print("\n=== INGREDIENTS INFLUENCING GRADE E ===")
class_E_idx = list(clf.classes_).index('e')
top_E_indices = clf.coef_[class_E_idx].argsort()[-15:][::-1]
for i in top_E_indices:
    print(f"{feature_names[i]}: {clf.coef_[class_E_idx][i]:.4f}")

# ==============================================================================
# SOURCE MODULE: ingredient_importance.py
# ==============================================================================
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


if False:  # bundled submission — run `ingredient_importance.py` from repo root instead
# if __name__ == "__main__":
    main()

# ==============================================================================
# SOURCE MODULE: api/main.py
# ==============================================================================
"""FastAPI backend for eco-score prediction and model comparison."""

from __future__ import annotations

import json
import sys
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eco_predict import EcoPredictor, narrative_from_shap  # noqa: E402

V2_MODEL_PATH = ROOT / "models" / "stage2_xgboost_eco_v2.pkl"
V2_RESULTS_PATH = ROOT / "results" / "stage2_xgboost_results_v2.json"
V3_MODEL_PATH = ROOT / "models" / "stage2_xgboost_eco_v3.pkl"
LABSE_V3_MODEL_PATH = ROOT / "models" / "stage2_labse_coral_v3.pkl"
LABSE_V3_MODEL_PATH_HYBRID = ROOT / "models" / "stage2_labse_coral_v3_hybrid.pkl"
LABSE_V3_PRODUCT_MODEL_PATH = ROOT / "models" / "stage2_labse_product_name_v3.pkl"
V3_RESULTS_PATH = ROOT / "results" / "stage2_xgboost_results_v3.json"
V3_COMPARISON_PATH = ROOT / "results" / "v3" / "comparison_summary.json"
V3_LABSE_ING_RESULTS = ROOT / "results" / "v3" / "labse_coral_v3_results.json"
V3_LABSE_ING_HYBRID_RESULTS = ROOT / "results" / "v3" / "labse_coral_v3_hybrid_results.json"
V3_LABSE_PN_RESULTS = ROOT / "results" / "v3" / "product_name" / "labse_coral_v3_results.json"
STAGE1_ING_RESULTS = ROOT / "results" / "stage1_results.json"
STAGE1_PN_RESULTS = ROOT / "results" / "stage1_product_name_results.json"
V3_PRODUCT_NAME_COMPARISON_PATH = ROOT / "results" / "v3" / "product_name_comparison.json"
REVIEW2_PRODUCT_NAME_COMPARISON_PATH = ROOT / "results" / "review2" / "product_name" / "comparison_summary.json"
REVIEW2_BASELINE_PATH = ROOT / "results" / "review2" / "ingredients_baseline.json"
REVIEW2_PRODUCT_NAME_PATH = ROOT / "results" / "review2" / "product_name_baseline.json"
REVIEW2_CROSS_PATH = ROOT / "results" / "review2" / "cross_comparison.json"
REVIEW2_MODELS_DETAIL_PATH = ROOT / "results" / "review2" / "models_detail.json"
_predictor_v2 = None
_predictor_v3 = None
_predictor_labse_v3 = None
_predictor_labse_product_v3 = None

app = FastAPI(title="Eco-Score API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_predictor: Optional[EcoPredictor] = None
_predictor_name: Optional[EcoPredictor] = None
_predictor_lock = threading.Lock()


def get_predictor() -> EcoPredictor:
    global _predictor
    if _predictor is not None:
        return _predictor
    with _predictor_lock:
        if _predictor is None:
            _predictor = EcoPredictor()
        return _predictor


def get_predictor_v2():
    global _predictor_v2
    if not V2_MODEL_PATH.exists():
        raise HTTPException(
            status_code=503,
            detail="V2 model not trained. Run: python3 prepare_mtl_dataset_v2.py && python3 train_stage2_xgboost_v2.py",
        )
    if _predictor_v2 is not None:
        return _predictor_v2
    with _predictor_lock:
        if _predictor_v2 is None:
            from eco_predict_v2 import EcoPredictorV2

            _predictor_v2 = EcoPredictorV2()
        return _predictor_v2


def get_predictor_v3():
    global _predictor_v3
    if not V3_MODEL_PATH.exists():
        raise HTTPException(
            status_code=503,
            detail="V3 model not trained. Run: python3 prepare_mtl_dataset_v3.py && python3 train_stage2_xgboost_v3.py",
        )
    if _predictor_v3 is not None:
        return _predictor_v3
    with _predictor_lock:
        if _predictor_v3 is None:
            from eco_predict_v3 import EcoPredictorV3

            _predictor_v3 = EcoPredictorV3()
        return _predictor_v3


def get_predictor_labse_v3():
    global _predictor_labse_v3
    model_path = LABSE_V3_MODEL_PATH
    if LABSE_V3_MODEL_PATH_HYBRID.exists():
        model_path = LABSE_V3_MODEL_PATH_HYBRID
    if not model_path.exists():
        raise HTTPException(
            status_code=503,
            detail="LaBSE v3 model not trained. Run: python3 train_labse_only_v3.py or train_labse_hybrid_v3.py",
        )
    if _predictor_labse_v3 is not None:
        return _predictor_labse_v3
    with _predictor_lock:
        if _predictor_labse_v3 is None:
            from eco_predict_labse_v3 import LaBSEPredictorV3

            _predictor_labse_v3 = LaBSEPredictorV3(
                model_path=model_path,
                input_mode="ingredients",
            )
        return _predictor_labse_v3


def get_predictor_labse_product_v3():
    global _predictor_labse_product_v3
    if not LABSE_V3_PRODUCT_MODEL_PATH.exists():
        raise HTTPException(
            status_code=503,
            detail="LaBSE product-name v3 model not trained. Run: python3 train_labse_product_name_v3.py",
        )
    if _predictor_labse_product_v3 is not None:
        return _predictor_labse_product_v3
    with _predictor_lock:
        if _predictor_labse_product_v3 is None:
            from eco_predict_labse_v3 import LaBSEPredictorV3

            _predictor_labse_product_v3 = LaBSEPredictorV3(input_mode="product_name")
        return _predictor_labse_product_v3


def get_product_name_predictor() -> EcoPredictor:
    global _predictor_name
    stage2 = ROOT / "models" / "stage2_xgboost_product_name.pkl"
    stage1 = ROOT / "models" / "stage1_product_name_mlp.pkl"
    if not stage2.exists() or not stage1.exists():
        raise HTTPException(
            status_code=503,
            detail="Product-name models are not trained yet. Run python3 train_product_name_pipeline.py",
        )
    if _predictor_name is not None:
        return _predictor_name
    with _predictor_lock:
        if _predictor_name is None:
            _predictor_name = EcoPredictor(
                stage2_path=stage2,
                stage1_path=stage1,
                input_mode="product_name",
            )
        return _predictor_name


@app.on_event("startup")
def preload_models() -> None:
    """Warm both pipelines so parallel demo requests do not race model load."""
    get_predictor()
    try:
        get_product_name_predictor()
    except HTTPException:
        pass


class PredictRequest(BaseModel):
    ingredients: str = Field(..., min_length=1)
    packaging: str = ""
    category: str = ""
    labels: str = ""
    nutrition: Optional[Dict[str, float]] = None


class ProductNameRequest(BaseModel):
    product_name: str = Field(..., min_length=1)
    packaging: str = ""
    category: str = ""
    labels: str = ""
    nutrition: Optional[Dict[str, float]] = None


class PredictResponse(BaseModel):
    grade: str
    confidence: float
    tier: str
    probabilities: Dict[str, float]
    coral_rank_probs: List[float]
    stage1_top_clusters: List[Dict[str, Any]]


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model": "stage2_xgboost_enhanced"}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    try:
        p = get_predictor().predict(
            req.ingredients,
            req.packaging,
            req.category,
            req.labels,
            req.nutrition,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return PredictResponse(
        grade=p.grade,
        confidence=p.confidence,
        tier=p.tier,
        probabilities=p.probabilities,
        coral_rank_probs=p.coral_rank_probs,
        stage1_top_clusters=p.stage1_top_clusters,
    )


@app.post("/explain")
def explain(req: PredictRequest) -> dict:
    try:
        pred = get_predictor()
        df = pred._row_df(
            req.ingredients,
            req.packaging,
            req.category,
            req.labels,
            req.nutrition,
        )
        result = pred.predict_row(df)
        shap_top: List[Dict[str, Any]] = []
        shap_error = None
        try:
            shap_top = pred.explain_shap_top_features(df)
        except Exception as exc:
            shap_error = str(exc)
        attributions = pred.ingredient_attributions(
            req.ingredients,
            req.packaging,
            category=req.category,
            labels=req.labels,
            nutrition=req.nutrition,
        )
        payload: Dict[str, Any] = {
            "prediction": {
                "grade": result.grade,
                "confidence": result.confidence,
                "tier": result.tier,
                "probabilities": result.probabilities,
                "stage1_top_clusters": result.stage1_top_clusters,
            },
            "summary": narrative_from_shap(
                result.grade, result.confidence, result.tier, shap_top
            ),
            "shap_howto": (
                "Each line is one reason the model used. "
                "Supports = pushed toward this grade. Opposes = pushed away from it. "
                "The number is how strong that push was, not a nutrition score."
            ),
            "shap_top_features": shap_top,
            "ingredient_attributions": attributions,
        }
        if shap_error:
            payload["shap_error"] = shap_error
        return payload
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/sensitivity")
def sensitivity(req: PredictRequest) -> dict:
    attrs = get_predictor().ingredient_attributions(
        req.ingredients,
        req.packaging,
        category=req.category,
        labels=req.labels,
        nutrition=req.nutrition,
    )
    return {"ingredient_attributions": attrs}


@app.get("/stats/comparison")
def stats_comparison() -> dict:
    """Final v3 benchmark published to results/comparison_summary.json."""
    path = ROOT / "results" / "comparison_summary.json"
    if not path.exists() and V3_COMPARISON_PATH.exists():
        path = V3_COMPARISON_PATH
    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail="Run python3 publish_review2_results.py to publish final comparison",
        )
    with open(path) as f:
        return json.load(f)


@app.get("/review2/stats/baseline")
def review2_baseline() -> dict:
    """XGBoost baseline, TF-IDF, LaBSE on ingredients (v3 data)."""
    if not REVIEW2_BASELINE_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail="Run python3 publish_review2_results.py after compare_all_models_v3.py",
        )
    with open(REVIEW2_BASELINE_PATH) as f:
        return json.load(f)


@app.get("/review2/stats/product-name")
def review2_product_name() -> dict:
    """All four models trained on product names (v3 data)."""
    if not REVIEW2_PRODUCT_NAME_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail="Run python3 compare_all_models_product_name_v3.py first",
        )
    with open(REVIEW2_PRODUCT_NAME_PATH) as f:
        return json.load(f)


@app.get("/review2/stats/cross")
def review2_cross() -> dict:
    """Ingredients vs product-name side-by-side comparison."""
    if not REVIEW2_CROSS_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail="Run python3 publish_review2_results.py after product-name benchmark",
        )
    with open(REVIEW2_CROSS_PATH) as f:
        return json.load(f)


@app.get("/review2/stats/models-detail")
def review2_models_detail() -> dict:
    """Full per-model metrics, analysis, and confusion matrices for Review 2."""
    if not REVIEW2_MODELS_DETAIL_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail="Run python3 publish_review2_results.py to generate models detail",
        )
    with open(REVIEW2_MODELS_DETAIL_PATH) as f:
        return json.load(f)


@app.get("/importance")
def importance() -> dict:
    path = ROOT / "results" / "ingredient_importance.json"
    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail="Run ingredient_importance.py first",
        )
    with open(path) as f:
        return json.load(f)


@app.get("/stats/fixtures")
def stats_fixtures() -> dict:
    path = ROOT / "results" / "test_fixtures.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="results/test_fixtures.json is missing")
    with open(path) as f:
        return json.load(f)


@app.get("/clusters")
def clusters() -> dict:
    path = ROOT / "data" / "cluster_names.json"
    if not path.exists():
        return {"clusters": {}}
    with open(path) as f:
        names = json.load(f)
    return {
        "clusters": [
            {"cluster_id": int(k), "name": v}
            for k, v in sorted(names.items(), key=lambda kv: int(kv[0]))
        ]
    }


def _explain_with(pred: EcoPredictor, text: str, req_packaging: str, category: str, labels: str, nutrition) -> dict:
    df = pred._row_df(text, req_packaging, category, labels, nutrition)
    result = pred.predict_row(df)
    shap_top: List[Dict[str, Any]] = []
    shap_error = None
    try:
        shap_top = pred.explain_shap_top_features(df)
    except Exception as exc:
        shap_error = str(exc)
    attributions = pred.ingredient_attributions(
        text,
        req_packaging,
        category=category,
        labels=labels,
        nutrition=nutrition,
    )
    payload: Dict[str, Any] = {
        "input_mode": pred.input_mode,
        "prediction": {
            "grade": result.grade,
            "confidence": result.confidence,
            "tier": result.tier,
            "probabilities": result.probabilities,
            "stage1_top_clusters": result.stage1_top_clusters,
        },
        "summary": narrative_from_shap(result.grade, result.confidence, result.tier, shap_top),
        "shap_howto": (
            "Each line is one reason the model used. "
            "Supports = pushed toward this grade. Opposes = pushed away from it."
        ),
        "shap_top_features": shap_top,
        "ingredient_attributions": attributions,
        "stage1": {
            "encoder": "all-mpnet-base-v2",
            "top_clusters": result.stage1_top_clusters,
            "text_used": df["stage1_text"].iloc[0],
        },
    }
    if shap_error:
        payload["shap_error"] = shap_error
    return payload


@app.post("/predict-product-name", response_model=PredictResponse)
def predict_product_name(req: ProductNameRequest) -> PredictResponse:
    try:
        p = get_product_name_predictor().predict(
            req.product_name,
            req.packaging,
            req.category,
            req.labels,
            req.nutrition,
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return PredictResponse(
        grade=p.grade,
        confidence=p.confidence,
        tier=p.tier,
        probabilities=p.probabilities,
        coral_rank_probs=p.coral_rank_probs,
        stage1_top_clusters=p.stage1_top_clusters,
    )


@app.post("/explain-product-name")
def explain_product_name(req: ProductNameRequest) -> dict:
    try:
        return _explain_with(
            get_product_name_predictor(),
            req.product_name,
            req.packaging,
            req.category,
            req.labels,
            req.nutrition,
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/stats/product-name")
def stats_product_name() -> dict:
    path = ROOT / "results" / "product_name_vs_ingredients.json"
    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail="Product-name comparative study not ready. Run python3 train_product_name_pipeline.py",
        )
    with open(path) as f:
        return json.load(f)


class WhatIfRequest(BaseModel):
    ingredients: str = Field(..., min_length=1)
    packaging: str = ""
    category: str = ""
    labels: str = ""
    nutrition: Optional[Dict[str, float]] = None
    modifications: Dict[str, Any] = Field(default_factory=dict)


@app.post("/what-if")
def what_if_analysis(req: WhatIfRequest) -> dict:
    """Run what-if analysis by applying modifications to the input."""
    try:
        pred = get_predictor()
        
        # Get baseline prediction
        base_result = pred.predict(
            req.ingredients,
            req.packaging,
            req.category,
            req.labels,
            req.nutrition,
        )
        
        # Apply modifications
        modified_ingredients = req.ingredients
        modified_packaging = req.packaging
        modified_nutrition = dict(req.nutrition) if req.nutrition else {}
        
        if "remove_ingredient" in req.modifications:
            ingredient = req.modifications["remove_ingredient"]
            import re
            pattern = re.compile(re.escape(ingredient), re.I)
            modified_ingredients = pattern.sub("", modified_ingredients)
            modified_ingredients = re.sub(r"\s+", " ", modified_ingredients).strip(" ,;")
        
        if "add_ingredient" in req.modifications:
            ingredient = req.modifications["add_ingredient"]
            modified_ingredients = f"{modified_ingredients}, {ingredient}".strip(", ")
        
        if "change_packaging" in req.modifications:
            modified_packaging = req.modifications["change_packaging"]
        
        if "nutrition_changes" in req.modifications:
            for key, value in req.modifications["nutrition_changes"].items():
                modified_nutrition[key] = value
        
        # Get modified prediction
        modified_result = pred.predict(
            modified_ingredients,
            modified_packaging,
            req.category,
            req.labels,
            modified_nutrition if modified_nutrition else None,
        )
        
        return {
            "baseline": {
                "grade": base_result.grade,
                "confidence": base_result.confidence,
                "tier": base_result.tier,
                "probabilities": base_result.probabilities,
            },
            "modified": {
                "grade": modified_result.grade,
                "confidence": modified_result.confidence,
                "tier": modified_result.tier,
                "probabilities": modified_result.probabilities,
                "inputs": {
                    "ingredients": modified_ingredients,
                    "packaging": modified_packaging,
                    "nutrition": modified_nutrition,
                },
            },
            "changes": {
                "grade_changed": base_result.grade != modified_result.grade,
                "grade_improved": (
                    ["e", "d", "c", "b", "a"].index(modified_result.grade.lower()) >
                    ["e", "d", "c", "b", "a"].index(base_result.grade.lower())
                ),
                "confidence_delta": modified_result.confidence - base_result.confidence,
                "tier_changed": base_result.tier != modified_result.tier,
            },
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/optimize-packaging")
def optimize_packaging(req: PredictRequest) -> dict:
    """Suggest packaging alternatives to improve eco-score."""
    try:
        pred = get_predictor()
        
        # Get baseline prediction
        base_result = pred.predict(
            req.ingredients,
            req.packaging,
            req.category,
            req.labels,
            req.nutrition,
        )
        
        # Common packaging alternatives ordered by environmental impact
        packaging_alternatives = [
            ("paper, cardboard", "Paper/Cardboard (recyclable, biodegradable)"),
            ("glass", "Glass (reusable, recyclable)"),
            ("aluminium", "Aluminum (recyclable)"),
            ("biodegradable plastic", "Biodegradable plastic"),
            ("plastic", "Standard plastic"),
            ("mixed materials", "Mixed materials (harder to recycle)"),
        ]
        
        recommendations = []
        for alt_pkg, description in packaging_alternatives:
            # Skip if it's already similar to current packaging
            if alt_pkg.lower() in req.packaging.lower():
                continue
            
            alt_result = pred.predict(
                req.ingredients,
                alt_pkg,
                req.category,
                req.labels,
                req.nutrition,
            )
            
            grade_order = ["e", "d", "c", "b", "a"]
            current_idx = grade_order.index(base_result.grade.lower())
            alt_idx = grade_order.index(alt_result.grade.lower())
            
            improvement = alt_idx - current_idx
            
            recommendations.append({
                "packaging": alt_pkg,
                "description": description,
                "predicted_grade": alt_result.grade,
                "confidence": alt_result.confidence,
                "tier": alt_result.tier,
                "probabilities": alt_result.probabilities,
                "improvement_level": improvement,
                "improves_grade": improvement > 0,
                "maintains_grade": improvement == 0,
                "worsens_grade": improvement < 0,
            })
        
        # Sort by improvement level (best first)
        recommendations.sort(key=lambda x: x["improvement_level"], reverse=True)
        
        return {
            "current": {
                "packaging": req.packaging,
                "grade": base_result.grade,
                "confidence": base_result.confidence,
                "tier": base_result.tier,
            },
            "recommendations": recommendations[:5],  # Top 5 recommendations
            "best_alternative": recommendations[0] if recommendations else None,
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/patterns/insights")
def pattern_insights() -> dict:
    """Get learned patterns about ingredients and packaging materials."""
    try:
        import re
        import pandas as pd
        from collections import Counter

        train_paths = [
            ROOT / "data" / "mtl" / "train.csv",
            ROOT / "data" / "train_part1.csv",
            ROOT / "data" / "train_part2.csv",
        ]

        dfs = []
        for p in train_paths:
            if p.exists():
                dfs.append(pd.read_csv(p))
                break
        if not dfs:
            for p in train_paths[1:]:
                if p.exists():
                    dfs.append(pd.read_csv(p, nrows=10000))
            if dfs:
                dfs = [pd.concat(dfs, ignore_index=True)]

        if not dfs:
            raise HTTPException(status_code=404, detail="Training data not found")

        df = dfs[0]
        grade_col = next(
            (c for c in df.columns if "environmental_score_grade" in c.lower()),
            next(c for c in df.columns if "grade" in c.lower()),
        )

        packaging_col = next((c for c in df.columns if c in ("packaging_en", "clean_packaging", "packaging")), None)
        ingredients_col = next((c for c in df.columns if c in ("ingredients_text", "clean_ingredients", "ingredients")), None)

        df = df[df[grade_col].isin(["a", "b", "c", "d", "e"])].copy()
        if "clean_ingredients" in df.columns:
            ingredients_col = "clean_ingredients"

        PER_TIER = 5

        STOP = {
            "with", "from", "that", "this", "pour", "avec", "sans", "the", "and", "des", "les",
            "une", "aux", "dans", "en:", "fr:", "de", "du", "la", "le", "et", "en", "may",
            "contain", "contains", "including", "minimum", "product", "products", "ingredients",
        }

        GENERIC = {
            "salt", "sugar", "water", "wheat", "flour", "cereal", "vegetable", "oil", "fat",
            "added", "disaccharide", "flavouring", "flavoring", "plant", "dairy", "milk",
            "preservative", "antioxidant", "stabiliser", "stabilizer", "emulsifier", "acid",
            "extract", "natural", "organic", "fresh", "pure", "prepared", "preparation",
        }

        def tokenize_packaging(series: pd.Series) -> Counter:
            counter: Counter = Counter()
            for val in series.dropna():
                for raw in re.split(r"[,;|/]", str(val).lower()):
                    tok = re.sub(r"[^a-z0-9\-]", " ", raw).strip()
                    for part in tok.split():
                        if len(part) > 3 and part not in STOP and part not in GENERIC and not part.isdigit():
                            counter[part] += 1
            return counter

        def tokenize_ingredients(series: pd.Series) -> Counter:
            counter: Counter = Counter()
            for val in series.dropna():
                for raw in str(val).lower().split(","):
                    tok = re.sub(r"[^a-z0-9\s\-]", " ", raw).strip()
                    tok = " ".join(tok.split())
                    if len(tok) < 4 or tok in STOP:
                        continue
                    if tok in GENERIC or any(tok == g or tok.startswith(g + " ") for g in GENERIC):
                        continue
                    counter[tok] += 1
            return counter

        def assign_tiers(
            c_top: Counter,
            c_mid: Counter,
            c_low: Counter,
            n_top: int,
            n_mid: int,
            n_low: int,
            *,
            min_total: int = 12,
            min_dominance: float = 2.0,
        ) -> dict[str, list[str]]:
            """Assign each token to exactly one tier where it is clearly dominant."""
            all_tokens = set(c_top) | set(c_mid) | set(c_low)
            buckets: dict[str, list[tuple[str, float]]] = {"top": [], "middle": [], "low": []}

            for tok in all_tokens:
                total = c_top.get(tok, 0) + c_mid.get(tok, 0) + c_low.get(tok, 0)
                if total < min_total:
                    continue

                rt = c_top.get(tok, 0) / max(n_top, 1)
                rm = c_mid.get(tok, 0) / max(n_mid, 1)
                rl = c_low.get(tok, 0) / max(n_low, 1)
                ranked = sorted([("top", rt), ("middle", rm), ("low", rl)], key=lambda x: -x[1])
                best_tier, best_rate = ranked[0]
                second_rate = ranked[1][1]

                if best_rate < 0.0015:
                    continue
                if best_rate / (second_rate + 1e-12) < min_dominance:
                    continue

                # Tier-specific guards so B/C signals don't leak into D/E (and vice versa)
                if best_tier == "low" and not (rl >= rt * 2.0 and rl >= rm * 1.6 and rl > rm):
                    continue
                if best_tier == "top" and not (rt >= rl * 2.0 and rt >= rm * 1.4 and rt > rm):
                    continue
                if best_tier == "middle" and not (rm >= rt * 1.3 and rm >= rl * 1.3):
                    continue

                score = best_rate / (second_rate + 1e-12)
                buckets[best_tier].append((tok, score))

            out: dict[str, list[str]] = {}
            for tier in ("top", "middle", "low"):
                buckets[tier].sort(key=lambda x: (-x[1], x[0]))
                out[tier] = [t for t, _ in buckets[tier][:PER_TIER]]
            return out

        top_df = df[df[grade_col].isin(["a", "b"])]
        mid_df = df[df[grade_col] == "c"]
        low_df = df[df[grade_col].isin(["d", "e"])]

        packaging_tokens: dict[str, list[str]] = {"top": [], "middle": [], "low": []}
        if packaging_col:
            packaging_tokens = assign_tiers(
                tokenize_packaging(top_df[packaging_col]),
                tokenize_packaging(mid_df[packaging_col]),
                tokenize_packaging(low_df[packaging_col]),
                len(top_df),
                len(mid_df),
                len(low_df),
                min_total=10,
                min_dominance=1.8,
            )

        ingredient_tokens: dict[str, list[str]] = {"top": [], "middle": [], "low": []}
        if ingredients_col:
            ingredient_tokens = assign_tiers(
                tokenize_ingredients(top_df[ingredients_col]),
                tokenize_ingredients(mid_df[ingredients_col]),
                tokenize_ingredients(low_df[ingredients_col]),
                len(top_df),
                len(mid_df),
                len(low_df),
                min_total=15,
                min_dominance=2.2,
            )

        grade_dist = df[grade_col].value_counts().to_dict()

        return {
            "packaging": {
                "top_materials": [
                    {"material": m, "impact": "Enriched in A–B vs other grades", "grades": "A-B"}
                    for m in packaging_tokens["top"]
                ],
                "middle_materials": [
                    {"material": m, "impact": "Enriched in C vs other grades", "grades": "C"}
                    for m in packaging_tokens["middle"]
                ],
                "low_materials": [
                    {"material": m, "impact": "Enriched in D–E vs other grades", "grades": "D-E"}
                    for m in packaging_tokens["low"]
                ],
            },
            "ingredients": {
                "top_ingredients": [
                    {"ingredient": i, "association": "More frequent in A–B products", "grades": "A-B"}
                    for i in ingredient_tokens["top"]
                ],
                "middle_ingredients": [
                    {"ingredient": i, "association": "More frequent in C products", "grades": "C"}
                    for i in ingredient_tokens["middle"]
                ],
                "low_ingredients": [
                    {"ingredient": i, "association": "More frequent in D–E products", "grades": "D-E"}
                    for i in ingredient_tokens["low"]
                ],
            },
            "summary": {
                "total_products_analyzed": len(df),
                "grade_distribution": grade_dist,
            },
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


# ── V2 experiment routes (isolated from v1) ──────────────────────────────────


class PredictResponseV2(BaseModel):
    model_version: str = "v2"
    grade: str
    confidence: float
    tier: str
    probabilities: Dict[str, float]
    low_confidence: bool
    confidence_margin: float
    runner_up_grade: Optional[str] = None
    stage1_top_clusters: List[Dict[str, Any]]


@app.get("/v2/health")
def health_v2() -> dict:
    available = V2_MODEL_PATH.exists()
    return {
        "status": "ok" if available else "model_missing",
        "model": "stage2_xgboost_eco_v2",
        "model_available": available,
        "results_path": str(V2_RESULTS_PATH),
    }


@app.get("/v2/stats/results")
def stats_v2_results() -> dict:
    if not V2_RESULTS_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail="Run python3 train_stage2_xgboost_v2.py to generate results",
        )
    with open(V2_RESULTS_PATH) as f:
        return json.load(f)


@app.post("/v2/predict", response_model=PredictResponseV2)
def predict_v2(req: PredictRequest) -> PredictResponseV2:
    try:
        p = get_predictor_v2().predict(
            req.ingredients,
            req.packaging,
            req.category,
            req.labels,
            req.nutrition,
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return PredictResponseV2(
        model_version=p.model_version,
        grade=p.grade,
        confidence=p.confidence,
        tier=p.tier,
        probabilities=p.probabilities,
        low_confidence=p.low_confidence,
        confidence_margin=p.confidence_margin,
        runner_up_grade=p.runner_up_grade,
        stage1_top_clusters=p.stage1_top_clusters,
    )


@app.post("/v2/explain")
def explain_v2(req: PredictRequest) -> dict:
    try:
        pred = get_predictor_v2()
        df = pred._row_df(
            req.ingredients,
            req.packaging,
            req.category,
            req.labels,
            req.nutrition,
        )
        result = pred.predict_row(df)
        attributions = pred.ingredient_attributions(
            req.ingredients,
            req.packaging,
            category=req.category,
            labels=req.labels,
            nutrition=req.nutrition,
        )
        summary = (
            f"Predicted Eco-Score {result.grade.upper()} "
            f"({result.confidence * 100:.0f}% confidence, {result.tier} tier)."
        )
        if result.low_confidence:
            summary += (
                f" Low confidence — runner-up is {result.runner_up_grade.upper()} "
                f"(margin {result.confidence_margin:.2f})."
            )
        return {
            "model_version": "v2",
            "prediction": {
                "grade": result.grade,
                "confidence": result.confidence,
                "tier": result.tier,
                "probabilities": result.probabilities,
                "low_confidence": result.low_confidence,
                "confidence_margin": result.confidence_margin,
                "runner_up_grade": result.runner_up_grade,
                "stage1_top_clusters": result.stage1_top_clusters,
            },
            "summary": summary,
            "ingredient_attributions": attributions,
            "phase3_notes": [
                "3-way ensemble (CORAL + multiclass XGB + alternate XGB)",
                "Hierarchical tier refinement (A/B and D/E heads)",
                "Temperature-scaled probabilities",
                "low_confidence flag when top-2 margin < 0.15",
            ],
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


# ── V3 experiment routes (LaBSE + CORAL production model) ───────────────────────


def _explain_labse_v3(pred, text: str, req_packaging: str, category: str, labels: str, nutrition) -> dict:
    df = pred._row_df(text, req_packaging, category, labels, nutrition)
    result = pred.predict_row(df)
    shap_top: List[Dict[str, Any]] = []
    shap_error = None
    try:
        shap_top = pred.explain_feature_drivers(df)
    except Exception as exc:
        shap_error = str(exc)
    attributions = pred.ingredient_attributions(
        text,
        req_packaging,
        category=category,
        labels=labels,
        nutrition=nutrition,
    )
    summary = (
        f"Predicted Eco-Score {result.grade.upper()} "
        f"({result.confidence * 100:.0f}% confidence, {result.tier} tier). "
        f"Ingredient count: {result.ingredient_count}."
    )
    if result.low_confidence:
        summary += (
            f" Low confidence — runner-up is {result.runner_up_grade.upper()} "
            f"(margin {result.confidence_margin:.2f})."
        )
    payload: Dict[str, Any] = {
        "model_version": "labse_coral_v3",
        "input_mode": pred.input_mode,
        "prediction": {
            "grade": result.grade,
            "confidence": result.confidence,
            "tier": result.tier,
            "probabilities": result.probabilities,
            "low_confidence": result.low_confidence,
            "confidence_margin": result.confidence_margin,
            "ingredient_count": result.ingredient_count,
            "runner_up_grade": result.runner_up_grade,
            "stage1_top_clusters": result.stage1_top_clusters,
        },
        "summary": narrative_from_shap(result.grade, result.confidence, result.tier, shap_top) if shap_top else summary,
        "shap_howto": (
            "Each line is one reason the model used. "
            "Supports = pushed toward this grade. Opposes = pushed away from it. "
            "LaBSE v3 uses perturbation-based feature drivers on structured packaging, nutrition, and clusters."
        ),
        "shap_top_features": shap_top,
        "ingredient_attributions": attributions,
        "v3_improvements": [
            "LaBSE + CORAL v3 — best accuracy on fair-pipeline v3 benchmark (61.66%)",
            "Full structured packaging + nutrition + Stage 1 soft_probs pipeline",
            "Perturbation-based XAI for packaging, nutrition, and cluster drivers",
            "low_confidence flag when top-2 margin < 0.15",
        ],
    }
    if shap_error:
        payload["shap_error"] = shap_error
    return payload


def _tier3_from_cm(matrix: list) -> float:
    correct = total = 0.0
    for i, row in enumerate(matrix):
        true_tier = 0 if i <= 1 else (1 if i == 2 else 2)
        for j, n in enumerate(row):
            total += n
            pred_tier = 0 if j <= 1 else (1 if j == 2 else 2)
            if true_tier == pred_tier:
                correct += n
    return correct / total if total else 0.0


def _load_json(path: Path) -> dict:
    with open(path) as f:
        return json.load(f)


def _stage2_arm_from_labse_results(results: dict, stage1_input: str, stage1_top1: float | None) -> dict:
    tm = results.get("test_metrics_5class", {})
    cm = tm.get("confusion_matrix", {}).get("matrix")
    tier3 = round(_tier3_from_cm(cm), 4) if cm else None
    return {
        "stage1_input": stage1_input,
        "stage1_test_top1": stage1_top1,
        "stage2_test_accuracy": tm.get("accuracy"),
        "stage2_adjacent_accuracy": tm.get("adjacent_accuracy"),
        "stage2_tier3_accuracy": tier3,
        "stage2_macro_f1": tm.get("macro_f1"),
    }


def _build_v3_product_name_study() -> dict:
    """Ingredients vs product-name LaBSE v3 metrics for the studio UI."""
    ing_results_path = V3_LABSE_ING_HYBRID_RESULTS if V3_LABSE_ING_HYBRID_RESULTS.exists() else V3_LABSE_ING_RESULTS
    if not ing_results_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Run python3 train_labse_only_v3.py or train_labse_hybrid_v3.py",
        )
    if not V3_LABSE_PN_RESULTS.exists():
        raise HTTPException(
            status_code=404,
            detail="Run python3 train_labse_product_name_v3.py to generate product-name LaBSE results",
        )

    ing_labse = _load_json(ing_results_path)
    pn_labse = _load_json(V3_LABSE_PN_RESULTS)

    ing_s1_top1 = None
    pn_s1_top1 = None
    if STAGE1_ING_RESULTS.exists():
        ing_s1_top1 = _load_json(STAGE1_ING_RESULTS).get("test_metrics", {}).get("top1_accuracy")
    if STAGE1_PN_RESULTS.exists():
        pn_s1_top1 = _load_json(STAGE1_PN_RESULTS).get("test_metrics", {}).get("top1_accuracy")

    ing_arm = _stage2_arm_from_labse_results(
        ing_labse, "ingredients + packaging", ing_s1_top1
    )
    pn_arm = _stage2_arm_from_labse_results(
        pn_labse, "product name + packaging", pn_s1_top1
    )

    ing_acc = ing_arm.get("stage2_test_accuracy") or 0
    pn_acc = pn_arm.get("stage2_test_accuracy") or 0
    ing_adj = ing_arm.get("stage2_adjacent_accuracy")
    pn_adj = pn_arm.get("stage2_adjacent_accuracy")
    ing_s1 = ing_arm.get("stage1_test_top1")
    pn_s1 = pn_arm.get("stage1_test_top1")
    s1_gap = ((ing_s1 or 0) - (pn_s1 or 0)) * 100 if ing_s1 is not None and pn_s1 is not None else None
    adj_gap_pp = ((pn_adj or 0) - (ing_adj or 0)) * 100 if ing_adj is not None and pn_adj is not None else None

    adjacent_note = None
    if adj_gap_pp is not None and adj_gap_pp > 0:
        adjacent_note = (
            f"Product-name adjacent accuracy is {pn_adj * 100:.2f}% vs ingredients {ing_adj * 100:.2f}% "
            f"(+{adj_gap_pp:.2f} pp). This small gap does NOT mean names are better overall — ingredients still "
            f"win on exact accuracy ({ing_acc * 100:.2f}% vs {pn_acc * 100:.2f}%) and Stage 1 alignment "
            f"({ing_s1 * 100:.1f}% vs {pn_s1 * 100:.1f}% top-1). Shorter marketing names compress into "
            f"coarser LaBSE vectors that land near the correct tier (good/mid/bad) more often when wrong on "
            f"the exact A–E label; longer ingredient lists add lexical noise that can push a near-miss one "
            f"grade farther away even when the model is more precise on exact matches."
        )
    elif adj_gap_pp is not None and adj_gap_pp <= 0:
        hybrid_note = " Hybrid ingredient encoding (salient-first + per-token max-pool) is active for the ingredients arm."
        adjacent_note = (
            f"Ingredients adjacent accuracy is {ing_adj * 100:.2f}% vs product name {pn_adj * 100:.2f}% "
            f"({abs(adj_gap_pp):.2f} pp advantage).{hybrid_note if V3_LABSE_ING_HYBRID_RESULTS.exists() else ''} "
            f"Ingredients still lead on exact accuracy ({ing_acc * 100:.2f}% vs {pn_acc * 100:.2f}%) and "
            f"Stage 1 ({ing_s1 * 100:.1f}% vs {pn_s1 * 100:.1f}% top-1)."
        )

    return {
        "study": "LaBSE + CORAL v3 (Hybrid) — controlled ablation: ingredients vs product name (v3 data)",
        "model": "LaBSE + CORAL v3 (Hybrid)",
        "stage2_model": "Hybrid LaBSE (sentence + max-pool) + soft_probs + structured → CORAL MLP",
        "architecture": {
            "stage1": "MPNet (all-mpnet-base-v2) + MLP → 30 food-cluster soft probabilities",
            "stage2": "LaBSE sentence embeddings + soft_probs + 228 structured packaging/category/nutrition features → CORAL MLP",
            "structured": "Same 228 structured features in both arms (packaging, category, labels, nutrition)",
        },
        "arms": {"ingredients": ing_arm, "product_name": pn_arm},
        "why_ingredients_win": [
            "Product names omit high-impact constituents (palm oil, beef fat) that LaBSE detects in full ingredient lists.",
            "Packaging-driven grade conflicts (~16% of rows) need explicit structured tokens — marketing names alone are lossy.",
            f"Stage 1 cluster top-1: ingredients {ing_s1 * 100:.1f}% vs product name {pn_s1 * 100:.1f}%"
            + (f" (+{s1_gap:.1f} pp) — names poorly recover food-category priors." if s1_gap is not None else "."),
            f"Stage 2 LaBSE v3 exact accuracy: ingredients {ing_acc * 100:.2f}% vs product name {pn_acc * 100:.2f}% on the same fair pipeline.",
        ],
        "what_this_supports": (
            "Both arms use the identical LaBSE + CORAL v3 Stage 2 stack and structured feature pipeline; "
            "only Stage 1 text input changes. The gap proves fine-grained ingredient+packaging text is "
            "statistically necessary for Eco-Score, even with the best v3 neural model."
        ),
        "adjacent_accuracy_note": adjacent_note,
    }


class PredictResponseV3(BaseModel):
    model_version: str = "v3"
    grade: str
    confidence: float
    tier: str
    probabilities: Dict[str, float]
    low_confidence: bool
    confidence_margin: float
    ingredient_count: int
    runner_up_grade: Optional[str] = None
    stage1_top_clusters: List[Dict[str, Any]]


@app.get("/v3/health")
def health_v3() -> dict:
    labse_available = LABSE_V3_MODEL_PATH.exists() or LABSE_V3_MODEL_PATH_HYBRID.exists()
    comparison_available = V3_COMPARISON_PATH.exists()
    return {
        "status": "ok" if labse_available else "model_missing",
        "model": "labse_coral_v3_hybrid" if LABSE_V3_MODEL_PATH_HYBRID.exists() else "labse_coral_v3",
        "model_available": labse_available,
        "product_name_model_available": LABSE_V3_PRODUCT_MODEL_PATH.exists(),
        "comparison_available": comparison_available,
        "results_path": str(V3_RESULTS_PATH),
        "comparison_path": str(V3_COMPARISON_PATH),
        "improvements": [
            "labse_coral_v3_hybrid_production",
            "salient_first_ingredient_max_pool",
            "fair_pipeline_structured_features",
            "perturbation_xai",
        ],
        "hybrid_encoding": LABSE_V3_MODEL_PATH_HYBRID.exists(),
    }


@app.get("/v3/stats/results")
def stats_v3_results() -> dict:
    """Production LaBSE v3 results (hybrid when available)."""
    if V3_LABSE_ING_HYBRID_RESULTS.exists():
        with open(V3_LABSE_ING_HYBRID_RESULTS) as f:
            data = json.load(f)
        data["production_model"] = "labse_coral_v3_hybrid"
        return data
    if V3_LABSE_ING_RESULTS.exists():
        with open(V3_LABSE_ING_RESULTS) as f:
            return json.load(f)
    if not V3_RESULTS_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail="Run python3 train_labse_hybrid_v3.py or train_stage2_xgboost_v3.py",
        )
    with open(V3_RESULTS_PATH) as f:
        return json.load(f)


@app.get("/v3/stats/comparison")
def stats_v3_comparison() -> dict:
    """All-model benchmark on v3 preprocessed data (results/v3/comparison_summary.json)."""
    if not V3_COMPARISON_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail="Run python3 compare_all_models_v3.py to generate v3 model comparison",
        )
    with open(V3_COMPARISON_PATH) as f:
        return json.load(f)


@app.post("/v3/predict", response_model=PredictResponseV3)
def predict_v3_endpoint(req: PredictRequest) -> PredictResponseV3:
    try:
        p = get_predictor_labse_v3().predict(
            req.ingredients,
            req.packaging,
            req.category,
            req.labels,
            req.nutrition,
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return PredictResponseV3(
        model_version=p.model_version,
        grade=p.grade,
        confidence=p.confidence,
        tier=p.tier,
        probabilities=p.probabilities,
        low_confidence=p.low_confidence,
        confidence_margin=p.confidence_margin,
        ingredient_count=p.ingredient_count,
        runner_up_grade=p.runner_up_grade,
        stage1_top_clusters=p.stage1_top_clusters,
    )


@app.post("/v3/explain")
def explain_v3(req: PredictRequest) -> dict:
    try:
        return _explain_labse_v3(
            get_predictor_labse_v3(),
            req.ingredients,
            req.packaging,
            req.category,
            req.labels,
            req.nutrition,
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/v3/sensitivity")
def sensitivity_v3(req: PredictRequest) -> dict:
    attrs = get_predictor_labse_v3().ingredient_attributions(
        req.ingredients,
        req.packaging,
        category=req.category,
        labels=req.labels,
        nutrition=req.nutrition,
    )
    return {"ingredient_attributions": attrs}


@app.post("/v3/what-if")
def what_if_v3(req: WhatIfRequest) -> dict:
    try:
        pred = get_predictor_labse_v3()
        base_result = pred.predict(
            req.ingredients,
            req.packaging,
            req.category,
            req.labels,
            req.nutrition,
        )
        modified_ingredients = req.ingredients
        modified_packaging = req.packaging
        modified_nutrition = dict(req.nutrition) if req.nutrition else {}

        if "remove_ingredient" in req.modifications:
            import re

            ingredient = req.modifications["remove_ingredient"]
            pattern = re.compile(re.escape(ingredient), re.I)
            modified_ingredients = pattern.sub("", modified_ingredients)
            modified_ingredients = re.sub(r"\s+", " ", modified_ingredients).strip(" ,;")

        if "add_ingredient" in req.modifications:
            ingredient = req.modifications["add_ingredient"]
            modified_ingredients = f"{modified_ingredients}, {ingredient}".strip(", ")

        if "change_packaging" in req.modifications:
            modified_packaging = req.modifications["change_packaging"]

        if "nutrition_changes" in req.modifications:
            for key, value in req.modifications["nutrition_changes"].items():
                modified_nutrition[key] = value

        modified_result = pred.predict(
            modified_ingredients,
            modified_packaging,
            req.category,
            req.labels,
            modified_nutrition if modified_nutrition else None,
        )

        grade_order = ["e", "d", "c", "b", "a"]
        return {
            "baseline": {
                "grade": base_result.grade,
                "confidence": base_result.confidence,
                "tier": base_result.tier,
                "probabilities": base_result.probabilities,
            },
            "modified": {
                "grade": modified_result.grade,
                "confidence": modified_result.confidence,
                "tier": modified_result.tier,
                "probabilities": modified_result.probabilities,
                "inputs": {
                    "ingredients": modified_ingredients,
                    "packaging": modified_packaging,
                    "nutrition": modified_nutrition,
                },
            },
            "changes": {
                "grade_changed": base_result.grade != modified_result.grade,
                "grade_improved": grade_order.index(modified_result.grade.lower()) > grade_order.index(base_result.grade.lower()),
                "confidence_delta": modified_result.confidence - base_result.confidence,
                "tier_changed": base_result.tier != modified_result.tier,
            },
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/v3/optimize-packaging")
def optimize_packaging_v3(req: PredictRequest) -> dict:
    try:
        pred = get_predictor_labse_v3()
        base_result = pred.predict(
            req.ingredients,
            req.packaging,
            req.category,
            req.labels,
            req.nutrition,
        )
        packaging_alternatives = [
            ("paper, cardboard", "Paper/Cardboard (recyclable, biodegradable)"),
            ("glass", "Glass (reusable, recyclable)"),
            ("aluminium", "Aluminum (recyclable)"),
            ("biodegradable plastic", "Biodegradable plastic"),
            ("plastic", "Standard plastic"),
            ("mixed materials", "Mixed materials (harder to recycle)"),
        ]
        recommendations = []
        grade_order = ["e", "d", "c", "b", "a"]
        current_idx = grade_order.index(base_result.grade.lower())
        for alt_pkg, description in packaging_alternatives:
            if alt_pkg.lower() in req.packaging.lower():
                continue
            alt_result = pred.predict(
                req.ingredients,
                alt_pkg,
                req.category,
                req.labels,
                req.nutrition,
            )
            alt_idx = grade_order.index(alt_result.grade.lower())
            improvement = alt_idx - current_idx
            recommendations.append({
                "packaging": alt_pkg,
                "description": description,
                "predicted_grade": alt_result.grade,
                "confidence": alt_result.confidence,
                "tier": alt_result.tier,
                "probabilities": alt_result.probabilities,
                "improvement_level": improvement,
                "improves_grade": improvement > 0,
                "maintains_grade": improvement == 0,
                "worsens_grade": improvement < 0,
            })
        recommendations.sort(key=lambda x: x["improvement_level"], reverse=True)
        return {
            "current": {
                "packaging": req.packaging,
                "grade": base_result.grade,
                "confidence": base_result.confidence,
                "tier": base_result.tier,
            },
            "recommendations": recommendations[:5],
            "best_alternative": recommendations[0] if recommendations else None,
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/v3/predict-product-name", response_model=PredictResponseV3)
def predict_product_name_v3(req: ProductNameRequest) -> PredictResponseV3:
    try:
        p = get_predictor_labse_product_v3().predict(
            req.product_name,
            req.packaging,
            req.category,
            req.labels,
            req.nutrition,
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return PredictResponseV3(
        model_version=p.model_version,
        grade=p.grade,
        confidence=p.confidence,
        tier=p.tier,
        probabilities=p.probabilities,
        low_confidence=p.low_confidence,
        confidence_margin=p.confidence_margin,
        ingredient_count=p.ingredient_count,
        runner_up_grade=p.runner_up_grade,
        stage1_top_clusters=p.stage1_top_clusters,
    )


@app.post("/v3/explain-product-name")
def explain_product_name_v3(req: ProductNameRequest) -> dict:
    try:
        return _explain_labse_v3(
            get_predictor_labse_product_v3(),
            req.product_name,
            req.packaging,
            req.category,
            req.labels,
            req.nutrition,
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/v3/stats/product-name")
def stats_product_name_v3() -> dict:
    return _build_v3_product_name_study()


@app.get("/v3/stats/product-name-comparison")
def stats_product_name_comparison_v3() -> dict:
    path = V3_PRODUCT_NAME_COMPARISON_PATH
    if not path.exists() and REVIEW2_PRODUCT_NAME_COMPARISON_PATH.exists():
        path = REVIEW2_PRODUCT_NAME_COMPARISON_PATH
    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail="Run python3 compare_all_models_product_name_v3.py for product-name benchmark",
        )
    with open(path) as f:
        return json.load(f)

# End of backend bundle — ~7910 lines from 22 modules
