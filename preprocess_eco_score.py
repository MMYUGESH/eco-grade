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
if __name__ == "__main__":
    # Accept an optional CLI argument for the dataset path
    path = sys.argv[1] if len(sys.argv) > 1 else DATASET_PATH
    main(filepath=path)
