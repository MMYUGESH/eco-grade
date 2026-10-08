#!/usr/bin/env python3
"""Train and save LaBSE + CORAL v3 ingredients model only (uses cached embeddings if present)."""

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
    train_labse_coral_v3,
)
from train_stage2_xgboost import ECO2ID


def main() -> None:
    config = ComparisonConfig(
        data_dir=Path("data/mtl_v3"),
        results_dir=Path("results/v3"),
        cache_dir=Path("data/cache/v3"),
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
        model_save=Path("models/stage2_labse_coral_v3.pkl"),
    )
    out = RESULTS_DIR / "labse_coral_v3_results.json"
    out.write_text(json.dumps(result, indent=2))
    print(f"Saved model + {out}")
    print(f"Test accuracy: {result['test_metrics_5class']['accuracy'] * 100:.2f}%")


if __name__ == "__main__":
    main()
