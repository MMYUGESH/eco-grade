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


if __name__ == "__main__":
    main()
