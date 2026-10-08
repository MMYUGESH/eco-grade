#!/usr/bin/env python3
"""Train LaBSE + CORAL on product-name v3 data (full structured pipeline)."""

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

DATA_DIR_PN = Path("data/product_name_mtl_v3")
RESULTS_PN = Path("results/v3/product_name")


def main() -> None:
    config = ComparisonConfig(
        data_dir=DATA_DIR_PN,
        results_dir=RESULTS_PN,
        cache_dir=Path("data/cache/v3_product_name_labse"),
        input_mode="product_name",
    )
    _apply_config(config)
    import train_stage2_xgboost_v3 as v3mod

    v3mod.DATA_DIR = DATA_DIR_PN
    v3mod.STAGE1_MODEL_PATH = Path("models/stage1_product_name_mlp.pkl")

    ensure_preprocessing_v3()
    train = pd.read_csv(DATA_DIR_PN / "train.csv")
    val = pd.read_csv(DATA_DIR_PN / "val.csv")
    test = pd.read_csv(DATA_DIR_PN / "test.csv")
    yte_eco = np.array([ECO2ID[g] for g in test["environmental_score_grade"]])

    result = train_labse_coral_v3(
        train,
        val,
        test,
        yte_eco,
        input_mode="product_name",
        stage1_model=Path("models/stage1_product_name_mlp.pkl"),
        model_save=Path("models/stage2_labse_product_name_v3.pkl"),
        cache_tag="product_name",
    )

    out = RESULTS_PN / "labse_coral_v3_results.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    acc = result["test_metrics_5class"]["accuracy"]
    print(f"Product-name LaBSE v3 test accuracy: {acc*100:.2f}%")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
