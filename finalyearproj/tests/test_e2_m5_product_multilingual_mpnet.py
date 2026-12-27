"""Tests and artifact integrity verification for E2 Model 5 (Product-Only Multilingual MPNet + Softmax MLP)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

BASE_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = BASE_DIR.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from src.models.train_e2_m1_product_tfidf_logreg import (  # noqa: E402
    ALLOWED_INPUT_COLUMN,
    READ_COLUMNS,
    SPLITS_DIR,
    prepare_product_name_texts,
    sha256_file,
)
from src.models.train_e2_m5_product_multilingual_mpnet import (  # noqa: E402
    EMBED_CACHE_DIR,
    EMBEDDING_DIM,
    ENCODER_MODEL_ID,
    MAX_SEQ_LENGTH,
    NORMALIZE_EMBEDDINGS,
    OUT_DIR,
    PINNED_REVISION,
    SEEDS,
    MPNetSoftmaxMLP,
    _m5_predict_probs,
)


def test_e2_m5_allowlist_unicode_and_empty() -> None:
    assert ALLOWED_INPUT_COLUMN == "product_name_normalized"
    assert READ_COLUMNS == ["row_id", "product_name_normalized", "environmental_score_grade"]

    df_bad = pd.DataFrame({"row_id": [1], "product_name_normalized": ["x"], "ingredients_normalized": ["eau"]})
    try:
        prepare_product_name_texts(df_bad)
        raise AssertionError("Expected AssertionError on disallowed feature column")
    except AssertionError:
        pass

    df = pd.DataFrame(
        {
            "row_id": [10, 11, 12],
            "product_name_normalized": ["Crème  brûlée  bio", None, "   "],
            "environmental_score_grade": ["a", "c", "b"],
        }
    )
    texts, stats = prepare_product_name_texts(df)
    assert texts[0] == "Crème brûlée bio"
    assert texts[1] == ""
    assert texts[2] == ""
    assert stats["total_empty_count"] == 2
    assert stats["non_nfc_after_count"] == 0


def test_mpnet_mlp_architecture_and_five_seed_ensemble() -> None:
    assert EMBEDDING_DIM == 768
    assert MAX_SEQ_LENGTH == 128
    assert NORMALIZE_EMBEDDINGS is True

    model = MPNetSoftmaxMLP(in_dim=768, hidden=(512, 256), dropout=0.4, num_classes=7)
    assert not hasattr(model, "coral_head")
    X = np.random.default_rng(7).normal(size=(12, 768)).astype(np.float32)
    logits = model(torch.from_numpy(X))
    assert logits.shape == (12, 7)

    probs_list = [_m5_predict_probs(model, X, "cpu") for _ in range(5)]
    ens = np.mean(probs_list, axis=0)
    assert ens.shape == (12, 7)
    assert np.all(np.isfinite(ens))
    assert np.all((ens >= 0.0) & (ens <= 1.0))
    assert np.allclose(ens.sum(axis=1), 1.0, atol=1e-6)


def test_e2_m5_cache_artifacts_hashes_and_api() -> None:
    expected_hashes = {
        "train": "15620bffae661d6111a437415bd311dd9d88128e540466fd43878810c7e6b36a",
        "validation": "1228a54c17fd1404dbd9d6dc58183c3a7a81c9b313096417d2a6bc0325bc6eda",
        "test": "a9801f1f33f28cdac17f82b22af0b503ee98a18aefd2ccbc9fa19b950bb8ff6b",
    }
    for sp, h in expected_hashes.items():
        assert sha256_file(SPLITS_DIR / f"{sp}.parquet") == h

    summary_path = OUT_DIR / "e2_m5_summary.json"
    assert summary_path.exists(), f"Missing {summary_path}"
    assert (OUT_DIR / "E2_M5_REPORT.md").exists()
    summary = json.loads(summary_path.read_text())

    cfg = summary["config"]
    assert cfg["encoder_model_id"] == ENCODER_MODEL_ID
    assert cfg["pinned_revision"] == PINNED_REVISION
    assert cfg["embedding_dim"] == 768
    assert cfg["max_seq_length"] == 128
    assert cfg["normalize_embeddings"] is True
    assert cfg["seeds"] == SEEDS
    assert cfg["early_stopping_criterion"] == "val_ce_loss"
    assert cfg["dropout_selection_criterion"] == "val_macro_f1 (seed 0)"

    # Verify separate MPNet cache and alignment
    for sp, rows in [("train", 31850), ("validation", 6826), ("test", 6826)]:
        arr = np.load(EMBED_CACHE_DIR / f"{sp}.npy", mmap_mode="r")
        assert arr.shape == (rows, 768)
        assert np.all(np.isfinite(arr))
        man = json.loads((EMBED_CACHE_DIR / f"{sp}_manifest.json").read_text())
        assert man["text_field"] == "product_name_normalized"
        assert man["split_parquet_sha256"] == expected_hashes[sp]

    for s in SEEDS:
        assert (OUT_DIR / "checkpoints" / f"seed_{s}_model.pt").exists()
        assert (OUT_DIR / "predictions" / "per_seed" / f"e2_m5_seed{s}_val.parquet").exists()
        assert (OUT_DIR / "predictions" / "per_seed" / f"e2_m5_seed{s}_test.parquet").exists()

    ens_df = pd.read_parquet(OUT_DIR / "predictions" / "e2_m5_ensemble_test_predictions.parquet")
    te_df = pd.read_parquet(SPLITS_DIR / "test.parquet", columns=["row_id"])
    assert len(ens_df) == 6826
    assert np.array_equal(ens_df["row_id"].to_numpy(), te_df["row_id"].to_numpy())
    prob_cols = ["prob_a_plus", "prob_a", "prob_b", "prob_c", "prob_d", "prob_e", "prob_f"]
    probs = ens_df[prob_cols].to_numpy(dtype=np.float64)
    assert np.all(np.isfinite(probs))
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)

    assert len(summary["e2_family_comparison"]["rows"]) == 5

    from fastapi.testclient import TestClient
    from api.main import app

    client = TestClient(app)
    resp = client.get("/phase2a/e2-m5")
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["config"]["embedding_dim"] == 768
    assert abs(payload["full_test_metrics"]["exact_accuracy"] - summary["full_test_metrics"]["exact_accuracy"]) < 1e-6
