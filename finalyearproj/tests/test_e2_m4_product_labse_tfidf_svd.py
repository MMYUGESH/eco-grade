"""Tests and artifact integrity verification for E2 Model 4 (Product-Only LaBSE + TF-IDF SVD Unified Softmax MLP)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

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
from src.models.train_e2_m4_product_labse_tfidf_svd import (  # noqa: E402
    OUT_DIR,
    SEEDS,
    UnifiedSoftmaxMLP,
    build_tfidf_svd_branch,
    predict_probs,
)


def test_e2_m4_allowlist_unicode_and_empty() -> None:
    assert ALLOWED_INPUT_COLUMN == "product_name_normalized"
    assert READ_COLUMNS == ["row_id", "product_name_normalized", "environmental_score_grade"]

    df_bad = pd.DataFrame({"row_id": [1], "product_name_normalized": ["x"], "ingredients_normalized": ["water"]})
    try:
        prepare_product_name_texts(df_bad)
        raise AssertionError("Expected assertion error on prohibited input column")
    except AssertionError:
        pass

    df = pd.DataFrame(
        {
            "row_id": [1, 2, 3],
            "product_name_normalized": ["Crème  brûlée  bio", None, "   "],
            "environmental_score_grade": ["b", "c", "a"],
        }
    )
    texts, stats = prepare_product_name_texts(df)
    assert texts[0] == "Crème brûlée bio"
    assert texts[1] == ""
    assert texts[2] == ""
    assert stats["total_empty_count"] == 2
    assert stats["non_nfc_after_count"] == 0


def test_train_only_tfidf_svd_and_unified_dims() -> None:
    tr = [
        "yaourt nature bio",
        "yaourt nature sucré",
        "biscuit chocolat noir",
        "biscuit chocolat lait",
        "huile olive vierge",
        "huile tournesol",
        "jus pomme bio",
        "jus orange pressé",
        "fromage chèvre frais",
        "fromage brebis",
        "chocolat noir 70",
        "pomme bio gala",
        "",
    ]
    va = ["unseenvaltoken1 unseenvaltoken2", "yaourt bio", ""]
    te = ["unseentesttoken9", "chocolat bio", ""]

    word_vec, char_vec, svd, X_tfidf, X_svd, meta = build_tfidf_svd_branch(
        tr, va, te, n_components=4, random_state=42
    )
    assert "unseenvaltoken1" not in word_vec.vocabulary_
    assert "unseentesttoken9" not in word_vec.vocabulary_
    assert "unseentesttoken9" not in char_vec.vocabulary_
    assert X_tfidf["test"][2].nnz == 0
    assert np.allclose(X_svd["test"][2], 0.0)
    assert X_svd["train"].shape == (len(tr), 4)
    assert X_svd["validation"].shape == (len(va), 4)
    assert X_svd["test"].shape == (len(te), 4)
    assert np.all(np.isfinite(X_svd["train"])) and np.all(np.isfinite(X_svd["test"]))
    assert meta["svd_n_components"] == 4

    # Unified concatenation 768 + svd_dim
    labse_te = np.ones((len(te), 768), dtype=np.float32)
    uni_te = np.hstack([labse_te, X_svd["test"]]).astype(np.float32)
    assert uni_te.shape == (len(te), 772)


def test_unified_mlp_softmax_and_five_seed_averaging() -> None:
    model = UnifiedSoftmaxMLP(in_dim=1024, hidden=(512, 256), dropout=0.4, num_classes=7)
    assert not hasattr(model, "coral_head")
    X = np.random.default_rng(0).normal(size=(16, 1024)).astype(np.float32)
    logits = model(torch.from_numpy(X))
    assert logits.shape == (16, 7)

    p1 = predict_probs(model, X, "cpu")
    p2 = predict_probs(model, X, "cpu")
    avg = (p1 + p2) / 2.0
    assert avg.shape == (16, 7)
    assert np.all(np.isfinite(avg))
    assert np.all((avg >= 0.0) & (avg <= 1.0))
    assert np.allclose(avg.sum(axis=1), 1.0, atol=1e-6)


def test_e2_m4_artifacts_hashes_and_api() -> None:
    expected_hashes = {
        "train": "15620bffae661d6111a437415bd311dd9d88128e540466fd43878810c7e6b36a",
        "validation": "1228a54c17fd1404dbd9d6dc58183c3a7a81c9b313096417d2a6bc0325bc6eda",
        "test": "a9801f1f33f28cdac17f82b22af0b503ee98a18aefd2ccbc9fa19b950bb8ff6b",
    }
    for sp, h in expected_hashes.items():
        assert sha256_file(SPLITS_DIR / f"{sp}.parquet") == h

    summary_path = OUT_DIR / "e2_m4_summary.json"
    assert summary_path.exists(), f"Missing {summary_path}"
    summary = json.loads(summary_path.read_text())
    assert (OUT_DIR / "E2_M4_REPORT.md").exists()
    assert summary["config"]["labse_dim"] == 768
    assert summary["config"]["tfidf_svd_dim"] == 256
    assert summary["config"]["unified_input_dim"] == 1024
    assert summary["config"]["seeds"] == SEEDS
    assert [r["in_dim"] for r in summary["ablations_validation_5seed"]["summary"]] == [768, 256, 1024]

    for s in SEEDS:
        assert (OUT_DIR / "checkpoints" / f"seed_{s}_model.pt").exists()
        assert (OUT_DIR / "predictions" / "per_seed" / f"e2_m4_seed{s}_test.parquet").exists()

    ens_df = pd.read_parquet(OUT_DIR / "predictions" / "e2_m4_ensemble_test_predictions.parquet")
    te_df = pd.read_parquet(SPLITS_DIR / "test.parquet", columns=["row_id"])
    assert len(ens_df) == 6826
    assert np.array_equal(ens_df["row_id"].to_numpy(), te_df["row_id"].to_numpy())
    prob_cols = ["prob_a_plus", "prob_a", "prob_b", "prob_c", "prob_d", "prob_e", "prob_f"]
    probs = ens_df[prob_cols].to_numpy(dtype=np.float64)
    assert np.all(np.isfinite(probs))
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)

    # API verification
    from fastapi.testclient import TestClient
    from api.main import app

    client = TestClient(app)
    resp = client.get("/phase2a/e2-m4")
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["config"]["unified_input_dim"] == 1024
    assert abs(payload["full_test_metrics"]["exact_accuracy"] - summary["full_test_metrics"]["exact_accuracy"]) < 1e-6
