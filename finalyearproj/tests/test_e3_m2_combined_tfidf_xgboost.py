"""Focused unit tests for E3 M2 (Combined TF-IDF + Multiclass XGBoost C1)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from finalyearproj.src.evaluation.metrics import CLASSES, compute_all_metrics, labels_to_ordinal
from finalyearproj.src.models.train_e3_m2_combined_tfidf_xgboost import (
    APPROVAL_PATH,
    E1_XGB_TEST_DIR,
    E2_M2_PRED_PATH,
    E3_M1_C1_PRED_PATH,
    ING_CHAR_TFIDF_PARAMS,
    ING_WORD_TFIDF_PARAMS,
    NAME_CHAR_TFIDF_PARAMS,
    NAME_WORD_TFIDF_PARAMS,
    build_c1_vectorizers_and_matrices,
    holm_adjust,
    load_seen_unseen_masks,
    map_gain_by_block,
    normalize_text_nfc,
    validate_probs,
    verify_approved_splits_and_load,
)


def test_split_hashes_target_ordering_and_seen_unseen_alignment() -> None:
    tr_df, va_df, te_df, info = verify_approved_splits_and_load()
    approval = json.loads(APPROVAL_PATH.read_text())

    assert info["strategy"] == "A_conservative"
    assert len(tr_df) == 31850
    assert len(va_df) == 6826
    assert len(te_df) == 6826
    for sp in ("train", "validation", "test"):
        assert info["hashes"][sp] == approval["split_verification"][sp]["sha256"]

    assert list(labels_to_ordinal(CLASSES)) == [0, 1, 2, 3, 4, 5, 6]

    masks = load_seen_unseen_masks(te_df)
    assert int(masks["key_unseen_4650"].sum()) == 4650
    assert int(masks["key_seen_plus_empty_2176"].sum()) == 2176
    assert not np.any(masks["key_unseen_4650"] & masks["key_seen_plus_empty_2176"])

    te_ids = te_df["row_id"].to_numpy(dtype=np.int64)
    assert np.array_equal(pd.read_parquet(E1_XGB_TEST_DIR / "seed_0.parquet")["row_id"].to_numpy(dtype=np.int64), te_ids)
    assert np.array_equal(pd.read_parquet(E2_M2_PRED_PATH)["row_id"].to_numpy(dtype=np.int64), te_ids)
    assert np.array_equal(pd.read_parquet(E3_M1_C1_PRED_PATH)["row_id"].to_numpy(dtype=np.int64), te_ids)


def test_c1_block_ordering_caps_train_only_fit_and_float32_csr(monkeypatch) -> None:
    # Lower min_df=1 in synthetic copy? Better: test real caps/params & synthetic multi-row corpus with min_df=2
    assert NAME_WORD_TFIDF_PARAMS["max_features"] == 15000
    assert NAME_CHAR_TFIDF_PARAMS["max_features"] == 15000
    assert ING_WORD_TFIDF_PARAMS["max_features"] == 15000
    assert ING_CHAR_TFIDF_PARAMS["max_features"] == 15000

    tr_n = ["jus pomme bio", "jus pomme bio", "fromage lait", "fromage lait"]
    va_n = ["jus uniquevalonly", "fromage"]
    te_n = ["pomme uniquetestonly", ""]
    tr_i = ["pomme eau sucre", "pomme eau sucre", "lait sel présure", "lait sel présure"]
    va_i = ["pomme eau valonlytoken", "lait sel"]
    te_i = ["sucre eau testonlytoken", "eau"]

    vecs, mats, meta = build_c1_vectorizers_and_matrices(tr_n, va_n, te_n, tr_i, va_i, te_i)
    assert meta["block_order"] == ["name_word", "name_char", "ingredient_word", "ingredient_char"]

    # Val/test-only tokens must NOT enter training vocabularies
    assert "uniquevalonly" not in vecs["name_word"].vocabulary_
    assert "uniquetestonly" not in vecs["name_word"].vocabulary_
    assert "valonlytoken" not in vecs["ingredient_word"].vocabulary_
    assert "testonlytoken" not in vecs["ingredient_word"].vocabulary_

    # Matrix dimensions, block sum, and float32 CSR checks
    vs = meta["vocab_sizes"]
    assert vs["total_features"] == vs["name_word"] + vs["name_char"] + vs["ingredient_word"] + vs["ingredient_char"]
    for sp in ("train", "validation", "test"):
        assert mats[sp].dtype == np.float32
        assert mats[sp].shape[1] == vs["total_features"]

    # Verify exact block offsets and gain attribution mapping
    offsets = meta["block_offsets"]
    assert offsets["name_word"][0] == 0
    assert offsets["name_char"][0] == offsets["name_word"][1]
    assert offsets["ingredient_word"][0] == offsets["name_char"][1]
    assert offsets["ingredient_char"][0] == offsets["ingredient_word"][1]
    assert offsets["ingredient_char"][1] == vs["total_features"]

    fake_gain = {
        f"f{offsets['name_word'][0]}": 10.0,
        f"f{offsets['name_char'][0]}": 20.0,
        f"f{offsets['ingredient_word'][0]}": 30.0,
        f"f{offsets['ingredient_char'][0]}": 40.0,
    }
    imp = map_gain_by_block(fake_gain, offsets, vs)
    assert imp["total_gain"] == 100.0
    assert imp["blocks"]["name_word"]["pct_of_total_gain"] == 10.0
    assert imp["blocks"]["ingredient_char"]["pct_of_total_gain"] == 40.0


def test_probabilities_ensemble_metrics_and_holm() -> None:
    p0 = np.array([[0.7, 0.1, 0.1, 0.05, 0.05, 0.0, 0.0], [0.0, 0.0, 0.0, 0.1, 0.1, 0.2, 0.6]], dtype=np.float64)
    p1 = np.array([[0.5, 0.3, 0.1, 0.05, 0.05, 0.0, 0.0], [0.0, 0.0, 0.0, 0.1, 0.2, 0.3, 0.4]], dtype=np.float64)
    validate_probs(p0, 2)
    validate_probs(p1, 2)

    p_ens = np.mean([p0, p1], axis=0)
    validate_probs(p_ens, 2)
    preds = p_ens.argmax(axis=1)
    assert preds.tolist() == [0, 6]

    y = np.array([0, 5], dtype=int)
    m = compute_all_metrics(y, preds, p_ens)
    # idx 0: tier Good vs Good (match); idx 1: tier Bad (5) vs Bad (6) (match), exact 1/2, adj 2/2
    assert abs(m["exact_accuracy"] - 0.5) < 1e-12
    assert abs(m["adjacent_accuracy_pm1"] - 1.0) < 1e-12
    assert abs(m["three_tier_accuracy"] - 1.0) < 1e-12

    adj = holm_adjust([0.01, 0.04, 0.03])
    assert np.allclose(adj, [0.03, 0.06, 0.06])
    assert normalize_text_nfc("  Pâte   d'amande ") == "Pâte d'amande"
