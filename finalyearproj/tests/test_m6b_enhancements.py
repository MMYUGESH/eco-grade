"""Unit tests for M6b compaction, cache keys, soft clustering, and origin cues."""

from __future__ import annotations

import numpy as np

from src.models.m6b_enhancements import (
    compact_ingredient_list,
    compute_text_cache_key,
    distances_to_soft_probs,
    fit_salience_idf,
    has_origin_cue,
)


def test_cache_key_distinguishes_variants_and_text() -> None:
    texts_a = ["eau, sucre", "farine de blé"]
    texts_b = ["sucre, eau", "farine de blé"]
    k1 = compute_text_cache_key(
        texts_a, variant="original", encoder_model_id="LaBSE", pinned_revision="rev1",
        max_seq_length=256, embedding_dim=768, normalize_embeddings=True,
    )
    k2 = compute_text_cache_key(
        texts_a, variant="compacted", encoder_model_id="LaBSE", pinned_revision="rev1",
        max_seq_length=256, embedding_dim=768, normalize_embeddings=True,
    )
    k3 = compute_text_cache_key(
        texts_b, variant="original", encoder_model_id="LaBSE", pinned_revision="rev1",
        max_seq_length=256, embedding_dim=768, normalize_embeddings=True,
    )
    assert k1 != k2
    assert k1 != k3


def test_salient_compaction_and_idf() -> None:
    train_texts = ["eau, sucre, sel", "eau, farine de blé", "eau, cacao rare du pérou"]
    idf = fit_salience_idf(train_texts)
    assert idf["cacao rare du pérou"] > idf["eau"]

    long_list = ", ".join(["eau"] * 10 + ["ingrédient_spécial_alpha", "ingrédient_spécial_beta"] + ["sel"] * 10)
    comp, meta = compact_ingredient_list(long_list, idf, token_budget=6, salient_fraction=0.5)
    assert meta["changed"] is True
    assert meta["compacted_tokens"] <= 6
    assert "ingrédient_spécial_alpha" in comp


def test_distances_to_soft_probs() -> None:
    d = np.array([[0.0, 1.0, 2.0], [1.0, 1.0, 1.0]], dtype=np.float32)
    p = distances_to_soft_probs(d, temperature=0.5)
    assert p.shape == (2, 3)
    assert np.allclose(p.sum(axis=1), 1.0, atol=1e-5)
    assert p[0, 0] > p[0, 1] > p[0, 2]
    assert np.allclose(p[1], 1.0 / 3.0, atol=1e-5)


def test_origin_cue_word_boundary() -> None:
    assert has_origin_cue("viande de porc (origine France), sel") is True
    assert has_origin_cue("eau, sucre, sel") is False
