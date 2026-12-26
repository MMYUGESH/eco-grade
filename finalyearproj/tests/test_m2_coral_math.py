"""Unit tests for M2 CORAL ordinal head, threshold-to-class conversion, and temperature scaling."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.models.m2_labse_coral_model import (
    LaBSEDualCoralMLP,
    blend_and_scale_probs,
    coral_loss_fn,
    coral_probs_to_class_probs,
    coral_targets,
)


def test_coral_ordered_biases_and_monotonic_probs() -> None:
    torch.manual_seed(0)
    model = LaBSEDualCoralMLP(in_dim=768, hidden=(512, 256), dropout=0.2)
    # Randomize bias deltas to positive & negative values to stress-test monotonicity
    with torch.no_grad():
        model.coral_bias_deltas.copy_(torch.tensor([-2.0, 0.5, 3.0, -0.1, 1.2]))
    biases = model.get_ordered_biases().detach().numpy()
    assert len(biases) == 6
    assert np.all(np.diff(biases) <= 0.0)

    x = torch.randn(16, 768)
    out = model(x)
    q = torch.sigmoid(out["coral_logits"]).detach().numpy()
    # Since g(x) is shared and biases are non-increasing, q[:, k] >= q[:, k+1] strictly
    assert np.all(np.diff(q, axis=1) <= 1e-6)


def test_coral_probs_to_class_probs_hand_computed() -> None:
    q = np.array([
        [0.9, 0.7, 0.5, 0.3, 0.1, 0.05],
        [0.8, 0.85, 0.4, 0.2, 0.1, 0.0],  # slight non-monotonicity to test clipping + renorm
    ])
    p = coral_probs_to_class_probs(q)
    assert p.shape == (2, 7)
    assert np.allclose(p[0], [0.1, 0.2, 0.2, 0.2, 0.2, 0.05, 0.05], atol=1e-12)
    # Row 1: raw diffs = [0.2, -0.05->0, 0.45, 0.2, 0.1, 0.1, 0.0], sum = 1.05
    expected_r1 = np.array([0.2, 0.0, 0.45, 0.2, 0.1, 0.1, 0.0]) / 1.05
    assert np.allclose(p[1], expected_r1, atol=1e-12)
    assert np.allclose(p.sum(axis=1), 1.0, atol=1e-12)


def test_coral_targets_and_loss() -> None:
    y = torch.tensor([0, 3, 6])
    t = coral_targets(y)
    assert t.tolist() == [
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
    ]
    logits = torch.zeros((3, 6))
    loss = coral_loss_fn(logits, y)
    # Sum of 6 BCEs at logit=0 is 6 * ln(2)
    assert float(loss.item()) == pytest.approx(6.0 * np.log(2.0), abs=1e-5)


def test_blend_and_temperature_preserves_argmax() -> None:
    rng = np.random.default_rng(42)
    p_c = rng.dirichlet(np.ones(7), size=20)
    p_s = rng.dirichlet(np.ones(7), size=20)
    p_t1 = blend_and_scale_probs(p_c, p_s, w=0.4, temperature=1.0)
    p_t2 = blend_and_scale_probs(p_c, p_s, w=0.4, temperature=2.5)
    p_t05 = blend_and_scale_probs(p_c, p_s, w=0.4, temperature=0.5)
    assert np.array_equal(p_t1.argmax(axis=1), p_t2.argmax(axis=1))
    assert np.array_equal(p_t1.argmax(axis=1), p_t05.argmax(axis=1))
    assert np.allclose(p_t2.sum(axis=1), 1.0, atol=1e-12)
