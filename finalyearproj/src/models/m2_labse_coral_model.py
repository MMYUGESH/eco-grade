"""M2 Architecture: Shared MLP Trunk (768 -> 512 -> 256) + Dual CORAL (ordered thresholds) and Softmax Heads."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize_scalar

from src.evaluation.metrics import compute_all_metrics, compute_multiclass_log_loss

NUM_CLASSES = 7
NUM_THRESHOLDS = NUM_CLASSES - 1  # 6 ordered thresholds: P(y > k) for k = 0..5


class LaBSEDualCoralMLP(nn.Module):
    """Shared MLP trunk with true CORAL ordinal head (shared weights + ordered biases) and 7-class Softmax head."""

    def __init__(
        self,
        in_dim: int = 768,
        hidden: tuple[int, int] = (512, 256),
        dropout: float = 0.2,
        num_classes: int = NUM_CLASSES,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.hidden = hidden
        self.dropout = dropout
        self.num_classes = num_classes
        self.num_thresholds = num_classes - 1

        self.trunk = nn.Sequential(
            nn.Linear(in_dim, hidden[0]),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden[0], hidden[1]),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        # True CORAL head (Cao et al., 2020): shared linear weights + monotonically ordered threshold biases
        # b_0 >= b_1 >= ... >= b_5 guaranteed via b_k = bias_0 - cumsum(softplus(bias_deltas))
        self.coral_fc = nn.Linear(hidden[1], 1, bias=False)
        self.coral_bias_0 = nn.Parameter(torch.zeros(1))
        self.coral_bias_deltas = nn.Parameter(torch.zeros(self.num_thresholds - 1))

        # Standard 7-class Softmax head
        self.softmax_head = nn.Linear(hidden[1], num_classes)

    def get_ordered_biases(self) -> torch.Tensor:
        steps = F.softplus(self.coral_bias_deltas)
        cum_steps = torch.cumsum(steps, dim=0)
        rest = self.coral_bias_0 - cum_steps
        return torch.cat([self.coral_bias_0, rest], dim=0)  # shape (6,), non-increasing

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.trunk(x)
        g = self.coral_fc(h)  # (B, 1)
        biases = self.get_ordered_biases().unsqueeze(0)  # (1, 6)
        coral_logits = g + biases  # (B, 6)
        softmax_logits = self.softmax_head(h)  # (B, 7)
        return {"coral_logits": coral_logits, "softmax_logits": softmax_logits}


def coral_targets(y: torch.Tensor, num_thresholds: int = NUM_THRESHOLDS) -> torch.Tensor:
    """Binary ordinal targets I(y > k) for k = 0..num_thresholds-1."""
    thresholds = torch.arange(num_thresholds, device=y.device).unsqueeze(0)
    return (y.unsqueeze(1) > thresholds).float()


def coral_loss_fn(coral_logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """CORAL loss equal to the sum of six binary cross-entropies (averaged over batch)."""
    targets = coral_targets(y, num_thresholds=coral_logits.size(1))
    bce = F.binary_cross_entropy_with_logits(coral_logits, targets, reduction="none")
    return bce.sum(dim=1).mean()


def coral_probs_to_class_probs(q: np.ndarray) -> np.ndarray:
    """Convert 6 threshold probabilities q[k] = P(y > k) into 7-class probabilities.

    P(y=0) = 1 - q[0]
    P(y=k) = q[k-1] - q[k] for k=1..5
    P(y=6) = q[5]
    Clips small negative numerical values to 0.0 and renormalizes each row to sum to 1.0.
    """
    q_arr = np.asarray(q, dtype=np.float64)
    assert q_arr.ndim == 2 and q_arr.shape[1] == NUM_THRESHOLDS, f"Expected (N, 6), got {q_arr.shape}"
    n = q_arr.shape[0]
    p = np.empty((n, NUM_CLASSES), dtype=np.float64)
    p[:, 0] = 1.0 - q_arr[:, 0]
    for k in range(1, NUM_THRESHOLDS):
        p[:, k] = q_arr[:, k - 1] - q_arr[:, k]
    p[:, NUM_THRESHOLDS] = q_arr[:, NUM_THRESHOLDS - 1]

    # Clip small negative numerical noise to 0.0 and renormalize
    p = np.clip(p, 0.0, None)
    row_sums = p.sum(axis=1, keepdims=True)
    # Guard against degenerate all-zero row (should never occur with monotonic biases)
    zero_rows = row_sums.ravel() <= 0.0
    if np.any(zero_rows):
        p[zero_rows] = 1.0 / NUM_CLASSES
        row_sums = p.sum(axis=1, keepdims=True)
    p = p / row_sums

    assert bool(np.all(np.isfinite(p))), "Non-finite CORAL class probabilities"
    assert bool(np.all((p >= 0.0) & (p <= 1.0))), "CORAL class probabilities out of [0, 1]"
    assert bool(np.allclose(p.sum(axis=1), 1.0, atol=1e-5)), "CORAL class probabilities do not sum to 1"
    return p


def blend_and_scale_probs(
    p_coral: np.ndarray,
    p_softmax: np.ndarray,
    w: float,
    temperature: float,
    *,
    eps: float = 1e-15,
) -> np.ndarray:
    """Blend CORAL and Softmax probabilities and apply temperature scaling in log-probability space.

    p_blend = w * p_coral + (1 - w) * p_softmax
    p_final = softmax(log(clip(p_blend, eps, 1.0)) / T)
    """
    assert temperature > 0.0, f"Temperature must be > 0, got {temperature}"
    p_blend = float(w) * np.asarray(p_coral, dtype=np.float64) + (1.0 - float(w)) * np.asarray(p_softmax, dtype=np.float64)
    p_blend = np.clip(p_blend, eps, 1.0)
    log_p = np.log(p_blend) / float(temperature)
    log_p = log_p - log_p.max(axis=1, keepdims=True)
    exp_p = np.exp(log_p)
    p_final = exp_p / exp_p.sum(axis=1, keepdims=True)

    assert bool(np.all(np.isfinite(p_final))), "Non-finite blended probabilities"
    assert bool(np.all((p_final >= 0.0) & (p_final <= 1.0))), "Blended probabilities out of [0, 1]"
    assert bool(np.allclose(p_final.sum(axis=1), 1.0, atol=1e-5)), "Blended probabilities do not sum to 1"
    return p_final


def tune_blend_and_temperature(
    y_val: np.ndarray,
    p_coral_val: np.ndarray,
    p_softmax_val: np.ndarray,
) -> tuple[float, float, list[dict[str, Any]]]:
    """Sweep w in {0.0, 0.1, ..., 1.0} and tune temperature T > 0 on validation set only.

    Selection order:
      1. Highest validation Macro-F1
      2. Lowest validation MAE
      3. Lowest validation multiclass log loss
    """
    w_grid = [round(i * 0.1, 1) for i in range(11)]
    rows: list[dict[str, Any]] = []

    for w in w_grid:
        # Optimize T > 0 to minimize validation log loss for this blend weight w
        def _obj(t_val: float) -> float:
            p_cal = blend_and_scale_probs(p_coral_val, p_softmax_val, w, t_val)
            return compute_multiclass_log_loss(y_val, p_cal)

        opt_res = minimize_scalar(_obj, bounds=(0.1, 10.0), method="bounded")
        best_t = float(opt_res.x)
        p_cal = blend_and_scale_probs(p_coral_val, p_softmax_val, w, best_t)
        pred_cal = p_cal.argmax(axis=1)
        m = compute_all_metrics(y_val, pred_cal, p_cal)

        rows.append({
            "w_coral": w,
            "w_softmax": round(1.0 - w, 1),
            "temperature": round(best_t, 6),
            "val_exact_accuracy": m["exact_accuracy"],
            "val_adjacent_accuracy": m["adjacent_accuracy_pm1"],
            "val_three_tier_accuracy": m["three_tier_accuracy"],
            "val_macro_f1": m["macro_f1"],
            "val_mae": m["ordinal_mae"],
            "val_qwk": m["qwk"],
            "val_log_loss": m["multiclass_log_loss"],
            "val_brier_score": m["multiclass_brier_score"],
            "val_ece": m["ece"],
        })

    best_row = sorted(
        rows,
        key=lambda r: (-r["val_macro_f1"], r["val_mae"], r["val_log_loss"]),
    )[0]
    return float(best_row["w_coral"]), float(best_row["temperature"]), rows
