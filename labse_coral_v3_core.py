"""Shared LaBSE + CORAL v3 model core (training + inference)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from train_stage2_xgboost import ECO

NUM_THRESHOLDS = len(ECO) - 1


def coral_targets_torch(y: torch.Tensor) -> torch.Tensor:
    thresholds = torch.arange(NUM_THRESHOLDS, device=y.device).unsqueeze(0)
    return (y.unsqueeze(1) > thresholds).float()


def coral_probs_to_class_probs(rank_probs: torch.Tensor) -> torch.Tensor:
    ones = torch.ones(rank_probs.size(0), 1, device=rank_probs.device)
    zeros = torch.zeros(rank_probs.size(0), 1, device=rank_probs.device)
    p_ge = torch.cat([ones, rank_probs, zeros], dim=1)
    class_probs = p_ge[:, :-1] - p_ge[:, 1:]
    class_probs = torch.clamp(class_probs, min=1e-6)
    return class_probs / class_probs.sum(dim=-1, keepdim=True)


class LaBSEMLPCoral(nn.Module):
    def __init__(self, in_dim: int, hidden: tuple[int, ...] = (512, 256)):
        super().__init__()
        layers: list[nn.Module] = []
        prev = in_dim
        for h in hidden:
            layers.extend([nn.Linear(prev, h), nn.ReLU(), nn.Dropout(0.2)])
            prev = h
        self.trunk = nn.Sequential(*layers)
        self.eco_coral = nn.Linear(prev, NUM_THRESHOLDS)
        self.eco_class = nn.Linear(prev, len(ECO))

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.trunk(x)
        return {"coral_logits": self.eco_coral(h), "class_logits": self.eco_class(h)}

    def predict_probs(self, x: torch.Tensor) -> torch.Tensor:
        out = self.forward(x)
        coral_p = torch.sigmoid(out["coral_logits"])
        class_p = F.softmax(out["class_logits"], dim=-1)
        blend = 0.45 * coral_probs_to_class_probs(coral_p) + 0.55 * class_p
        return blend
