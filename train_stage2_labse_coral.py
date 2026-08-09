"""
Stage 2 experiment: LaBSE embeddings + MLP + CORAL ordinal loss.

Inference inputs: stage1_text + soft_probs (same as XGBoost pipeline).
Train-only teacher: nutriscore_grade (auxiliary head, not used at prediction).

Compare against TF-IDF + XGBoost baseline (~55% exact A-E).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader, TensorDataset

ECO = ["a", "b", "c", "d", "e"]
TIER = ["good", "mid", "bad"]
ECO2ID = {g: i for i, g in enumerate(ECO)}
TIER2ID = {t: i for i, t in enumerate(TIER)}
NUM_THRESHOLDS = len(ECO) - 1

LABSE_NAME = "sentence-transformers/LaBSE"
DATA_DIR = Path("data/mtl")
CACHE_DIR = Path("data/cache")
RESULTS_PATH = Path("results/stage2_labse_coral_results.json")

BATCH_SIZE = 128
EPOCHS = 25
LR = 1e-3
NUTRI_AUX_WEIGHT = 0.12
DEVICE = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")


def to_tier(grade: str) -> str:
    if grade in ("a", "b"):
        return "good"
    if grade == "c":
        return "mid"
    return "bad"


def adjacent_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true.astype(int) - y_pred.astype(int)) <= 1))


def soft_matrix(df: pd.DataFrame) -> np.ndarray:
    return np.stack(df["soft_probs"].apply(json.loads).values)


def coral_targets(y: torch.Tensor) -> torch.Tensor:
    thresholds = torch.arange(NUM_THRESHOLDS, device=y.device).unsqueeze(0)
    return (y.unsqueeze(1) > thresholds).float()


def coral_probs_to_class_probs(rank_probs: torch.Tensor) -> torch.Tensor:
    ones = torch.ones(rank_probs.size(0), 1, device=rank_probs.device)
    zeros = torch.zeros(rank_probs.size(0), 1, device=rank_probs.device)
    p_ge = torch.cat([ones, rank_probs, zeros], dim=1)
    class_probs = p_ge[:, :-1] - p_ge[:, 1:]
    class_probs = torch.clamp(class_probs, min=1e-6)
    return class_probs / class_probs.sum(dim=-1, keepdim=True)


def encode_labse(encoder: SentenceTransformer, texts: list[str], cache_path: Path) -> np.ndarray:
    if cache_path.exists():
        print(f"  Loading cached embeddings: {cache_path}")
        return np.load(cache_path)
    print(f"  Encoding {len(texts):,} texts with LaBSE...")
    emb = encoder.encode(texts, batch_size=64, show_progress_bar=True, normalize_embeddings=True)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, emb)
    return emb


def build_features(df: pd.DataFrame, emb: np.ndarray) -> np.ndarray:
    return np.concatenate([emb, soft_matrix(df)], axis=1).astype(np.float32)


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
        self.nutri_head = nn.Linear(prev, len(ECO))  # train-only teacher
        self.tier_head = nn.Linear(prev, len(TIER))

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.trunk(x)
        return {
            "coral_logits": self.eco_coral(h),
            "class_logits": self.eco_class(h),
            "nutri_logits": self.nutri_head(h),
            "tier_logits": self.tier_head(h),
        }


def eco_class_weights(y: np.ndarray) -> torch.Tensor:
    counts = np.bincount(y, minlength=len(ECO)).astype(np.float32)
    counts = np.maximum(counts, 1.0)
    w = 1.0 / np.sqrt(counts)
    return torch.tensor(w / w.mean(), dtype=torch.float32)


def train_model(
    model: LaBSEMLPCoral,
    train_loader: DataLoader,
    val_loader: DataLoader,
    class_w: torch.Tensor,
    epochs: int,
) -> LaBSEMLPCoral:
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    best_state = None
    best_val = 0.0
    patience = 5
    stale = 0

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for xb, y_eco, y_nutri, y_tier in train_loader:
            xb = xb.to(DEVICE)
            y_eco = y_eco.to(DEVICE)
            y_nutri = y_nutri.to(DEVICE)
            y_tier = y_tier.to(DEVICE)

            out = model(xb)
            coral_t = coral_targets(y_eco)
            coral_loss = F.binary_cross_entropy_with_logits(out["coral_logits"], coral_t)

            ce_loss = F.cross_entropy(out["class_logits"], y_eco, weight=class_w.to(DEVICE))
            nutri_loss = F.cross_entropy(out["nutri_logits"], y_nutri)
            tier_loss = F.cross_entropy(out["tier_logits"], y_tier)

            loss = 0.55 * coral_loss + 0.35 * ce_loss + NUTRI_AUX_WEIGHT * nutri_loss + 0.08 * tier_loss
            opt.zero_grad()
            loss.backward()
            opt.step()
            train_loss += loss.item()

        val_acc = evaluate(model, val_loader, mode="eco")[0]
        print(f"  Epoch {epoch:02d} | loss {train_loss/len(train_loader):.4f} | val eco acc {val_acc*100:.2f}%")
        if val_acc > best_val:
            best_val = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                print(f"  Early stop at epoch {epoch}")
                break

    if best_state:
        model.load_state_dict(best_state)
    return model


@torch.no_grad()
def evaluate(model: LaBSEMLPCoral, loader: DataLoader, mode: str = "eco") -> tuple[float, np.ndarray, np.ndarray]:
    model.eval()
    preds, truths = [], []
    for xb, y_eco, y_nutri, y_tier in loader:
        xb = xb.to(DEVICE)
        out = model(xb)
        if mode == "eco":
            coral_p = torch.sigmoid(out["coral_logits"])
            class_p = F.softmax(out["class_logits"], dim=-1)
            blend = 0.45 * coral_probs_to_class_probs(coral_p) + 0.55 * class_p
            pred = blend.argmax(dim=-1).cpu().numpy()
            truths.append(y_eco.numpy())
        else:
            pred = out["tier_logits"].argmax(dim=-1).cpu().numpy()
            truths.append(y_tier.numpy())
        preds.append(pred)
    y_pred = np.concatenate(preds)
    y_true = np.concatenate(truths)
    return accuracy_score(y_true, y_pred), y_true, y_pred


def main() -> None:
    t0 = time.perf_counter()
    print(f"=== Stage 2 LaBSE + MLP + CORAL (device={DEVICE}) ===\n")

    train = pd.read_csv(DATA_DIR / "train.csv")
    val = pd.read_csv(DATA_DIR / "val.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")

    encoder = SentenceTransformer(LABSE_NAME)
    emb_dim = encoder.get_sentence_embedding_dimension()

    t_enc = time.perf_counter()
    emb_tr = encode_labse(encoder, train["stage1_text"].fillna("").tolist(), CACHE_DIR / "labse_train.npy")
    emb_va = encode_labse(encoder, val["stage1_text"].fillna("").tolist(), CACHE_DIR / "labse_val.npy")
    emb_te = encode_labse(encoder, test["stage1_text"].fillna("").tolist(), CACHE_DIR / "labse_test.npy")
    encode_time = time.perf_counter() - t_enc
    print(f"Embedding time: {encode_time/60:.1f} min | dim={emb_dim}\n")

    Xtr = build_features(train, emb_tr)
    Xva = build_features(val, emb_va)
    Xte = build_features(test, emb_te)

    ytr_eco = np.array([ECO2ID[g] for g in train["environmental_score_grade"]])
    yva_eco = np.array([ECO2ID[g] for g in val["environmental_score_grade"]])
    yte_eco = np.array([ECO2ID[g] for g in test["environmental_score_grade"]])
    ytr_nutri = np.array([ECO2ID[g] for g in train["nutriscore_grade"]])
    yva_nutri = np.array([ECO2ID[g] for g in val["nutriscore_grade"]])
    ytr_tier = np.array([TIER2ID[to_tier(g)] for g in train["environmental_score_grade"]])
    yva_tier = np.array([TIER2ID[to_tier(g)] for g in val["environmental_score_grade"]])
    yte_tier = np.array([TIER2ID[to_tier(g)] for g in test["environmental_score_grade"]])
    yte_tier_labels = np.array([to_tier(g) for g in test["environmental_score_grade"]])

    def make_loader(X, ye, yn, yt, shuffle=False):
        ds = TensorDataset(
            torch.tensor(X),
            torch.tensor(ye, dtype=torch.long),
            torch.tensor(yn, dtype=torch.long),
            torch.tensor(yt, dtype=torch.long),
        )
        return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=shuffle)

    train_loader = make_loader(Xtr, ytr_eco, ytr_nutri, ytr_tier, shuffle=True)
    val_loader = make_loader(Xva, yva_eco, yva_nutri, yva_tier)
    test_loader = make_loader(Xte, yte_eco, np.zeros_like(yte_eco), yte_tier)

    model = LaBSEMLPCoral(in_dim=Xtr.shape[1]).to(DEVICE)
    class_w = eco_class_weights(ytr_eco)

    print("Training MLP + CORAL...")
    t_train = time.perf_counter()
    model = train_model(model, train_loader, val_loader, class_w, EPOCHS)
    train_time = time.perf_counter() - t_train

    _, _, pred5_ids = evaluate(model, test_loader, mode="eco")
    _, _, pred3_ids = evaluate(model, test_loader, mode="tier")
    pred5 = np.array([ECO[i] for i in pred5_ids])
    pred3 = np.array([TIER[i] for i in pred3_ids])
    yte_labels = test["environmental_score_grade"].values

    acc5 = accuracy_score(yte_labels, pred5)
    adj5 = adjacent_accuracy(yte_eco, pred5_ids)
    f15 = f1_score(yte_labels, pred5, labels=ECO, average="macro")
    acc3 = accuracy_score(yte_tier_labels, pred3)
    f13 = f1_score(yte_tier_labels, pred3, labels=TIER, average="macro")

    total_time = time.perf_counter() - t0
    baseline = 0.5496

    results = {
        "model": "LaBSE + MLP + CORAL (+ nutriscore teacher train-only)",
        "encoder": LABSE_NAME,
        "input_at_prediction": ["stage1_text", "soft_probs"],
        "train_only_teacher": "nutriscore auxiliary head",
        "embedding_dim": emb_dim,
        "feature_dim": int(Xtr.shape[1]),
        "timing_minutes": {
            "labse_encoding": round(encode_time / 60, 1),
            "mlp_training": round(train_time / 60, 1),
            "total": round(total_time / 60, 1),
        },
        "test_metrics_5class": {
            "accuracy": round(float(acc5), 4),
            "adjacent_accuracy": round(float(adj5), 4),
            "macro_f1": round(float(f15), 4),
        },
        "test_metrics_3tier": {
            "accuracy": round(float(acc3), 4),
            "macro_f1": round(float(f13), 4),
        },
        "vs_xgboost_baseline": {
            "baseline_5class_accuracy": baseline,
            "delta_5class": round(float(acc5 - baseline), 4),
            "improved": bool(acc5 > baseline),
        },
        "confusion_matrix_5class": confusion_matrix(yte_labels, pred5, labels=ECO).tolist(),
        "confusion_matrix_3tier": confusion_matrix(yte_tier_labels, pred3, labels=TIER).tolist(),
    }

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=2)
    joblib.dump(
        {"model_state": model.state_dict(), "in_dim": Xtr.shape[1], "encoder": LABSE_NAME},
        Path("models/stage2_labse_coral.pt"),
    )

    print("\n=== TEST RESULTS (LaBSE + MLP + CORAL) ===")
    print(f"5-class accuracy  : {acc5*100:.2f}%  (XGBoost baseline {baseline*100:.2f}%)")
    print(f"Adjacent (±1)     : {adj5*100:.2f}%")
    print(f"3-tier accuracy   : {acc3*100:.2f}%")
    print(f"Total time        : {total_time/60:.1f} min")
    print(f"Saved -> {RESULTS_PATH}")


if __name__ == "__main__":
    main()
