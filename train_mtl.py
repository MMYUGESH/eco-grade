"""
Stage 2: DeBERTa eco-score with ordinal CORAL loss.

Inputs at inference: ingredients + packaging (stage1_text) + Stage 1 soft probs.
Train-only auxiliaries: labels_en (masked when empty) + nutriscore (hidden teacher).
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import time
from pathlib import Path
from typing import Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import Dataset
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from transformers import (
    AutoModel,
    AutoTokenizer,
    EarlyStoppingCallback,
    PretrainedConfig,
    PreTrainedModel,
    Trainer,
    TrainingArguments,
)
from transformers.modeling_outputs import SequenceClassifierOutput

BASE_MODEL = "microsoft/deberta-v3-base"
DATA_DIR = "data/mtl"
RESULTS_DIR = "results"
PLOTS_DIR = "plots"
MODELS_DIR = "models"
INPUT_FIELD = "stage1_text"

ECO_GRADES = ["a", "b", "c", "d", "e"]
ECO_LABEL2ID = {g: i for i, g in enumerate(ECO_GRADES)}
NUTRI_LABEL2ID = {g: i for i, g in enumerate(ECO_GRADES)}
NUM_ECO = len(ECO_GRADES)
NUM_THRESHOLDS = NUM_ECO - 1  # CORAL: K-1 binary ranks

MAX_LENGTH = 256
LEARNING_RATE = 2e-5
BATCH_SIZE = 16
NUM_EPOCHS = 8
WARMUP_RATIO = 0.1
WEIGHT_DECAY = 0.01
GRADIENT_ACCUMULATION_STEPS = 4
EARLY_STOPPING_PATIENCE = 4
RANDOM_SEED = 42

# Loss mix: ordinal CORAL + soft CE with adjacent mass
CORAL_WEIGHT = 0.7
CE_WEIGHT = 0.3
ADJACENT_SMOOTH = 0.12
LABEL_AUX_WEIGHT = 0.05
NUTRI_AUX_WEIGHT = 0.10
TOP_LABEL_TAGS = 20

# Keep eco-relevant label tags; drop packaging/legal noise
ECO_RELEVANT_LABEL_HINTS = (
    "organic",
    "bio",
    "palm",
    "vegan",
    "vegetarian",
    "agriculture",
    "french meat",
    "made in france",
    "no preservatives",
    "no colorings",
    "no gluten",
    "no added sugar",
    "fair trade",
    "rainforest",
    "sustainable",
    "recycl",
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(levelname)-8s │ %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

CLUSTER_CONFIG_PATH = Path("data/ingredient_cluster_config.json")
LABEL_VOCAB_PATH = Path("data/label_vocab.json")
CLUSTER_ECO_PRIOR_PATH = Path("data/cluster_eco_prior.json")


def load_num_clusters() -> int:
    if CLUSTER_CONFIG_PATH.exists():
        with open(CLUSTER_CONFIG_PATH) as f:
            return int(json.load(f)["n_clusters"])
    return 30


def build_label_vocab(train_df: pd.DataFrame, top_n: int = TOP_LABEL_TAGS) -> list[str]:
    counts: dict[str, int] = {}
    for raw in train_df["labels_en"].fillna(""):
        for tag in str(raw).split(","):
            tag = tag.strip().lower()
            if len(tag) <= 2:
                continue
            if any(h in tag for h in ECO_RELEVANT_LABEL_HINTS):
                counts[tag] = counts.get(tag, 0) + 1
    # Fallback to frequency if filter is too strict
    if len(counts) < 8:
        counts = {}
        for raw in train_df["labels_en"].fillna(""):
            for tag in str(raw).split(","):
                tag = tag.strip().lower()
                if len(tag) > 2 and tag not in {"green dot", "triman", "nutriscore"}:
                    counts[tag] = counts.get(tag, 0) + 1
    return [t for t, _ in sorted(counts.items(), key=lambda x: -x[1])[:top_n]]


def labels_to_multi_hot(raw: str, vocab: list[str]) -> list[float]:
    present = {t.strip().lower() for t in str(raw).split(",") if t.strip()}
    return [1.0 if tag in present else 0.0 for tag in vocab]


def build_cluster_eco_prior(train_df: pd.DataFrame, n_clusters: int) -> np.ndarray:
    """n_clusters x 5 matrix of P(eco | cluster) from train only."""
    prior = np.ones((n_clusters, NUM_ECO), dtype=np.float32) / NUM_ECO
    for cid in range(n_clusters):
        subset = train_df.loc[train_df["cluster_id"] == cid, "environmental_score_grade"]
        if len(subset) == 0:
            continue
        counts = subset.value_counts()
        for g, i in ECO_LABEL2ID.items():
            prior[cid, i] = counts.get(g, 0)
        prior[cid] = prior[cid] + 1.0  # Laplace
        prior[cid] /= prior[cid].sum()
    return prior


def soft_probs_to_eco_prior(soft_probs: list[float], cluster_prior: np.ndarray) -> list[float]:
    sp = np.asarray(soft_probs, dtype=np.float32)
    prior = sp @ cluster_prior
    prior = prior / (prior.sum() + 1e-8)
    return prior.tolist()


def compute_class_weights(train_df: pd.DataFrame) -> torch.Tensor:
    """Mild inverse-sqrt weights (less aggressive than inverse-freq)."""
    counts = train_df["environmental_score_grade"].value_counts()
    weights = []
    for grade in ECO_GRADES:
        c = max(int(counts.get(grade, 1)), 1)
        weights.append(1.0 / math.sqrt(c))
    w = torch.tensor(weights, dtype=torch.float32)
    return w * (len(weights) / w.sum())


def adjacent_soft_targets(labels: torch.Tensor, num_classes: int, adjacent: float) -> torch.Tensor:
    """One-hot with mass shared to neighboring grades."""
    device = labels.device
    n = labels.shape[0]
    targets = torch.zeros(n, num_classes, device=device)
    idx = torch.arange(n, device=device)
    targets[idx, labels] = 1.0 - adjacent
    left = labels - 1
    right = labels + 1
    has_left = left >= 0
    has_right = right < num_classes
    # Split adjacent mass across available neighbors
    neighbor_count = has_left.float() + has_right.float()
    neighbor_count = torch.clamp(neighbor_count, min=1.0)
    share = adjacent / neighbor_count
    targets[idx[has_left], left[has_left]] = share[has_left]
    targets[idx[has_right], right[has_right]] = share[has_right]
    # Edges keep leftover mass on the true class
    edge = ~has_left | ~has_right
    targets[idx[edge], labels[edge]] = 1.0 - share[edge]
    return targets


def coral_targets(labels: torch.Tensor, num_classes: int) -> torch.Tensor:
    """CORAL targets: for threshold k, 1 if label > k."""
    # labels: [B], targets: [B, K-1]
    thresholds = torch.arange(num_classes - 1, device=labels.device).unsqueeze(0)
    return (labels.unsqueeze(1) > thresholds).float()


def coral_loss(logits: torch.Tensor, labels: torch.Tensor, weight: torch.Tensor | None = None) -> torch.Tensor:
    """
    logits: [B, K-1] for P(y > k)
    Convert rank probs to class probs for optional weighting via sample weights.
    """
    targets = coral_targets(labels, NUM_ECO)
    loss = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")  # [B, K-1]
    loss = loss.mean(dim=1)  # [B]
    if weight is not None:
        sample_w = weight[labels]
        loss = loss * sample_w
        return loss.mean()
    return loss.mean()


def coral_logits_to_class_logits(rank_logits: torch.Tensor) -> torch.Tensor:
    """
    Convert CORAL rank logits to 5-class scores for argmax / CE.
    P(y=k) ∝ P(y>k-1) * (1-P(y>k)) with cumulative consistency.
    """
    # probs_gt[k] = P(y > k)
    probs_gt = torch.sigmoid(rank_logits)  # [B, 4]
    # Enforce non-increasing via cummin on reverse (simple consistency)
    # Use soft product construction
    ones = torch.ones(probs_gt.size(0), 1, device=probs_gt.device)
    zeros = torch.zeros(probs_gt.size(0), 1, device=probs_gt.device)
    # P(y>=0)=1, P(y>=1)=P(y>0), ..., P(y>=4)=P(y>3), P(y>=5)=0
    p_ge = torch.cat([ones, probs_gt, zeros], dim=1)  # [B, 6]
    class_probs = p_ge[:, :-1] - p_ge[:, 1:]  # [B, 5]
    class_probs = torch.clamp(class_probs, min=1e-6)
    class_probs = class_probs / class_probs.sum(dim=-1, keepdim=True)
    return torch.log(class_probs)


class DebertaMTLConfig(PretrainedConfig):
    model_type = "deberta-v2"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.num_eco_labels = NUM_ECO
        self.num_clusters = load_num_clusters()
        self.num_label_tags = kwargs.get("num_label_tags", TOP_LABEL_TAGS)
        self.num_thresholds = NUM_THRESHOLDS


class DebertaMTL(PreTrainedModel):
    config_class = DebertaMTLConfig

    def __init__(self, config):
        super().__init__(config)
        self.deberta = AutoModel.from_pretrained(BASE_MODEL)
        self.dropout = nn.Dropout(0.15)
        # fused = CLS + soft_probs + eco_prior(5)
        fused_hidden_size = self.deberta.config.hidden_size + config.num_clusters + NUM_ECO

        self.eco_rank_head = nn.Sequential(
            nn.Linear(fused_hidden_size, 512),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, config.num_thresholds),
        )
        self.eco_class_head = nn.Sequential(
            nn.Linear(fused_hidden_size, 256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, config.num_eco_labels),
        )
        self.label_classifier = nn.Linear(fused_hidden_size, config.num_label_tags)
        self.nutri_classifier = nn.Linear(fused_hidden_size, NUM_ECO)

        self.post_init()
        self._eco_class_weights = None

    def set_eco_class_weights(self, weights: torch.Tensor) -> None:
        self._eco_class_weights = weights

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        token_type_ids=None,
        soft_probs=None,
        eco_prior=None,
        labels=None,
        label_targets=None,
        nutri_labels=None,
        return_dict=None,
    ):
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        outputs = self.deberta(
            input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            return_dict=return_dict,
        )

        cls_token_state = self.dropout(outputs[0][:, 0, :])
        extras = []
        if soft_probs is not None:
            extras.append(soft_probs.float())
        if eco_prior is not None:
            extras.append(eco_prior.float())
        if extras:
            cls_token_state = torch.cat([cls_token_state, *extras], dim=-1)

        rank_logits = self.eco_rank_head(cls_token_state)
        class_logits = self.eco_class_head(cls_token_state)
        # Ensemble score for prediction: average log-probs from CORAL + CE head
        coral_class_logits = coral_logits_to_class_logits(rank_logits)
        eco_logits = 0.6 * coral_class_logits + 0.4 * F.log_softmax(class_logits, dim=-1)

        label_logits = self.label_classifier(cls_token_state)
        nutri_logits = self.nutri_classifier(cls_token_state)

        loss = None
        if labels is not None:
            weight = self._eco_class_weights
            if weight is not None:
                weight = weight.to(eco_logits.device)

            c_loss = coral_loss(rank_logits, labels.view(-1), weight=weight)

            soft_t = adjacent_soft_targets(labels.view(-1), NUM_ECO, ADJACENT_SMOOTH)
            log_probs = F.log_softmax(class_logits, dim=-1)
            ce_loss = -(soft_t * log_probs).sum(dim=-1)
            if weight is not None:
                ce_loss = ce_loss * weight[labels.view(-1)]
            ce_loss = ce_loss.mean()

            loss = CORAL_WEIGHT * c_loss + CE_WEIGHT * ce_loss

            if label_targets is not None:
                # Only rows that have at least one eco-relevant label
                mask = label_targets.sum(dim=-1) > 0
                if mask.any():
                    label_loss = F.binary_cross_entropy_with_logits(
                        label_logits[mask], label_targets[mask].float()
                    )
                    loss = loss + LABEL_AUX_WEIGHT * label_loss

            if nutri_labels is not None:
                nutri_loss = F.cross_entropy(nutri_logits, nutri_labels.view(-1))
                loss = loss + NUTRI_AUX_WEIGHT * nutri_loss

        return SequenceClassifierOutput(
            loss=loss,
            logits=eco_logits,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


def prepare_dataset(
    df: pd.DataFrame,
    tokenizer,
    max_length: int,
    label_vocab: list[str],
    cluster_prior: np.ndarray,
) -> Dataset:
    df = df.copy()
    df[INPUT_FIELD] = df[INPUT_FIELD].fillna("")
    df["labels"] = df["environmental_score_grade"].map(ECO_LABEL2ID)
    df["nutri_labels"] = df["nutriscore_grade"].map(NUTRI_LABEL2ID).fillna(2).astype(int)
    df["soft_probs"] = df["soft_probs"].apply(json.loads)
    df["eco_prior"] = df["soft_probs"].apply(lambda sp: soft_probs_to_eco_prior(sp, cluster_prior))
    df["label_targets"] = df["labels_en"].apply(lambda x: labels_to_multi_hot(x, label_vocab))

    dataset = Dataset.from_pandas(
        df[[INPUT_FIELD, "labels", "soft_probs", "eco_prior", "label_targets", "nutri_labels"]]
    )

    def _tok(batch):
        return tokenizer(
            batch[INPUT_FIELD],
            padding="max_length",
            truncation=True,
            max_length=max_length,
        )

    return dataset.map(_tok, batched=True, remove_columns=[INPUT_FIELD])


def adjacent_accuracy(y_true_ids: np.ndarray, y_pred_ids: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true_ids - y_pred_ids) <= 1))


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    if isinstance(labels, tuple):
        labels = labels[0]
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "adjacent_accuracy": adjacent_accuracy(labels, preds),
        "macro_f1": f1_score(labels, preds, average="macro", zero_division=0),
        "weighted_f1": f1_score(labels, preds, average="weighted", zero_division=0),
        "macro_precision": precision_score(labels, preds, average="macro", zero_division=0),
        "macro_recall": recall_score(labels, preds, average="macro", zero_division=0),
    }


def evaluate_test(trainer, test_dataset, test_df):
    predictions = trainer.predict(test_dataset)
    eco_logits = (
        predictions.predictions[0]
        if isinstance(predictions.predictions, tuple)
        else predictions.predictions
    )
    pred_ids = np.argmax(eco_logits, axis=-1)
    y_pred = [ECO_GRADES[p] for p in pred_ids]
    y_true = test_df["environmental_score_grade"].tolist()
    y_true_ids = np.array([ECO_LABEL2ID[g] for g in y_true])

    report = classification_report(
        y_true, y_pred, labels=ECO_GRADES, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=ECO_GRADES)

    metrics = {
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "adjacent_accuracy": round(adjacent_accuracy(y_true_ids, pred_ids), 4),
        "macro_f1": round(
            f1_score(y_true, y_pred, average="macro", labels=ECO_GRADES, zero_division=0), 4
        ),
        "weighted_f1": round(
            f1_score(y_true, y_pred, average="weighted", labels=ECO_GRADES, zero_division=0), 4
        ),
        "macro_precision": round(
            precision_score(y_true, y_pred, average="macro", labels=ECO_GRADES, zero_division=0),
            4,
        ),
        "macro_recall": round(
            recall_score(y_true, y_pred, average="macro", labels=ECO_GRADES, zero_division=0), 4
        ),
        "per_class": {
            g: {
                "precision": round(report[g]["precision"], 4),
                "recall": round(report[g]["recall"], 4),
                "f1": round(report[g]["f1-score"], 4),
                "support": int(report[g]["support"]),
            }
            for g in ECO_GRADES
        },
    }
    return metrics, cm, y_true, y_pred


def save_confusion_matrix(cm: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    tick_labels = [g.upper() for g in ECO_GRADES]
    ax.set(
        xticks=np.arange(len(ECO_GRADES)),
        yticks=np.arange(len(ECO_GRADES)),
        xticklabels=tick_labels,
        yticklabels=tick_labels,
        ylabel="True grade",
        xlabel="Predicted grade",
        title="Eco-Score Confusion Matrix (Test Set)",
    )
    plt.setp(ax.get_xticklabels(), rotation=0)
    thresh = cm.max() / 2.0 if cm.max() else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume_from_checkpoint", type=str, default=None)
    args = parser.parse_args()

    for d in (RESULTS_DIR, MODELS_DIR, PLOTS_DIR):
        Path(d).mkdir(exist_ok=True)

    log.info(
        "Stage 2 (v2): CORAL ordinal + adjacent soft CE + cluster eco-prior + masked label aux"
    )

    data_path = Path(DATA_DIR)
    train_df = pd.read_csv(data_path / "train.csv")
    val_df = pd.read_csv(data_path / "val.csv")
    test_df = pd.read_csv(data_path / "test.csv")

    n_clusters = load_num_clusters()
    cluster_prior = build_cluster_eco_prior(train_df, n_clusters)
    with open(CLUSTER_ECO_PRIOR_PATH, "w") as f:
        json.dump(cluster_prior.tolist(), f)

    label_vocab = build_label_vocab(train_df)
    with open(LABEL_VOCAB_PATH, "w") as f:
        json.dump(label_vocab, f, indent=2)
    log.info("Eco-relevant label vocab: %d tags -> %s", len(label_vocab), label_vocab[:8])

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    config = DebertaMTLConfig(num_label_tags=len(label_vocab))

    if args.resume_from_checkpoint:
        model = DebertaMTL.from_pretrained(args.resume_from_checkpoint, config=config)
    else:
        model = DebertaMTL(config)

    class_weights = compute_class_weights(train_df)
    model.set_eco_class_weights(class_weights)
    log.info("Eco class weights (inv-sqrt): %s", dict(zip(ECO_GRADES, class_weights.tolist())))

    train_ds = prepare_dataset(train_df, tokenizer, MAX_LENGTH, label_vocab, cluster_prior)
    val_ds = prepare_dataset(val_df, tokenizer, MAX_LENGTH, label_vocab, cluster_prior)
    test_ds = prepare_dataset(test_df, tokenizer, MAX_LENGTH, label_vocab, cluster_prior)

    output_model_dir = Path(MODELS_DIR) / "deberta_mtl_soft_probs"
    use_fp16 = torch.cuda.is_available()

    training_args = TrainingArguments(
        output_dir=str(output_model_dir),
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE * 2,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
        learning_rate=LEARNING_RATE,
        warmup_ratio=WARMUP_RATIO,
        weight_decay=WEIGHT_DECAY,
        eval_strategy="steps",
        eval_steps=250,
        save_strategy="steps",
        save_steps=250,
        logging_strategy="steps",
        logging_steps=50,
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        greater_is_better=True,
        save_total_limit=3,
        fp16=use_fp16,
        seed=RANDOM_SEED,
        report_to="none",
        remove_unused_columns=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=EARLY_STOPPING_PATIENCE)],
    )

    log.info("Training on %d rows | val %d | test %d", len(train_df), len(val_df), len(test_df))
    t0 = time.perf_counter()
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    training_time = time.perf_counter() - t0
    log.info("Training completed in %.1f s (%.1f min)", training_time, training_time / 60)

    val_results = trainer.evaluate(val_ds)
    test_metrics, cm, y_true, y_pred = evaluate_test(trainer, test_ds, test_df)

    cm_path = Path(PLOTS_DIR) / "confusion_matrix.png"
    save_confusion_matrix(cm, cm_path)

    log.info("TEST RESULTS (CORAL ordinal Stage 2):")
    log.info("  Accuracy          : %.2f%%", test_metrics["accuracy"] * 100)
    log.info("  Adjacent (±1) Acc : %.2f%%", test_metrics["adjacent_accuracy"] * 100)
    log.info("  Macro F1          : %.2f%%", test_metrics["macro_f1"] * 100)
    log.info("  Precision         : %.2f%%", test_metrics["macro_precision"] * 100)
    log.info("  Recall            : %.2f%%", test_metrics["macro_recall"] * 100)
    for g in ECO_GRADES:
        pc = test_metrics["per_class"][g]
        log.info(
            "  Grade %s: P=%.2f R=%.2f F1=%.2f (n=%d)",
            g.upper(),
            pc["precision"] * 100,
            pc["recall"] * 100,
            pc["f1"] * 100,
            pc["support"],
        )

    results = {
        "model": "DeBERTa-v3-base + Stage1 soft probs + CORAL ordinal",
        "input": "ingredients + packaging (stage1_text)",
        "train_only_auxiliary": "eco-relevant labels_en (masked empty) + nutriscore teacher",
        "loss": {
            "coral_weight": CORAL_WEIGHT,
            "ce_weight": CE_WEIGHT,
            "adjacent_smooth": ADJACENT_SMOOTH,
            "label_aux_weight": LABEL_AUX_WEIGHT,
            "nutri_aux_weight": NUTRI_AUX_WEIGHT,
        },
        "training_rows": len(train_df),
        "training_time_seconds": round(training_time, 2),
        "validation_metrics": {
            k.replace("eval_", ""): round(v, 4)
            for k, v in val_results.items()
            if isinstance(v, float)
        },
        "test_metrics": test_metrics,
        "confusion_matrix": {
            "labels": [g.upper() for g in ECO_GRADES],
            "matrix": cm.tolist(),
        },
        "confusion_matrix_plot": str(cm_path),
    }

    results_path = Path(RESULTS_DIR) / "deberta_mtl_results_final.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)

    best_dir = output_model_dir / "best_model"
    model.save_pretrained(str(best_dir))
    tokenizer.save_pretrained(str(best_dir))
    log.info("Saved model -> %s", best_dir)
    log.info("Saved results -> %s", results_path)
    log.info("Saved confusion matrix -> %s", cm_path)


if __name__ == "__main__":
    main()
