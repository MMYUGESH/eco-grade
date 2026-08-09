#!/usr/bin/env python3
"""
Eco-Score Prediction — Fine-Tuned DeBERTa (Strategy 1)
======================================================

Fine-tunes DeBERTa-v3-base using Multi-Task Feature Inference on English-Only data.
Automatically infers missing categories, packaging, and origins, and
incorporates them into the transformer input string.

Supports sequential fine-tuning chunks.
"""

from __future__ import annotations

import argparse
import json
import logging
import pickle
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)

# ──────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────
BASE_MODEL: str = "microsoft/deberta-v3-base"
DATA_DIR:   str = "data"
PLOTS_DIR:  str = "plots"
RESULTS_DIR: str = "results"
MODELS_DIR: str = "models"

LABEL_COL: str = "environmental_score_grade"
GRADES: list[str] = ["a", "b", "c", "d", "e"]
GRADE_LABELS: list[str] = ["A", "B", "C", "D", "E"]
NUM_LABELS: int = 5

LABEL2ID: dict[str, int] = {g: i for i, g in enumerate(GRADES)}
ID2LABEL: dict[int, str] = {i: g.upper() for i, g in enumerate(GRADES)}

# Default hyperparameters
MAX_LENGTH:     int = 256
LEARNING_RATE:  float = 3e-5
BATCH_SIZE:     int = 16
NUM_EPOCHS:     int = 3
WARMUP_RATIO:   float = 0.1
WEIGHT_DECAY:   float = 0.01
GRADIENT_ACCUMULATION_STEPS: int = 4
EARLY_STOPPING_PATIENCE: int = 2
RANDOM_SEED:    int = 42

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(levelname)-8s │ %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        dev = torch.device("cuda")
        log.info("Device: CUDA — %s", torch.cuda.get_device_name(0))
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        dev = torch.device("mps")
        log.info("Device: Apple MPS (Metal Performance Shaders)")
    else:
        dev = torch.device("cpu")
        log.info("Device: CPU  ⚠️  training will be slow!")
    return dev


def load_category_pipeline(model_path: Path):
    with open(model_path / "vectorizer.pkl", "rb") as f:
        vectorizer = pickle.load(f)
    with open(model_path / "classifier.pkl", "rb") as f:
        classifier = pickle.load(f)
    return vectorizer, classifier


def prepare_inferred_text(df: pd.DataFrame, vectorizer, category_clf, defaults: dict) -> pd.DataFrame:
    """Predicts categories and maps defaults to construct a dense context string."""
    df = df.copy()
    
    # 1. Predict Categories
    X_text = vectorizer.transform(df["clean_ingredients"].fillna("Unknown"))
    pred_cats = category_clf.predict(X_text)
    df["predicted_category"] = pred_cats
    
    # 2. Map Packaging & Origin Defaults
    df["inferred_packaging"] = df["predicted_category"].apply(lambda c: defaults.get(c, {}).get("packaging", "unknown"))
    df["inferred_origin"] = df["predicted_category"].apply(lambda c: defaults.get(c, {}).get("countries", "unknown"))
    
    # 3. Build dense text block
    df["combined_context"] = df.apply(
        lambda r: f"Ingredients: {r['clean_ingredients']} | Category: {r['predicted_category']} | Packaging: {r['inferred_packaging']} | Origin: {r['inferred_origin']}",
        axis=1
    )
    return df


def prepare_dataset(df: pd.DataFrame, text_col: str, tokenizer, max_length: int) -> Dataset:
    df = df.copy()
    df[text_col] = df[text_col].fillna("Unknown").astype(str)
    df["label"] = df[LABEL_COL].map(LABEL2ID)
    dataset = Dataset.from_pandas(df[[text_col, "label"]])

    def _tok(batch):
        return tokenizer(
            batch[text_col],
            padding="max_length",
            truncation=True,
            max_length=max_length,
        )

    dataset = dataset.map(_tok, batched=True, remove_columns=[text_col])
    return dataset


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    pg = [GRADES[p] for p in preds]
    tg = [GRADES[l] for l in labels]
    return {
        "accuracy":        accuracy_score(tg, pg),
        "macro_f1":        f1_score(tg, pg, average="macro", labels=GRADES),
        "weighted_f1":     f1_score(tg, pg, average="weighted", labels=GRADES),
        "macro_precision": precision_score(tg, pg, average="macro", labels=GRADES, zero_division=0),
        "macro_recall":    recall_score(tg, pg, average="macro", labels=GRADES, zero_division=0),
    }


def plot_training_history(log_history: list, train_file: str, out: Path) -> None:
    train_entries = [(e["epoch"], e["loss"]) for e in log_history if "loss" in e and "eval_loss" not in e]
    eval_entries = [e for e in log_history if "eval_loss" in e]
    if not eval_entries:
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    if train_entries:
        eps, losses = zip(*train_entries)
        ax.plot(eps, losses, "b-o", label="Train Loss", markersize=4)
    eval_eps   = [e["epoch"] for e in eval_entries]
    eval_loss  = [e["eval_loss"] for e in eval_entries]
    ax.plot(eval_eps, eval_loss, "r-s", label="Val Loss", markersize=6)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Training & Validation Loss", fontweight="bold")
    ax.legend()
    ax.grid(alpha=0.3)

    ax = axes[1]
    for key, colour, marker in [
        ("eval_accuracy",    "#2ecc71", "o"),
        ("eval_macro_f1",    "#3498db", "s"),
        ("eval_weighted_f1", "#e74c3c", "^"),
    ]:
        vals = [e.get(key) for e in eval_entries]
        if any(v is not None for v in vals):
            valid = [(ep, v) for ep, v in zip(eval_eps, vals) if v is not None]
            if valid:
                e_, v_ = zip(*valid)
                label = key.replace("eval_", "").replace("_", " ").title()
                ax.plot(e_, v_, f"-{marker}", color=colour, label=label, markersize=6)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Score")
    ax.set_title("Validation Metrics", fontweight="bold")
    ax.legend()
    ax.grid(alpha=0.3)
    ax.set_ylim(0, 1)

    fig.suptitle(f"DeBERTa Training History — {train_file}", fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out / f"training_history_deberta_{train_file}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def evaluate_on_test(trainer, test_dataset, test_df):
    predictions = trainer.predict(test_dataset)
    pred_ids = np.argmax(predictions.predictions, axis=-1)
    y_pred = [GRADES[p] for p in pred_ids]
    y_true = test_df[LABEL_COL].tolist()

    metrics = {
        "split": "test",
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "macro_f1": round(f1_score(y_true, y_pred, average="macro", labels=GRADES), 4),
        "weighted_f1": round(f1_score(y_true, y_pred, average="weighted", labels=GRADES), 4),
        "macro_precision": round(precision_score(y_true, y_pred, average="macro", labels=GRADES, zero_division=0), 4),
        "macro_recall": round(recall_score(y_true, y_pred, average="macro", labels=GRADES, zero_division=0), 4),
    }
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune DeBERTa-v3-base with Multi-Task Inference")
    parser.add_argument("--train_file", type=str, default="train_part1", help="Train split chunk (train_part1, train_part2)")
    parser.add_argument("--model_name_or_path", type=str, default=BASE_MODEL, help="Model path to load/resume")
    parser.add_argument("--batch_size",  type=int,   default=BATCH_SIZE)
    parser.add_argument("--epochs",      type=int,   default=NUM_EPOCHS)
    parser.add_argument("--lr",          type=float, default=LEARNING_RATE)
    parser.add_argument("--max_length",  type=int,   default=MAX_LENGTH)
    args = parser.parse_args()

    for d in (PLOTS_DIR, RESULTS_DIR, MODELS_DIR):
        Path(d).mkdir(exist_ok=True)

    log.info("=" * 62)
    log.info("DeBERTa Track — (Chunk: %s)", args.train_file)
    log.info("=" * 62)

    device = get_device()

    # Load categories pipeline
    vectorizer, category_clf = load_category_pipeline(Path("models/category_classifier"))
    
    # Load defaults
    with open(Path(DATA_DIR) / "category_defaults.json", "r") as f:
        defaults = json.load(f)

    # Load splits directly from DATA_DIR
    data_path = Path(DATA_DIR)
    train_df = pd.read_csv(data_path / f"{args.train_file}.csv")
    val_df = pd.read_csv(data_path / "val.csv")
    test_df = pd.read_csv(data_path / "test.csv")

    log.info("Preparing feature-inferred context strings...")
    train_df = prepare_inferred_text(train_df, vectorizer, category_clf, defaults)
    val_df = prepare_inferred_text(val_df, vectorizer, category_clf, defaults)
    test_df = prepare_inferred_text(test_df, vectorizer, category_clf, defaults)

    log.info("Loading tokenizer from: %s", BASE_MODEL)
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    
    log.info("Loading model from: %s", args.model_name_or_path)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name_or_path,
        num_labels=NUM_LABELS,
        id2label=ID2LABEL,
        label2id={v: k for k, v in ID2LABEL.items()},
    )

    log.info("Tokenising datasets...")
    train_ds = prepare_dataset(train_df, "combined_context", tokenizer, args.max_length)
    val_ds   = prepare_dataset(val_df,   "combined_context", tokenizer, args.max_length)
    test_ds  = prepare_dataset(test_df,  "combined_context", tokenizer, args.max_length)

    output_model_dir = Path(MODELS_DIR) / f"deberta_track_{args.train_file}"
    use_fp16 = torch.cuda.is_available()

    steps_per_epoch = len(train_ds) // args.batch_size
    eval_steps = max(steps_per_epoch // 2, 50)

    training_args = TrainingArguments(
        output_dir=str(output_model_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size * 2,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
        learning_rate=args.lr,
        warmup_ratio=WARMUP_RATIO,
        weight_decay=WEIGHT_DECAY,
        eval_strategy="steps",
        eval_steps=eval_steps,
        save_strategy="steps",
        save_steps=eval_steps,
        logging_strategy="steps",
        logging_steps=25,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        save_total_limit=2,
        fp16=use_fp16,
        seed=RANDOM_SEED,
        report_to="none",
        disable_tqdm=False,
        dataloader_pin_memory=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=EARLY_STOPPING_PATIENCE)],
    )

    log.info("Starting DeBERTa training...")
    t0 = time.perf_counter()
    trainer.train()
    training_time = time.perf_counter() - t0
    log.info("Training completed in %.1f s", training_time)

    val_results = trainer.evaluate(val_ds)
    log.info("VALIDATION SET RESULTS:")
    for k, v in sorted(val_results.items()):
        if isinstance(v, float):
            log.info("  %-22s: %.4f", k, v)

    test_metrics = evaluate_on_test(trainer, test_ds, test_df)
    log.info("TEST SET RESULTS:")
    log.info("  Accuracy        : %.2f%%", test_metrics["accuracy"] * 100)
    log.info("  Macro F1        : %.2f%%", test_metrics["macro_f1"] * 100)

    plot_training_history(trainer.state.log_history, args.train_file, Path(PLOTS_DIR))

    results = {
        "model": f"DeBERTa-v3-base Track ({args.train_file})",
        "train_file": args.train_file,
        "training_time_seconds": round(training_time, 2),
        "validation_metrics": {k.replace("eval_", ""): round(v, 4) for k, v in val_results.items() if isinstance(v, float)},
        "test_metrics": test_metrics,
    }

    results_path = Path(RESULTS_DIR) / f"deberta_track_{args.train_file}_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)

    best_dir = output_model_dir / "best_model"
    trainer.save_model(str(best_dir))
    tokenizer.save_pretrained(str(best_dir))
    log.info("Saved model → %s/", best_dir)
    log.info("DeBERTa Track complete!")


if __name__ == "__main__":
    main()
