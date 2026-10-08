"""
V3 inference — isolated from v1/v2 prediction pipelines.

Usage:
  from eco_predict_v3 import EcoPredictorV3
  pred = EcoPredictorV3().predict(ingredients, packaging, category=..., labels=..., nutrition={...})
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack

import train_stage2_xgboost_v3 as _v3_mod
import __main__

if not hasattr(__main__, "StructuredFeatureEncoderV3"):
    __main__.StructuredFeatureEncoderV3 = _v3_mod.StructuredFeatureEncoderV3

from eco_predict import (
    cluster_label,
    get_sentence_encoder,
    parse_ingredients,
    ingredient_in_words,
)
from prepare_mtl_dataset import build_stage1_text, clean_text
from train_stage2_xgboost import ECO, predict_coral, to_tier
from train_stage2_xgboost_v3 import (
    MODEL_PATH,
    NUTRITION_COLS_V3,
    StructuredFeatureEncoderV3,
)
from train_stage2_xgboost_v2 import (
    apply_temperature,
    blend_three_way,
    hierarchical_refine_probs,
)

STAGE1_MODEL_PATH = Path("models/stage1_category_mlp.pkl")
Z_STATS_V3_PATH = Path("data/z_stats_v3.json")


@dataclass
class EcoPredictionV3:
    grade: str
    confidence: float
    tier: str
    probabilities: dict[str, float]
    low_confidence: bool
    confidence_margin: float
    ingredient_count: int
    model_version: str = "v3"
    stage1_top_clusters: list[dict[str, Any]] = field(default_factory=list)
    runner_up_grade: str | None = None


def load_z_stats_v3() -> dict[str, dict[str, float]]:
    if not Z_STATS_V3_PATH.exists():
        raise FileNotFoundError(
            f"Missing {Z_STATS_V3_PATH}. Run python3 prepare_mtl_dataset_v3.py first."
        )
    return json.loads(Z_STATS_V3_PATH.read_text())


def nutrition_to_zscores_v3(nutrition: dict[str, float] | None) -> dict[str, float]:
    """Convert raw nutrition values to z-scores for v3 model."""
    stats = load_z_stats_v3()
    out: dict[str, float] = {}
    for col in NUTRITION_COLS_V3:
        if not nutrition or nutrition.get(col) is None:
            out[col] = np.nan
            continue
        raw = float(nutrition[col])
        mean = float(stats.get(col, {}).get("mean", 0.0))
        std = float(stats.get(col, {}).get("std") or 1.0)
        out[col] = (raw - mean) / std
    return out


def count_ingredients(text: str) -> int:
    """Count distinct ingredients from ingredient list text."""
    if not isinstance(text, str) or not text.strip():
        return 0
    text = re.sub(r"\([^)]*\)", "", text)
    text = re.sub(r"\d+\.?\d*\s*%", "", text)
    parts = re.split(r"[,;]", text.lower())
    count = 0
    for p in parts:
        p = re.sub(r"\s+", " ", p).strip()
        if len(p) >= 2 and not p.isdigit():
            count += 1
    return count


def ingredient_count_to_zscore(count: int) -> float:
    """Convert ingredient count to z-score."""
    stats = load_z_stats_v3()
    ing_stats = stats.get("ingredient_count", {"mean": 10.0, "std": 7.0})
    mean = float(ing_stats.get("mean", 10.0))
    std = float(ing_stats.get("std") or 1.0)
    return (count - mean) / std


class EcoPredictorV3:
    def __init__(
        self,
        stage2_path: Path | str = MODEL_PATH,
        stage1_path: Path | str = STAGE1_MODEL_PATH,
    ) -> None:
        self.stage2_path = Path(stage2_path)
        if not self.stage2_path.exists():
            raise FileNotFoundError(
                f"V3 model not found at {self.stage2_path}. Run python3 train_stage2_xgboost_v3.py"
            )
        self.bundle = joblib.load(self.stage2_path)
        self.vectorizers = self.bundle["vectorizers"]
        self.structured_encoder: StructuredFeatureEncoderV3 = self.bundle["structured_encoder"]
        self.coral_models = self.bundle["coral_models"]
        self.eco_multi = self.bundle["eco_multi"]
        self.eco_alt = self.bundle["eco_alt"]
        self.tier_clf = self.bundle["tier_clf"]
        self.good_head = self.bundle.get("good_head")
        self.bad_head = self.bundle.get("bad_head")
        self.ensemble_weights = tuple(self.bundle["ensemble_weights"])
        self.hier_weight = float(self.bundle["hier_weight"])
        self.temperature = float(self.bundle["temperature"])
        self.abstain_threshold = float(self.bundle.get("abstain_margin_threshold", 0.15))

        s1 = joblib.load(stage1_path)
        self.stage1_encoder = get_sentence_encoder(s1["encoder_name"])
        self.stage1_clf = s1["classifier"]

    def _soft_probs(self, stage1_text: str) -> list[float]:
        emb = self.stage1_encoder.encode([stage1_text], show_progress_bar=False)
        return self.stage1_clf.predict_proba(emb)[0].tolist()

    def _row_df(
        self,
        ingredients_text: str,
        packaging: str = "",
        category: str = "",
        labels: str = "",
        nutrition: dict[str, float] | None = None,
    ) -> pd.DataFrame:
        clean_main = clean_text(ingredients_text)
        clean_pkg = clean_text(packaging.replace("|", ","))
        stage1_text = build_stage1_text(clean_main, clean_pkg)
        
        # Count ingredients
        ing_count = count_ingredients(ingredients_text)
        ing_count_zscore = ingredient_count_to_zscore(ing_count)
        
        row = {
            "clean_ingredients": clean_main,
            "clean_packaging": clean_pkg,
            "stage1_text": stage1_text,
            "main_category_en": category or "unknown",
            "labels_en": labels or "",
            "soft_probs": json.dumps(self._soft_probs(stage1_text)),
            "ingredient_count": ing_count,
            "ingredient_count_zscore": ing_count_zscore,
        }
        row.update(nutrition_to_zscores_v3(nutrition))
        return pd.DataFrame([row])

    def _features(self, df: pd.DataFrame) -> csr_matrix:
        word = self.vectorizers["word"]
        char = self.vectorizers["char"]
        text = df["stage1_text"].fillna("")
        soft = csr_matrix(np.stack(df["soft_probs"].apply(json.loads).values))
        struct = self.structured_encoder.transform(df)
        return hstack([word.transform(text), char.transform(text), soft, struct])

    def predict_row(self, df: pd.DataFrame) -> EcoPredictionV3:
        X = self._features(df)
        _, coral_probs = predict_coral(self.coral_models, X)
        multi_probs = self.eco_multi.predict_proba(X)
        alt_probs = self.eco_alt.predict_proba(X)
        flat = blend_three_way(coral_probs, multi_probs, alt_probs, self.ensemble_weights)

        tier_probs = self.tier_clf.predict_proba(X)
        hier = hierarchical_refine_probs(flat, tier_probs, self.good_head, self.bad_head, X)
        combined = (1.0 - self.hier_weight) * flat + self.hier_weight * hier
        combined = np.clip(combined, 1e-6, None)
        combined /= combined.sum(axis=1, keepdims=True)

        final = apply_temperature(combined, self.temperature)[0]
        pred_id = int(np.argmax(final))
        sorted_probs = np.sort(final)[::-1]
        margin = float(sorted_probs[0] - sorted_probs[1])
        runner_up_id = int(np.argsort(final)[-2])

        soft = json.loads(df["soft_probs"].iloc[0])
        top_idx = np.argsort(soft)[::-1][:3]
        clusters = [
            {
                "cluster_id": int(i),
                "name": cluster_label(int(i)),
                "probability": round(float(soft[i]), 4),
            }
            for i in top_idx
        ]

        return EcoPredictionV3(
            grade=ECO[pred_id],
            confidence=float(final[pred_id]),
            tier=to_tier(ECO[pred_id]),
            probabilities={g: round(float(final[i]), 4) for i, g in enumerate(ECO)},
            low_confidence=margin < self.abstain_threshold,
            confidence_margin=round(margin, 4),
            ingredient_count=int(df["ingredient_count"].iloc[0]),
            stage1_top_clusters=clusters,
            runner_up_grade=ECO[runner_up_id],
        )

    def predict(
        self,
        ingredients_text: str,
        packaging: str = "",
        category: str = "",
        labels: str = "",
        nutrition: dict[str, float] | None = None,
    ) -> EcoPredictionV3:
        return self.predict_row(
            self._row_df(ingredients_text, packaging, category, labels, nutrition)
        )

    def ingredient_attributions(
        self, ingredients_text: str, packaging: str = "", **kwargs: Any
    ) -> list[dict[str, Any]]:
        """Map ingredient tokens to approximate impact via leave-one-out confidence delta."""
        base_df = self._row_df(ingredients_text, packaging, **kwargs)
        base = self.predict_row(base_df)
        tokens = parse_ingredients(ingredients_text) or [ingredients_text.strip().lower()]
        results = []
        for tok in tokens:
            reduced = re.sub(re.escape(tok), "", ingredients_text, flags=re.I)
            reduced = re.sub(r"\s+", " ", reduced).strip(" ,;")
            if not reduced:
                continue
            pred = self.predict(reduced, packaging, **kwargs)
            delta = round(pred.confidence - base.confidence, 4)
            flipped = pred.grade != base.grade
            results.append(
                {
                    "ingredient": tok,
                    "delta_confidence": delta,
                    "grade_if_removed": pred.grade,
                    "grade_flipped": flipped,
                    "explanation": ingredient_in_words(
                        tok, delta, pred.grade, flipped, base.grade
                    ),
                }
            )
        results.sort(key=lambda x: abs(x["delta_confidence"]), reverse=True)
        return results
