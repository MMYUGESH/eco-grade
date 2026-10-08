"""LaBSE + CORAL v3 inference — full structured pipeline (production model for /v3)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

from eco_predict import (
    cluster_label,
    get_sentence_encoder,
    ingredient_in_words,
    parse_ingredients,
    shap_in_words,
)
from eco_predict_v3 import (
    count_ingredients,
    ingredient_count_to_zscore,
    nutrition_to_zscores_v3,
)
from labse_coral_v3_core import LaBSEMLPCoral
from labse_ingredient_encoding import build_labse_stage1_text, encode_labse_hybrid, max_pool_token_embeddings, _encode_unique_tokens
from prepare_mtl_dataset import build_stage1_text, build_stage1_text_product, clean_text
from train_stage2_xgboost import ECO, ECO2ID, to_tier
from train_stage2_xgboost_v3 import NUTRITION_COLS_V3, StructuredFeatureEncoderV3

MODEL_PATH_ING = Path("models/stage2_labse_coral_v3_hybrid.pkl") if Path(
    "models/stage2_labse_coral_v3_hybrid.pkl"
).exists() else Path("models/stage2_labse_coral_v3.pkl")
MODEL_PATH_ING_HYBRID = Path("models/stage2_labse_coral_v3_hybrid.pkl")
MODEL_PATH_PRODUCT = Path("models/stage2_labse_product_name_v3.pkl")
STAGE1_ING = Path("models/stage1_category_mlp.pkl")
STAGE1_PRODUCT = Path("models/stage1_product_name_mlp.pkl")
DEVICE = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")


@dataclass
class LaBSEPredictionV3:
    grade: str
    confidence: float
    tier: str
    probabilities: dict[str, float]
    low_confidence: bool
    confidence_margin: float
    ingredient_count: int
    model_version: str = "labse_coral_v3"
    stage1_top_clusters: list[dict[str, Any]] = field(default_factory=list)
    runner_up_grade: str | None = None


class LaBSEPredictorV3:
    def __init__(
        self,
        model_path: Path | str | None = None,
        stage1_path: Path | str | None = None,
        input_mode: str = "ingredients",
    ) -> None:
        self.input_mode = input_mode
        if model_path is None:
            model_path = MODEL_PATH_PRODUCT if input_mode == "product_name" else MODEL_PATH_ING
        if stage1_path is None:
            stage1_path = STAGE1_PRODUCT if input_mode == "product_name" else STAGE1_ING
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"LaBSE v3 model not found at {self.model_path}. "
                "Run python3 compare_all_models_v3.py or train_labse_product_name_v3.py"
            )
        bundle = joblib.load(self.model_path)
        self.labse_name: str = bundle["labse_name"]
        self.structured_encoder: StructuredFeatureEncoderV3 = bundle["structured_encoder"]
        self.in_dim: int = int(bundle["in_dim"])
        self.abstain_threshold = float(bundle.get("abstain_margin_threshold", 0.15))
        self.hybrid_encoding = bool(bundle.get("hybrid_encoding", False))
        self.compact_ingredients = bool(bundle.get("compact_ingredients", False))

        self.model = LaBSEMLPCoral(self.in_dim).to(DEVICE)
        self.model.load_state_dict(bundle["model_state"])
        self.model.eval()

        s1 = joblib.load(stage1_path)
        self.stage1_encoder = get_sentence_encoder(s1["encoder_name"])
        self.stage1_clf = s1["classifier"]
        self.labse_encoder = SentenceTransformer(self.labse_name)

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
        if self.input_mode == "product_name":
            stage1_text = build_stage1_text_product(clean_main, clean_pkg)
        else:
            stage1_text = build_stage1_text(clean_main, clean_pkg)

        ing_count = count_ingredients(ingredients_text) if self.input_mode != "product_name" else 0
        ing_count_zscore = ingredient_count_to_zscore(ing_count) if ing_count else 0.0

        row = {
            "clean_ingredients": clean_main,
            "clean_product_name": clean_main,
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

    def _labse_matrix(self, df: pd.DataFrame) -> np.ndarray:
        if self.hybrid_encoding and self.input_mode == "ingredients":
            texts = [
                build_labse_stage1_text(
                    str(row.get("clean_ingredients", "")),
                    str(row.get("clean_packaging", "")),
                )
                for _, row in df.iterrows()
            ]
            sent = self.labse_encoder.encode(texts, show_progress_bar=False, normalize_embeddings=True)
            sent = np.asarray(sent, dtype=np.float32)
            token_lists = [
                parse_ingredients(str(row.get("clean_ingredients", ""))) or []
                for _, row in df.iterrows()
            ]
            emb_map = _encode_unique_tokens(self.labse_encoder, token_lists)
            max_emb = max_pool_token_embeddings(token_lists, emb_map, dim=sent.shape[1])
            return np.concatenate([sent, max_emb], axis=1).astype(np.float32)

        texts = df["stage1_text"].fillna("").tolist()
        if self.compact_ingredients and self.input_mode == "ingredients":
            texts = [
                build_labse_stage1_text(
                    str(row.get("clean_ingredients", "")),
                    str(row.get("clean_packaging", "")),
                )
                for _, row in df.iterrows()
            ]
        emb = self.labse_encoder.encode(texts, show_progress_bar=False, normalize_embeddings=True)
        return np.asarray(emb, dtype=np.float32)

    def _vector(self, df: pd.DataFrame) -> np.ndarray:
        emb = self._labse_matrix(df)
        soft = np.stack(df["soft_probs"].apply(json.loads).values).astype(np.float32)
        struct = self.structured_encoder.transform(df).toarray().astype(np.float32)
        return np.concatenate([emb, soft, struct], axis=1).astype(np.float32)

    def _probs_from_vector(self, X: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            x = torch.tensor(X, dtype=torch.float32).to(DEVICE)
            return self.model.predict_probs(x).cpu().numpy()

    def predict_row(self, df: pd.DataFrame) -> LaBSEPredictionV3:
        probs = self._probs_from_vector(self._vector(df))[0]
        pred_id = int(np.argmax(probs))
        sorted_probs = np.sort(probs)[::-1]
        margin = float(sorted_probs[0] - sorted_probs[1])
        runner_up_id = int(np.argsort(probs)[-2])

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

        return LaBSEPredictionV3(
            grade=ECO[pred_id],
            confidence=float(probs[pred_id]),
            tier=to_tier(ECO[pred_id]),
            probabilities={g: round(float(probs[i]), 4) for i, g in enumerate(ECO)},
            low_confidence=margin < self.abstain_threshold,
            confidence_margin=round(margin, 4),
            ingredient_count=int(df.get("ingredient_count", pd.Series([0])).iloc[0]),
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
    ) -> LaBSEPredictionV3:
        return self.predict_row(
            self._row_df(ingredients_text, packaging, category, labels, nutrition)
        )

    def ingredient_attributions(
        self, ingredients_text: str, packaging: str = "", **kwargs: Any
    ) -> list[dict[str, Any]]:
        base = self.predict(ingredients_text, packaging, **kwargs)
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

    def explain_feature_drivers(self, df: pd.DataFrame, top_n: int = 15) -> list[dict[str, Any]]:
        """Perturbation-based drivers on structured packaging, nutrition, and clusters."""
        base_probs = self._probs_from_vector(self._vector(df))[0]
        pred_id = int(np.argmax(base_probs))
        grade = ECO[pred_id]
        base_conf = float(base_probs[pred_id])
        drivers: list[tuple[str, float, float]] = []

        row = df.iloc[0].copy()
        pkg_tokens = set(str(row.get("clean_packaging", "")).split())
        for tok in self.structured_encoder.packaging_vocab:
            if tok not in pkg_tokens:
                continue
            trial = df.copy()
            new_pkg = " ".join(t for t in str(trial.at[0, "clean_packaging"]).split() if t != tok)
            trial.at[0, "clean_packaging"] = new_pkg
            if self.input_mode == "product_name":
                trial.at[0, "stage1_text"] = build_stage1_text_product(
                    trial.at[0, "clean_product_name"], new_pkg
                )
            else:
                trial.at[0, "stage1_text"] = build_stage1_text(
                    trial.at[0, "clean_ingredients"], new_pkg
                )
            probs = self._probs_from_vector(self._vector(trial))[0]
            drivers.append((f"pkg:{tok}", float(probs[pred_id]) - base_conf, 1.0))

        for col in NUTRITION_COLS_V3:
            if col not in df.columns:
                continue
            val = df.at[0, col]
            if pd.isna(val):
                continue
            trial = df.copy()
            trial.at[0, col] = 0.0
            probs = self._probs_from_vector(self._vector(trial))[0]
            drivers.append((f"nutri:{col}", float(probs[pred_id]) - base_conf, float(val)))

        soft = json.loads(row["soft_probs"])
        top_clusters = np.argsort(soft)[::-1][:5]
        for cid in top_clusters:
            trial = df.copy()
            s = list(soft)
            orig = s[cid]
            s[cid] = 0.0
            total = sum(s) or 1.0
            s = [x / total for x in s]
            trial.at[0, "soft_probs"] = json.dumps(s)
            probs = self._probs_from_vector(self._vector(trial))[0]
            drivers.append((f"cluster:{cid}", float(probs[pred_id]) - base_conf, float(orig)))

        drivers.sort(key=lambda x: abs(x[1]), reverse=True)
        return [
            shap_in_words(name, delta, val, grade)
            for name, delta, val in drivers[:top_n]
        ]
