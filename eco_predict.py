"""
Shared inference for Stage 1 + Stage 2 XGBoost eco-score pipeline.
Used by explain_confidence.py, ingredient_sensitivity.py, and the FastAPI backend.
"""

from __future__ import annotations

import json
import os
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sentence_transformers import SentenceTransformer
from sklearn.neural_network import MLPClassifier

import train_stage2_xgboost as _stage2_mod
import __main__

# Models pickled when train_stage2_xgboost.py was run as __main__
if not hasattr(__main__, "StructuredFeatureEncoder"):
    __main__.StructuredFeatureEncoder = _stage2_mod.StructuredFeatureEncoder


def _ensure_numpy_pickle_compat() -> None:
    """Allow NumPy 1.26 to unpickle RandomState/MT19937 objects saved by NumPy 2.x."""
    import numpy.random as _nr
    import numpy.random._pickle as _nrp
    from numpy.random.bit_generator import BitGenerator as _BitGenerator

    if getattr(_nrp, "_eco_compat_patched", False):
        return

    class _CompatMT19937(_nr.MT19937):
        def __setstate__(self, state: Any) -> None:
            try:
                super().__setstate__(state)
            except ValueError:
                pass

    _CompatMT19937.__name__ = "MT19937"
    _nrp.BitGenerators[_nr.MT19937] = _CompatMT19937
    _nrp.BitGenerators["MT19937"] = _CompatMT19937

    def _compat_bg_ctor(bit_generator_name: Any = "MT19937") -> Any:
        if isinstance(bit_generator_name, _BitGenerator):
            return bit_generator_name
        if bit_generator_name in _nrp.BitGenerators:
            return _nrp.BitGenerators[bit_generator_name]()
        raise ValueError(f"{bit_generator_name} is not a known BitGenerator module.")

    _nrp.__bit_generator_ctor = _compat_bg_ctor
    _nrp.__randomstate_ctor = lambda bg="MT19937", ctor=_compat_bg_ctor: _nr.RandomState(ctor(bg))
    _nrp.__generator_ctor = lambda bg="MT19937", ctor=_compat_bg_ctor: _nr.Generator(ctor(bg))
    _nrp._eco_compat_patched = True


_ensure_numpy_pickle_compat()

from prepare_mtl_dataset import build_stage1_text, build_stage1_text_product, clean_text
from train_stage2_xgboost import (
    ECO,
    MODEL_PATH,
    STAGE1_MODEL_PATH,
    StructuredFeatureEncoder,
    ensemble_eco_probs,
    predict_coral,
    to_tier,
)

NUTRITION_COLS = [
    "energy-kcal_100g",
    "proteins_100g",
    "fat_100g",
    "carbohydrates_100g",
]

NUTRITION_LABELS = {
    "energy-kcal_100g": "calories per 100g",
    "proteins_100g": "protein per 100g",
    "fat_100g": "fat per 100g",
    "carbohydrates_100g": "carbohydrates per 100g",
}

TIER_WORDS = {
    "good": "Good (A–B)",
    "mid": "Mid (C)",
    "bad": "Bad (D–E)",
}

_CLUSTER_NAMES_PATH = Path(__file__).resolve().parent / "data" / "cluster_names.json"
_Z_STATS_PATH = Path(__file__).resolve().parent / "data" / "z_stats.json"
_CLUSTER_NAMES: dict[str, str] | None = None
_Z_STATS: dict[str, dict[str, float]] | None = None
_ENCODER_CACHE: dict[str, SentenceTransformer] = {}
_ENCODER_LOCK = threading.Lock()


def get_sentence_encoder(name: str) -> SentenceTransformer:
    """Load SentenceTransformer once per model id (thread-safe).

    Parallel first loads of the same encoder (e.g. ingredients + product-name
    predict endpoints hit together) otherwise race and can fail with meta-tensor
    errors from HuggingFace.
    """
    with _ENCODER_LOCK:
        cached = _ENCODER_CACHE.get(name)
        if cached is not None:
            return cached
        try:
            encoder = SentenceTransformer(name, local_files_only=True)
        except Exception:
            encoder = SentenceTransformer(name)
        _ENCODER_CACHE[name] = encoder
        return encoder


def load_cluster_names() -> dict[str, str]:
    global _CLUSTER_NAMES
    if _CLUSTER_NAMES is None:
        if _CLUSTER_NAMES_PATH.exists():
            _CLUSTER_NAMES = json.loads(_CLUSTER_NAMES_PATH.read_text())
        else:
            _CLUSTER_NAMES = {}
    return _CLUSTER_NAMES


def cluster_label(cluster_id: int) -> str:
    names = load_cluster_names()
    name = names.get(str(cluster_id), "")
    return name if name else f"Cluster {cluster_id}"


def load_z_stats() -> dict[str, dict[str, float]]:
    global _Z_STATS
    if _Z_STATS is None:
        if _Z_STATS_PATH.exists():
            _Z_STATS = json.loads(_Z_STATS_PATH.read_text())
        else:
            _Z_STATS = {}
    return _Z_STATS


def nutrition_to_zscores(nutrition: dict[str, float] | None) -> dict[str, float]:
    """Convert raw per-100g nutrients to the z-scores Stage 2 was trained on.

    Missing values stay NaN so StructuredFeatureEncoder can impute the train median.
    Passing 0 here would mean 'average calories/fat' (~303 kcal, 17g fat), which
    makes plant-based A products look like typical processed food and predicts D/E.
    """
    stats = load_z_stats()
    out: dict[str, float] = {}
    for col in NUTRITION_COLS:
        if not nutrition or nutrition.get(col) is None:
            out[col] = np.nan
            continue
        raw = float(nutrition[col])
        mean = float(stats.get(col, {}).get("mean", 0.0))
        std = float(stats.get(col, {}).get("std") or 1.0)
        out[col] = (raw - mean) / std
    return out


def zscore_to_raw(col: str, z_value: float) -> float:
    stats = load_z_stats().get(col, {})
    return float(z_value) * float(stats.get("std") or 1.0) + float(stats.get("mean", 0.0))


def _strength_word(abs_shap: float) -> str:
    if abs_shap >= 0.4:
        return "strongly"
    if abs_shap >= 0.15:
        return "moderately"
    return "slightly"




# Contextual hints for common character n-gram patterns in eco-score predictions
_CHAR_PATTERN_HINTS = {
    # Palm oil - major eco-score factor
    "palm": "palm oil indicator (significant environmental impact)",
    "alm ": "may indicate palm oil content",
    "lm o": "typically from palm oil",
    "coco": "coconut or cocoa content",
    "coa ": "may relate to cocoa ingredients",
    # Organic/natural markers - positive signals
    "orga": "suggests organic certification",
    "gani": "part of organic label",
    "bio ": "indicates organic/biological origin",
    "natu": "natural ingredient marker",
    "atur": "part of natural descriptor",
    # Packaging materials - affects eco-score
    "plas": "plastic packaging indicator",
    "asti": "may indicate plastic materials",
    "glas": "glass packaging (recyclable)",
    "card": "cardboard packaging",
    "pape": "paper-based packaging",
    "recy": "recycling or recyclable indicator",
    "ycla": "part of recyclable marker",
    # Sustainable certifications
    "fair": "fair trade certification marker",
    "sust": "sustainability indicator",
    "eco ": "ecological certification",
    "cert": "certification marker",
    # Processing indicators - can affect score
    "arti": "artificial ingredient indicator",
    "fici": "part of artificial marker",
    "colo": "coloring/additive indicator",
    "flav": "flavoring indicator",
    "pres": "preservative indicator",
    "addi": "additive marker",
    "proc": "processed ingredient indicator",
    "ultr": "ultra-processed indicator",
    # Positive ingredient markers
    "frui": "fruit content indicator",
    "vege": "vegetable content",
    "legu": "legume content (positive)",
    "whol": "whole grain indicator",
    "fibe": "fiber content marker",
    "iber": "part of fiber descriptor",
    "vita": "vitamin content",
    "mine": "mineral content",
    # Origin indicators
    "fran": "French origin",
    "ital": "Italian origin",
    "loca": "local sourcing indicator",
    "impo": "imported product marker",
    # Animal products
    "milk": "dairy content",
    "meat": "meat content",
    "fish": "fish/seafood content",
    "egg ": "egg content",
    "chic": "chicken/poultry content",
    "beef": "beef content",
    "pork": "pork content",
}


def _char_pattern_context(snippet: str) -> str:
    """Generate contextual explanation for character n-gram patterns."""
    snippet_lower = snippet.lower().strip()
    
    # Check for exact or partial matches in our hints dictionary
    for pattern, hint in _CHAR_PATTERN_HINTS.items():
        if pattern in snippet_lower or snippet_lower in pattern:
            return hint
    
    # Generate context-aware explanations based on pattern characteristics
    if len(snippet_lower) <= 2:
        return "common letter combination in ingredient names"
    
    # Check for common linguistic patterns
    if snippet_lower.endswith("ing"):
        return "processing method indicator"
    if snippet_lower.endswith("ed "):
        return "processed state descriptor"
    if snippet_lower.endswith("ose"):
        return "sugar type indicator (e.g., glucose, fructose)"
    if snippet_lower.endswith("ate"):
        return "chemical compound or additive marker"
    if snippet_lower.startswith("un") or snippet_lower.startswith("non"):
        return "negation prefix in ingredient descriptor"
    if snippet_lower.endswith("eur") or snippet_lower.endswith("eur"):
        return "may indicate French origin terms"
    if "acid" in snippet_lower:
        return "acid compound indicator"
    if "oil" in snippet_lower:
        return "oil/fat content indicator"
    if "sug" in snippet_lower:
        return "sugar content indicator"
    if "salt" in snippet_lower:
        return "salt/sodium indicator"
    
    return "ingredient/packaging text pattern"

def describe_feature(raw_name: str, feature_value: float) -> dict[str, str]:
    """Turn a model feature id into a short human label + what was observed."""
    kind, _, rest = raw_name.partition(":")
    rest = rest.strip()
    if kind == "nutri":
        label = NUTRITION_LABELS.get(rest, rest.replace("_", " "))
        if np.isnan(feature_value):
            observed = f"{label} was missing on this product"
        else:
            raw = zscore_to_raw(rest, feature_value)
            unit = " kcal" if rest.startswith("energy") else "g"
            observed = f"{label} was {raw:.1f}{unit}"
        return {"kind": "nutrition", "label": label, "observed": observed}
    if kind == "word":
        return {
            "kind": "ingredient text",
            "label": f"the word “{rest}”",
            "observed": (
                f"the ingredient/packaging text contains “{rest}”"
                if feature_value > 0
                else f"the word “{rest}” is weak or absent in the text"
            ),
        }
    if kind == "char":
        snippet = rest.strip()
        context = _char_pattern_context(snippet)
        return {
            "kind": "text pattern",
            "label": f"the text snippet “{snippet}”",
            "observed": (
                f"the character pattern “{snippet}” appears in ingredients/packaging ({context})"
                if feature_value > 0
                else f"the text pattern “{snippet}” is weak or absent"
            ),
        }
    if kind == "cluster":
        name = cluster_label(int(rest)) if rest.isdigit() else f"cluster {rest}"
        return {
            "kind": "product group",
            "label": name,
            "observed": f"Stage 1 placed this product near “{name}”",
        }
    if kind == "pkg":
        return {
            "kind": "packaging",
            "label": f"packaging: {rest}",
            "observed": (
                f"packaging includes “{rest}”"
                if feature_value > 0
                else f"packaging does not include “{rest}”"
            ),
        }
    if kind == "cat":
        return {
            "kind": "category",
            "label": f"category: {rest}",
            "observed": (
                f"the product category matches “{rest}”"
                if feature_value > 0
                else f"the product is not in category “{rest}”"
            ),
        }
    if kind == "label":
        return {
            "kind": "label",
            "label": f"label: {rest}",
            "observed": (
                f"the product carries the “{rest}” label"
                if feature_value > 0
                else f"the “{rest}” label is not present"
            ),
        }
    return {
        "kind": "feature",
        "label": raw_name,
        "observed": f"{raw_name} = {feature_value:g}",
    }


def shap_in_words(raw_name: str, shap_value: float, feature_value: float, grade: str) -> dict[str, Any]:
    meta = describe_feature(raw_name, feature_value)
    supports = shap_value > 0
    direction = "supports" if supports else "opposes"
    strength = _strength_word(abs(shap_value))
    grade_u = grade.upper()
    if supports:
        effect = f"{strength} increased the chance of grade {grade_u}"
    else:
        effect = f"{strength} decreased the chance of grade {grade_u}"
    explanation = f"{meta['observed'].capitalize()}. That {effect}."
    return {
        "feature": raw_name,
        "shap_value": round(float(shap_value), 4),
        "feature_value": round(float(feature_value), 4),
        "kind": meta["kind"],
        "label": meta["label"],
        "direction": direction,
        "explanation": explanation,
    }


def narrative_from_shap(
    grade: str,
    confidence: float,
    tier: str,
    shap_rows: list[dict[str, Any]],
) -> str:
    grade_u = grade.upper()
    tier_w = TIER_WORDS.get(tier, tier)
    supports = [r for r in shap_rows if r.get("direction") == "supports"][:2]
    opposes = [r for r in shap_rows if r.get("direction") == "opposes"][:2]
    parts = [
        f"The model predicted Eco-Score {grade_u} "
        f"({confidence * 100:.0f}% confidence, {tier_w} tier)."
    ]
    if supports:
        names = ", ".join(r["label"] for r in supports)
        parts.append(f"The strongest reasons for {grade_u} were {names}.")
    if opposes:
        names = ", ".join(r["label"] for r in opposes)
        parts.append(
            f"Some signals argued against {grade_u} — mainly {names} — "
            f"so the model is not fully certain."
        )
    parts.append(
        "Green / positive SHAP means that signal pushed toward this grade; "
        "red / negative means it pushed away from it."
    )
    return " ".join(parts)


def ingredient_in_words(
    token: str,
    delta_confidence: float,
    grade_if_removed: str,
    grade_flipped: bool,
    base_grade: str,
) -> str:
    base_u = base_grade.upper()
    other_u = grade_if_removed.upper()
    if grade_flipped:
        return (
            f"If you remove “{token}”, the predicted grade would change from {base_u} to {other_u}. "
            f"This ingredient is a key driver of the current score."
        )
    if abs(delta_confidence) < 0.01:
        return (
            f"Removing “{token}” would keep grade {base_u} and barely change confidence. "
            f"It is not a main driver here."
        )
    if delta_confidence > 0:
        return (
            f"Removing “{token}” would keep grade {base_u} but make the model more confident. "
            f"This ingredient currently makes the prediction a bit less sure."
        )
    return (
        f"Removing “{token}” would keep grade {base_u} but lower confidence. "
        f"The model is using this ingredient as supporting evidence for {base_u}."
    )


def parse_ingredients(text: str) -> list[str]:
    text = re.sub(r"\([^)]*\)", "", str(text))
    text = re.sub(r"\d+\.?\d*\s*%", "", text)
    parts = re.split(r"[,;]", text.lower())
    out: list[str] = []
    for p in parts:
        p = re.sub(r"\s+", " ", p).strip()
        if len(p) >= 2 and not p.isdigit():
            out.append(p)
    return out


def parse_name_tokens(text: str) -> list[str]:
    parts = re.split(r"[\s,/|+\-]+", str(text).lower())
    out: list[str] = []
    for p in parts:
        p = re.sub(r"[^a-z0-9]", "", p)
        if len(p) >= 2 and not p.isdigit():
            out.append(p)
    return out


@dataclass
class EcoPrediction:
    grade: str
    confidence: float
    tier: str
    probabilities: dict[str, float]
    coral_rank_probs: list[float]
    stage1_top_clusters: list[dict[str, Any]] = field(default_factory=list)


class EcoPredictor:
    def __init__(
        self,
        stage2_path: Path | str = MODEL_PATH,
        stage1_path: Path | str = STAGE1_MODEL_PATH,
        input_mode: str = "ingredients",
    ) -> None:
        self.input_mode = "product_name" if input_mode == "product_name" else "ingredients"
        self.stage2_path = Path(stage2_path)
        self.stage1_path = Path(stage1_path)
        self.bundle = joblib.load(self.stage2_path)
        self.vectorizers = self.bundle["vectorizers"]
        self.structured_encoder: StructuredFeatureEncoder = self.bundle["structured_encoder"]
        self.coral_models = self.bundle["coral_models"]
        self.eco_multi = self.bundle["eco_multi"]
        self.coral_weight = float(self.bundle["coral_ensemble_weight"])
        self.tier_clf = self.bundle.get("tier_clf")

        s1 = joblib.load(self.stage1_path)
        self.stage1_encoder = get_sentence_encoder(s1["encoder_name"])
        self.stage1_clf: MLPClassifier = s1["classifier"]

    def _soft_probs(self, stage1_text: str) -> list[float]:
        emb = self.stage1_encoder.encode([stage1_text], show_progress_bar=False)
        probs = self.stage1_clf.predict_proba(emb)[0]
        return probs.tolist()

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
        soft_probs = self._soft_probs(stage1_text)
        row = {
            "clean_ingredients": clean_main,
            "clean_product_name": clean_main,
            "clean_packaging": clean_pkg,
            "stage1_text": stage1_text,
            "main_category_en": category or "unknown",
            "labels_en": labels or "",
            "soft_probs": json.dumps(soft_probs),
        }
        row.update(nutrition_to_zscores(nutrition))
        return pd.DataFrame([row])

    def _features(self, df: pd.DataFrame) -> csr_matrix:
        word = self.vectorizers["word"]
        char = self.vectorizers["char"]
        text = df["stage1_text"].fillna("")
        soft = csr_matrix(np.stack(df["soft_probs"].apply(json.loads).values))
        struct = self.structured_encoder.transform(df)
        return hstack([word.transform(text), char.transform(text), soft, struct])

    def predict_row(self, df: pd.DataFrame) -> EcoPrediction:
        X = self._features(df)
        _, coral_probs = predict_coral(self.coral_models, X)
        multi_probs = self.eco_multi.predict_proba(X)
        final = ensemble_eco_probs(coral_probs, multi_probs, self.coral_weight)[0]
        pred_id = int(np.argmax(final))
        grade = ECO[pred_id]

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

        rank_stack = np.column_stack([m.predict_proba(X)[:, 1] for m in self.coral_models])[0]

        return EcoPrediction(
            grade=grade,
            confidence=float(final[pred_id]),
            tier=to_tier(grade),
            probabilities={g: round(float(final[i]), 4) for i, g in enumerate(ECO)},
            coral_rank_probs=[round(float(x), 4) for x in rank_stack.tolist()],
            stage1_top_clusters=clusters,
        )

    def predict(
        self,
        ingredients_text: str,
        packaging: str = "",
        category: str = "",
        labels: str = "",
        nutrition: dict[str, float] | None = None,
    ) -> EcoPrediction:
        df = self._row_df(ingredients_text, packaging, category, labels, nutrition)
        return self.predict_row(df)

    def _feature_names(self) -> list[str]:
        word_names = self.vectorizers["word"].get_feature_names_out()
        char_names = self.vectorizers["char"].get_feature_names_out()
        return (
            [f"word:{n}" for n in word_names]
            + [f"char:{n}" for n in char_names]
            + [f"cluster:{i}" for i in range(30)]
            + [f"pkg:{t}" for t in self.structured_encoder.packaging_vocab]
            + [f"cat:{c}" for c in self.structured_encoder.category_vocab]
            + [f"label:{t}" for t in self.structured_encoder.label_vocab]
            + [f"nutri:{c}" for c in NUTRITION_COLS]
        )

    @staticmethod
    def _shap_vector_for_class(shap_vals: Any, pred_id: int, n_features: int) -> np.ndarray:
        arr = shap_vals.values if hasattr(shap_vals, "values") else shap_vals
        if isinstance(arr, list):
            chosen = np.asarray(arr[min(pred_id, len(arr) - 1)])
            if chosen.ndim == 2:
                chosen = chosen[0]
            return np.asarray(chosen, dtype=float).reshape(-1)

        arr = np.asarray(arr, dtype=float)
        if arr.ndim == 3:
            if arr.shape[1] == n_features:
                return arr[0, :, min(pred_id, arr.shape[2] - 1)]
            if arr.shape[2] == n_features:
                return arr[0, min(pred_id, arr.shape[1] - 1), :]
            return arr[0].reshape(-1)[:n_features]
        if arr.ndim == 2:
            if arr.shape[1] == n_features:
                return arr[0]
            if arr.shape[0] == n_features and arr.shape[1] <= 10:
                return arr[:, min(pred_id, arr.shape[1] - 1)]
            return arr[0]
        return arr.reshape(-1)

    def explain_shap_top_features(self, df: pd.DataFrame, top_n: int = 15) -> list[dict[str, Any]]:
        try:
            import shap
        except ImportError:
            return []

        X = self._features(df)
        n_features = int(X.shape[1])
        explainer = shap.TreeExplainer(self.eco_multi)
        shap_vals = explainer.shap_values(X)
        pred_id = int(np.argmax(self.eco_multi.predict_proba(X)[0]))
        values = self._shap_vector_for_class(shap_vals, pred_id, n_features)
        names = self._feature_names()
        dense = X.toarray()[0]
        n = min(len(names), values.size, dense.size)
        if n == 0:
            return []
        scored = [(names[i], float(values[i]), float(dense[i])) for i in range(n)]
        scored.sort(key=lambda x: abs(x[1]), reverse=True)
        grade = ECO[pred_id]
        return [shap_in_words(nme, s, v, grade) for nme, s, v in scored[:top_n]]

    def ingredient_attributions(
        self, ingredients_text: str, packaging: str = "", **kwargs: Any
    ) -> list[dict[str, Any]]:
        """Map ingredient tokens to approximate impact via leave-one-out confidence delta."""
        base_df = self._row_df(ingredients_text, packaging, **kwargs)
        base = self.predict_row(base_df)
        tokens = (
            parse_name_tokens(ingredients_text)
            if self.input_mode == "product_name"
            else parse_ingredients(ingredients_text)
        )
        if not tokens:
            tokens = [ingredients_text.strip().lower()]

        results = []
        for tok in tokens:
            pattern = re.compile(re.escape(tok), re.I)
            reduced = pattern.sub("", ingredients_text)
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
