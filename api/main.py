"""FastAPI backend for eco-score prediction and model comparison."""

from __future__ import annotations

import json
import sys
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eco_predict import EcoPredictor, narrative_from_shap  # noqa: E402

V2_MODEL_PATH = ROOT / "models" / "stage2_xgboost_eco_v2.pkl"
V2_RESULTS_PATH = ROOT / "results" / "stage2_xgboost_results_v2.json"
V3_MODEL_PATH = ROOT / "models" / "stage2_xgboost_eco_v3.pkl"
LABSE_V3_MODEL_PATH = ROOT / "models" / "stage2_labse_coral_v3.pkl"
LABSE_V3_MODEL_PATH_HYBRID = ROOT / "models" / "stage2_labse_coral_v3_hybrid.pkl"
LABSE_V3_PRODUCT_MODEL_PATH = ROOT / "models" / "stage2_labse_product_name_v3.pkl"
V3_RESULTS_PATH = ROOT / "results" / "stage2_xgboost_results_v3.json"
V3_COMPARISON_PATH = ROOT / "results" / "v3" / "comparison_summary.json"
V3_LABSE_ING_RESULTS = ROOT / "results" / "v3" / "labse_coral_v3_results.json"
V3_LABSE_ING_HYBRID_RESULTS = ROOT / "results" / "v3" / "labse_coral_v3_hybrid_results.json"
V3_LABSE_PN_RESULTS = ROOT / "results" / "v3" / "product_name" / "labse_coral_v3_results.json"
STAGE1_ING_RESULTS = ROOT / "results" / "stage1_results.json"
STAGE1_PN_RESULTS = ROOT / "results" / "stage1_product_name_results.json"
V3_PRODUCT_NAME_COMPARISON_PATH = ROOT / "results" / "v3" / "product_name_comparison.json"
REVIEW2_PRODUCT_NAME_COMPARISON_PATH = ROOT / "results" / "review2" / "product_name" / "comparison_summary.json"
REVIEW2_BASELINE_PATH = ROOT / "results" / "review2" / "ingredients_baseline.json"
REVIEW2_PRODUCT_NAME_PATH = ROOT / "results" / "review2" / "product_name_baseline.json"
REVIEW2_CROSS_PATH = ROOT / "results" / "review2" / "cross_comparison.json"
REVIEW2_MODELS_DETAIL_PATH = ROOT / "results" / "review2" / "models_detail.json"
_predictor_v2 = None
_predictor_v3 = None
_predictor_labse_v3 = None
_predictor_labse_product_v3 = None

app = FastAPI(title="Eco-Score API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_predictor: Optional[EcoPredictor] = None
_predictor_name: Optional[EcoPredictor] = None
_predictor_lock = threading.Lock()


def get_predictor() -> EcoPredictor:
    global _predictor
    if _predictor is not None:
        return _predictor
    with _predictor_lock:
        if _predictor is None:
            _predictor = EcoPredictor()
        return _predictor


def get_predictor_v2():
    global _predictor_v2
    if not V2_MODEL_PATH.exists():
        raise HTTPException(
            status_code=503,
            detail="V2 model not trained. Run: python3 prepare_mtl_dataset_v2.py && python3 train_stage2_xgboost_v2.py",
        )
    if _predictor_v2 is not None:
        return _predictor_v2
    with _predictor_lock:
        if _predictor_v2 is None:
            from eco_predict_v2 import EcoPredictorV2

            _predictor_v2 = EcoPredictorV2()
        return _predictor_v2


def get_predictor_v3():
    global _predictor_v3
    if not V3_MODEL_PATH.exists():
        raise HTTPException(
            status_code=503,
            detail="V3 model not trained. Run: python3 prepare_mtl_dataset_v3.py && python3 train_stage2_xgboost_v3.py",
        )
    if _predictor_v3 is not None:
        return _predictor_v3
    with _predictor_lock:
        if _predictor_v3 is None:
            from eco_predict_v3 import EcoPredictorV3

            _predictor_v3 = EcoPredictorV3()
        return _predictor_v3


def get_predictor_labse_v3():
    global _predictor_labse_v3
    model_path = LABSE_V3_MODEL_PATH
    if LABSE_V3_MODEL_PATH_HYBRID.exists():
        model_path = LABSE_V3_MODEL_PATH_HYBRID
    if not model_path.exists():
        raise HTTPException(
            status_code=503,
            detail="LaBSE v3 model not trained. Run: python3 train_labse_only_v3.py or train_labse_hybrid_v3.py",
        )
    if _predictor_labse_v3 is not None:
        return _predictor_labse_v3
    with _predictor_lock:
        if _predictor_labse_v3 is None:
            from eco_predict_labse_v3 import LaBSEPredictorV3

            _predictor_labse_v3 = LaBSEPredictorV3(
                model_path=model_path,
                input_mode="ingredients",
            )
        return _predictor_labse_v3


def get_predictor_labse_product_v3():
    global _predictor_labse_product_v3
    if not LABSE_V3_PRODUCT_MODEL_PATH.exists():
        raise HTTPException(
            status_code=503,
            detail="LaBSE product-name v3 model not trained. Run: python3 train_labse_product_name_v3.py",
        )
    if _predictor_labse_product_v3 is not None:
        return _predictor_labse_product_v3
    with _predictor_lock:
        if _predictor_labse_product_v3 is None:
            from eco_predict_labse_v3 import LaBSEPredictorV3

            _predictor_labse_product_v3 = LaBSEPredictorV3(input_mode="product_name")
        return _predictor_labse_product_v3


def get_product_name_predictor() -> EcoPredictor:
    global _predictor_name
    stage2 = ROOT / "models" / "stage2_xgboost_product_name.pkl"
    stage1 = ROOT / "models" / "stage1_product_name_mlp.pkl"
    if not stage2.exists() or not stage1.exists():
        raise HTTPException(
            status_code=503,
            detail="Product-name models are not trained yet. Run python3 train_product_name_pipeline.py",
        )
    if _predictor_name is not None:
        return _predictor_name
    with _predictor_lock:
        if _predictor_name is None:
            _predictor_name = EcoPredictor(
                stage2_path=stage2,
                stage1_path=stage1,
                input_mode="product_name",
            )
        return _predictor_name


@app.on_event("startup")
def preload_models() -> None:
    """Warm both pipelines so parallel demo requests do not race model load."""
    get_predictor()
    try:
        get_product_name_predictor()
    except HTTPException:
        pass


class PredictRequest(BaseModel):
    ingredients: str = Field(..., min_length=1)
    packaging: str = ""
    category: str = ""
    labels: str = ""
    nutrition: Optional[Dict[str, float]] = None


class ProductNameRequest(BaseModel):
    product_name: str = Field(..., min_length=1)
    packaging: str = ""
    category: str = ""
    labels: str = ""
    nutrition: Optional[Dict[str, float]] = None


class PredictResponse(BaseModel):
    grade: str
    confidence: float
    tier: str
    probabilities: Dict[str, float]
    coral_rank_probs: List[float]
    stage1_top_clusters: List[Dict[str, Any]]


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model": "stage2_xgboost_enhanced"}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    try:
        p = get_predictor().predict(
            req.ingredients,
            req.packaging,
            req.category,
            req.labels,
            req.nutrition,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return PredictResponse(
        grade=p.grade,
        confidence=p.confidence,
        tier=p.tier,
        probabilities=p.probabilities,
        coral_rank_probs=p.coral_rank_probs,
        stage1_top_clusters=p.stage1_top_clusters,
    )


@app.post("/explain")
def explain(req: PredictRequest) -> dict:
    try:
        pred = get_predictor()
        df = pred._row_df(
            req.ingredients,
            req.packaging,
            req.category,
            req.labels,
            req.nutrition,
        )
        result = pred.predict_row(df)
        shap_top: List[Dict[str, Any]] = []
        shap_error = None
        try:
            shap_top = pred.explain_shap_top_features(df)
        except Exception as exc:
            shap_error = str(exc)
        attributions = pred.ingredient_attributions(
            req.ingredients,
            req.packaging,
            category=req.category,
            labels=req.labels,
            nutrition=req.nutrition,
        )
        payload: Dict[str, Any] = {
            "prediction": {
                "grade": result.grade,
                "confidence": result.confidence,
                "tier": result.tier,
                "probabilities": result.probabilities,
                "stage1_top_clusters": result.stage1_top_clusters,
            },
            "summary": narrative_from_shap(
                result.grade, result.confidence, result.tier, shap_top
            ),
            "shap_howto": (
                "Each line is one reason the model used. "
                "Supports = pushed toward this grade. Opposes = pushed away from it. "
                "The number is how strong that push was, not a nutrition score."
            ),
            "shap_top_features": shap_top,
            "ingredient_attributions": attributions,
        }
        if shap_error:
            payload["shap_error"] = shap_error
        return payload
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/sensitivity")
def sensitivity(req: PredictRequest) -> dict:
    attrs = get_predictor().ingredient_attributions(
        req.ingredients,
        req.packaging,
        category=req.category,
        labels=req.labels,
        nutrition=req.nutrition,
    )
    return {"ingredient_attributions": attrs}


@app.get("/stats/comparison")
def stats_comparison() -> dict:
    """Final v3 benchmark published to results/comparison_summary.json."""
    path = ROOT / "results" / "comparison_summary.json"
    if not path.exists() and V3_COMPARISON_PATH.exists():
        path = V3_COMPARISON_PATH
    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail="Run python3 publish_review2_results.py to publish final comparison",
        )
    with open(path) as f:
        return json.load(f)


@app.get("/review2/stats/baseline")
def review2_baseline() -> dict:
    """XGBoost baseline, TF-IDF, LaBSE on ingredients (v3 data)."""
    if not REVIEW2_BASELINE_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail="Run python3 publish_review2_results.py after compare_all_models_v3.py",
        )
    with open(REVIEW2_BASELINE_PATH) as f:
        return json.load(f)


@app.get("/review2/stats/product-name")
def review2_product_name() -> dict:
    """All four models trained on product names (v3 data)."""
    if not REVIEW2_PRODUCT_NAME_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail="Run python3 compare_all_models_product_name_v3.py first",
        )
    with open(REVIEW2_PRODUCT_NAME_PATH) as f:
        return json.load(f)


@app.get("/review2/stats/cross")
def review2_cross() -> dict:
    """Ingredients vs product-name side-by-side comparison."""
    if not REVIEW2_CROSS_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail="Run python3 publish_review2_results.py after product-name benchmark",
        )
    with open(REVIEW2_CROSS_PATH) as f:
        return json.load(f)


@app.get("/review2/stats/models-detail")
def review2_models_detail() -> dict:
    """Full per-model metrics, analysis, and confusion matrices for Review 2."""
    if not REVIEW2_MODELS_DETAIL_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail="Run python3 publish_review2_results.py to generate models detail",
        )
    with open(REVIEW2_MODELS_DETAIL_PATH) as f:
        return json.load(f)


@app.get("/importance")
def importance() -> dict:
    path = ROOT / "results" / "ingredient_importance.json"
    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail="Run ingredient_importance.py first",
        )
    with open(path) as f:
        return json.load(f)


@app.get("/stats/fixtures")
def stats_fixtures() -> dict:
    path = ROOT / "results" / "test_fixtures.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="results/test_fixtures.json is missing")
    with open(path) as f:
        return json.load(f)


@app.get("/clusters")
def clusters() -> dict:
    path = ROOT / "data" / "cluster_names.json"
    if not path.exists():
        return {"clusters": {}}
    with open(path) as f:
        names = json.load(f)
    return {
        "clusters": [
            {"cluster_id": int(k), "name": v}
            for k, v in sorted(names.items(), key=lambda kv: int(kv[0]))
        ]
    }


def _explain_with(pred: EcoPredictor, text: str, req_packaging: str, category: str, labels: str, nutrition) -> dict:
    df = pred._row_df(text, req_packaging, category, labels, nutrition)
    result = pred.predict_row(df)
    shap_top: List[Dict[str, Any]] = []
    shap_error = None
    try:
        shap_top = pred.explain_shap_top_features(df)
    except Exception as exc:
        shap_error = str(exc)
    attributions = pred.ingredient_attributions(
        text,
        req_packaging,
        category=category,
        labels=labels,
        nutrition=nutrition,
    )
    payload: Dict[str, Any] = {
        "input_mode": pred.input_mode,
        "prediction": {
            "grade": result.grade,
            "confidence": result.confidence,
            "tier": result.tier,
            "probabilities": result.probabilities,
            "stage1_top_clusters": result.stage1_top_clusters,
        },
        "summary": narrative_from_shap(result.grade, result.confidence, result.tier, shap_top),
        "shap_howto": (
            "Each line is one reason the model used. "
            "Supports = pushed toward this grade. Opposes = pushed away from it."
        ),
        "shap_top_features": shap_top,
        "ingredient_attributions": attributions,
        "stage1": {
            "encoder": "all-mpnet-base-v2",
            "top_clusters": result.stage1_top_clusters,
            "text_used": df["stage1_text"].iloc[0],
        },
    }
    if shap_error:
        payload["shap_error"] = shap_error
    return payload


@app.post("/predict-product-name", response_model=PredictResponse)
def predict_product_name(req: ProductNameRequest) -> PredictResponse:
    try:
        p = get_product_name_predictor().predict(
            req.product_name,
            req.packaging,
            req.category,
            req.labels,
            req.nutrition,
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return PredictResponse(
        grade=p.grade,
        confidence=p.confidence,
        tier=p.tier,
        probabilities=p.probabilities,
        coral_rank_probs=p.coral_rank_probs,
        stage1_top_clusters=p.stage1_top_clusters,
    )


@app.post("/explain-product-name")
def explain_product_name(req: ProductNameRequest) -> dict:
    try:
        return _explain_with(
            get_product_name_predictor(),
            req.product_name,
            req.packaging,
            req.category,
            req.labels,
            req.nutrition,
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/stats/product-name")
def stats_product_name() -> dict:
    path = ROOT / "results" / "product_name_vs_ingredients.json"
    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail="Product-name comparative study not ready. Run python3 train_product_name_pipeline.py",
        )
    with open(path) as f:
        return json.load(f)


class WhatIfRequest(BaseModel):
    ingredients: str = Field(..., min_length=1)
    packaging: str = ""
    category: str = ""
    labels: str = ""
    nutrition: Optional[Dict[str, float]] = None
    modifications: Dict[str, Any] = Field(default_factory=dict)


@app.post("/what-if")
def what_if_analysis(req: WhatIfRequest) -> dict:
    """Run what-if analysis by applying modifications to the input."""
    try:
        pred = get_predictor()
        
        # Get baseline prediction
        base_result = pred.predict(
            req.ingredients,
            req.packaging,
            req.category,
            req.labels,
            req.nutrition,
        )
        
        # Apply modifications
        modified_ingredients = req.ingredients
        modified_packaging = req.packaging
        modified_nutrition = dict(req.nutrition) if req.nutrition else {}
        
        if "remove_ingredient" in req.modifications:
            ingredient = req.modifications["remove_ingredient"]
            import re
            pattern = re.compile(re.escape(ingredient), re.I)
            modified_ingredients = pattern.sub("", modified_ingredients)
            modified_ingredients = re.sub(r"\s+", " ", modified_ingredients).strip(" ,;")
        
        if "add_ingredient" in req.modifications:
            ingredient = req.modifications["add_ingredient"]
            modified_ingredients = f"{modified_ingredients}, {ingredient}".strip(", ")
        
        if "change_packaging" in req.modifications:
            modified_packaging = req.modifications["change_packaging"]
        
        if "nutrition_changes" in req.modifications:
            for key, value in req.modifications["nutrition_changes"].items():
                modified_nutrition[key] = value
        
        # Get modified prediction
        modified_result = pred.predict(
            modified_ingredients,
            modified_packaging,
            req.category,
            req.labels,
            modified_nutrition if modified_nutrition else None,
        )
        
        return {
            "baseline": {
                "grade": base_result.grade,
                "confidence": base_result.confidence,
                "tier": base_result.tier,
                "probabilities": base_result.probabilities,
            },
            "modified": {
                "grade": modified_result.grade,
                "confidence": modified_result.confidence,
                "tier": modified_result.tier,
                "probabilities": modified_result.probabilities,
                "inputs": {
                    "ingredients": modified_ingredients,
                    "packaging": modified_packaging,
                    "nutrition": modified_nutrition,
                },
            },
            "changes": {
                "grade_changed": base_result.grade != modified_result.grade,
                "grade_improved": (
                    ["e", "d", "c", "b", "a"].index(modified_result.grade.lower()) >
                    ["e", "d", "c", "b", "a"].index(base_result.grade.lower())
                ),
                "confidence_delta": modified_result.confidence - base_result.confidence,
                "tier_changed": base_result.tier != modified_result.tier,
            },
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/optimize-packaging")
def optimize_packaging(req: PredictRequest) -> dict:
    """Suggest packaging alternatives to improve eco-score."""
    try:
        pred = get_predictor()
        
        # Get baseline prediction
        base_result = pred.predict(
            req.ingredients,
            req.packaging,
            req.category,
            req.labels,
            req.nutrition,
        )
        
        # Common packaging alternatives ordered by environmental impact
        packaging_alternatives = [
            ("paper, cardboard", "Paper/Cardboard (recyclable, biodegradable)"),
            ("glass", "Glass (reusable, recyclable)"),
            ("aluminium", "Aluminum (recyclable)"),
            ("biodegradable plastic", "Biodegradable plastic"),
            ("plastic", "Standard plastic"),
            ("mixed materials", "Mixed materials (harder to recycle)"),
        ]
        
        recommendations = []
        for alt_pkg, description in packaging_alternatives:
            # Skip if it's already similar to current packaging
            if alt_pkg.lower() in req.packaging.lower():
                continue
            
            alt_result = pred.predict(
                req.ingredients,
                alt_pkg,
                req.category,
                req.labels,
                req.nutrition,
            )
            
            grade_order = ["e", "d", "c", "b", "a"]
            current_idx = grade_order.index(base_result.grade.lower())
            alt_idx = grade_order.index(alt_result.grade.lower())
            
            improvement = alt_idx - current_idx
            
            recommendations.append({
                "packaging": alt_pkg,
                "description": description,
                "predicted_grade": alt_result.grade,
                "confidence": alt_result.confidence,
                "tier": alt_result.tier,
                "probabilities": alt_result.probabilities,
                "improvement_level": improvement,
                "improves_grade": improvement > 0,
                "maintains_grade": improvement == 0,
                "worsens_grade": improvement < 0,
            })
        
        # Sort by improvement level (best first)
        recommendations.sort(key=lambda x: x["improvement_level"], reverse=True)
        
        return {
            "current": {
                "packaging": req.packaging,
                "grade": base_result.grade,
                "confidence": base_result.confidence,
                "tier": base_result.tier,
            },
            "recommendations": recommendations[:5],  # Top 5 recommendations
            "best_alternative": recommendations[0] if recommendations else None,
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/patterns/insights")
def pattern_insights() -> dict:
    """Get learned patterns about ingredients and packaging materials."""
    try:
        import re
        import pandas as pd
        from collections import Counter

        train_paths = [
            ROOT / "data" / "mtl" / "train.csv",
            ROOT / "data" / "train_part1.csv",
            ROOT / "data" / "train_part2.csv",
        ]

        dfs = []
        for p in train_paths:
            if p.exists():
                dfs.append(pd.read_csv(p))
                break
        if not dfs:
            for p in train_paths[1:]:
                if p.exists():
                    dfs.append(pd.read_csv(p, nrows=10000))
            if dfs:
                dfs = [pd.concat(dfs, ignore_index=True)]

        if not dfs:
            raise HTTPException(status_code=404, detail="Training data not found")

        df = dfs[0]
        grade_col = next(
            (c for c in df.columns if "environmental_score_grade" in c.lower()),
            next(c for c in df.columns if "grade" in c.lower()),
        )

        packaging_col = next((c for c in df.columns if c in ("packaging_en", "clean_packaging", "packaging")), None)
        ingredients_col = next((c for c in df.columns if c in ("ingredients_text", "clean_ingredients", "ingredients")), None)

        df = df[df[grade_col].isin(["a", "b", "c", "d", "e"])].copy()
        if "clean_ingredients" in df.columns:
            ingredients_col = "clean_ingredients"

        PER_TIER = 5

        STOP = {
            "with", "from", "that", "this", "pour", "avec", "sans", "the", "and", "des", "les",
            "une", "aux", "dans", "en:", "fr:", "de", "du", "la", "le", "et", "en", "may",
            "contain", "contains", "including", "minimum", "product", "products", "ingredients",
        }

        GENERIC = {
            "salt", "sugar", "water", "wheat", "flour", "cereal", "vegetable", "oil", "fat",
            "added", "disaccharide", "flavouring", "flavoring", "plant", "dairy", "milk",
            "preservative", "antioxidant", "stabiliser", "stabilizer", "emulsifier", "acid",
            "extract", "natural", "organic", "fresh", "pure", "prepared", "preparation",
        }

        def tokenize_packaging(series: pd.Series) -> Counter:
            counter: Counter = Counter()
            for val in series.dropna():
                for raw in re.split(r"[,;|/]", str(val).lower()):
                    tok = re.sub(r"[^a-z0-9\-]", " ", raw).strip()
                    for part in tok.split():
                        if len(part) > 3 and part not in STOP and part not in GENERIC and not part.isdigit():
                            counter[part] += 1
            return counter

        def tokenize_ingredients(series: pd.Series) -> Counter:
            counter: Counter = Counter()
            for val in series.dropna():
                for raw in str(val).lower().split(","):
                    tok = re.sub(r"[^a-z0-9\s\-]", " ", raw).strip()
                    tok = " ".join(tok.split())
                    if len(tok) < 4 or tok in STOP:
                        continue
                    if tok in GENERIC or any(tok == g or tok.startswith(g + " ") for g in GENERIC):
                        continue
                    counter[tok] += 1
            return counter

        def assign_tiers(
            c_top: Counter,
            c_mid: Counter,
            c_low: Counter,
            n_top: int,
            n_mid: int,
            n_low: int,
            *,
            min_total: int = 12,
            min_dominance: float = 2.0,
        ) -> dict[str, list[str]]:
            """Assign each token to exactly one tier where it is clearly dominant."""
            all_tokens = set(c_top) | set(c_mid) | set(c_low)
            buckets: dict[str, list[tuple[str, float]]] = {"top": [], "middle": [], "low": []}

            for tok in all_tokens:
                total = c_top.get(tok, 0) + c_mid.get(tok, 0) + c_low.get(tok, 0)
                if total < min_total:
                    continue

                rt = c_top.get(tok, 0) / max(n_top, 1)
                rm = c_mid.get(tok, 0) / max(n_mid, 1)
                rl = c_low.get(tok, 0) / max(n_low, 1)
                ranked = sorted([("top", rt), ("middle", rm), ("low", rl)], key=lambda x: -x[1])
                best_tier, best_rate = ranked[0]
                second_rate = ranked[1][1]

                if best_rate < 0.0015:
                    continue
                if best_rate / (second_rate + 1e-12) < min_dominance:
                    continue

                # Tier-specific guards so B/C signals don't leak into D/E (and vice versa)
                if best_tier == "low" and not (rl >= rt * 2.0 and rl >= rm * 1.6 and rl > rm):
                    continue
                if best_tier == "top" and not (rt >= rl * 2.0 and rt >= rm * 1.4 and rt > rm):
                    continue
                if best_tier == "middle" and not (rm >= rt * 1.3 and rm >= rl * 1.3):
                    continue

                score = best_rate / (second_rate + 1e-12)
                buckets[best_tier].append((tok, score))

            out: dict[str, list[str]] = {}
            for tier in ("top", "middle", "low"):
                buckets[tier].sort(key=lambda x: (-x[1], x[0]))
                out[tier] = [t for t, _ in buckets[tier][:PER_TIER]]
            return out

        top_df = df[df[grade_col].isin(["a", "b"])]
        mid_df = df[df[grade_col] == "c"]
        low_df = df[df[grade_col].isin(["d", "e"])]

        packaging_tokens: dict[str, list[str]] = {"top": [], "middle": [], "low": []}
        if packaging_col:
            packaging_tokens = assign_tiers(
                tokenize_packaging(top_df[packaging_col]),
                tokenize_packaging(mid_df[packaging_col]),
                tokenize_packaging(low_df[packaging_col]),
                len(top_df),
                len(mid_df),
                len(low_df),
                min_total=10,
                min_dominance=1.8,
            )

        ingredient_tokens: dict[str, list[str]] = {"top": [], "middle": [], "low": []}
        if ingredients_col:
            ingredient_tokens = assign_tiers(
                tokenize_ingredients(top_df[ingredients_col]),
                tokenize_ingredients(mid_df[ingredients_col]),
                tokenize_ingredients(low_df[ingredients_col]),
                len(top_df),
                len(mid_df),
                len(low_df),
                min_total=15,
                min_dominance=2.2,
            )

        grade_dist = df[grade_col].value_counts().to_dict()

        return {
            "packaging": {
                "top_materials": [
                    {"material": m, "impact": "Enriched in A–B vs other grades", "grades": "A-B"}
                    for m in packaging_tokens["top"]
                ],
                "middle_materials": [
                    {"material": m, "impact": "Enriched in C vs other grades", "grades": "C"}
                    for m in packaging_tokens["middle"]
                ],
                "low_materials": [
                    {"material": m, "impact": "Enriched in D–E vs other grades", "grades": "D-E"}
                    for m in packaging_tokens["low"]
                ],
            },
            "ingredients": {
                "top_ingredients": [
                    {"ingredient": i, "association": "More frequent in A–B products", "grades": "A-B"}
                    for i in ingredient_tokens["top"]
                ],
                "middle_ingredients": [
                    {"ingredient": i, "association": "More frequent in C products", "grades": "C"}
                    for i in ingredient_tokens["middle"]
                ],
                "low_ingredients": [
                    {"ingredient": i, "association": "More frequent in D–E products", "grades": "D-E"}
                    for i in ingredient_tokens["low"]
                ],
            },
            "summary": {
                "total_products_analyzed": len(df),
                "grade_distribution": grade_dist,
            },
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


# ── V2 experiment routes (isolated from v1) ──────────────────────────────────


class PredictResponseV2(BaseModel):
    model_version: str = "v2"
    grade: str
    confidence: float
    tier: str
    probabilities: Dict[str, float]
    low_confidence: bool
    confidence_margin: float
    runner_up_grade: Optional[str] = None
    stage1_top_clusters: List[Dict[str, Any]]


@app.get("/v2/health")
def health_v2() -> dict:
    available = V2_MODEL_PATH.exists()
    return {
        "status": "ok" if available else "model_missing",
        "model": "stage2_xgboost_eco_v2",
        "model_available": available,
        "results_path": str(V2_RESULTS_PATH),
    }


@app.get("/v2/stats/results")
def stats_v2_results() -> dict:
    if not V2_RESULTS_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail="Run python3 train_stage2_xgboost_v2.py to generate results",
        )
    with open(V2_RESULTS_PATH) as f:
        return json.load(f)


@app.post("/v2/predict", response_model=PredictResponseV2)
def predict_v2(req: PredictRequest) -> PredictResponseV2:
    try:
        p = get_predictor_v2().predict(
            req.ingredients,
            req.packaging,
            req.category,
            req.labels,
            req.nutrition,
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return PredictResponseV2(
        model_version=p.model_version,
        grade=p.grade,
        confidence=p.confidence,
        tier=p.tier,
        probabilities=p.probabilities,
        low_confidence=p.low_confidence,
        confidence_margin=p.confidence_margin,
        runner_up_grade=p.runner_up_grade,
        stage1_top_clusters=p.stage1_top_clusters,
    )


@app.post("/v2/explain")
def explain_v2(req: PredictRequest) -> dict:
    try:
        pred = get_predictor_v2()
        df = pred._row_df(
            req.ingredients,
            req.packaging,
            req.category,
            req.labels,
            req.nutrition,
        )
        result = pred.predict_row(df)
        attributions = pred.ingredient_attributions(
            req.ingredients,
            req.packaging,
            category=req.category,
            labels=req.labels,
            nutrition=req.nutrition,
        )
        summary = (
            f"Predicted Eco-Score {result.grade.upper()} "
            f"({result.confidence * 100:.0f}% confidence, {result.tier} tier)."
        )
        if result.low_confidence:
            summary += (
                f" Low confidence — runner-up is {result.runner_up_grade.upper()} "
                f"(margin {result.confidence_margin:.2f})."
            )
        return {
            "model_version": "v2",
            "prediction": {
                "grade": result.grade,
                "confidence": result.confidence,
                "tier": result.tier,
                "probabilities": result.probabilities,
                "low_confidence": result.low_confidence,
                "confidence_margin": result.confidence_margin,
                "runner_up_grade": result.runner_up_grade,
                "stage1_top_clusters": result.stage1_top_clusters,
            },
            "summary": summary,
            "ingredient_attributions": attributions,
            "phase3_notes": [
                "3-way ensemble (CORAL + multiclass XGB + alternate XGB)",
                "Hierarchical tier refinement (A/B and D/E heads)",
                "Temperature-scaled probabilities",
                "low_confidence flag when top-2 margin < 0.15",
            ],
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


# ── V3 experiment routes (LaBSE + CORAL production model) ───────────────────────


def _explain_labse_v3(pred, text: str, req_packaging: str, category: str, labels: str, nutrition) -> dict:
    df = pred._row_df(text, req_packaging, category, labels, nutrition)
    result = pred.predict_row(df)
    shap_top: List[Dict[str, Any]] = []
    shap_error = None
    try:
        shap_top = pred.explain_feature_drivers(df)
    except Exception as exc:
        shap_error = str(exc)
    attributions = pred.ingredient_attributions(
        text,
        req_packaging,
        category=category,
        labels=labels,
        nutrition=nutrition,
    )
    summary = (
        f"Predicted Eco-Score {result.grade.upper()} "
        f"({result.confidence * 100:.0f}% confidence, {result.tier} tier). "
        f"Ingredient count: {result.ingredient_count}."
    )
    if result.low_confidence:
        summary += (
            f" Low confidence — runner-up is {result.runner_up_grade.upper()} "
            f"(margin {result.confidence_margin:.2f})."
        )
    payload: Dict[str, Any] = {
        "model_version": "labse_coral_v3",
        "input_mode": pred.input_mode,
        "prediction": {
            "grade": result.grade,
            "confidence": result.confidence,
            "tier": result.tier,
            "probabilities": result.probabilities,
            "low_confidence": result.low_confidence,
            "confidence_margin": result.confidence_margin,
            "ingredient_count": result.ingredient_count,
            "runner_up_grade": result.runner_up_grade,
            "stage1_top_clusters": result.stage1_top_clusters,
        },
        "summary": narrative_from_shap(result.grade, result.confidence, result.tier, shap_top) if shap_top else summary,
        "shap_howto": (
            "Each line is one reason the model used. "
            "Supports = pushed toward this grade. Opposes = pushed away from it. "
            "LaBSE v3 uses perturbation-based feature drivers on structured packaging, nutrition, and clusters."
        ),
        "shap_top_features": shap_top,
        "ingredient_attributions": attributions,
        "v3_improvements": [
            "LaBSE + CORAL v3 — best accuracy on fair-pipeline v3 benchmark (61.66%)",
            "Full structured packaging + nutrition + Stage 1 soft_probs pipeline",
            "Perturbation-based XAI for packaging, nutrition, and cluster drivers",
            "low_confidence flag when top-2 margin < 0.15",
        ],
    }
    if shap_error:
        payload["shap_error"] = shap_error
    return payload


def _tier3_from_cm(matrix: list) -> float:
    correct = total = 0.0
    for i, row in enumerate(matrix):
        true_tier = 0 if i <= 1 else (1 if i == 2 else 2)
        for j, n in enumerate(row):
            total += n
            pred_tier = 0 if j <= 1 else (1 if j == 2 else 2)
            if true_tier == pred_tier:
                correct += n
    return correct / total if total else 0.0


def _load_json(path: Path) -> dict:
    with open(path) as f:
        return json.load(f)


def _stage2_arm_from_labse_results(results: dict, stage1_input: str, stage1_top1: float | None) -> dict:
    tm = results.get("test_metrics_5class", {})
    cm = tm.get("confusion_matrix", {}).get("matrix")
    tier3 = round(_tier3_from_cm(cm), 4) if cm else None
    return {
        "stage1_input": stage1_input,
        "stage1_test_top1": stage1_top1,
        "stage2_test_accuracy": tm.get("accuracy"),
        "stage2_adjacent_accuracy": tm.get("adjacent_accuracy"),
        "stage2_tier3_accuracy": tier3,
        "stage2_macro_f1": tm.get("macro_f1"),
    }


def _build_v3_product_name_study() -> dict:
    """Ingredients vs product-name LaBSE v3 metrics for the studio UI."""
    ing_results_path = V3_LABSE_ING_HYBRID_RESULTS if V3_LABSE_ING_HYBRID_RESULTS.exists() else V3_LABSE_ING_RESULTS
    if not ing_results_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Run python3 train_labse_only_v3.py or train_labse_hybrid_v3.py",
        )
    if not V3_LABSE_PN_RESULTS.exists():
        raise HTTPException(
            status_code=404,
            detail="Run python3 train_labse_product_name_v3.py to generate product-name LaBSE results",
        )

    ing_labse = _load_json(ing_results_path)
    pn_labse = _load_json(V3_LABSE_PN_RESULTS)

    ing_s1_top1 = None
    pn_s1_top1 = None
    if STAGE1_ING_RESULTS.exists():
        ing_s1_top1 = _load_json(STAGE1_ING_RESULTS).get("test_metrics", {}).get("top1_accuracy")
    if STAGE1_PN_RESULTS.exists():
        pn_s1_top1 = _load_json(STAGE1_PN_RESULTS).get("test_metrics", {}).get("top1_accuracy")

    ing_arm = _stage2_arm_from_labse_results(
        ing_labse, "ingredients + packaging", ing_s1_top1
    )
    pn_arm = _stage2_arm_from_labse_results(
        pn_labse, "product name + packaging", pn_s1_top1
    )

    ing_acc = ing_arm.get("stage2_test_accuracy") or 0
    pn_acc = pn_arm.get("stage2_test_accuracy") or 0
    ing_adj = ing_arm.get("stage2_adjacent_accuracy")
    pn_adj = pn_arm.get("stage2_adjacent_accuracy")
    ing_s1 = ing_arm.get("stage1_test_top1")
    pn_s1 = pn_arm.get("stage1_test_top1")
    s1_gap = ((ing_s1 or 0) - (pn_s1 or 0)) * 100 if ing_s1 is not None and pn_s1 is not None else None
    adj_gap_pp = ((pn_adj or 0) - (ing_adj or 0)) * 100 if ing_adj is not None and pn_adj is not None else None

    adjacent_note = None
    if adj_gap_pp is not None and adj_gap_pp > 0:
        adjacent_note = (
            f"Product-name adjacent accuracy is {pn_adj * 100:.2f}% vs ingredients {ing_adj * 100:.2f}% "
            f"(+{adj_gap_pp:.2f} pp). This small gap does NOT mean names are better overall — ingredients still "
            f"win on exact accuracy ({ing_acc * 100:.2f}% vs {pn_acc * 100:.2f}%) and Stage 1 alignment "
            f"({ing_s1 * 100:.1f}% vs {pn_s1 * 100:.1f}% top-1). Shorter marketing names compress into "
            f"coarser LaBSE vectors that land near the correct tier (good/mid/bad) more often when wrong on "
            f"the exact A–E label; longer ingredient lists add lexical noise that can push a near-miss one "
            f"grade farther away even when the model is more precise on exact matches."
        )
    elif adj_gap_pp is not None and adj_gap_pp <= 0:
        hybrid_note = " Hybrid ingredient encoding (salient-first + per-token max-pool) is active for the ingredients arm."
        adjacent_note = (
            f"Ingredients adjacent accuracy is {ing_adj * 100:.2f}% vs product name {pn_adj * 100:.2f}% "
            f"({abs(adj_gap_pp):.2f} pp advantage).{hybrid_note if V3_LABSE_ING_HYBRID_RESULTS.exists() else ''} "
            f"Ingredients still lead on exact accuracy ({ing_acc * 100:.2f}% vs {pn_acc * 100:.2f}%) and "
            f"Stage 1 ({ing_s1 * 100:.1f}% vs {pn_s1 * 100:.1f}% top-1)."
        )

    return {
        "study": "LaBSE + CORAL v3 (Hybrid) — controlled ablation: ingredients vs product name (v3 data)",
        "model": "LaBSE + CORAL v3 (Hybrid)",
        "stage2_model": "Hybrid LaBSE (sentence + max-pool) + soft_probs + structured → CORAL MLP",
        "architecture": {
            "stage1": "MPNet (all-mpnet-base-v2) + MLP → 30 food-cluster soft probabilities",
            "stage2": "LaBSE sentence embeddings + soft_probs + 228 structured packaging/category/nutrition features → CORAL MLP",
            "structured": "Same 228 structured features in both arms (packaging, category, labels, nutrition)",
        },
        "arms": {"ingredients": ing_arm, "product_name": pn_arm},
        "why_ingredients_win": [
            "Product names omit high-impact constituents (palm oil, beef fat) that LaBSE detects in full ingredient lists.",
            "Packaging-driven grade conflicts (~16% of rows) need explicit structured tokens — marketing names alone are lossy.",
            f"Stage 1 cluster top-1: ingredients {ing_s1 * 100:.1f}% vs product name {pn_s1 * 100:.1f}%"
            + (f" (+{s1_gap:.1f} pp) — names poorly recover food-category priors." if s1_gap is not None else "."),
            f"Stage 2 LaBSE v3 exact accuracy: ingredients {ing_acc * 100:.2f}% vs product name {pn_acc * 100:.2f}% on the same fair pipeline.",
        ],
        "what_this_supports": (
            "Both arms use the identical LaBSE + CORAL v3 Stage 2 stack and structured feature pipeline; "
            "only Stage 1 text input changes. The gap proves fine-grained ingredient+packaging text is "
            "statistically necessary for Eco-Score, even with the best v3 neural model."
        ),
        "adjacent_accuracy_note": adjacent_note,
    }


class PredictResponseV3(BaseModel):
    model_version: str = "v3"
    grade: str
    confidence: float
    tier: str
    probabilities: Dict[str, float]
    low_confidence: bool
    confidence_margin: float
    ingredient_count: int
    runner_up_grade: Optional[str] = None
    stage1_top_clusters: List[Dict[str, Any]]


@app.get("/v3/health")
def health_v3() -> dict:
    labse_available = LABSE_V3_MODEL_PATH.exists() or LABSE_V3_MODEL_PATH_HYBRID.exists()
    comparison_available = V3_COMPARISON_PATH.exists()
    return {
        "status": "ok" if labse_available else "model_missing",
        "model": "labse_coral_v3_hybrid" if LABSE_V3_MODEL_PATH_HYBRID.exists() else "labse_coral_v3",
        "model_available": labse_available,
        "product_name_model_available": LABSE_V3_PRODUCT_MODEL_PATH.exists(),
        "comparison_available": comparison_available,
        "results_path": str(V3_RESULTS_PATH),
        "comparison_path": str(V3_COMPARISON_PATH),
        "improvements": [
            "labse_coral_v3_hybrid_production",
            "salient_first_ingredient_max_pool",
            "fair_pipeline_structured_features",
            "perturbation_xai",
        ],
        "hybrid_encoding": LABSE_V3_MODEL_PATH_HYBRID.exists(),
    }


@app.get("/v3/stats/results")
def stats_v3_results() -> dict:
    """Production LaBSE v3 results (hybrid when available)."""
    if V3_LABSE_ING_HYBRID_RESULTS.exists():
        with open(V3_LABSE_ING_HYBRID_RESULTS) as f:
            data = json.load(f)
        data["production_model"] = "labse_coral_v3_hybrid"
        return data
    if V3_LABSE_ING_RESULTS.exists():
        with open(V3_LABSE_ING_RESULTS) as f:
            return json.load(f)
    if not V3_RESULTS_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail="Run python3 train_labse_hybrid_v3.py or train_stage2_xgboost_v3.py",
        )
    with open(V3_RESULTS_PATH) as f:
        return json.load(f)


@app.get("/v3/stats/comparison")
def stats_v3_comparison() -> dict:
    """All-model benchmark on v3 preprocessed data (results/v3/comparison_summary.json)."""
    if not V3_COMPARISON_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail="Run python3 compare_all_models_v3.py to generate v3 model comparison",
        )
    with open(V3_COMPARISON_PATH) as f:
        return json.load(f)


@app.post("/v3/predict", response_model=PredictResponseV3)
def predict_v3_endpoint(req: PredictRequest) -> PredictResponseV3:
    try:
        p = get_predictor_labse_v3().predict(
            req.ingredients,
            req.packaging,
            req.category,
            req.labels,
            req.nutrition,
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return PredictResponseV3(
        model_version=p.model_version,
        grade=p.grade,
        confidence=p.confidence,
        tier=p.tier,
        probabilities=p.probabilities,
        low_confidence=p.low_confidence,
        confidence_margin=p.confidence_margin,
        ingredient_count=p.ingredient_count,
        runner_up_grade=p.runner_up_grade,
        stage1_top_clusters=p.stage1_top_clusters,
    )


@app.post("/v3/explain")
def explain_v3(req: PredictRequest) -> dict:
    try:
        return _explain_labse_v3(
            get_predictor_labse_v3(),
            req.ingredients,
            req.packaging,
            req.category,
            req.labels,
            req.nutrition,
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/v3/sensitivity")
def sensitivity_v3(req: PredictRequest) -> dict:
    attrs = get_predictor_labse_v3().ingredient_attributions(
        req.ingredients,
        req.packaging,
        category=req.category,
        labels=req.labels,
        nutrition=req.nutrition,
    )
    return {"ingredient_attributions": attrs}


@app.post("/v3/what-if")
def what_if_v3(req: WhatIfRequest) -> dict:
    try:
        pred = get_predictor_labse_v3()
        base_result = pred.predict(
            req.ingredients,
            req.packaging,
            req.category,
            req.labels,
            req.nutrition,
        )
        modified_ingredients = req.ingredients
        modified_packaging = req.packaging
        modified_nutrition = dict(req.nutrition) if req.nutrition else {}

        if "remove_ingredient" in req.modifications:
            import re

            ingredient = req.modifications["remove_ingredient"]
            pattern = re.compile(re.escape(ingredient), re.I)
            modified_ingredients = pattern.sub("", modified_ingredients)
            modified_ingredients = re.sub(r"\s+", " ", modified_ingredients).strip(" ,;")

        if "add_ingredient" in req.modifications:
            ingredient = req.modifications["add_ingredient"]
            modified_ingredients = f"{modified_ingredients}, {ingredient}".strip(", ")

        if "change_packaging" in req.modifications:
            modified_packaging = req.modifications["change_packaging"]

        if "nutrition_changes" in req.modifications:
            for key, value in req.modifications["nutrition_changes"].items():
                modified_nutrition[key] = value

        modified_result = pred.predict(
            modified_ingredients,
            modified_packaging,
            req.category,
            req.labels,
            modified_nutrition if modified_nutrition else None,
        )

        grade_order = ["e", "d", "c", "b", "a"]
        return {
            "baseline": {
                "grade": base_result.grade,
                "confidence": base_result.confidence,
                "tier": base_result.tier,
                "probabilities": base_result.probabilities,
            },
            "modified": {
                "grade": modified_result.grade,
                "confidence": modified_result.confidence,
                "tier": modified_result.tier,
                "probabilities": modified_result.probabilities,
                "inputs": {
                    "ingredients": modified_ingredients,
                    "packaging": modified_packaging,
                    "nutrition": modified_nutrition,
                },
            },
            "changes": {
                "grade_changed": base_result.grade != modified_result.grade,
                "grade_improved": grade_order.index(modified_result.grade.lower()) > grade_order.index(base_result.grade.lower()),
                "confidence_delta": modified_result.confidence - base_result.confidence,
                "tier_changed": base_result.tier != modified_result.tier,
            },
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/v3/optimize-packaging")
def optimize_packaging_v3(req: PredictRequest) -> dict:
    try:
        pred = get_predictor_labse_v3()
        base_result = pred.predict(
            req.ingredients,
            req.packaging,
            req.category,
            req.labels,
            req.nutrition,
        )
        packaging_alternatives = [
            ("paper, cardboard", "Paper/Cardboard (recyclable, biodegradable)"),
            ("glass", "Glass (reusable, recyclable)"),
            ("aluminium", "Aluminum (recyclable)"),
            ("biodegradable plastic", "Biodegradable plastic"),
            ("plastic", "Standard plastic"),
            ("mixed materials", "Mixed materials (harder to recycle)"),
        ]
        recommendations = []
        grade_order = ["e", "d", "c", "b", "a"]
        current_idx = grade_order.index(base_result.grade.lower())
        for alt_pkg, description in packaging_alternatives:
            if alt_pkg.lower() in req.packaging.lower():
                continue
            alt_result = pred.predict(
                req.ingredients,
                alt_pkg,
                req.category,
                req.labels,
                req.nutrition,
            )
            alt_idx = grade_order.index(alt_result.grade.lower())
            improvement = alt_idx - current_idx
            recommendations.append({
                "packaging": alt_pkg,
                "description": description,
                "predicted_grade": alt_result.grade,
                "confidence": alt_result.confidence,
                "tier": alt_result.tier,
                "probabilities": alt_result.probabilities,
                "improvement_level": improvement,
                "improves_grade": improvement > 0,
                "maintains_grade": improvement == 0,
                "worsens_grade": improvement < 0,
            })
        recommendations.sort(key=lambda x: x["improvement_level"], reverse=True)
        return {
            "current": {
                "packaging": req.packaging,
                "grade": base_result.grade,
                "confidence": base_result.confidence,
                "tier": base_result.tier,
            },
            "recommendations": recommendations[:5],
            "best_alternative": recommendations[0] if recommendations else None,
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/v3/predict-product-name", response_model=PredictResponseV3)
def predict_product_name_v3(req: ProductNameRequest) -> PredictResponseV3:
    try:
        p = get_predictor_labse_product_v3().predict(
            req.product_name,
            req.packaging,
            req.category,
            req.labels,
            req.nutrition,
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return PredictResponseV3(
        model_version=p.model_version,
        grade=p.grade,
        confidence=p.confidence,
        tier=p.tier,
        probabilities=p.probabilities,
        low_confidence=p.low_confidence,
        confidence_margin=p.confidence_margin,
        ingredient_count=p.ingredient_count,
        runner_up_grade=p.runner_up_grade,
        stage1_top_clusters=p.stage1_top_clusters,
    )


@app.post("/v3/explain-product-name")
def explain_product_name_v3(req: ProductNameRequest) -> dict:
    try:
        return _explain_labse_v3(
            get_predictor_labse_product_v3(),
            req.product_name,
            req.packaging,
            req.category,
            req.labels,
            req.nutrition,
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/v3/stats/product-name")
def stats_product_name_v3() -> dict:
    return _build_v3_product_name_study()


@app.get("/v3/stats/product-name-comparison")
def stats_product_name_comparison_v3() -> dict:
    path = V3_PRODUCT_NAME_COMPARISON_PATH
    if not path.exists() and REVIEW2_PRODUCT_NAME_COMPARISON_PATH.exists():
        path = REVIEW2_PRODUCT_NAME_COMPARISON_PATH
    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail="Run python3 compare_all_models_product_name_v3.py for product-name benchmark",
        )
    with open(path) as f:
        return json.load(f)
