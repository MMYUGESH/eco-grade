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


@app.get("/phase2a/e1-m1")
def phase2a_e1_m1() -> dict:
    import csv

    base = ROOT / "finalyearproj" / "results" / "phase2a" / "e1_m1_ingredients"
    if not base.exists():
        raise HTTPException(status_code=404, detail="M1 results not found under finalyearproj/results/phase2a/e1_m1_ingredients")

    with open(base / "metrics" / "m1_validation_metrics.json") as f:
        val_metrics = json.load(f)
    with open(base / "metrics" / "m1_test_metrics.json") as f:
        test_metrics = json.load(f)
    with open(base / "training_log.json") as f:
        training_log = json.load(f)

    with open(base / "hyperparameter_search" / "m1_validation_results.csv") as f:
        hp_rows = []
        for r in csv.DictReader(f):
            hp_rows.append({
                "C": float(r["C"]),
                "class_weight": r["class_weight"],
                "val_exact_accuracy": float(r["val_exact_accuracy"]),
                "val_adjacent_accuracy": float(r["val_adjacent_accuracy"]),
                "val_three_tier_accuracy": float(r["val_three_tier_accuracy"]),
                "val_macro_precision": float(r["val_macro_precision"]),
                "val_macro_recall": float(r["val_macro_recall"]),
                "val_macro_f1": float(r["val_macro_f1"]),
                "val_mae": float(r["val_mae"]),
                "val_qwk": float(r["val_qwk"]),
                "val_log_loss": float(r["val_log_loss"]),
                "val_brier_score": float(r["val_brier_score"]),
                "val_ece": float(r["val_ece"]),
                "n_iter_": int(r["n_iter_"]),
                "converged": r["converged"].strip().lower() == "true",
                "has_convergence_warning": r["has_convergence_warning"].strip().lower() == "true",
                "training_time_sec": float(r["training_time_sec"]),
            })

    with open(base / "per_class_metrics.csv") as f:
        per_class_rows = []
        for r in csv.DictReader(f):
            per_class_rows.append({
                "grade": r["grade"],
                "display": r["display"],
                "ordinal": int(r["ordinal"]),
                "val_precision": float(r["val_precision"]),
                "val_recall": float(r["val_recall"]),
                "val_f1": float(r["val_f1"]),
                "val_support": int(r["val_support"]),
                "test_precision": float(r["test_precision"]),
                "test_recall": float(r["test_recall"]),
                "test_f1": float(r["test_f1"]),
                "test_support": int(r["test_support"]),
                "test_predicted_count": int(r["test_predicted_count"]),
            })

    return {
        "model_name": "M1 — Ingredients-Only TF-IDF + Multinomial Logistic Regression",
        "experiment_id": "E1 / Model 1",
        "split_strategy": "Strategy A (A_conservative)",
        "validation_metrics": val_metrics,
        "test_metrics": test_metrics,
        "hyperparameter_search": hp_rows,
        "per_class_metrics": per_class_rows,
        "training_log": training_log,
    }


def _compact_seed0(s0: dict) -> dict:
    return {k: v for k, v in s0.items() if k != "calibration_spec"}


@app.get("/phase2a/e1-m2")
def phase2a_e1_m2() -> dict:
    import csv

    base = ROOT / "finalyearproj" / "results" / "phase2a" / "e1_m2_labse_coral"
    if not base.exists():
        raise HTTPException(status_code=404, detail="M2 results not found under finalyearproj/results/phase2a/e1_m2_labse_coral")

    with open(base / "metrics" / "m2_validation_metrics.json") as f:
        val_raw = json.load(f)
    with open(base / "metrics" / "m2_test_metrics.json") as f:
        test_raw = json.load(f)
    with open(base / "training_log.json") as f:
        training_log = json.load(f)

    with open(base / "hyperparameter_search" / "m2_validation_results.csv") as f:
        dropout_rows = [
            {
                "dropout": float(r["dropout"]),
                "best_epoch": int(r["best_epoch"]),
                "best_val_loss": float(r["best_val_loss"]),
                "val_coral_macro_f1": float(r["val_coral_macro_f1"]),
                "val_coral_mae": float(r["val_coral_mae"]),
                "val_softmax_macro_f1": float(r["val_softmax_macro_f1"]),
                "val_softmax_mae": float(r["val_softmax_mae"]),
                "selected_w_coral": float(r["selected_w_coral"]),
                "selected_temperature": float(r["selected_temperature"]),
                "val_blend_macro_f1": float(r["val_blend_macro_f1"]),
                "val_blend_mae": float(r["val_blend_mae"]),
                "val_blend_log_loss": float(r["val_blend_log_loss"]),
                "val_blend_exact_acc": float(r["val_blend_exact_acc"]),
                "training_duration_sec": float(r["training_duration_sec"]),
            }
            for r in csv.DictReader(f)
        ]

    with open(base / "hyperparameter_search" / "m2_blend_search.csv") as f:
        blend_rows = [
            {
                "dropout": float(r["dropout"]),
                "w_coral": float(r["w_coral"]),
                "w_softmax": float(r["w_softmax"]),
                "temperature": float(r["temperature"]),
                "val_exact_accuracy": float(r["val_exact_accuracy"]),
                "val_adjacent_accuracy": float(r["val_adjacent_accuracy"]),
                "val_three_tier_accuracy": float(r["val_three_tier_accuracy"]),
                "val_macro_f1": float(r["val_macro_f1"]),
                "val_mae": float(r["val_mae"]),
                "val_qwk": float(r["val_qwk"]),
                "val_log_loss": float(r["val_log_loss"]),
                "val_brier_score": float(r["val_brier_score"]),
                "val_ece": float(r["val_ece"]),
            }
            for r in csv.DictReader(f)
        ]

    with open(base / "per_class_metrics.csv") as f:
        per_class_rows = [
            {
                "variant": r["variant"],
                "grade": r["grade"],
                "display": r["display"],
                "ordinal": int(r["ordinal"]),
                "test_seed0_precision": float(r["test_seed0_precision"]),
                "test_seed0_recall": float(r["test_seed0_recall"]),
                "test_seed0_f1": float(r["test_seed0_f1"]),
                "test_5seed_f1_mean": float(r["test_5seed_f1_mean"]),
                "test_5seed_f1_std": float(r["test_5seed_f1_std"]),
                "support": int(r["support"]),
                "seed0_predicted_count": int(r["seed0_predicted_count"]),
            }
            for r in csv.DictReader(f)
        ]

    per_seed_test = test_raw["blend"]["per_seed"]
    five_seed_runs = []
    for run in training_log.get("five_seed_runs", []):
        s_key = str(run["seed"])
        sd = per_seed_test.get(s_key, {})
        five_seed_runs.append({
            **run,
            "test_blend_acc": float(sd.get("exact_accuracy", 0.0)),
            "test_blend_macro_f1": float(sd.get("macro_f1", 0.0)),
        })

    return {
        "model_name": "M2 — Ingredients-Only Frozen LaBSE + MLP (Dual CORAL + Softmax)",
        "experiment_id": "E1 / Model 2",
        "split_strategy": "Strategy A (A_conservative)",
        "architecture": "768-d Frozen LaBSE (ingredients_normalized, max_seq_length=256) → MLP (768 → 512 → 256, ReLU, Dropout 0.2) → Dual CORAL (w=0.1) + 7-class Softmax (w=0.9), T=1.2377",
        "selected_config": training_log.get("dropout_selection", {}),
        "validation_summary": {
            "coral": val_raw["coral"]["five_seed_summary"],
            "softmax": val_raw["softmax"]["five_seed_summary"],
            "blend": val_raw["blend"]["five_seed_summary"],
            "blend_seed0": _compact_seed0(val_raw["blend"]["seed_0_full"]),
        },
        "test_summary": {
            "coral": test_raw["coral"]["five_seed_summary"],
            "softmax": test_raw["softmax"]["five_seed_summary"],
            "blend": test_raw["blend"]["five_seed_summary"],
            "blend_seed0": _compact_seed0(test_raw["blend"]["seed_0_full"]),
        },
        "dropout_selection": dropout_rows,
        "blend_search": blend_rows,
        "per_class_metrics": per_class_rows,
        "five_seed_runs": five_seed_runs,
        "embedding_manifests": training_log.get("embedding_manifests", {}),
    }


@app.get("/phase2a/e1-m3")
def phase2a_e1_m3() -> dict:
    import csv

    base = ROOT / "finalyearproj" / "results" / "phase2a" / "e1_xgboost_baseline"
    if not base.exists():
        raise HTTPException(
            status_code=404,
            detail="XGBoostBaseline (M3) results not found under finalyearproj/results/phase2a/e1_xgboost_baseline",
        )

    with open(base / "metrics" / "xgb_validation_metrics.json") as f:
        val_raw = json.load(f)
    with open(base / "metrics" / "xgb_test_metrics.json") as f:
        test_raw = json.load(f)
    with open(base / "training_log.json") as f:
        training_log = json.load(f)

    with open(base / "metrics" / "xgb_seed_summary.csv") as f:
        five_seed_runs = [
            {
                "seed": int(r["seed"]),
                "n_estimators": int(r["n_estimators"]),
                "fit_sec": float(r["fit_sec"]),
                "val_inf_sec": float(r["val_inf_sec"]),
                "test_inf_sec": float(r["test_inf_sec"]),
                "val_exact_accuracy": float(r["val_exact_accuracy"]),
                "val_macro_f1": float(r["val_macro_f1"]),
                "test_exact_accuracy": float(r["test_exact_accuracy"]),
                "test_adjacent_accuracy_pm1": float(r["test_adjacent_accuracy_pm1"]),
                "test_three_tier_accuracy": float(r["test_three_tier_accuracy"]),
                "test_macro_f1": float(r["test_macro_f1"]),
                "test_ordinal_mae": float(r["test_ordinal_mae"]),
                "test_qwk": float(r["test_qwk"]),
                "test_multiclass_log_loss": float(r["test_multiclass_log_loss"]),
                "test_ece": float(r["test_ece"]),
            }
            for r in csv.DictReader(f)
        ]

    with open(base / "per_class_metrics.csv") as f:
        per_class_rows = [
            {
                "grade": r["grade"],
                "display": r["display"],
                "ordinal": int(r["ordinal"]),
                "precision": float(r["precision"]),
                "recall": float(r["recall"]),
                "f1": float(r["f1"]),
                "support": int(r["support"]),
                "predicted_count": int(r["predicted_count"]),
            }
            for r in csv.DictReader(f)
        ]

    with open(base / "top30_gain_features.csv") as f:
        top30_features = [
            {
                "rank": int(r["rank"]),
                "feature_index": int(r["feature_index"]),
                "feature_text": r["feature_text"],
                "feature_type": r["feature_type"],
                "gain_importance": float(r["gain_importance"]),
            }
            for r in csv.DictReader(f)
        ]

    s0_test = dict(test_raw["seed_0_full"])
    s0_test["bootstrap_95_ci"] = test_raw["bootstrap_95_cis_seed_0"]

    return {
        "model_name": "M3 — XGBoostBaseline (Ingredients-Only TF-IDF + Multiclass XGBoost)",
        "experiment_id": "E1 / Model 3 (XGBoostBaseline)",
        "split_strategy": "Strategy A (A_conservative)",
        "architecture": "15,000 word (1,2) + 15,000 char_wb (3,5) TF-IDF (30,000 sparse) → XGBClassifier (multi:softprob, max_depth=6, lr=0.08, subsample=0.85, colsample_bytree=0.75, reg_lambda=1.0, min_child_weight=3, hist, n_estimators=200 from Seed-0 early stop)",
        "xgboost_version": training_log.get("environment", {}).get("xgboost", "2.1.4"),
        "seed0_selection": training_log.get("seed0_selection", {}),
        "vectorization": training_log.get("vectorization", {}),
        "timings_sec": training_log.get("timings_sec", {}),
        "peak_rss_mb": training_log.get("peak_rss_mb", 0.0),
        "validation_seed0": val_raw["seed_0_early_stop"],
        "five_seed_summary": test_raw["five_seed_summary"],
        "seed0_test": s0_test,
        "five_seed_runs": five_seed_runs,
        "per_class_metrics": per_class_rows,
        "top30_gain_features": top30_features,
    }


@app.get("/phase2a/e1-m3b")
def phase2a_e1_m3b() -> dict:
    import csv

    base = ROOT / "finalyearproj" / "results" / "phase2a" / "e1_m3b_ordinal_xgboost"
    if not base.exists():
        raise HTTPException(
            status_code=404,
            detail="M3b Ordinal XGBoost results not found under finalyearproj/results/phase2a/e1_m3b_ordinal_xgboost",
        )

    with open(base / "metrics" / "m3b_validation_metrics.json") as f:
        val_raw = json.load(f)
    with open(base / "metrics" / "m3b_test_metrics.json") as f:
        test_raw = json.load(f)
    with open(base / "training_log.json") as f:
        training_log = json.load(f)

    with open(base / "metrics" / "m3b_seed_summary.csv") as f:
        five_seed_runs = [
            {
                "seed": int(r["seed"]),
                "fit_sec": float(r["fit_sec"]),
                "val_inf_sec": float(r["val_inf_sec"]),
                "test_inf_sec": float(r["test_inf_sec"]),
                "val_violation_pct": float(r["val_violation_pct"]),
                "test_violation_pct": float(r["test_violation_pct"]),
                "val_exact_accuracy": float(r["val_exact_accuracy"]),
                "val_macro_f1": float(r["val_macro_f1"]),
                "test_exact_accuracy": float(r["test_exact_accuracy"]),
                "test_adjacent_accuracy_pm1": float(r["test_adjacent_accuracy_pm1"]),
                "test_three_tier_accuracy": float(r["test_three_tier_accuracy"]),
                "test_macro_f1": float(r["test_macro_f1"]),
                "test_ordinal_mae": float(r["test_ordinal_mae"]),
                "test_qwk": float(r["test_qwk"]),
                "test_multiclass_log_loss": float(r["test_multiclass_log_loss"]),
                "test_ece": float(r["test_ece"]),
            }
            for r in csv.DictReader(f)
        ]

    with open(base / "metrics" / "m3b_seed0_threshold_test_metrics.csv") as f:
        threshold_test = [
            {
                "threshold": int(r["threshold"]),
                "name": r["name"],
                "positive_support": int(r["positive_support"]),
                "negative_support": int(r["negative_support"]),
                "positive_rate": float(r["positive_rate"]),
                "accuracy": float(r["accuracy"]),
                "precision": float(r["precision"]),
                "recall": float(r["recall"]),
                "f1": float(r["f1"]),
                "roc_auc": float(r["roc_auc"]),
                "binary_log_loss": float(r["binary_log_loss"]),
            }
            for r in csv.DictReader(f)
        ]

    with open(base / "per_class_metrics.csv") as f:
        per_class_rows = [
            {
                "grade": r["grade"],
                "display": r["display"],
                "ordinal": int(r["ordinal"]),
                "precision": float(r["precision"]),
                "recall": float(r["recall"]),
                "f1": float(r["f1"]),
                "support": int(r["support"]),
                "predicted_count": int(r["predicted_count"]),
            }
            for r in csv.DictReader(f)
        ]

    s0_test = dict(test_raw["seed_0_full"])
    s0_test["bootstrap_95_ci"] = test_raw["bootstrap_95_cis_seed_0"]

    return {
        "model_name": "M3b — Ingredients-Only TF-IDF + Ordinal XGBoost (6 Cumulative Binary Thresholds)",
        "experiment_id": "E1 / Model M3b (Ordinal XGBoost)",
        "split_strategy": "Strategy A (A_conservative)",
        "architecture": "15,000 word (1,2) + 15,000 char_wb (3,5) TF-IDF (30,000 sparse) → 6 binary XGBClassifier (binary:logistic, max_depth=6, lr=0.08, n_estimators=200) + row-wise non-increasing PAVA monotonicity projection",
        "xgboost_version": training_log.get("environment", {}).get("xgboost", "2.1.4"),
        "best_n_estimators_by_threshold": training_log.get("seed0_selection", {}).get("best_n_estimators_by_threshold", [200] * 6),
        "timings_sec": training_log.get("timings_sec", {}),
        "peak_rss_mb": training_log.get("peak_rss_mb", 0.0),
        "validation_seed0": val_raw["seed_0_early_stop"],
        "seed0_monotonicity": test_raw["seed_0_monotonicity"],
        "five_seed_summary": test_raw["five_seed_summary"],
        "seed0_test": s0_test,
        "five_seed_runs": five_seed_runs,
        "threshold_test_metrics": threshold_test,
        "per_class_metrics": per_class_rows,
    }


@app.get("/phase2a/e1-m4")
def phase2a_e1_m4() -> dict:
    import csv

    base = ROOT / "finalyearproj" / "results" / "phase2a" / "e1_m4_labse_softmax"
    if not base.exists():
        raise HTTPException(
            status_code=404,
            detail="M4 results not found under finalyearproj/results/phase2a/e1_m4_labse_softmax",
        )

    with open(base / "metrics" / "m4_validation_metrics.json") as f:
        val_raw = json.load(f)
    with open(base / "metrics" / "m4_test_metrics.json") as f:
        test_raw = json.load(f)
    with open(base / "training_log.json") as f:
        training_log = json.load(f)

    with open(base / "metrics" / "m4_seed_summary.csv") as f:
        five_seed_runs = [
            {
                "seed": int(r["seed"]),
                "dropout": float(r["dropout"]),
                "best_epoch": int(r["best_epoch"]),
                "stopped_epoch": int(r["stopped_epoch"]),
                "best_val_loss": float(r["best_val_loss"]),
                "training_duration_sec": float(r["training_duration_sec"]),
                "test_exact_accuracy": float(r["test_exact_accuracy"]),
                "test_adjacent_accuracy_pm1": float(r["test_adjacent_accuracy_pm1"]),
                "test_three_tier_accuracy": float(r["test_three_tier_accuracy"]),
                "test_macro_f1": float(r["test_macro_f1"]),
                "test_ordinal_mae": float(r["test_ordinal_mae"]),
                "test_qwk": float(r["test_qwk"]),
                "test_multiclass_log_loss": float(r["test_multiclass_log_loss"]),
                "test_ece": float(r["test_ece"]),
            }
            for r in csv.DictReader(f)
        ]

    with open(base / "per_class_metrics.csv") as f:
        per_class_rows = [
            {
                "grade": r["grade"],
                "display": r["display"],
                "ordinal": int(r["ordinal"]),
                "precision": float(r["precision"]),
                "recall": float(r["recall"]),
                "f1": float(r["f1"]),
                "support": int(r["support"]),
                "predicted_count": int(r["predicted_count"]),
            }
            for r in csv.DictReader(f)
        ]

    s0_test = dict(test_raw["seed_0_full"])
    s0_test["bootstrap_95_ci"] = test_raw["bootstrap_95_cis_seed_0"]

    return {
        "model_name": "M4 — Ingredients-Only Frozen LaBSE + MLP (Softmax-Only)",
        "experiment_id": "E1 / Model 4 (LaBSE Softmax-Only)",
        "split_strategy": "Strategy A (A_conservative)",
        "architecture": "768-d Frozen LaBSE (ingredients_normalized, max_seq_length=256) → MLP (768 → 512 → 256, ReLU, Dropout 0.4) → 7-class Softmax (CrossEntropyLoss only)",
        "selected_dropout": training_log.get("dropout_selection", {}).get("selected_dropout", 0.4),
        "timings_sec": training_log.get("timings_sec", {}),
        "peak_rss_mb": training_log.get("peak_rss_mb", 0.0),
        "validation_seed0": val_raw["seed_0_full"],
        "five_seed_summary": test_raw["five_seed_summary"],
        "seed0_test": s0_test,
        "five_seed_runs": five_seed_runs,
        "per_class_metrics": per_class_rows,
    }


@app.get("/phase2a/e1-m5")
def phase2a_e1_m5() -> dict:
    import csv

    base = ROOT / "finalyearproj" / "results" / "phase2a" / "e1_m5_multilingual_mpnet"
    if not base.exists():
        raise HTTPException(
            status_code=404,
            detail="M5 results not found under finalyearproj/results/phase2a/e1_m5_multilingual_mpnet",
        )

    try:
        with open(base / "metrics" / "m5_validation_metrics.json") as f:
            val_raw = json.load(f)
        with open(base / "metrics" / "m5_test_metrics.json") as f:
            test_raw = json.load(f)
        with open(base / "training_log.json") as f:
            training_log = json.load(f)

        with open(base / "metrics" / "m5_seed_summary.csv") as f:
            five_seed_runs = [
                {
                    "seed": int(r["seed"]),
                    "dropout": float(r["dropout"]),
                    "best_epoch": int(r["best_epoch"]),
                    "stopped_epoch": int(r["stopped_epoch"]),
                    "best_val_loss": float(r["best_val_loss"]),
                    "training_duration_sec": float(r["training_duration_sec"]),
                    "test_exact_accuracy": float(r["test_exact_accuracy"]),
                    "test_adjacent_accuracy_pm1": float(r["test_adjacent_accuracy_pm1"]),
                    "test_three_tier_accuracy": float(r["test_three_tier_accuracy"]),
                    "test_macro_f1": float(r["test_macro_f1"]),
                    "test_ordinal_mae": float(r["test_ordinal_mae"]),
                    "test_qwk": float(r["test_qwk"]),
                    "test_multiclass_log_loss": float(r["test_multiclass_log_loss"]),
                    "test_ece": float(r["test_ece"]),
                }
                for r in csv.DictReader(f)
            ]

        with open(base / "per_class_metrics.csv") as f:
            per_class_rows = [
                {
                    "grade": r["grade"],
                    "display": r["display"],
                    "ordinal": int(r["ordinal"]),
                    "precision": float(r["precision"]),
                    "recall": float(r["recall"]),
                    "f1": float(r["f1"]),
                    "support": int(r["support"]),
                    "predicted_count": int(r["predicted_count"]),
                }
                for r in csv.DictReader(f)
            ]
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"Missing M5 artifact: {exc.filename}") from exc
    except (json.JSONDecodeError, KeyError, ValueError) as exc:
        raise HTTPException(status_code=500, detail=f"Malformed M5 metrics artifact: {exc}") from exc

    s0_test = dict(test_raw["seed_0_full"])
    s0_test["bootstrap_95_ci"] = test_raw["bootstrap_95_cis_seed_0"]

    return {
        "model_name": "M5 — Ingredients-Only Multilingual MPNet + MLP (Softmax-Only)",
        "experiment_id": "E1 / Model 5 (Multilingual MPNet Softmax-Only)",
        "split_strategy": "Strategy A (A_conservative)",
        "architecture": "768-d Frozen paraphrase-multilingual-mpnet-base-v2 (ingredients_normalized, max_seq_length=128) → MLP (768 → 512 → 256, ReLU, Dropout 0.4) → 7-class Softmax (CrossEntropyLoss only)",
        "encoder": {
            "model_id": "sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
            "pinned_revision": "4328cf26390c98c5e3c738b4460a05b95f4911f5",
            "tokenizer_class": "XLMRobertaTokenizerFast",
            "max_seq_length": 128,
            "embedding_dim": 768,
            "normalize_embeddings": True,
        },
        "selected_dropout": training_log.get("dropout_selection", {}).get("selected_dropout", 0.4),
        "timings_sec": training_log.get("timings_sec", {}),
        "peak_rss_mb": training_log.get("peak_rss_mb", 0.0),
        "validation_seed0": val_raw["seed_0_full"],
        "five_seed_summary": test_raw["five_seed_summary"],
        "seed0_test": s0_test,
        "five_seed_runs": five_seed_runs,
        "per_class_metrics": per_class_rows,
    }


@app.get("/phase2a/e1-m6a")
def phase2a_e1_m6a() -> dict:
    import csv

    base = ROOT / "finalyearproj" / "results" / "phase2a" / "e1_m6a_ingredient_aware_labse"
    if not base.exists():
        raise HTTPException(
            status_code=404,
            detail="M6a results not found under finalyearproj/results/phase2a/e1_m6a_ingredient_aware_labse",
        )

    with open(base / "metrics" / "m6a_summary.json") as f:
        summary = json.load(f)
    with open(base / "metrics" / "m6a_final_seed_summary.csv") as f:
        five_seed_runs = [
            {
                "seed": int(r["seed"]),
                "best_epoch": int(r["best_epoch"]),
                "fit_sec": float(r["fit_sec"]),
                "test_exact_accuracy": float(r["test_exact_accuracy"]),
                "test_adjacent_accuracy_pm1": float(r["test_adjacent_accuracy_pm1"]),
                "test_three_tier_accuracy": float(r["test_three_tier_accuracy"]),
                "test_macro_f1": float(r["test_macro_f1"]),
                "test_weighted_f1": float(r["test_weighted_f1"]),
                "test_ordinal_mae": float(r["test_ordinal_mae"]),
                "test_qwk": float(r["test_qwk"]),
                "test_multiclass_log_loss": float(r["test_multiclass_log_loss"]),
                "test_ece": float(r["test_ece"]),
            }
            for r in csv.DictReader(f)
        ]
    with open(base / "per_class_metrics.csv") as f:
        per_class_rows = [
            {
                "grade": r["grade"],
                "display": r["display"],
                "ordinal": int(r["ordinal"]),
                "precision": float(r["precision"]),
                "recall": float(r["recall"]),
                "f1": float(r["f1"]),
                "support": int(r["support"]),
                "predicted_count": int(r["predicted_count"]),
            }
            for r in csv.DictReader(f)
        ]

    s0_test = dict(summary["seed_0_test"])
    s0_test["bootstrap_95_ci"] = summary["bootstrap_95_cis_seed_0"]
    return {
        "model_name": "M6a — Ingredient-Aware LaBSE Hybrid (Full-List + 1/i Position-Weighted Pooling)",
        "experiment_id": "E1 / Model M6a (M6-F Selected)",
        "split_strategy": "Strategy A (A_conservative)",
        "selected_config": summary["selected_config"],
        "best_pooling_variant": summary["best_pooling_variant"],
        "m4_reproduction": summary["m4_reproduction"],
        "ablation_validation_3seed": summary["ablation_validation_3seed"],
        "five_seed_summary": summary["five_seed_summary"],
        "seed0_test": s0_test,
        "five_seed_runs": five_seed_runs,
        "per_class_metrics": per_class_rows,
        "paired_vs_m4": summary["paired_vs_m4"],
        "organic_cue_analysis": summary["organic_cue_analysis"],
        "permutation_importance_val": summary["permutation_importance_val"],
        "timings_sec": summary["timings_sec"],
        "peak_rss_mb": summary["peak_rss_mb"],
    }


@app.get("/phase2a/e1-m6b")
def phase2a_e1_m6b() -> dict:
    import csv

    base = ROOT / "finalyearproj" / "results" / "phase2a" / "e1_m6b_ingredient_enhancements"
    if not base.exists():
        raise HTTPException(
            status_code=404,
            detail="M6b results not found under finalyearproj/results/phase2a/e1_m6b_ingredient_enhancements",
        )

    with open(base / "m6b_summary.json") as f:
        summary = json.load(f)
    with open(base / "final_model" / "m6b_final_seed_summary.csv") as f:
        five_seed_runs = [
            {
                "seed": int(r["seed"]),
                "best_epoch": int(r["best_epoch"]),
                "fit_sec": float(r["fit_sec"]),
                "test_exact_accuracy": float(r["test_exact_accuracy"]),
                "test_adjacent_accuracy_pm1": float(r["test_adjacent_accuracy_pm1"]),
                "test_three_tier_accuracy": float(r["test_three_tier_accuracy"]),
                "test_macro_f1": float(r["test_macro_f1"]),
                "test_weighted_f1": float(r["test_weighted_f1"]),
                "test_ordinal_mae": float(r["test_ordinal_mae"]),
                "test_qwk": float(r["test_qwk"]),
                "test_multiclass_log_loss": float(r["test_multiclass_log_loss"]),
                "test_ece": float(r["test_ece"]),
            }
            for r in csv.DictReader(f)
        ]

    s0_test = dict(summary["seed_0_test"])
    s0_test["bootstrap_95_ci"] = summary["bootstrap_95_cis_seed_0"]
    per_class_rows = [
        {"grade": g, **d}
        for g, d in s0_test["per_class"].items()
    ]
    return {
        "model_name": "M6b — Ingredient-Aware LaBSE + Word/Char TF-IDF SVD-256 (M6b-E Selected)",
        "experiment_id": "E1 / Model M6b (M6b-E Winner)",
        "split_strategy": "Strategy A (A_conservative)",
        "selected_config": summary["selection_rule"]["selected_code"],
        "ablation_validation_3seed": summary["ablation_validation_3seed"],
        "five_seed_summary": summary["five_seed_summary"],
        "seed0_test": s0_test,
        "five_seed_runs": five_seed_runs,
        "per_class_metrics": per_class_rows,
        "paired_vs_m4": summary["paired_vs_m4"],
        "paired_vs_m6a": summary["paired_vs_m6a"],
        "subgroup_analysis": summary["subgroup_analysis"],
        "permutation_importance": summary["permutation_importance"],
        "tfidf_svd": summary["tfidf_svd"],
        "clustering": summary["clustering"],
        "compaction": summary["compaction"]["stats"],
        "timings_sec": summary["timings_sec"],
        "peak_rss_mb": summary["peak_rss_mb"],
    }


_E1_WINNER_CACHE: Optional[Dict[str, Any]] = None


class E1PredictRequest(BaseModel):
    ingredients: str = Field(..., min_length=1)


def _get_e1_winner_bundle() -> Dict[str, Any]:
    global _E1_WINNER_CACHE
    if _E1_WINNER_CACHE is not None:
        return _E1_WINNER_CACHE

    import importlib.util
    import joblib
    import numpy as np
    import torch
    import torch.nn as nn

    feat_path = ROOT / "finalyearproj" / "src" / "models" / "m6a_ingredient_features.py"
    spec = importlib.util.spec_from_file_location("m6a_ingredient_features", feat_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {feat_path}")
    feat_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(feat_mod)

    class _M6bHybridMLP(nn.Module):
        def __init__(self, in_dim: int = 1792, dropout: float = 0.4, num_classes: int = 7) -> None:
            super().__init__()
            self.trunk = nn.Sequential(
                nn.Linear(in_dim, 512),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(512, 256),
                nn.ReLU(),
                nn.Dropout(dropout),
            )
            self.classifier = nn.Linear(256, num_classes)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.classifier(self.trunk(x))

    m6b_dir = ROOT / "finalyearproj" / "results" / "phase2a" / "e1_m6b_ingredient_enhancements"
    word_vec = joblib.load(m6b_dir / "tfidf" / "word_tfidf_1_3.joblib")
    char_vec = joblib.load(m6b_dir / "tfidf" / "char_tfidf_3_5.joblib")
    svd_both = joblib.load(m6b_dir / "tfidf" / "svd_both_256.joblib")

    from eco_predict import get_sentence_encoder

    encoder = get_sentence_encoder("sentence-transformers/LaBSE")
    encoder.max_seq_length = 256

    models: List[nn.Module] = []
    for seed in range(5):
        ckpt = m6b_dir / "final_model" / "checkpoints" / f"seed_{seed}.pt"
        if ckpt.exists():
            m = _M6bHybridMLP(in_dim=1792, dropout=0.4, num_classes=7)
            state = torch.load(ckpt, map_location="cpu")
            m.load_state_dict(state)
            m.eval()
            models.append(m)

    if not models:
        raise HTTPException(status_code=500, detail="No trained M6b checkpoints found.")

    _E1_WINNER_CACHE = {
        "encoder": encoder,
        "word_vec": word_vec,
        "char_vec": char_vec,
        "svd_both": svd_both,
        "models": models,
        "parse_ingredients": feat_mod.parse_ingredients,
        "pool_position_weighted": feat_mod.pool_position_weighted,
        "np": np,
    }
    return _E1_WINNER_CACHE


def _e1_predict_probs(bundle: Dict[str, Any], text: str) -> tuple[Dict[str, float], List[Dict[str, Any]]]:
    import torch
    import torch.nn.functional as F
    from scipy.sparse import hstack

    np = bundle["np"]
    encoder = bundle["encoder"]
    items, _fallback = bundle["parse_ingredients"](text)

    to_encode = [text] + list(items)
    embs = encoder.encode(
        to_encode,
        show_progress_bar=False,
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype(np.float32)

    full_emb = embs[0]
    if len(items) > 0:
        pos_emb = bundle["pool_position_weighted"](embs[1:])
        raw_weights = [1.0 / (idx + 1) for idx in range(len(items))]
        w_sum = sum(raw_weights)
        parsed_meta = [
            {
                "rank": idx + 1,
                "ingredient": item,
                "position_weight": round(raw_weights[idx] / w_sum, 4),
            }
            for idx, item in enumerate(items)
        ]
    else:
        pos_emb = np.zeros(768, dtype=np.float32)
        parsed_meta = []

    Xw = bundle["word_vec"].transform([text])
    Xc = bundle["char_vec"].transform([text])
    X_svd = bundle["svd_both"].transform(hstack([Xw, Xc], format="csr")).astype(np.float32)[0]

    X = np.concatenate([full_emb, pos_emb, X_svd], axis=0).astype(np.float32)
    xt = torch.from_numpy(X).unsqueeze(0)

    probs_sum = np.zeros(7, dtype=np.float64)
    with torch.no_grad():
        for m in bundle["models"]:
            p = F.softmax(m(xt), dim=-1)[0].cpu().numpy()
            probs_sum += p
    avg_probs = probs_sum / len(bundle["models"])

    grades = ["A+", "A", "B", "C", "D", "E", "F"]
    prob_map = {g: round(float(avg_probs[i]), 4) for i, g in enumerate(grades)}
    return prob_map, parsed_meta


@app.post("/phase2a/e1-predict")
def phase2a_e1_predict(req: E1PredictRequest) -> dict:
    """Predict 7-class Eco-Grade strictly from ingredients using the winning E1 model."""
    text = req.ingredients.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Ingredients text cannot be empty.")

    bundle = _get_e1_winner_bundle()
    probs, parsed_meta = _e1_predict_probs(bundle, text)

    grades = ["A+", "A", "B", "C", "D", "E", "F"]
    top_grade = max(grades, key=lambda g: probs[g])
    confidence = probs[top_grade]
    tier = "good" if top_grade in ("A+", "A", "B") else ("mid" if top_grade in ("C", "D") else "bad")
    tier_label = "Good (A+ / A / B)" if tier == "good" else ("Mid (C / D)" if tier == "mid" else "Bad (E / F)")

    # Leave-one-out ingredient impact (ingredients-only, up to 10 items)
    leave_one_out: List[Dict[str, Any]] = []
    items = [p["ingredient"] for p in parsed_meta]
    base_rank = grades.index(top_grade)
    if len(items) >= 2:
        for idx, item in enumerate(items[:10]):
            reduced = ", ".join(items[:idx] + items[idx + 1 :])
            alt_probs, _ = _e1_predict_probs(bundle, reduced)
            alt_grade = max(grades, key=lambda g: alt_probs[g])
            alt_rank = grades.index(alt_grade)
            # Positive step means grade got greener (lower ordinal index = better grade)
            grade_shift = base_rank - alt_rank
            leave_one_out.append({
                "rank": idx + 1,
                "ingredient": item,
                "position_weight": parsed_meta[idx]["position_weight"],
                "grade_if_removed": alt_grade,
                "confidence_if_removed": alt_probs[alt_grade],
                "grade_shift": grade_shift,
                "prob_delta_current": round(alt_probs[top_grade] - probs[top_grade], 4),
            })

    return {
        "model_name": "LaBSE + TF-IDF SVD (Unified · 5-Seed Ensemble)",
        "input_policy": "ingredients_normalized only (no packaging, category, nutrition, or origin metadata)",
        "grade": top_grade,
        "confidence": confidence,
        "tier": tier,
        "tier_label": tier_label,
        "probabilities": probs,
        "parsed_ingredients": parsed_meta,
        "leave_one_out": leave_one_out,
    }


@app.get("/phase2a/e2-m1")
def phase2a_e2_m1() -> dict:
    p = ROOT / "finalyearproj" / "results" / "phase2a" / "e2_m1_product_tfidf_logreg" / "e2_m1_summary.json"
    if not p.exists():
        raise HTTPException(
            status_code=404,
            detail="E2 M1 results not found under finalyearproj/results/phase2a/e2_m1_product_tfidf_logreg",
        )
    with open(p) as f:
        return json.load(f)


@app.get("/phase2a/e2-m2")
def phase2a_e2_m2() -> dict:
    p = ROOT / "finalyearproj" / "results" / "phase2a" / "e2_m2_product_tfidf_xgboost" / "e2_m2_summary.json"
    if not p.exists():
        raise HTTPException(
            status_code=404,
            detail="E2 M2 results not found under finalyearproj/results/phase2a/e2_m2_product_tfidf_xgboost",
        )
    with open(p) as f:
        return json.load(f)


@app.get("/phase2a/e2-m3")
def phase2a_e2_m3() -> dict:
    p = ROOT / "finalyearproj" / "results" / "phase2a" / "e2_m3_product_labse_coral_softmax" / "e2_m3_summary.json"
    if not p.exists():
        raise HTTPException(
            status_code=404,
            detail="E2 M3 results not found under finalyearproj/results/phase2a/e2_m3_product_labse_coral_softmax",
        )
    with open(p) as f:
        return json.load(f)


@app.get("/phase2a/e2-m4")
def phase2a_e2_m4() -> dict:
    p = ROOT / "finalyearproj" / "results" / "phase2a" / "e2_m4_product_labse_tfidf_svd" / "e2_m4_summary.json"
    if not p.exists():
        raise HTTPException(
            status_code=404,
            detail="E2 M4 results not found under finalyearproj/results/phase2a/e2_m4_product_labse_tfidf_svd",
        )
    with open(p) as f:
        return json.load(f)


@app.get("/phase2a/e2-m5")
def phase2a_e2_m5() -> dict:
    p = ROOT / "finalyearproj" / "results" / "phase2a" / "e2_m5_product_multilingual_mpnet" / "e2_m5_summary.json"
    if not p.exists():
        raise HTTPException(
            status_code=404,
            detail="E2 M5 results not found under finalyearproj/results/phase2a/e2_m5_product_multilingual_mpnet",
        )
    with open(p) as f:
        return json.load(f)


@app.get("/phase2a/e3-m1")
def phase2a_e3_m1() -> dict:
    from api.accuracy_explorer import load_e3_m1_payload

    try:
        return load_e3_m1_payload(ROOT)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/phase2a/e3-m2")
def phase2a_e3_m2() -> dict:
    p = ROOT / "finalyearproj" / "results" / "phase2a" / "e3_m2_combined_tfidf_xgboost" / "e3_m2_summary.json"
    if not p.exists():
        raise HTTPException(
            status_code=404,
            detail="E3 M2 results not found under finalyearproj/results/phase2a/e3_m2_combined_tfidf_xgboost",
        )
    with open(p) as f:
        return json.load(f)


@app.get("/phase2a/e3-m3")
def phase2a_e3_m3() -> dict:
    p = ROOT / "finalyearproj" / "results" / "phase2a" / "e3_m3_combined_labse_dual_mlp" / "e3_m3_summary.json"
    if not p.exists():
        raise HTTPException(
            status_code=404,
            detail="E3 M3 results not found under finalyearproj/results/phase2a/e3_m3_combined_labse_dual_mlp",
        )
    with open(p) as f:
        return json.load(f)


@app.get("/phase2a/e3-m4")
def phase2a_e3_m4() -> dict:
    p = ROOT / "finalyearproj" / "results" / "phase2a" / "e3_m4_labse_ingredient_pooling_tfidf_svd_mlp" / "e3_m4_summary.json"
    if not p.exists():
        raise HTTPException(
            status_code=404,
            detail="E3 M4 results not found under finalyearproj/results/phase2a/e3_m4_labse_ingredient_pooling_tfidf_svd_mlp",
        )
    with open(p) as f:
        return json.load(f)


@app.get("/phase2a/e3-m5")
def phase2a_e3_m5() -> dict:
    p = ROOT / "finalyearproj" / "results" / "phase2a" / "e3_m5_combined_mpnet_softmax_mlp" / "e3_m5_summary.json"
    if not p.exists():
        raise HTTPException(
            status_code=404,
            detail="E3 M5 results not found under finalyearproj/results/phase2a/e3_m5_combined_mpnet_softmax_mlp",
        )
    with open(p) as f:
        return json.load(f)


@app.get("/phase2a/e1-e3-accuracy-explorer")
def phase2a_e1_e3_accuracy_explorer() -> dict:
    from api.accuracy_explorer import load_e1_e3_accuracy_explorer

    return load_e1_e3_accuracy_explorer(ROOT)
