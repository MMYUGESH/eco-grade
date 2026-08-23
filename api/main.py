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
    path = ROOT / "results" / "comparison_summary.json"
    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail="Run compare_models.py first to generate comparison_summary.json",
        )
    with open(path) as f:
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
