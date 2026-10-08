# Stage 2 v2 — Isolated Experiment

This pipeline is **fully separate** from the production v1 flow. Nothing here overwrites v1 artifacts.

## What v2 adds

| Area | v1 | v2 |
|------|----|----|
| Dataset | `data/mtl/` | `data/mtl_v2/` (same rows + 3 nutrition cols) |
| Z-stats | `data/z_stats.json` | `data/z_stats_v2.json` |
| Model | `models/stage2_xgboost_eco.pkl` | `models/stage2_xgboost_eco_v2.pkl` |
| Results | `results/stage2_xgboost_results.json` | `results/stage2_xgboost_results_v2.json` |
| Predictor | `eco_predict.py` → `EcoPredictor` | `eco_predict_v2.py` → `EcoPredictorV2` |
| API default | unchanged (`/predict` uses v1) | optional — not wired unless you choose |

### New nutrition features (z-scored like existing 4)
- `sugars_100g`
- `fiber_100g`
- `fruits-vegetables-legumes_100g`

### Phase 3 model improvements
1. **3-way ensemble** — CORAL + multiclass XGB + alternate XGB (different hyperparameters)
2. **Hierarchical refinement** — tier classifier + A/B head + D/E head
3. **Temperature scaling** — calibrates probabilities on validation set
4. **Abstain flag** — `low_confidence=True` when top-2 grade margin < 0.15 (still returns best grade)

## Frontend (v2 route)

Open the dashboard and navigate to **`/v2`** (e.g. `http://localhost:5173/v2`).

- Uses API routes: `GET /v2/stats/results`, `POST /v2/predict`, `POST /v2/explain`
- Main studio at `/` still uses v1 model unchanged
- Header pill: **/v2 (Experiment)**

Restart API after code changes:
```bash
python3 -m uvicorn api.main:app --reload --port 8000
```


```bash
# 1) Build v2 dataset (augments existing mtl splits — does NOT modify data/mtl)
python3 prepare_mtl_dataset_v2.py

# 2) Train v2 model (~30-40 min)
python3 train_stage2_xgboost_v2.py

# 3) Predict with v2
python3 predict_v2.py --ingredients "water, sugar, cocoa" --packaging "plastic" --json
```

## Results (first run)

| Metric | v1 | v2 | Delta |
|--------|----|----|-------|
| Test accuracy | 59.82% | **61.02%** | +1.20 pp |
| Adjacent accuracy | 90.74% | 91.20% | +0.46 pp |
| 3-tier accuracy | 75.16% | 75.44% | +0.28 pp |
| Low-confidence rate | — | 24.7% (1236 products) | new |

v2 improves but does **not** reach 70% yet. Safe to keep experimenting in v2 without touching v1.

## Revert / discard v2

Delete only these paths — v1 is untouched:

```bash
rm -rf data/mtl_v2
rm -f data/z_stats_v2.json
rm -f models/stage2_xgboost_eco_v2.pkl
rm -f results/stage2_xgboost_results_v2.json
rm -f plots/confusion_matrix_v2.png plots/confusion_matrix_3tier_v2.png
rm -f prepare_mtl_dataset_v2.py train_stage2_xgboost_v2.py eco_predict_v2.py predict_v2.py
rm -f STAGE2_V2_CHANGELOG.md
```

## Files added (safe list)

- `prepare_mtl_dataset_v2.py`
- `train_stage2_xgboost_v2.py`
- `eco_predict_v2.py`
- `predict_v2.py`
- `STAGE2_V2_CHANGELOG.md` (this file)

## Low-confidence behaviour

v2 **always returns a grade**. When `low_confidence=True`:
- The model is unsure between the top two grades (margin < 0.15)
- `runner_up_grade` shows the second choice
- Your app can show a warning, use 3-tier output, or queue for review
- It does **not** skip prediction

## Promote v2 to production (only if results are better)

Manual steps — not automated:
1. Back up v1 model/results
2. Point `EcoPredictor` default path to v2 bundle **or** swap file names
3. Update API to expose `low_confidence` field
4. Re-run dashboard comparison

Until then, keep using `EcoPredictor()` / existing API for demos.
