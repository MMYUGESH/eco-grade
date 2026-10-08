# Stage 2 v3 Experiment — Word Trigrams + Ingredient Count

## What v3 Adds (on top of v2)

### 1. Word Trigrams (1,3)
- **Changed**: `ngram_range=(1, 2)` → `ngram_range=(1, 3)`
- **Why**: Captures longer meaningful phrases like:
  - "palm kernel oil" (specific and worse than generic palm oil)
  - "fair trade certified"
  - "organic whole grain"
  - "ultra processed food"
- **Vocab size**: Increased from ~80k to ~100k features

### 2. Ingredient Count Feature
- **New feature**: `ingredient_count_zscore`
- **Why**: Processing level signal — more ingredients often correlates with lower eco-scores
- **How**: Count distinct ingredients after parsing, z-score normalize

## Files Created/Modified

### New Files
- `prepare_mtl_dataset_v3.py` — Adds ingredient_count to data/mtl_v2
- `train_stage2_xgboost_v3.py` — Trains v3 model with trigrams + ingredient count
- `eco_predict_v3.py` — V3 inference
- `predict_v3.py` — CLI for v3 predictions

### Modified Files
- `api/main.py` — Added `/v3/*` endpoints

### Data Artifacts
- `data/mtl_v3/` — Dataset with ingredient_count column
- `data/z_stats_v3.json` — Z-score stats including ingredient_count
- `models/stage2_xgboost_eco_v3.pkl` — Trained v3 model
- `results/stage2_xgboost_results_v3.json` — Results and metrics
- `plots/confusion_matrix_v3.png` — 5-class confusion matrix
- `plots/confusion_matrix_3tier_v3.png` — 3-tier confusion matrix

## How to Run

### 1. Prepare Dataset
```bash
python3 prepare_mtl_dataset_v3.py
```

### 2. Train Model
```bash
python3 train_stage2_xgboost_v3.py
```

### 3. Test Prediction
```bash
python3 predict_v3.py --ingredients "water, palm kernel oil, sugar, emulsifier, artificial flavoring" --packaging "plastic"
```

### 4. View in Frontend
Start the API and frontend:
```bash
cd api && uvicorn main:app --reload --port 8000
cd eco-score-dashboard && npm run dev
```
Navigate to `/v3` route in the dashboard.

## API Endpoints

| Endpoint | Description |
|----------|-------------|
| `GET /v3/health` | Check v3 model status |
| `GET /v3/stats/results` | Get v3 training results |
| `POST /v3/predict` | Predict with v3 model |
| `POST /v3/explain` | Get explanation with ingredient attributions |

## Comparison with v1/v2

| Version | 5-class Accuracy | Adjacent Accuracy | Key Features |
|---------|------------------|-------------------|--------------|
| v1 | 59.82% | 90.74% | TF-IDF bigrams + structured |
| v2 | 61.02% | 91.20% | + 3 nutrition cols + ensemble + hierarchical |
| v3 | TBD | TBD | + trigrams + ingredient count |

## Reverting

To go back to v2, simply don't use the v3 endpoints. All v1 and v2 files are untouched.

Delete v3 artifacts:
```bash
rm -rf data/mtl_v3 data/z_stats_v3.json
rm models/stage2_xgboost_eco_v3.pkl
rm results/stage2_xgboost_results_v3.json
rm plots/confusion_matrix*_v3.png
```
