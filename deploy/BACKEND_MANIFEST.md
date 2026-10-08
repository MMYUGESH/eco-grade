# Backend deploy manifest (Hugging Face / Docker)

Minimum layout for the **v3 investor demo** API (`uvicorn api.main:app`).

## Python entrypoints and modules

- `api/main.py`
- `eco_predict.py`, `eco_predict_v2.py`, `eco_predict_v3.py`, `eco_predict_labse_v3.py`
- `labse_coral_v3_core.py`, `labse_ingredient_encoding.py`
- `prepare_mtl_dataset.py`, `train_stage2_xgboost.py`, `train_stage2_xgboost_v2.py`, `train_stage2_xgboost_v3.py`

## Model weights (small `.pkl` only — do not ship `models/deberta_*`)

| File | Role |
|------|------|
| `models/stage1_category_mlp.pkl` | Stage 1 (ingredients) |
| `models/stage1_product_name_mlp.pkl` | Stage 1 (product name) |
| `models/stage2_labse_coral_v3_hybrid.pkl` | Production LaBSE + CORAL (preferred) |
| `models/stage2_labse_coral_v3.pkl` | LaBSE fallback if hybrid missing |
| `models/stage2_labse_product_name_v3.pkl` | Product-name LaBSE v3 |
| `models/stage2_xgboost_eco_v3.pkl` | XGBoost v3 comparison endpoint |
| `models/ingredient_kmeans.pkl` | Stage 1 clustering support |

## Data JSON (versioned in git)

- `data/z_stats.json`, `data/z_stats_v3.json`, `data/cluster_names.json`, `data/ingredient_cluster_config.json`, and related `data/*.json` maps

## Results JSON (stats endpoints)

- `results/v3/comparison_summary.json`
- `results/v3/labse_coral_v3_hybrid_results.json`
- `results/stage2_xgboost_results_v3.json`
- Other paths referenced in `api/main.py` under `results/`

## Exclude from images / GitHub

- `models/deberta_*` and other large checkpoints
- `data/mtl_v*/**/*.csv` and raw Open Food Facts exports
- `eco-score-dashboard/node_modules`, `dist/`

Build with root `Dockerfile` and `.dockerignore`.
