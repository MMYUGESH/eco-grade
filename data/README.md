# Data layout

Small JSON artifacts in this folder (category maps, z-stats, preprocessing stats) are versioned for reproducibility.

**CSV train/val/test splits** under `mtl/`, `mtl_v2/`, `mtl_v3/`, `product_name_mtl/`, and `product_name_mtl_v3/` are not in git (large). Regenerate with:

```bash
python prepare_mtl_dataset_v2.py   # if starting from local data/mtl
python prepare_mtl_dataset_v3.py
python prepare_product_name_dataset_v3.py
```

Raw Open Food Facts exports belong at the repo root and are listed in `.gitignore`.
