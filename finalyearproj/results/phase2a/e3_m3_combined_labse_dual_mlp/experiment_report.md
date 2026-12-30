# E3 M3 — Combined Name + Ingredients LaBSE Dual CORAL/Softmax MLP (5/5 Seeds)

- **Status:** `completed` | Device: `cpu` | Total runtime: `87.31s` | Peak RSS: `1323.0 MB`
- **Embeddings:** Reused verified LaBSE caches (`[name_768 | ing_768]` = `1,536-d`, `max_seq_length=256` for both fields)
- **Selected Dropout:** `0.4` | Per-seed `(w_coral, T)`: seed0=(0.1, 1.2384), seed1=(0.0, 1.2810), seed2=(0.1, 1.1723), seed3=(0.0, 1.1513), seed4=(0.0, 1.2667)
- **Ensemble Blend Full Test (`6,826`):** Exact Acc `52.02%` (95% CI `[50.75%, 53.25%]`), Adj ±1 `90.17%`, 3-Tier `78.82%`, Macro-F1 `0.5289`, QWK `0.8339`, MAE `0.6012`, ECE `0.0432`
- **Canonical Unseen (`4,650`) / Seen+Empty (`2,176`):** `49.53%` vs `57.35%`
