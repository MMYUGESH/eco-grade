# E3 M2 — Combined Name + Ingredients TF-IDF Multiclass XGBoost (5-seed probability ensemble (5 of 5))

- **Status:** `completed` (`5/5` seeds completed; `completed_all_5_seeds`)
- **Runtime:** `1666.7s` total (`nthread=12`, peak RSS `570.5 MB`)
- **C1 Features:** `60,000` (`name_word=15,000`, `name_char=15,000`, `ingredient_word=15,000`, `ingredient_char=15,000`)
- **Full Test (6,826):** Exact Acc `53.18%` (95% CI `[51.99%, 54.32%]`), Adj ±1 `86.76%`, 3-Tier `78.32%`, Macro-F1 `0.5385`, QWK `0.7928`, MAE `0.6550`
- **Canonical Seen+Empty (2,176) / Unseen (4,650):** `57.03%` (`1241`) vs `51.38%` (`2389`)
