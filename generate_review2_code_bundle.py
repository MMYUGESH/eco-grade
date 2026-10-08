#!/usr/bin/env python3
"""
Merge backend-only Eco-Score source into one Python file for staff submission.

Output: review2/Eco_Score_Backend_Complete.py

Pipeline order: preprocess → dataset prep → Stage 1/2 training → benchmark/results → inference → API.
This file is for code review / submission; run the original per-module scripts from the repo root.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "review2" / "Eco_Score_Backend_Complete.py"

# End-to-end backend (no frontend dashboard)
BACKEND_PIPELINE_ORDER = [
    "preprocess_eco_score.py",
    "split_dataset.py",
    "prepare_mtl_dataset.py",
    "build_ingredient_clusters.py",
    "prepare_mtl_dataset_v2.py",
    "prepare_mtl_dataset_v3.py",
    "train_stage1_category.py",
    "train_stage2_xgboost.py",
    "train_stage2_xgboost_v2.py",
    "train_stage2_xgboost_v3.py",
    "labse_coral_v3_core.py",
    "labse_ingredient_encoding.py",
    "train_labse_hybrid_v3.py",
    "compare_all_models_v3.py",
    "rebuild_v3_comparison.py",
    "eco_predict.py",
    "eco_predict_v3.py",
    "eco_predict_labse_v3.py",
    "predict_v3.py",
    "explain_ingredients.py",
    "ingredient_importance.py",
    "api/main.py",
]

def section_header(path: str) -> str:
    bar = "# " + "=" * 78
    return f"{bar}\n# SOURCE MODULE: {path}\n{bar}"


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def disable_main_guard(content: str, rel: str) -> str:
    """Prevent every script block from running if someone executes the merged file."""
    needle = 'if __name__ == "__main__":'
    repl = (
        f'if False:  # bundled submission — run `{rel}` from repo root instead\n'
        f'# if __name__ == "__main__":'
    )
    return content.replace(needle, repl)


def requirements_comment() -> str:
    req = ROOT / "api" / "requirements.txt"
    if not req.exists():
        return ""
    lines = read_text(req).strip().splitlines()
    body = "\n".join(f"#   {line}" for line in lines if line.strip())
    return (
        "# Python dependencies (api/requirements.txt + ML stack used in training):\n"
        f"{body}\n"
        "#   torch, sentence-transformers, xgboost, scikit-learn, pandas, numpy,\n"
        "#   joblib, matplotlib, scipy, tqdm, pydantic\n"
    )


def main() -> None:
    missing = [p for p in BACKEND_PIPELINE_ORDER if not (ROOT / p).exists()]
    if missing:
        raise SystemExit("Missing files:\n" + "\n".join(missing))

    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    header = f'''"""
Eco-Score Prediction — Backend source (single-file submission bundle)
====================================================================
Generated: {generated}

Contains {len(BACKEND_PIPELINE_ORDER)} modules concatenated in pipeline order:

  1. Data preprocessing (Open Food Facts → cleaned CSV)
  2. MTL dataset preparation (v1 → v2 → v3 features)
  3. Ingredient clustering for Stage 1
  4. Stage 1 training (MPNet + MLP → 30 food clusters)
  5. Stage 2 training (XGBoost v3 + LaBSE+CORAL hybrid v3)
  6. Four-model benchmark, metrics JSON, comparison plots
  7. Inference CLIs and FastAPI backend (/v3 predict & results)

NOT included: trained models (*.pkl), CSV datasets, plots, React dashboard.

To execute the pipeline, use the separate .py files in the project root
(not this merged file — imports between modules expect separate files).

{requirements_comment().rstrip()}
"""
'''

    parts: list[str] = [header.rstrip(), ""]
    total_lines = 0

    for rel in BACKEND_PIPELINE_ORDER:
        path = ROOT / rel
        content = disable_main_guard(read_text(path), rel)
        parts.append(section_header(rel))
        parts.append(content.rstrip("\n"))
        parts.append("")
        total_lines += content.count("\n") + 1

    parts.append(f"# End of backend bundle — ~{total_lines} lines from {len(BACKEND_PIPELINE_ORDER)} modules")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(parts) + "\n", encoding="utf-8")
    size_kb = OUT.stat().st_size / 1024
    print(f"Wrote {OUT} ({len(BACKEND_PIPELINE_ORDER)} modules, ~{total_lines} lines, {size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
