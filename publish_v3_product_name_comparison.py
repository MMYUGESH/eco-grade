#!/usr/bin/env python3
"""Publish v3 product-name comparison JSON for the /v3 studio UI."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

SRC = Path("results/review2/product_name/comparison_summary.json")
DST = Path("results/v3/product_name_comparison.json")


def main() -> None:
    if not SRC.exists():
        raise SystemExit(f"Missing {SRC} — run compare_all_models_product_name_v3.py first")
    DST.parent.mkdir(parents=True, exist_ok=True)
    data = json.loads(SRC.read_text())
    data["published_for"] = "v3_studio"
    DST.write_text(json.dumps(data, indent=2))
    print(f"Published {DST}")


if __name__ == "__main__":
    main()
