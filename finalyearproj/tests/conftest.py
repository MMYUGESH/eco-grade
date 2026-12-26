"""Pytest configuration and shared fixtures for finalyearproj Phase 1 validation."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJ_DIR = Path(__file__).resolve().parents[1]
SRC_DATA_DIR = PROJ_DIR / "src" / "data"

for p in (str(PROJ_DIR), str(SRC_DATA_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from src.data.feature_pipeline import load_config  # noqa: E402


@pytest.fixture(scope="session")
def proj_dir() -> Path:
    return PROJ_DIR


@pytest.fixture(scope="session")
def config() -> dict:
    return load_config(PROJ_DIR / "configs" / "experiment_config.yaml")
