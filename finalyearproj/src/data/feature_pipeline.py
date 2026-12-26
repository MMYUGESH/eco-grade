"""Explicit feature allow-list enforcement and provenance isolation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

import pandas as pd
import yaml

BASE_DIR = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = BASE_DIR / "configs" / "experiment_config.yaml"


class FeatureLeakageError(ValueError):
    """Raised whenever an excluded, target, identifier, provenance, or unknown column enters features."""


def load_config(config_path: Path | str | None = None) -> dict[str, Any]:
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    with open(path) as f:
        return yaml.safe_load(f)


class FeatureAllowList:
    """Central feature allow-list and leakage guard backed by experiment_config.yaml."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config = config if config is not None else load_config()
        self.target_col = str(self.config["target"]["column"])
        self.ordinal_col = str(self.config["target"]["ordinal_column"])
        self.excluded_features = set(self.config["excluded_features"].keys())
        self.identifiers_and_grouping = set(self.config["identifiers_and_grouping"])
        self.provenance_only = set(self.config["provenance_only_columns"])
        self.non_feature_derived = set(self.config["non_feature_derived_columns"])
        self.allowed_groups: dict[str, list[str]] = {
            k: list(v) for k, v in self.config["allowed_feature_groups"].items()
        }
        self.all_allowed_columns: set[str] = {
            col for cols in self.allowed_groups.values() for col in cols
        }
        self.regimes: dict[str, dict[str, Any]] = dict(self.config["feature_regimes"])
        self.eval_overrides: dict[str, dict[str, Any]] = dict(
            self.config.get("evaluation_overrides", {})
        )

    def resolve_columns(self, regime: str, evaluation: str | None = None) -> list[str]:
        if regime not in self.regimes:
            raise KeyError(f"Unknown feature regime {regime!r}. Available: {list(self.regimes.keys())}")
        groups = list(self.regimes[regime]["groups"])
        if evaluation and evaluation in self.eval_overrides:
            force_excl = set(self.eval_overrides[evaluation].get("force_exclude_groups", []))
            groups = [g for g in groups if g not in force_excl]

        cols: list[str] = []
        for g in groups:
            if g not in self.allowed_groups:
                raise KeyError(f"Unknown feature group {g!r}")
            cols.extend(self.allowed_groups[g])
        self.validate_columns(cols)
        return cols

    def get_disclosure(self, regime: str) -> str:
        if regime not in self.regimes:
            raise KeyError(f"Unknown feature regime {regime!r}")
        return str(self.regimes[regime].get("disclosure", ""))

    def validate_columns(self, cols: Iterable[str]) -> None:
        for col in cols:
            if col in (self.target_col, self.ordinal_col):
                raise FeatureLeakageError(f"Target column {col!r} is forbidden in feature matrices.")
            if col in self.excluded_features:
                reason = self.config["excluded_features"][col]
                raise FeatureLeakageError(f"Excluded column {col!r} rejected: {reason}")
            if col in self.identifiers_and_grouping:
                raise FeatureLeakageError(f"Identifier/grouping column {col!r} rejected from features.")
            if col in self.provenance_only:
                raise FeatureLeakageError(f"Provenance-only column {col!r} rejected from features.")
            if col in self.non_feature_derived:
                raise FeatureLeakageError(f"Non-feature derived column {col!r} rejected from features.")
            if col not in self.all_allowed_columns:
                raise FeatureLeakageError(f"Unknown column {col!r} is not in allowed_feature_groups.")


def build_feature_frame(
    df: pd.DataFrame,
    regime: str,
    evaluation: str | None = None,
    extra_columns: Iterable[str] | None = None,
    config: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Return a strictly allow-listed feature DataFrame for the requested regime & evaluation."""
    allow = FeatureAllowList(config)
    prov_overlap = set(df.columns) & allow.provenance_only
    if prov_overlap:
        raise FeatureLeakageError(
            f"Input DataFrame contains provenance-only columns {sorted(prov_overlap)}; "
            "provenance data must never enter feature generation."
        )

    cols = allow.resolve_columns(regime, evaluation=evaluation)
    if extra_columns is not None:
        extra_list = list(extra_columns)
        allow.validate_columns(extra_list)
        cols = cols + [c for c in extra_list if c not in cols]

    missing_in_df = [c for c in cols if c not in df.columns]
    if missing_in_df:
        raise KeyError(f"Requested allow-listed columns missing from DataFrame: {missing_in_df}")
    return df[cols].copy()


def load_master_for_features(path: Path | str, config: dict[str, Any] | None = None) -> pd.DataFrame:
    """Load predictive dataset while strictly refusing provenance files or provenance-only columns."""
    p = Path(path)
    if "provenance" in p.name.lower():
        raise FeatureLeakageError(
            f"Refusing to load provenance file {p.name!r} into feature pipeline."
        )
    allow = FeatureAllowList(config)
    df = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p, low_memory=False)
    prov_overlap = set(df.columns) & allow.provenance_only
    if prov_overlap:
        raise FeatureLeakageError(
            f"Loaded dataset {p.name!r} contains provenance-only columns: {sorted(prov_overlap)}"
        )
    return df
