"""Read-only aggregator and verifier for the E1–E3 Accuracy, Seen/Unseen & Model Comparison Dashboard.

Reads strictly from saved JSON/CSV/parquet artifacts on disk without modifying any dataset,
approved split, training script, or experiment result. Never estimates or invents missing metrics.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional


METRIC_KEYS = (
    "exact_accuracy",
    "adjacent_accuracy_pm1",
    "three_tier_accuracy",
    "macro_f1",
    "weighted_f1",
    "ordinal_mae",
    "qwk",
    "multiclass_log_loss",
    "multiclass_brier_score",
    "ece",
)


def _load_json(path: Path) -> Optional[Any]:
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def _extract_metrics(block: Optional[Dict[str, Any]], *, is_mean_dict: bool = False) -> Optional[Dict[str, Any]]:
    if not block:
        return None
    out: Dict[str, Any] = {}
    for k in METRIC_KEYS:
        val = block.get(k)
        if isinstance(val, dict) and "mean" in val:
            out[k] = float(val["mean"])
            if "std" in val:
                out[f"{k}_std"] = float(val["std"])
        elif isinstance(val, (int, float)):
            out[k] = float(val)
        else:
            out[k] = None
    out["is_five_seed_mean"] = is_mean_dict
    return out


def _integer_correct(acc: Optional[float], n: Optional[int]) -> Optional[int]:
    if acc is None or n is None or n <= 0:
        return None
    return int(round(float(acc) * int(n)))


def _verify_weighted_partition(
    total_n: Optional[int],
    total_acc: Optional[float],
    parts: List[tuple[Optional[int], Optional[float]]],
) -> Dict[str, Any]:
    if total_n is None or total_acc is None:
        return {"verified": False, "reason": "Full test count or accuracy unavailable."}
    total_correct = _integer_correct(total_acc, total_n)
    part_sum_n = 0
    part_sum_correct = 0
    for pn, pacc in parts:
        if pn is None or pacc is None:
            return {"verified": False, "reason": "One or more subgroup slices are unavailable."}
        part_sum_n += int(pn)
        part_sum_correct += int(round(float(pacc) * int(pn)))
    reconstructed_acc = part_sum_correct / part_sum_n if part_sum_n > 0 else 0.0
    return {
        "verified": (part_sum_n == total_n) and (part_sum_correct == total_correct),
        "total_n": total_n,
        "partition_sum_n": part_sum_n,
        "total_correct": total_correct,
        "partition_sum_correct": part_sum_correct,
        "saved_overall_accuracy": float(total_acc),
        "reconstructed_weighted_accuracy": reconstructed_acc,
        "abs_diff": abs(float(total_acc) - reconstructed_acc),
    }


def load_e3_m1_payload(root: Path) -> Dict[str, Any]:
    base = root / "finalyearproj" / "results" / "phase2a" / "e3_m1_combined_tfidf_logreg"
    if not base.exists():
        raise FileNotFoundError(
            "E3 M1 results not found under finalyearproj/results/phase2a/e3_m1_combined_tfidf_logreg"
        )

    summary = _load_json(base / "summary.json") or {}
    val_metrics = _load_json(base / "validation_metrics.json") or {}
    test_metrics = _load_json(base / "test_metrics.json") or {}
    subgroup_metrics = _load_json(base / "subgroup_metrics.json") or {}
    paired_comparisons = _load_json(base / "paired_comparisons.json") or {}
    seen_unseen_audit = _load_json(base / "name_seen_unseen_audit.json") or {}
    selected_configs = _load_json(base / "selected_configurations.json") or {}
    feature_dimensions = _load_json(base / "feature_dimensions.json") or {}
    balanced_audit = _load_json(base / "balanced_configurations_audit.json") or []
    lbfgs_sensitivity = _load_json(base / "lbfgs_balanced_sensitivity.json") or {}
    organic_cue_audit = _load_json(base / "organic_cue_audit.json") or {}
    feature_coeff = _load_json(base / "feature_coefficient_analysis.json") or {}
    confidence_intervals = _load_json(base / "confidence_intervals.json") or {}
    dataset_integrity = _load_json(base / "dataset_integrity_report.json") or {}

    grid_rows: List[Dict[str, Any]] = []
    grid_path = base / "hyperparameter_grid_results.csv"
    if grid_path.exists():
        with open(grid_path, newline="") as f:
            for row in csv.DictReader(f):
                parsed: Dict[str, Any] = {}
                for k, v in row.items():
                    if v is None or v == "":
                        parsed[k] = None
                    elif v.lower() in ("true", "false"):
                        parsed[k] = v.lower() == "true"
                    else:
                        try:
                            parsed[k] = int(v) if k in ("n_iter", "final_n_iter", "max_iter") else float(v)
                        except ValueError:
                            parsed[k] = v
                grid_rows.append(parsed)

    return {
        "model_name": summary.get("model_name", "E3 Model 1 — Combined Product Name + Ingredients TF-IDF Logistic Regression"),
        "experiment_id": summary.get("experiment_id", "E3 / Model 1"),
        "split_strategy": summary.get("split_strategy", "Strategy A (A_conservative)"),
        "dataset_integrity": dataset_integrity,
        "name_seen_unseen_audit": seen_unseen_audit,
        "feature_dimensions": feature_dimensions,
        "selected_configurations": selected_configs,
        "validation_metrics": val_metrics,
        "test_metrics": test_metrics,
        "subgroup_metrics": subgroup_metrics,
        "paired_comparisons": paired_comparisons,
        "balanced_configurations_audit": balanced_audit,
        "lbfgs_balanced_sensitivity": lbfgs_sensitivity,
        "organic_cue_audit": organic_cue_audit,
        "feature_coefficient_analysis": feature_coeff,
        "confidence_intervals": confidence_intervals,
        "hyperparameter_grid_results": grid_rows,
        "runtime_report": summary.get("runtime_report", {}),
    }


def _build_e2_entry(
    model_id: str,
    model_name: str,
    short_name: str,
    eval_unit: str,
    summary_rel: str,
    root: Path,
) -> Dict[str, Any]:
    path = root / "finalyearproj" / "results" / "phase2a" / summary_rel
    data = _load_json(path)
    if not data:
        return {
            "id": model_id,
            "experiment": "E2",
            "model_name": model_name,
            "short_name": short_name,
            "modality": "Product Name Only (product_name_normalized)",
            "evaluation_unit": eval_unit,
            "available": False,
            "source_file": f"finalyearproj/results/phase2a/{summary_rel}",
            "unavailable_reason": "Saved summary artifact not found.",
        }

    val_raw = data.get("ensemble_validation_metrics") or data.get("validation_metrics")
    full = data.get("full_test_metrics") or {}
    seen = data.get("test_name_seen_metrics") or {}
    unseen = data.get("test_name_unseen_metrics") or {}
    empty = data.get("empty_name_metrics")
    if empty is None and isinstance(data.get("empty_product_name_analysis"), dict):
        empty = data["empty_product_name_analysis"].get("test_metrics")

    full_n = full.get("n_samples")
    full_acc = full.get("exact_accuracy")
    seen_n = seen.get("n_samples")
    seen_acc = seen.get("exact_accuracy")
    unseen_n = unseen.get("n_samples")
    unseen_acc = unseen.get("exact_accuracy")
    empty_n = empty.get("n_samples", empty.get("n_rows")) if isinstance(empty, dict) else None
    empty_acc = empty.get("exact_accuracy") if isinstance(empty, dict) else None

    key_check = _verify_weighted_partition(
        full_n,
        full_acc,
        [(seen_n, seen_acc), (unseen_n, unseen_acc), (empty_n, empty_acc)],
    )

    return {
        "id": model_id,
        "experiment": "E2",
        "model_name": model_name,
        "short_name": short_name,
        "modality": "Product Name Only (product_name_normalized)",
        "evaluation_unit": eval_unit,
        "available": True,
        "source_file": f"finalyearproj/results/phase2a/{summary_rel}",
        "validation_metrics": {
            "available": val_raw is not None,
            "n_samples": (val_raw or {}).get("n_samples"),
            "metrics": _extract_metrics(val_raw),
        },
        "full_test": {
            "n_samples": full_n,
            "correct_count": _integer_correct(full_acc, full_n),
            "incorrect_count": (full_n - _integer_correct(full_acc, full_n)) if (full_n and _integer_correct(full_acc, full_n) is not None) else None,
            "metrics": _extract_metrics(full),
        },
        "seen_unseen": {
            "authoritative_definition": "product_name_key_three_way",
            "product_name_key_three_way": {
                "available": True,
                "definition_label": "Canonical product_name_key (Non-empty Seen 2,154 / Unseen 4,650 / Empty 22)",
                "seen_count": seen_n,
                "seen_correct": _integer_correct(seen_acc, seen_n),
                "seen_accuracy": seen_acc,
                "unseen_count": unseen_n,
                "unseen_correct": _integer_correct(unseen_acc, unseen_n),
                "unseen_accuracy": unseen_acc,
                "empty_count": empty_n,
                "empty_correct": _integer_correct(empty_acc, empty_n),
                "empty_accuracy": empty_acc,
                "seen_minus_unseen_pp": round((seen_acc - unseen_acc) * 100, 4) if (seen_acc is not None and unseen_acc is not None) else None,
                "weighted_verification": key_check,
            },
            "exact_normalized_complement": {
                "available": False,
                "definition_label": "Exact case-sensitive product_name_normalized (1,638 Seen / 5,188 Unseen)",
                "unavailable_reason": "Not partitioned under exact case-sensitive normalization in standalone E2 summaries (only E3 M1 evaluated both complements).",
            },
        },
    }


def load_e1_e3_accuracy_explorer(root: Path) -> Dict[str, Any]:
    phase2a = root / "finalyearproj" / "results" / "phase2a"
    approval = _load_json(root / "finalyearproj" / "results" / "audit" / "checkpoint3_2" / "primary_split_approval.json") or {}
    e3_dir = phase2a / "e3_m1_combined_tfidf_logreg"
    e3_audit = _load_json(e3_dir / "name_seen_unseen_audit.json") or {}
    e3_test = _load_json(e3_dir / "test_metrics.json") or {}
    e3_val = _load_json(e3_dir / "validation_metrics.json") or {}
    e3_sub = _load_json(e3_dir / "subgroup_metrics.json") or {}
    e3_paired = _load_json(e3_dir / "paired_comparisons.json") or {}
    e3_sel = _load_json(e3_dir / "selected_configurations.json") or {}

    # Paired unseen (n=4,650) values saved inside E2/E3 comparison files for E1 models
    e2_m4_sum = _load_json(phase2a / "e2_m4_product_labse_tfidf_svd" / "e2_m4_summary.json") or {}
    e2_m5_sum = _load_json(phase2a / "e2_m5_product_multilingual_mpnet" / "e2_m5_summary.json") or {}

    models: List[Dict[str, Any]] = []

    # ---- E1 Models ----
    e1_m1_test = _load_json(phase2a / "e1_m1_ingredients" / "metrics" / "m1_test_metrics.json")
    e1_m1_val = _load_json(phase2a / "e1_m1_ingredients" / "metrics" / "m1_validation_metrics.json")
    e1_m1_exact_sub = (e3_sub.get("exact_normalized_complement") or {}).get("A")
    e1_m1_key_sub = (e3_sub.get("key_complement") or {}).get("A")
    models.append({
        "id": "e1_m1",
        "experiment": "E1",
        "model_name": "E1 Model 1 — TF-IDF + Multinomial Logistic Regression",
        "short_name": "TF-IDF + LogReg",
        "modality": "Ingredients Only (ingredients_normalized)",
        "evaluation_unit": "Single deterministic model",
        "available": e1_m1_test is not None,
        "source_file": "finalyearproj/results/phase2a/e1_m1_ingredients/metrics/m1_test_metrics.json (+ E3 Arm A audit)",
        "validation_metrics": {
            "available": e1_m1_val is not None,
            "n_samples": (e1_m1_val or {}).get("n_samples"),
            "metrics": _extract_metrics(e1_m1_val),
        },
        "full_test": {
            "n_samples": (e1_m1_test or {}).get("n_samples"),
            "correct_count": _integer_correct((e1_m1_test or {}).get("exact_accuracy"), (e1_m1_test or {}).get("n_samples")),
            "incorrect_count": ((e1_m1_test or {}).get("n_samples") - _integer_correct((e1_m1_test or {}).get("exact_accuracy"), (e1_m1_test or {}).get("n_samples"))) if e1_m1_test else None,
            "metrics": _extract_metrics(e1_m1_test),
        },
        "seen_unseen": {
            "authoritative_definition": "exact_normalized_complement_and_key_complement_via_e3_arm_a",
            "product_name_key_complement": {
                "available": e1_m1_key_sub is not None,
                "definition_label": "Canonical product_name_key complement (Seen+Empty 2,176 / Unseen 4,650)",
                "seen_count": ((e1_m1_key_sub or {}).get("name_seen_plus_empty") or {}).get("n_samples"),
                "seen_correct": _integer_correct(((e1_m1_key_sub or {}).get("name_seen_plus_empty") or {}).get("exact_accuracy"), ((e1_m1_key_sub or {}).get("name_seen_plus_empty") or {}).get("n_samples")),
                "seen_accuracy": ((e1_m1_key_sub or {}).get("name_seen_plus_empty") or {}).get("exact_accuracy"),
                "unseen_count": ((e1_m1_key_sub or {}).get("name_unseen_4650") or {}).get("n_samples"),
                "unseen_correct": _integer_correct(((e1_m1_key_sub or {}).get("name_unseen_4650") or {}).get("exact_accuracy"), ((e1_m1_key_sub or {}).get("name_unseen_4650") or {}).get("n_samples")),
                "unseen_accuracy": ((e1_m1_key_sub or {}).get("name_unseen_4650") or {}).get("exact_accuracy"),
                "seen_minus_unseen_pp": round(((((e1_m1_key_sub or {}).get("name_seen_plus_empty") or {}).get("exact_accuracy", 0)) - (((e1_m1_key_sub or {}).get("name_unseen_4650") or {}).get("exact_accuracy", 0))) * 100, 4) if e1_m1_key_sub else None,
                "weighted_verification": _verify_weighted_partition(
                    (e1_m1_test or {}).get("n_samples"),
                    (e1_m1_test or {}).get("exact_accuracy"),
                    [
                        (((e1_m1_key_sub or {}).get("name_seen_plus_empty") or {}).get("n_samples"), ((e1_m1_key_sub or {}).get("name_seen_plus_empty") or {}).get("exact_accuracy")),
                        (((e1_m1_key_sub or {}).get("name_unseen_4650") or {}).get("n_samples"), ((e1_m1_key_sub or {}).get("name_unseen_4650") or {}).get("exact_accuracy")),
                    ],
                ) if e1_m1_key_sub else {"verified": False},
            },
            "exact_normalized_complement": {
                "available": e1_m1_exact_sub is not None,
                "definition_label": "Exact case-sensitive product_name_normalized (1,638 Seen / 5,188 Unseen)",
                "seen_count": ((e1_m1_exact_sub or {}).get("name_seen") or {}).get("n_samples"),
                "seen_correct": _integer_correct(((e1_m1_exact_sub or {}).get("name_seen") or {}).get("exact_accuracy"), ((e1_m1_exact_sub or {}).get("name_seen") or {}).get("n_samples")),
                "seen_accuracy": ((e1_m1_exact_sub or {}).get("name_seen") or {}).get("exact_accuracy"),
                "unseen_count": ((e1_m1_exact_sub or {}).get("name_unseen") or {}).get("n_samples"),
                "unseen_correct": _integer_correct(((e1_m1_exact_sub or {}).get("name_unseen") or {}).get("exact_accuracy"), ((e1_m1_exact_sub or {}).get("name_unseen") or {}).get("n_samples")),
                "unseen_accuracy": ((e1_m1_exact_sub or {}).get("name_unseen") or {}).get("exact_accuracy"),
                "seen_minus_unseen_pp": round(((((e1_m1_exact_sub or {}).get("name_seen") or {}).get("exact_accuracy", 0)) - (((e1_m1_exact_sub or {}).get("name_unseen") or {}).get("exact_accuracy", 0))) * 100, 4) if e1_m1_exact_sub else None,
                "weighted_verification": _verify_weighted_partition(
                    (e1_m1_test or {}).get("n_samples"),
                    (e1_m1_test or {}).get("exact_accuracy"),
                    [
                        (((e1_m1_exact_sub or {}).get("name_seen") or {}).get("n_samples"), ((e1_m1_exact_sub or {}).get("name_seen") or {}).get("exact_accuracy")),
                        (((e1_m1_exact_sub or {}).get("name_unseen") or {}).get("n_samples"), ((e1_m1_exact_sub or {}).get("name_unseen") or {}).get("exact_accuracy")),
                    ],
                ) if e1_m1_exact_sub else {"verified": False},
            },
        },
    })

    # Remaining E1 models from their saved summaries (+ saved unseen 4,650 paired points where available)
    e1_xgb_test = _load_json(phase2a / "e1_xgboost_baseline" / "metrics" / "xgb_test_metrics.json")
    e1_xgb_val = _load_json(phase2a / "e1_xgboost_baseline" / "metrics" / "xgb_validation_metrics.json")
    e1_m2_test = _load_json(phase2a / "e1_m2_labse_coral" / "metrics" / "m2_test_metrics.json")
    e1_m2_val = _load_json(phase2a / "e1_m2_labse_coral" / "metrics" / "m2_validation_metrics.json")
    e1_m4_test = _load_json(phase2a / "e1_m4_labse_softmax" / "metrics" / "m4_test_metrics.json")
    e1_m4_val = _load_json(phase2a / "e1_m4_labse_softmax" / "metrics" / "m4_validation_metrics.json")
    e1_m5_test = _load_json(phase2a / "e1_m5_multilingual_mpnet" / "metrics" / "m5_test_metrics.json")
    e1_m5_val = _load_json(phase2a / "e1_m5_multilingual_mpnet" / "metrics" / "m5_validation_metrics.json")
    e1_m6b_sum = _load_json(phase2a / "e1_m6b_ingredient_enhancements" / "m6b_summary.json")

    e1_m4_unseen_4650 = (((e2_m4_sum.get("paired_comparisons") or {}).get("test_name_unseen") or {}).get("vs_e1_m4") or {}).get("comp_metrics")
    e1_m5_unseen_4650 = None
    e1_m5_paired = (((e2_m5_sum.get("paired_comparisons") or {}).get("test_name_unseen") or {}).get("vs_e1_m5"))
    if isinstance(e1_m5_paired, dict):
        # E2 M5 stores delta_e2m5_minus_comp; comp exact = e2m5_unseen - delta
        e2m5_unseen_exact = (e2_m5_sum.get("test_name_unseen_metrics") or {}).get("exact_accuracy")
        delta = (e1_m5_paired.get("delta_e2m5_minus_comp") or {}).get("exact_accuracy")
        if e2m5_unseen_exact is not None and delta is not None:
            e1_m5_unseen_4650 = {"n_samples": e1_m5_paired.get("n_rows", 4650), "exact_accuracy": float(e2m5_unseen_exact) - float(delta)}

    e1_m6b_ens_full = (((e3_paired.get("full_test") or {}).get("comparisons") or {}).get("vs_E1_M6b_StrongestE1") or {}).get("comparator_point")
    e1_m6b_ens_unseen = (((e3_paired.get("test_name_unseen") or {}).get("comparisons") or {}).get("vs_E1_M6b_StrongestE1") or {}).get("comparator_point")

    e1_specs = [
        (
            "e1_xgb",
            "E1 Model 2 — TF-IDF + Multiclass XGBoost",
            "TF-IDF + XGBoost",
            "5-seed mean (seeds 0–4)",
            "finalyearproj/results/phase2a/e1_xgboost_baseline/metrics/xgb_test_metrics.json",
            (e1_xgb_val or {}).get("five_seed_summary"),
            (e1_xgb_test or {}).get("five_seed_summary"),
            None,
        ),
        (
            "e1_m2_coral",
            "E1 Model 3 — LaBSE + Dual CORAL & Softmax",
            "LaBSE + CORAL",
            "5-seed mean (blend head, seeds 0–4)",
            "finalyearproj/results/phase2a/e1_m2_labse_coral/metrics/m2_test_metrics.json",
            ((e1_m2_val or {}).get("blend") or {}).get("five_seed_summary"),
            ((e1_m2_test or {}).get("blend") or {}).get("five_seed_summary"),
            None,
        ),
        (
            "e1_m6b",
            "E1 Model 4 — LaBSE + 1/i Pooling + TF-IDF SVD (Unified)",
            "LaBSE + TF-IDF SVD",
            "5-seed mean (per-seed M6b-E winner)",
            "finalyearproj/results/phase2a/e1_m6b_ingredient_enhancements/m6b_summary.json",
            None,
            (e1_m6b_sum or {}).get("five_seed_summary"),
            None,
        ),
        (
            "e1_m5_mpnet",
            "E1 Model 5 — Multilingual MPNet + Softmax MLP",
            "Multilingual MPNet",
            "5-seed mean (seeds 0–4)",
            "finalyearproj/results/phase2a/e1_m5_multilingual_mpnet/metrics/m5_test_metrics.json",
            (e1_m5_val or {}).get("five_seed_summary"),
            (e1_m5_test or {}).get("five_seed_summary"),
            e1_m5_unseen_4650,
        ),
        (
            "e1_m4_labse",
            "E1 Auxiliary — LaBSE + Softmax MLP (Baseline)",
            "LaBSE + Softmax MLP",
            "5-seed mean (seeds 0–4)",
            "finalyearproj/results/phase2a/e1_m4_labse_softmax/metrics/m4_test_metrics.json",
            (e1_m4_val or {}).get("five_seed_summary"),
            (e1_m4_test or {}).get("five_seed_summary"),
            e1_m4_unseen_4650,
        ),
    ]

    for mid, mname, sname, eunit, src, vblock, tblock, unseen_ref in e1_specs:
        unseen_acc_val = (unseen_ref or {}).get("exact_accuracy") if isinstance(unseen_ref, dict) else None
        unseen_n_val = (unseen_ref or {}).get("n_samples", 4650) if unseen_acc_val is not None else None
        models.append({
            "id": mid,
            "experiment": "E1",
            "model_name": mname,
            "short_name": sname,
            "modality": "Ingredients Only (ingredients_normalized)",
            "evaluation_unit": eunit,
            "available": tblock is not None,
            "source_file": src,
            "validation_metrics": {
                "available": vblock is not None,
                "n_samples": 6826 if vblock is not None else None,
                "metrics": _extract_metrics(vblock, is_mean_dict=True),
            },
            "full_test": {
                "n_samples": 6826 if tblock is not None else None,
                "correct_count": None,
                "incorrect_count": None,
                "count_note": "Five-seed mean/std across seeds 0–4 (not a single discrete run count).",
                "metrics": _extract_metrics(tblock, is_mean_dict=True),
            },
            "seen_unseen": {
                "authoritative_definition": "e1_ingredient_disjoint",
                "product_name_key_complement": {
                    "available": unseen_acc_val is not None,
                    "definition_label": "Canonical product_name_key unseen (n=4,650) from saved paired artifacts; seen slice not saved in E1",
                    "seen_count": None,
                    "seen_correct": None,
                    "seen_accuracy": None,
                    "unseen_count": unseen_n_val,
                    "unseen_correct": _integer_correct(unseen_acc_val, unseen_n_val) if unseen_acc_val is not None else None,
                    "unseen_accuracy": unseen_acc_val,
                    "seen_minus_unseen_pp": None,
                    "unavailable_reason": "E1 splits are ingredient-disjoint (0% ingredient overlap); standalone E1 reports did not record a separate product-name-seen subgroup.",
                },
                "exact_normalized_complement": {
                    "available": False,
                    "definition_label": "Exact case-sensitive product_name_normalized (1,638 Seen / 5,188 Unseen)",
                    "unavailable_reason": "Exact case-sensitive product-name slice was evaluated only in E3 M1.",
                },
            },
        })

    # Also expose E1 M6b 5-seed ensemble card when saved in E3 paired_comparisons
    if e1_m6b_ens_full:
        m6b_full_n = 6826
        m6b_full_acc = e1_m6b_ens_full.get("exact_accuracy")
        m6b_unseen_acc = (e1_m6b_ens_unseen or {}).get("exact_accuracy")
        models.append({
            "id": "e1_m6b_ensemble",
            "experiment": "E1",
            "model_name": "E1 Model 4 (5-Seed Ensemble) — LaBSE + 1/i Pooling + TF-IDF SVD (Strongest E1)",
            "short_name": "LaBSE + TF-IDF SVD (5-Seed Ens)",
            "modality": "Ingredients Only (ingredients_normalized)",
            "evaluation_unit": "5-seed probability ensemble",
            "available": True,
            "source_file": "finalyearproj/results/phase2a/e3_m1_combined_tfidf_logreg/paired_comparisons.json",
            "validation_metrics": {
                "available": False,
                "n_samples": None,
                "metrics": None,
            },
            "full_test": {
                "n_samples": m6b_full_n,
                "correct_count": _integer_correct(m6b_full_acc, m6b_full_n),
                "incorrect_count": (m6b_full_n - _integer_correct(m6b_full_acc, m6b_full_n)) if m6b_full_acc is not None else None,
                "metrics": _extract_metrics(e1_m6b_ens_full),
            },
            "seen_unseen": {
                "authoritative_definition": "product_name_key_4650_paired_only",
                "product_name_key_complement": {
                    "available": m6b_unseen_acc is not None,
                    "definition_label": "Canonical product_name_key unseen (n=4,650) from E3 paired comparison; seen slice not saved",
                    "seen_count": None,
                    "seen_correct": None,
                    "seen_accuracy": None,
                    "unseen_count": 4650 if m6b_unseen_acc is not None else None,
                    "unseen_correct": _integer_correct(m6b_unseen_acc, 4650),
                    "unseen_accuracy": m6b_unseen_acc,
                    "seen_minus_unseen_pp": None,
                    "unavailable_reason": "Paired comparison evaluated full_test (6,826) and canonical unseen (4,650); separate seen (2,176) subgroup was not saved for E1 M6b.",
                },
                "exact_normalized_complement": {
                    "available": False,
                    "definition_label": "Exact case-sensitive product_name_normalized (1,638 Seen / 5,188 Unseen)",
                    "unavailable_reason": "Not evaluated under exact case-sensitive complement.",
                },
            },
        })

    # ---- E2 Models ----
    models.extend([
        _build_e2_entry("e2_m1", "E2 Model 1 — Product-Only TF-IDF + Logistic Regression", "TF-IDF + LogReg", "Single deterministic model", "e2_m1_product_tfidf_logreg/e2_m1_summary.json", root),
        _build_e2_entry("e2_m2", "E2 Model 2 — Product-Only TF-IDF + Multiclass XGBoost", "TF-IDF + XGBoost", "5-seed probability ensemble", "e2_m2_product_tfidf_xgboost/e2_m2_summary.json", root),
        _build_e2_entry("e2_m3", "E2 Model 3 — Product-Only LaBSE + Dual CORAL & Softmax", "LaBSE + CORAL", "5-seed probability ensemble", "e2_m3_product_labse_coral_softmax/e2_m3_summary.json", root),
        _build_e2_entry("e2_m4", "E2 Model 4 — Product-Only LaBSE + TF-IDF SVD (Unified)", "LaBSE + TF-IDF SVD", "5-seed probability ensemble", "e2_m4_product_labse_tfidf_svd/e2_m4_summary.json", root),
        _build_e2_entry("e2_m5", "E2 Model 5 — Product-Only Multilingual MPNet + Softmax MLP", "Multilingual MPNet", "5-seed probability ensemble", "e2_m5_product_multilingual_mpnet/e2_m5_summary.json", root),
    ])

    # ---- E3 Model 1 Arms (A, B, C1, C2) ----
    e3_arm_meta = [
        ("e3_m1_a", "A", "E3 M1 Arm A — Ingredients-Only TF-IDF + LogReg", "Arm A: Ingredients Only", "Ingredients Only (ingredients_normalized)"),
        ("e3_m1_b", "B", "E3 M1 Arm B — Product-Name-Only TF-IDF + LogReg", "Arm B: Product Name Only", "Product Name Only (product_name_normalized)"),
        ("e3_m1_c1", "C1", "E3 M1 Arm C1 — Separate Modality Blocks (Primary)", "Arm C1: Separate Blocks (Primary)", "Combined (product_name + ingredients, 4 separate blocks)"),
        ("e3_m1_c2", "C2", "E3 M1 Arm C2 — Single Joined Text (Ablation)", "Arm C2: Joined String (Ablation)", "Combined (single joined string)"),
    ]
    for mid, arm_key, mname, sname, modality in e3_arm_meta:
        tblock = e3_test.get(arm_key)
        vblock = e3_val.get(arm_key)
        exact_sub = (e3_sub.get("exact_normalized_complement") or {}).get(arm_key) or {}
        key_sub = (e3_sub.get("key_complement") or {}).get(arm_key) or {}
        empty_block = ((e3_sub.get("missing_modality") or {}).get("empty_name") or {}).get(arm_key)

        ex_seen = exact_sub.get("name_seen") or {}
        ex_unseen = exact_sub.get("name_unseen") or {}
        ky_seen_plus_empty = key_sub.get("name_seen_plus_empty") or {}
        ky_unseen = key_sub.get("name_unseen_4650") or {}

        t_n = (tblock or {}).get("n_samples")
        t_acc = (tblock or {}).get("exact_accuracy")

        exact_check = _verify_weighted_partition(
            t_n, t_acc,
            [(ex_seen.get("n_samples"), ex_seen.get("exact_accuracy")), (ex_unseen.get("n_samples"), ex_unseen.get("exact_accuracy"))],
        )
        key_comp_check = _verify_weighted_partition(
            t_n, t_acc,
            [(ky_seen_plus_empty.get("n_samples"), ky_seen_plus_empty.get("exact_accuracy")), (ky_unseen.get("n_samples"), ky_unseen.get("exact_accuracy"))],
        )

        # Also derive non-empty key seen (2,154) ONLY when exact complement (2,176 seen+empty and 22 empty) is verified directly from saved subgroup_metrics!
        empty_n = (empty_block or {}).get("n_samples")
        empty_acc = (empty_block or {}).get("exact_accuracy")
        nonempty_seen_n = None
        nonempty_seen_correct = None
        nonempty_seen_acc = None
        if ky_seen_plus_empty.get("n_samples") and empty_n is not None and empty_acc is not None:
            k_seen_corr = _integer_correct(ky_seen_plus_empty.get("exact_accuracy"), ky_seen_plus_empty.get("n_samples"))
            e_corr = _integer_correct(empty_acc, empty_n)
            if k_seen_corr is not None and e_corr is not None:
                nonempty_seen_n = int(ky_seen_plus_empty["n_samples"]) - int(empty_n)
                nonempty_seen_correct = int(k_seen_corr) - int(e_corr)
                nonempty_seen_acc = nonempty_seen_correct / nonempty_seen_n if nonempty_seen_n > 0 else None

        models.append({
            "id": mid,
            "experiment": "E3",
            "arm": arm_key,
            "model_name": mname,
            "short_name": sname,
            "modality": modality,
            "evaluation_unit": f"Single deterministic model (C={((e3_sel.get(arm_key) or {}).get('C'))}, class_weight={((e3_sel.get(arm_key) or {}).get('class_weight'))})",
            "available": tblock is not None,
            "source_file": "finalyearproj/results/phase2a/e3_m1_combined_tfidf_logreg/test_metrics.json",
            "validation_metrics": {
                "available": vblock is not None,
                "n_samples": (vblock or {}).get("n_samples"),
                "metrics": _extract_metrics(vblock),
            },
            "full_test": {
                "n_samples": t_n,
                "correct_count": _integer_correct(t_acc, t_n),
                "incorrect_count": (t_n - _integer_correct(t_acc, t_n)) if (t_n and _integer_correct(t_acc, t_n) is not None) else None,
                "metrics": _extract_metrics(tblock),
            },
            "seen_unseen": {
                "authoritative_definition": "both_exact_normalized_and_key_complement",
                "exact_normalized_complement": {
                    "available": bool(ex_seen and ex_unseen),
                    "definition_label": "Exact case-sensitive product_name_normalized (1,638 Seen / 5,188 Unseen)",
                    "seen_count": ex_seen.get("n_samples"),
                    "seen_correct": _integer_correct(ex_seen.get("exact_accuracy"), ex_seen.get("n_samples")),
                    "seen_accuracy": ex_seen.get("exact_accuracy"),
                    "unseen_count": ex_unseen.get("n_samples"),
                    "unseen_correct": _integer_correct(ex_unseen.get("exact_accuracy"), ex_unseen.get("n_samples")),
                    "unseen_accuracy": ex_unseen.get("exact_accuracy"),
                    "seen_minus_unseen_pp": round((ex_seen.get("exact_accuracy", 0) - ex_unseen.get("exact_accuracy", 0)) * 100, 4) if (ex_seen and ex_unseen) else None,
                    "weighted_verification": exact_check,
                },
                "product_name_key_complement": {
                    "available": bool(ky_seen_plus_empty and ky_unseen),
                    "definition_label": "Canonical product_name_key complement (2,176 Seen+Empty / 4,650 Unseen)",
                    "seen_count": ky_seen_plus_empty.get("n_samples"),
                    "seen_correct": _integer_correct(ky_seen_plus_empty.get("exact_accuracy"), ky_seen_plus_empty.get("n_samples")),
                    "seen_accuracy": ky_seen_plus_empty.get("exact_accuracy"),
                    "unseen_count": ky_unseen.get("n_samples"),
                    "unseen_correct": _integer_correct(ky_unseen.get("exact_accuracy"), ky_unseen.get("n_samples")),
                    "unseen_accuracy": ky_unseen.get("exact_accuracy"),
                    "seen_minus_unseen_pp": round((ky_seen_plus_empty.get("exact_accuracy", 0) - ky_unseen.get("exact_accuracy", 0)) * 100, 4) if (ky_seen_plus_empty and ky_unseen) else None,
                    "weighted_verification": key_comp_check,
                },
                "product_name_key_three_way": {
                    "available": nonempty_seen_n is not None and bool(ky_unseen),
                    "definition_label": "Canonical product_name_key (Non-empty Seen 2,154 / Unseen 4,650 / Empty 22)",
                    "seen_count": nonempty_seen_n,
                    "seen_correct": nonempty_seen_correct,
                    "seen_accuracy": nonempty_seen_acc,
                    "unseen_count": ky_unseen.get("n_samples"),
                    "unseen_correct": _integer_correct(ky_unseen.get("exact_accuracy"), ky_unseen.get("n_samples")),
                    "unseen_accuracy": ky_unseen.get("exact_accuracy"),
                    "empty_count": empty_n,
                    "empty_correct": _integer_correct(empty_acc, empty_n),
                    "empty_accuracy": empty_acc,
                    "seen_minus_unseen_pp": round((nonempty_seen_acc - ky_unseen.get("exact_accuracy", 0)) * 100, 4) if (nonempty_seen_acc is not None and ky_unseen) else None,
                    "weighted_verification": _verify_weighted_partition(
                        t_n, t_acc,
                        [(nonempty_seen_n, nonempty_seen_acc), (ky_unseen.get("n_samples"), ky_unseen.get("exact_accuracy")), (empty_n, empty_acc)],
                    ) if nonempty_seen_acc is not None else {"verified": False},
                },
            },
        })

    # ---- E3 Model 2 (C1 Combined TF-IDF + Multiclass XGBoost) ----
    e3_m2_dir = phase2a / "e3_m2_combined_tfidf_xgboost"
    e3_m2_sum = _load_json(e3_m2_dir / "e3_m2_summary.json")
    if e3_m2_sum:
        m2_val = e3_m2_sum.get("validation_primary_metrics") or {}
        m2_ft = e3_m2_sum.get("full_test_metrics") or {}
        m2_sub = e3_m2_sum.get("subgroup_analysis") or {}
        m2_comp = m2_sub.get("canonical_key_complement") or {}
        m2_3way = m2_sub.get("canonical_key_three_way") or {}
        m2_exact = m2_sub.get("secondary_exact_normalized_complement") or {}

        m2_n = m2_ft.get("n_samples")
        m2_acc = m2_ft.get("exact_accuracy")
        c_seen_e = m2_comp.get("name_seen_plus_empty") or {}
        c_unseen = m2_comp.get("name_unseen_4650") or {}
        w3_seen = m2_3way.get("name_seen_nonempty_2154") or {}
        w3_empty = m2_3way.get("empty_name_22") or {}
        ex_s = m2_exact.get("name_seen_1638") or {}
        ex_u = m2_exact.get("name_unseen_5188") or {}

        models.append({
            "id": "e3_m2",
            "experiment": "E3",
            "arm": "C1",
            "model_name": e3_m2_sum.get("model_name", "E3 Model 2 — Combined TF-IDF + Multiclass XGBoost (C1)"),
            "short_name": "M2: TF-IDF + XGBoost (C1)",
            "modality": "Combined (product_name + ingredients, 4 separate C1 blocks, 60k capped)",
            "evaluation_unit": e3_m2_sum.get("evaluation_label", "5-seed probability ensemble"),
            "available": True,
            "source_file": "finalyearproj/results/phase2a/e3_m2_combined_tfidf_xgboost/e3_m2_summary.json",
            "validation_metrics": {
                "available": bool(m2_val),
                "n_samples": m2_val.get("n_samples"),
                "metrics": _extract_metrics(m2_val),
            },
            "full_test": {
                "n_samples": m2_n,
                "correct_count": _integer_correct(m2_acc, m2_n),
                "incorrect_count": (m2_n - _integer_correct(m2_acc, m2_n)) if (m2_n and _integer_correct(m2_acc, m2_n) is not None) else None,
                "metrics": _extract_metrics(m2_ft),
            },
            "seen_unseen": {
                "authoritative_definition": "canonical_product_name_key_primary",
                "product_name_key_three_way": {
                    "available": bool(w3_seen and c_unseen and w3_empty),
                    "definition_label": "Canonical product_name_key (Non-empty Seen 2,154 / Unseen 4,650 / Empty 22)",
                    "seen_count": w3_seen.get("n_samples"),
                    "seen_correct": _integer_correct(w3_seen.get("exact_accuracy"), w3_seen.get("n_samples")),
                    "seen_accuracy": w3_seen.get("exact_accuracy"),
                    "unseen_count": c_unseen.get("n_samples"),
                    "unseen_correct": _integer_correct(c_unseen.get("exact_accuracy"), c_unseen.get("n_samples")),
                    "unseen_accuracy": c_unseen.get("exact_accuracy"),
                    "empty_count": w3_empty.get("n_samples"),
                    "empty_correct": _integer_correct(w3_empty.get("exact_accuracy"), w3_empty.get("n_samples")),
                    "empty_accuracy": w3_empty.get("exact_accuracy"),
                    "seen_minus_unseen_pp": round((w3_seen.get("exact_accuracy", 0) - c_unseen.get("exact_accuracy", 0)) * 100, 4) if (w3_seen and c_unseen) else None,
                    "weighted_verification": _verify_weighted_partition(
                        m2_n, m2_acc,
                        [(w3_seen.get("n_samples"), w3_seen.get("exact_accuracy")), (c_unseen.get("n_samples"), c_unseen.get("exact_accuracy")), (w3_empty.get("n_samples"), w3_empty.get("exact_accuracy"))],
                    ) if (w3_seen and c_unseen and w3_empty) else {"verified": False},
                },
                "product_name_key_complement": {
                    "available": bool(c_seen_e and c_unseen),
                    "definition_label": "Canonical product_name_key complement (2,176 Seen+Empty / 4,650 Unseen)",
                    "seen_count": c_seen_e.get("n_samples"),
                    "seen_correct": _integer_correct(c_seen_e.get("exact_accuracy"), c_seen_e.get("n_samples")),
                    "seen_accuracy": c_seen_e.get("exact_accuracy"),
                    "unseen_count": c_unseen.get("n_samples"),
                    "unseen_correct": _integer_correct(c_unseen.get("exact_accuracy"), c_unseen.get("n_samples")),
                    "unseen_accuracy": c_unseen.get("exact_accuracy"),
                    "seen_minus_unseen_pp": round((c_seen_e.get("exact_accuracy", 0) - c_unseen.get("exact_accuracy", 0)) * 100, 4) if (c_seen_e and c_unseen) else None,
                    "weighted_verification": _verify_weighted_partition(
                        m2_n, m2_acc,
                        [(c_seen_e.get("n_samples"), c_seen_e.get("exact_accuracy")), (c_unseen.get("n_samples"), c_unseen.get("exact_accuracy"))],
                    ) if (c_seen_e and c_unseen) else {"verified": False},
                },
                "exact_normalized_complement": {
                    "available": bool(ex_s and ex_u),
                    "definition_label": "Exact case-sensitive product_name_normalized (1,638 Seen / 5,188 Unseen)",
                    "seen_count": ex_s.get("n_samples"),
                    "seen_correct": _integer_correct(ex_s.get("exact_accuracy"), ex_s.get("n_samples")),
                    "seen_accuracy": ex_s.get("exact_accuracy"),
                    "unseen_count": ex_u.get("n_samples"),
                    "unseen_correct": _integer_correct(ex_u.get("exact_accuracy"), ex_u.get("n_samples")),
                    "unseen_accuracy": ex_u.get("exact_accuracy"),
                    "seen_minus_unseen_pp": round((ex_s.get("exact_accuracy", 0) - ex_u.get("exact_accuracy", 0)) * 100, 4) if (ex_s and ex_u) else None,
                    "weighted_verification": _verify_weighted_partition(
                        m2_n, m2_acc,
                        [(ex_s.get("n_samples"), ex_s.get("exact_accuracy")), (ex_u.get("n_samples"), ex_u.get("exact_accuracy"))],
                    ) if (ex_s and ex_u) else {"verified": False},
                },
            },
        })
    else:
        models.append({
            "id": "e3_m2",
            "experiment": "E3",
            "arm": "C1",
            "model_name": "E3 Model 2 — Combined TF-IDF + Multiclass XGBoost (C1)",
            "short_name": "M2: TF-IDF + XGBoost (C1)",
            "modality": "Combined (product_name + ingredients, C1)",
            "evaluation_unit": "Unavailable",
            "available": False,
            "source_file": "finalyearproj/results/phase2a/e3_m2_combined_tfidf_xgboost/e3_m2_summary.json",
            "unavailable_reason": "Saved E3 M2 summary artifact not found.",
        })

    # ---- E3 Model 3 (C1 Concatenated LaBSE Dual CORAL + Softmax MLP) ----
    e3_m3_dir = phase2a / "e3_m3_combined_labse_dual_mlp"
    e3_m3_sum = _load_json(e3_m3_dir / "e3_m3_summary.json")
    if e3_m3_sum:
        m3_val = (e3_m3_sum.get("ensemble_validation_metrics") or {}).get("blend") or {}
        m3_ft = (e3_m3_sum.get("ensemble_full_test_metrics") or {}).get("blend") or {}
        m3_sub = e3_m3_sum.get("subgroup_analysis") or {}
        m3_comp = m3_sub.get("canonical_key_complement") or {}
        m3_3way = m3_sub.get("canonical_key_three_way") or {}

        m3_n = m3_ft.get("n_samples")
        m3_acc = m3_ft.get("exact_accuracy")
        m3_seen_e = m3_comp.get("name_seen_plus_empty") or {}
        m3_unseen = m3_comp.get("name_unseen_4650") or {}
        m3_w3_seen = m3_3way.get("name_seen_nonempty_2154") or {}
        m3_w3_empty = m3_3way.get("empty_name_22") or {}

        models.append({
            "id": "e3_m3",
            "experiment": "E3",
            "arm": "C1",
            "model_name": e3_m3_sum.get("model_name", "E3 Model 3 — Combined LaBSE + Dual CORAL & Softmax MLP (C1)"),
            "short_name": "M3: LaBSE + CORAL/Softmax (C1)",
            "modality": "Combined (C1 concatenated 1,536-d [name_768 | ing_768] LaBSE)",
            "evaluation_unit": "5-seed calibrated blend ensemble",
            "available": True,
            "source_file": "finalyearproj/results/phase2a/e3_m3_combined_labse_dual_mlp/e3_m3_summary.json",
            "validation_metrics": {
                "available": bool(m3_val),
                "n_samples": m3_val.get("n_samples"),
                "metrics": _extract_metrics(m3_val),
            },
            "full_test": {
                "n_samples": m3_n,
                "correct_count": m3_ft.get("correct_count") or _integer_correct(m3_acc, m3_n),
                "incorrect_count": (
                    m3_n - (m3_ft.get("correct_count") or _integer_correct(m3_acc, m3_n))
                ) if (m3_n and (m3_ft.get("correct_count") is not None or _integer_correct(m3_acc, m3_n) is not None)) else None,
                "metrics": _extract_metrics(m3_ft),
            },
            "seen_unseen": {
                "authoritative_definition": "canonical_product_name_key_primary",
                "product_name_key_three_way": {
                    "available": bool(m3_w3_seen and m3_unseen and m3_w3_empty),
                    "definition_label": "Canonical product_name_key (Non-empty Seen 2,154 / Unseen 4,650 / Empty 22)",
                    "seen_count": m3_w3_seen.get("n_samples"),
                    "seen_correct": m3_w3_seen.get("correct_count") or _integer_correct(m3_w3_seen.get("exact_accuracy"), m3_w3_seen.get("n_samples")),
                    "seen_accuracy": m3_w3_seen.get("exact_accuracy"),
                    "unseen_count": m3_unseen.get("n_samples"),
                    "unseen_correct": m3_unseen.get("correct_count") or _integer_correct(m3_unseen.get("exact_accuracy"), m3_unseen.get("n_samples")),
                    "unseen_accuracy": m3_unseen.get("exact_accuracy"),
                    "empty_count": m3_w3_empty.get("n_samples"),
                    "empty_correct": m3_w3_empty.get("correct_count") or _integer_correct(m3_w3_empty.get("exact_accuracy"), m3_w3_empty.get("n_samples")),
                    "empty_accuracy": m3_w3_empty.get("exact_accuracy"),
                    "seen_minus_unseen_pp": round((m3_w3_seen.get("exact_accuracy", 0) - m3_unseen.get("exact_accuracy", 0)) * 100, 4) if (m3_w3_seen and m3_unseen) else None,
                    "weighted_verification": _verify_weighted_partition(
                        m3_n, m3_acc,
                        [(m3_w3_seen.get("n_samples"), m3_w3_seen.get("exact_accuracy")), (m3_unseen.get("n_samples"), m3_unseen.get("exact_accuracy")), (m3_w3_empty.get("n_samples"), m3_w3_empty.get("exact_accuracy"))],
                    ) if (m3_w3_seen and m3_unseen and m3_w3_empty) else {"verified": False},
                },
                "product_name_key_complement": {
                    "available": bool(m3_seen_e and m3_unseen),
                    "definition_label": "Canonical product_name_key complement (2,176 Seen+Empty / 4,650 Unseen)",
                    "seen_count": m3_seen_e.get("n_samples"),
                    "seen_correct": m3_seen_e.get("correct_count") or _integer_correct(m3_seen_e.get("exact_accuracy"), m3_seen_e.get("n_samples")),
                    "seen_accuracy": m3_seen_e.get("exact_accuracy"),
                    "unseen_count": m3_unseen.get("n_samples"),
                    "unseen_correct": m3_unseen.get("correct_count") or _integer_correct(m3_unseen.get("exact_accuracy"), m3_unseen.get("n_samples")),
                    "unseen_accuracy": m3_unseen.get("exact_accuracy"),
                    "seen_minus_unseen_pp": round((m3_seen_e.get("exact_accuracy", 0) - m3_unseen.get("exact_accuracy", 0)) * 100, 4) if (m3_seen_e and m3_unseen) else None,
                    "weighted_verification": _verify_weighted_partition(
                        m3_n, m3_acc,
                        [(m3_seen_e.get("n_samples"), m3_seen_e.get("exact_accuracy")), (m3_unseen.get("n_samples"), m3_unseen.get("exact_accuracy"))],
                    ) if (m3_seen_e and m3_unseen) else {"verified": False},
                },
                "exact_normalized_complement": {
                    "available": False,
                    "definition_label": "Exact case-sensitive product_name_normalized (Not evaluated for E3 M3; uses canonical key primary)",
                },
            },
        })
    else:
        models.append({
            "id": "e3_m3",
            "experiment": "E3",
            "arm": "C1",
            "model_name": "E3 Model 3 — Combined LaBSE + Dual CORAL & Softmax MLP (C1)",
            "short_name": "M3: LaBSE + CORAL/Softmax (C1)",
            "modality": "Combined (product_name + ingredients, C1)",
            "evaluation_unit": "Unavailable",
            "available": False,
            "source_file": "finalyearproj/results/phase2a/e3_m3_combined_labse_dual_mlp/e3_m3_summary.json",
            "unavailable_reason": "Saved E3 M3 summary artifact not found.",
        })

    # ---- E3 Model 4 (Combined Joined LaBSE + M6-F 1/i Ingredient Pooling + 4-Block TF-IDF/SVD MLP) ----
    e3_m4_dir = phase2a / "e3_m4_labse_ingredient_pooling_tfidf_svd_mlp"
    e3_m4_sum = _load_json(e3_m4_dir / "e3_m4_summary.json")
    if e3_m4_sum:
        m4_val = e3_m4_sum.get("ensemble_validation_metrics") or {}
        m4_ft = e3_m4_sum.get("ensemble_test_metrics") or {}
        m4_su = e3_m4_sum.get("seen_unseen_metrics") or {}
        m4_seen_e = m4_su.get("canonical_seen_plus_empty") or {}
        m4_unseen = m4_su.get("canonical_unseen") or {}

        m4_n = m4_ft.get("n_samples")
        m4_acc = m4_ft.get("exact_accuracy")
        m4_k = e3_m4_sum.get("k_completed_of_5", 5)

        models.append({
            "id": "e3_m4",
            "experiment": "E3",
            "arm": "C1",
            "model_name": "E3 Model 4 — Combined LaBSE + Ingredient 1/i Pooling + TF-IDF/SVD MLP (C1)",
            "short_name": "M4: LaBSE + 1/i Pool + SVD (C1)",
            "modality": "Combined (1,792-d: [Joined LaBSE 768 | M6-F 1/i Pool 768 | 4-Block TF-IDF SVD 256])",
            "evaluation_unit": f"{m4_k}-seed probability ensemble",
            "available": True,
            "source_file": "finalyearproj/results/phase2a/e3_m4_labse_ingredient_pooling_tfidf_svd_mlp/e3_m4_summary.json",
            "validation_metrics": {
                "available": bool(m4_val),
                "n_samples": m4_val.get("n_samples"),
                "metrics": _extract_metrics(m4_val),
            },
            "full_test": {
                "n_samples": m4_n,
                "correct_count": _integer_correct(m4_acc, m4_n),
                "incorrect_count": (
                    m4_n - _integer_correct(m4_acc, m4_n)
                ) if (m4_n and _integer_correct(m4_acc, m4_n) is not None) else None,
                "metrics": _extract_metrics(m4_ft),
            },
            "seen_unseen": {
                "authoritative_definition": "canonical_product_name_key_primary",
                "product_name_key_complement": {
                    "available": bool(m4_seen_e and m4_unseen),
                    "definition_label": "Canonical product_name_key complement (2,176 Seen+Empty / 4,650 Unseen)",
                    "seen_count": m4_seen_e.get("n_samples"),
                    "seen_correct": _integer_correct(m4_seen_e.get("exact_accuracy"), m4_seen_e.get("n_samples")),
                    "seen_accuracy": m4_seen_e.get("exact_accuracy"),
                    "unseen_count": m4_unseen.get("n_samples"),
                    "unseen_correct": _integer_correct(m4_unseen.get("exact_accuracy"), m4_unseen.get("n_samples")),
                    "unseen_accuracy": m4_unseen.get("exact_accuracy"),
                    "seen_minus_unseen_pp": round((m4_seen_e.get("exact_accuracy", 0) - m4_unseen.get("exact_accuracy", 0)) * 100, 4) if (m4_seen_e and m4_unseen) else None,
                    "weighted_verification": _verify_weighted_partition(
                        m4_n, m4_acc,
                        [(m4_seen_e.get("n_samples"), m4_seen_e.get("exact_accuracy")), (m4_unseen.get("n_samples"), m4_unseen.get("exact_accuracy"))],
                    ) if (m4_seen_e and m4_unseen) else {"verified": False},
                },
                "exact_normalized_complement": {
                    "available": False,
                    "definition_label": "Exact case-sensitive product_name_normalized (Not evaluated for E3 M4; uses canonical key primary)",
                },
            },
        })
    else:
        models.append({
            "id": "e3_m4",
            "experiment": "E3",
            "arm": "C1",
            "model_name": "E3 Model 4 — Combined LaBSE + Ingredient 1/i Pooling + TF-IDF/SVD MLP (C1)",
            "short_name": "M4: LaBSE + 1/i Pool + SVD (C1)",
            "modality": "Combined (product_name + ingredients, C1)",
            "evaluation_unit": "Unavailable",
            "available": False,
            "source_file": "finalyearproj/results/phase2a/e3_m4_labse_ingredient_pooling_tfidf_svd_mlp/e3_m4_summary.json",
            "unavailable_reason": "Saved E3 M4 summary artifact not found.",
        })

    # ---- E3 Model 5 (Combined Multilingual MPNet + Softmax MLP) ----
    e3_m5_dir = phase2a / "e3_m5_combined_mpnet_softmax_mlp"
    e3_m5_sum = _load_json(e3_m5_dir / "e3_m5_summary.json")
    if e3_m5_sum:
        m5_val = e3_m5_sum.get("ensemble_validation_metrics") or {}
        m5_ft = e3_m5_sum.get("ensemble_test_metrics") or {}
        m5_su = e3_m5_sum.get("seen_unseen_metrics") or {}
        m5_seen_e = m5_su.get("canonical_seen_plus_empty") or {}
        m5_unseen = m5_su.get("canonical_unseen") or {}

        m5_n = m5_ft.get("n_samples")
        m5_acc = m5_ft.get("exact_accuracy")
        m5_k = e3_m5_sum.get("k_completed_of_5", 5)

        models.append({
            "id": "e3_m5_mpnet",
            "experiment": "E3",
            "arm": "C1",
            "model_name": "E3 Model 5 — Combined Multilingual MPNet + Softmax MLP (C1)",
            "short_name": "M5: Multilingual MPNet (C1)",
            "modality": "Combined (768-d frozen Multilingual MPNet, max_seq=128)",
            "evaluation_unit": f"{m5_k}-seed probability ensemble",
            "available": True,
            "source_file": "finalyearproj/results/phase2a/e3_m5_combined_mpnet_softmax_mlp/e3_m5_summary.json",
            "validation_metrics": {
                "available": bool(m5_val),
                "n_samples": m5_val.get("n_samples"),
                "metrics": _extract_metrics(m5_val),
            },
            "full_test": {
                "n_samples": m5_n,
                "correct_count": _integer_correct(m5_acc, m5_n),
                "incorrect_count": (
                    m5_n - _integer_correct(m5_acc, m5_n)
                ) if (m5_n and _integer_correct(m5_acc, m5_n) is not None) else None,
                "metrics": _extract_metrics(m5_ft),
            },
            "seen_unseen": {
                "authoritative_definition": "canonical_product_name_key_primary",
                "product_name_key_complement": {
                    "available": bool(m5_seen_e and m5_unseen),
                    "definition_label": "Canonical product_name_key complement (2,176 Seen+Empty / 4,650 Unseen)",
                    "seen_count": m5_seen_e.get("n_samples"),
                    "seen_correct": _integer_correct(m5_seen_e.get("exact_accuracy"), m5_seen_e.get("n_samples")),
                    "seen_accuracy": m5_seen_e.get("exact_accuracy"),
                    "unseen_count": m5_unseen.get("n_samples"),
                    "unseen_correct": _integer_correct(m5_unseen.get("exact_accuracy"), m5_unseen.get("n_samples")),
                    "unseen_accuracy": m5_unseen.get("exact_accuracy"),
                    "seen_minus_unseen_pp": round((m5_seen_e.get("exact_accuracy", 0) - m5_unseen.get("exact_accuracy", 0)) * 100, 4) if (m5_seen_e and m5_unseen) else None,
                    "weighted_verification": _verify_weighted_partition(
                        m5_n, m5_acc,
                        [(m5_seen_e.get("n_samples"), m5_seen_e.get("exact_accuracy")), (m5_unseen.get("n_samples"), m5_unseen.get("exact_accuracy"))],
                    ) if (m5_seen_e and m5_unseen) else {"verified": False},
                },
                "exact_normalized_complement": {
                    "available": False,
                    "definition_label": "Exact case-sensitive product_name_normalized (Not evaluated for E3 M5; uses canonical key primary)",
                },
            },
        })
    else:
        models.append({
            "id": "e3_m5_mpnet",
            "experiment": "E3",
            "arm": "C1",
            "model_name": "E3 Model 5 — Combined Multilingual MPNet + Softmax MLP (C1)",
            "short_name": "M5: Multilingual MPNet (C1)",
            "modality": "Combined (product_name + ingredients, C1)",
            "evaluation_unit": "Unavailable",
            "available": False,
            "source_file": "finalyearproj/results/phase2a/e3_m5_combined_mpnet_softmax_mlp/e3_m5_summary.json",
            "unavailable_reason": "Saved E3 M5 summary artifact not found.",
        })

    # ---- E4-A (Complete Multi-Feature Eco-Grade Prediction Using E3 M4 Without Stage 1) ----
    e4_a_dir = phase2a / "e4_a_complete_without_stage1"
    e4_a_sum = _load_json(e4_a_dir / "e4_a_summary.json")
    if e4_a_sum:
        e4a_val = e4_a_sum.get("ensemble_validation_metrics") or {}
        e4a_ft = e4_a_sum.get("ensemble_test_metrics") or {}
        e4a_sgs = e4_a_sum.get("subgroups") or []
        e4a_unseen = next((g for g in e4a_sgs if str(g.get("subgroup", "")).startswith("2.")), None)
        e4a_seen_e = next((g for g in e4a_sgs if str(g.get("subgroup", "")).startswith("3.")), None)

        e4a_n = e4a_ft.get("n_samples")
        e4a_acc = e4a_ft.get("exact_accuracy")
        e4a_k = e4_a_sum.get("k_completed_of_5", 5)

        unseen_n = e4a_unseen.get("n_samples") if e4a_unseen else None
        unseen_acc = (e4a_unseen.get("e4_a") or {}).get("exact_accuracy") if e4a_unseen else None
        seen_n = e4a_seen_e.get("n_samples") if e4a_seen_e else None
        seen_acc = (e4a_seen_e.get("e4_a") or {}).get("exact_accuracy") if e4a_seen_e else None

        models.append({
            "id": "e4_a",
            "experiment": "E4",
            "arm": "E4-A",
            "model_name": "E4-A — Complete Multi-Feature E3 M4 (Name + Ing + Packaging + Nutrition + Category, No Stage 1)",
            "short_name": "E4-A: Multi-Feature E3 M4 (2,208-d)",
            "modality": "Metadata-Assisted Multi-Feature (2,208-d: E3 M4 1,792 + Packaging 64 + Nutrition 18 + Category 334)",
            "evaluation_unit": f"{e4a_k}-seed probability ensemble",
            "available": True,
            "source_file": "finalyearproj/results/phase2a/e4_a_complete_without_stage1/e4_a_summary.json",
            "validation_metrics": {
                "available": bool(e4a_val),
                "n_samples": e4a_val.get("n_samples"),
                "metrics": _extract_metrics(e4a_val),
            },
            "full_test": {
                "n_samples": e4a_n,
                "correct_count": _integer_correct(e4a_acc, e4a_n),
                "incorrect_count": (
                    e4a_n - _integer_correct(e4a_acc, e4a_n)
                ) if (e4a_n and _integer_correct(e4a_acc, e4a_n) is not None) else None,
                "metrics": _extract_metrics(e4a_ft),
            },
            "seen_unseen": {
                "authoritative_definition": "canonical_product_name_key_primary",
                "product_name_key_complement": {
                    "available": bool(seen_n and unseen_n and seen_acc is not None and unseen_acc is not None),
                    "definition_label": "Canonical product_name_key complement (2,176 Seen+Empty / 4,650 Unseen)",
                    "seen_count": seen_n,
                    "seen_correct": _integer_correct(seen_acc, seen_n),
                    "seen_accuracy": seen_acc,
                    "unseen_count": unseen_n,
                    "unseen_correct": _integer_correct(unseen_acc, unseen_n),
                    "unseen_accuracy": unseen_acc,
                    "seen_minus_unseen_pp": round((seen_acc - unseen_acc) * 100, 4) if (seen_acc is not None and unseen_acc is not None) else None,
                    "weighted_verification": _verify_weighted_partition(
                        e4a_n, e4a_acc,
                        [(seen_n, seen_acc), (unseen_n, unseen_acc)],
                    ) if (seen_n and unseen_n and seen_acc is not None and unseen_acc is not None) else {"verified": False},
                },
                "exact_normalized_complement": {
                    "available": False,
                    "definition_label": "Exact case-sensitive product_name_normalized (Not evaluated for E4-A; uses canonical key primary)",
                },
            },
        })
    else:
        models.append({
            "id": "e4_a",
            "experiment": "E4",
            "arm": "E4-A",
            "model_name": "E4-A — Complete Multi-Feature E3 M4 (Without Stage 1)",
            "short_name": "E4-A: Multi-Feature E3 M4",
            "modality": "Metadata-Assisted Multi-Feature (2,208-d)",
            "evaluation_unit": "Unavailable",
            "available": False,
            "source_file": "finalyearproj/results/phase2a/e4_a_complete_without_stage1/e4_a_summary.json",
            "unavailable_reason": "Saved E4-A summary artifact not found.",
        })

    # Verify E3 M1 saved test_predictions.csv directly against saved C1 full_test_metrics
    pred_csv = e3_dir / "test_predictions.csv"
    e3_pred_check: Dict[str, Any] = {"available": False}
    if pred_csv.exists():
        total_rows = 0
        correct_rows = 0
        with open(pred_csv, newline="") as f:
            for row in csv.DictReader(f):
                total_rows += 1
                if row.get("true_grade") == row.get("predicted_grade"):
                    correct_rows += 1
        c1_saved_acc = (e3_test.get("C1") or {}).get("exact_accuracy")
        e3_pred_check = {
            "available": True,
            "file": "finalyearproj/results/phase2a/e3_m1_combined_tfidf_logreg/test_predictions.csv",
            "total_rows": total_rows,
            "correct_rows": correct_rows,
            "computed_exact_accuracy": correct_rows / total_rows if total_rows else None,
            "saved_metric_exact_accuracy": c1_saved_acc,
            "matches_saved_metric": (
                c1_saved_acc is not None and abs((correct_rows / total_rows) - float(c1_saved_acc)) < 1e-12
            ),
        }

    m2_pred_csv = e3_m2_dir / "predictions" / "e3_m2_test_predictions.csv"
    e3_m2_pred_check: Dict[str, Any] = {"available": False}
    if m2_pred_csv.exists() and e3_m2_sum:
        m2_tot = 0
        m2_corr = 0
        with open(m2_pred_csv, newline="") as f:
            for row in csv.DictReader(f):
                m2_tot += 1
                if row.get("true_grade") == row.get("predicted_grade"):
                    m2_corr += 1
        m2_saved_acc = (e3_m2_sum.get("full_test_metrics") or {}).get("exact_accuracy")
        e3_m2_pred_check = {
            "available": True,
            "file": "finalyearproj/results/phase2a/e3_m2_combined_tfidf_xgboost/predictions/e3_m2_test_predictions.csv",
            "total_rows": m2_tot,
            "correct_rows": m2_corr,
            "computed_exact_accuracy": m2_corr / m2_tot if m2_tot else None,
            "saved_metric_exact_accuracy": m2_saved_acc,
            "matches_saved_metric": (
                m2_saved_acc is not None and abs((m2_corr / m2_tot) - float(m2_saved_acc)) < 1e-12
            ),
        }

    m3_pred_csv = e3_m3_dir / "predictions" / "e3_m3_ensemble_blend_test_predictions.csv"
    e3_m3_pred_check: Dict[str, Any] = {"available": False}
    if m3_pred_csv.exists() and e3_m3_sum:
        m3_tot = 0
        m3_corr = 0
        with open(m3_pred_csv, newline="") as f:
            for row in csv.DictReader(f):
                m3_tot += 1
                if row.get("true_grade") == row.get("predicted_grade"):
                    m3_corr += 1
        m3_saved_acc = ((e3_m3_sum.get("ensemble_full_test_metrics") or {}).get("blend") or {}).get("exact_accuracy")
        e3_m3_pred_check = {
            "available": True,
            "file": "finalyearproj/results/phase2a/e3_m3_combined_labse_dual_mlp/predictions/e3_m3_ensemble_blend_test_predictions.csv",
            "total_rows": m3_tot,
            "correct_rows": m3_corr,
            "computed_exact_accuracy": m3_corr / m3_tot if m3_tot else None,
            "saved_metric_exact_accuracy": m3_saved_acc,
            "matches_saved_metric": (
                m3_saved_acc is not None and abs((m3_corr / m3_tot) - float(m3_saved_acc)) < 1e-12
            ),
        }

    m4_pred_csv = e3_m4_dir / "predictions" / "e3_m4_ensemble_test_predictions.csv"
    e3_m4_pred_check: Dict[str, Any] = {"available": False}
    if m4_pred_csv.exists() and e3_m4_sum:
        m4_tot = 0
        m4_corr = 0
        with open(m4_pred_csv, newline="") as f:
            for row in csv.DictReader(f):
                m4_tot += 1
                if row.get("true_grade") == row.get("predicted_grade"):
                    m4_corr += 1
        m4_saved_acc = (e3_m4_sum.get("ensemble_test_metrics") or {}).get("exact_accuracy")
        e3_m4_pred_check = {
            "available": True,
            "file": "finalyearproj/results/phase2a/e3_m4_labse_ingredient_pooling_tfidf_svd_mlp/predictions/e3_m4_ensemble_test_predictions.csv",
            "total_rows": m4_tot,
            "correct_rows": m4_corr,
            "computed_exact_accuracy": m4_corr / m4_tot if m4_tot else None,
            "saved_metric_exact_accuracy": m4_saved_acc,
            "matches_saved_metric": (
                m4_saved_acc is not None and abs((m4_corr / m4_tot) - float(m4_saved_acc)) < 1e-12
            ),
        }

    m5_pred_csv = e3_m5_dir / "predictions" / "e3_m5_mpnet_ensemble_test_predictions.csv"
    e3_m5_pred_check: Dict[str, Any] = {"available": False}
    if m5_pred_csv.exists() and e3_m5_sum:
        m5_tot = 0
        m5_corr = 0
        with open(m5_pred_csv, newline="") as f:
            for row in csv.DictReader(f):
                m5_tot += 1
                if row.get("true_grade") == row.get("predicted_grade"):
                    m5_corr += 1
        m5_saved_acc = (e3_m5_sum.get("ensemble_test_metrics") or {}).get("exact_accuracy")
        e3_m5_pred_check = {
            "available": True,
            "file": "finalyearproj/results/phase2a/e3_m5_combined_mpnet_softmax_mlp/predictions/e3_m5_mpnet_ensemble_test_predictions.csv",
            "total_rows": m5_tot,
            "correct_rows": m5_corr,
            "computed_exact_accuracy": m5_corr / m5_tot if m5_tot else None,
            "saved_metric_exact_accuracy": m5_saved_acc,
            "matches_saved_metric": (
                m5_saved_acc is not None and abs((m5_corr / m5_tot) - float(m5_saved_acc)) < 1e-12
            ),
        }

    e4_a_pred_csv = e4_a_dir / "predictions" / "e4_a_ensemble_test_predictions.csv"
    e4_a_pred_check: Dict[str, Any] = {"available": False}
    if e4_a_pred_csv.exists() and e4_a_sum:
        e4a_tot = 0
        e4a_corr = 0
        with open(e4_a_pred_csv, newline="") as f:
            for row in csv.DictReader(f):
                e4a_tot += 1
                if row.get("true_grade") == row.get("predicted_grade"):
                    e4a_corr += 1
        e4a_saved_acc = (e4_a_sum.get("ensemble_test_metrics") or {}).get("exact_accuracy")
        e4_a_pred_check = {
            "available": True,
            "file": "finalyearproj/results/phase2a/e4_a_complete_without_stage1/predictions/e4_a_ensemble_test_predictions.csv",
            "total_rows": e4a_tot,
            "correct_rows": e4a_corr,
            "computed_exact_accuracy": e4a_corr / e4a_tot if e4a_tot else None,
            "saved_metric_exact_accuracy": e4a_saved_acc,
            "matches_saved_metric": (
                e4a_saved_acc is not None and abs((e4a_corr / e4a_tot) - float(e4a_saved_acc)) < 1e-12
            ),
        }

    try:
        e3_showcase: Optional[Dict[str, Any]] = load_e3_m1_payload(root)
    except FileNotFoundError:
        e3_showcase = None

    return {
        "dataset_overview": {
            "split_strategy": approval.get("primary_strategy"),
            "split_counts": {
                "train": approval.get("train_rows"),
                "validation": approval.get("validation_rows"),
                "test": approval.get("test_rows"),
            },
            "grade_order": ["A+", "A", "B", "C", "D", "E", "F"],
            "seen_unseen_audit": e3_audit,
        },
        "models": models,
        "e3_m1_showcase": e3_showcase,
        "e3_m2_showcase": e3_m2_sum,
        "e3_m3_showcase": e3_m3_sum,
        "e3_m4_showcase": e3_m4_sum,
        "e3_m5_showcase": e3_m5_sum,
        "e4_a_showcase": e4_a_sum,
        "integrity_checks": {
            "e3_c1_predictions_verification": e3_pred_check,
            "e3_m2_predictions_verification": e3_m2_pred_check,
            "e3_m3_predictions_verification": e3_m3_pred_check,
            "e3_m4_predictions_verification": e3_m4_pred_check,
            "e3_m5_predictions_verification": e3_m5_pred_check,
            "e4_a_predictions_verification": e4_a_pred_check,
            "weighted_partition_summary": [
                {
                    "id": m["id"],
                    "short_name": m["short_name"],
                    "experiment": m["experiment"],
                    "checks": {
                        k: v.get("weighted_verification")
                        for k, v in (m.get("seen_unseen") or {}).items()
                        if isinstance(v, dict) and "weighted_verification" in v
                    },
                }
                for m in models
                if m.get("available")
            ],
        },
    }
