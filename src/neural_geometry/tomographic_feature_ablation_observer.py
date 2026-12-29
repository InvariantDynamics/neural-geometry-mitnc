from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from neural_geometry.cli_validation import emit_validation_result
from neural_geometry.smoke_gpt2 import assert_path_outside_repo, utc_timestamp
from neural_geometry.tomographic_feature_baseline_observer import (
    BASELINE_SCHEMA_VERSION,
    _attach_splits,
    _evaluate,
    _nearest_centroid_predictions,
    _split_rows,
    validate_feature_baseline_observer,
)
from neural_geometry.tomographic_feature_dataset import FEATURE_DATASET_SCHEMA_VERSION, validate_feature_dataset
from neural_geometry.tomographic_feature_split_contract import SPLIT_CONTRACT_SCHEMA_VERSION, validate_feature_split_contract
from neural_geometry.tomographic_scan import write_json


FEATURE_ABLATION_SCHEMA_VERSION = "sno.tomographic_feature_ablation_observer.v0"
FEATURE_ABLATION_EVIDENCE_CLASS = "DIAGNOSTIC_TOMOGRAPHIC_FEATURE_ABLATION_OBSERVER"
FEATURE_ABLATION_CLAIM_CLASSIFICATION = "tomographic_feature_ablation_observer_not_model_evidence"

MODEL_METADATA_NUMERIC = {"model_scale_rank", "hidden_state_tensor_count"}
LAYER_DEPTH_NUMERIC = {"layer_index", "normalized_layer_depth"}
DISTANCE_GEOMETRY_NUMERIC = {
    "structure_neighbor_distance_mean",
    "non_neighbor_distance_mean",
    "neighbor_non_neighbor_margin",
    "neighbor_non_neighbor_ratio",
    "distance_unit_count",
    "pair_count",
    "structure_neighbor_pair_count",
    "non_neighbor_pair_count",
}
ACTIVATION_SUMMARY_NUMERIC = {"activation_mean", "activation_std", "activation_min", "activation_max", "activation_l2_norm_mean"}
PANEL_CONCEPT_CATEGORICAL = {"panel_family", "ground_truth_topology", "concept_family"}
MODEL_CATEGORICAL = {"model_family"}


def _allowed_subset(allowed: dict[str, Any], *, numeric: set[str] | None = None, categorical: set[str] | None = None, drop_numeric: set[str] | None = None, drop_categorical: set[str] | None = None) -> dict[str, list[str]]:
    allowed_numeric = [str(field) for field in allowed.get("numeric", [])]
    allowed_categorical = [str(field) for field in allowed.get("categorical", [])]
    if numeric is not None:
        allowed_numeric = [field for field in allowed_numeric if field in numeric]
    if categorical is not None:
        allowed_categorical = [field for field in allowed_categorical if field in categorical]
    if drop_numeric:
        allowed_numeric = [field for field in allowed_numeric if field not in drop_numeric]
    if drop_categorical:
        allowed_categorical = [field for field in allowed_categorical if field not in drop_categorical]
    return {"numeric": allowed_numeric, "categorical": allowed_categorical}


def _ablation_specs(allowed: dict[str, Any]) -> list[dict[str, Any]]:
    numeric_all = set(str(field) for field in allowed.get("numeric", []))
    categorical_all = set(str(field) for field in allowed.get("categorical", []))
    return [
        {"ablation_id": "all_allowed_features", "allowed": _allowed_subset(allowed)},
        {"ablation_id": "no_model_metadata", "allowed": _allowed_subset(allowed, drop_numeric=MODEL_METADATA_NUMERIC, drop_categorical=MODEL_CATEGORICAL)},
        {"ablation_id": "no_panel_concept_categoricals", "allowed": _allowed_subset(allowed, drop_categorical=PANEL_CONCEPT_CATEGORICAL)},
        {"ablation_id": "no_layer_depth_fields", "allowed": _allowed_subset(allowed, drop_numeric=LAYER_DEPTH_NUMERIC)},
        {"ablation_id": "no_distance_geometry_fields", "allowed": _allowed_subset(allowed, drop_numeric=DISTANCE_GEOMETRY_NUMERIC)},
        {"ablation_id": "no_activation_summary_fields", "allowed": _allowed_subset(allowed, drop_numeric=ACTIVATION_SUMMARY_NUMERIC)},
        {"ablation_id": "distance_geometry_only", "allowed": _allowed_subset(allowed, numeric=DISTANCE_GEOMETRY_NUMERIC, categorical=set())},
        {"ablation_id": "activation_summary_only", "allowed": _allowed_subset(allowed, numeric=ACTIVATION_SUMMARY_NUMERIC, categorical=set())},
        {"ablation_id": "categorical_only", "allowed": _allowed_subset(allowed, numeric=set(), categorical=categorical_all)},
        {"ablation_id": "numeric_only", "allowed": _allowed_subset(allowed, numeric=numeric_all, categorical=set())},
    ]


def _baseline_nearest(report: dict[str, Any], split_name: str) -> dict[str, Any]:
    reports = report.get("evaluation_reports", {}).get(split_name, [])
    for item in reports:
        if isinstance(item, dict) and item.get("observer_name") == "nearest_centroid_aggregate_features_train_only":
            return item
    return {}


def _run_ablation(train_rows: list[dict[str, Any]], eval_rows: list[dict[str, Any]], allowed: dict[str, list[str]], *, ablation_id: str, baseline_nearest: dict[str, Any]) -> dict[str, Any]:
    predictions, feature_count = _nearest_centroid_predictions(train_rows, eval_rows, allowed)
    report = _evaluate(f"nearest_centroid_{ablation_id}", train_rows, eval_rows, predictions)
    accuracy = float(report.get("accuracy") or 0.0)
    brier = float(report.get("brier_score") or 0.0)
    baseline_accuracy = float(baseline_nearest.get("accuracy") or 0.0)
    baseline_brier = float(baseline_nearest.get("brier_score") or 0.0)
    report.update(
        {
            "ablation_id": ablation_id,
            "feature_count": feature_count,
            "numeric_features": allowed.get("numeric", []),
            "categorical_features": allowed.get("categorical", []),
            "accuracy_delta_vs_full_nearest_centroid": round(accuracy - baseline_accuracy, 6),
            "brier_delta_vs_full_nearest_centroid": round(brier - baseline_brier, 6),
            "raw_feature_vectors_rendered": False,
            "model_weights_rendered": False,
        }
    )
    return report


def _summarize(split_reports: list[dict[str, Any]]) -> dict[str, Any]:
    if not split_reports:
        return {"best_accuracy_ablation_id": None, "best_brier_ablation_id": None, "most_damaging_accuracy_drop_ablation_id": None}
    best_accuracy = max(split_reports, key=lambda item: float(item.get("accuracy") or 0.0))
    best_brier = min(split_reports, key=lambda item: float(item.get("brier_score") or 1.0))
    worst_delta = min(split_reports, key=lambda item: float(item.get("accuracy_delta_vs_full_nearest_centroid") or 0.0))
    return {
        "best_accuracy_ablation_id": best_accuracy.get("ablation_id"),
        "best_accuracy": best_accuracy.get("accuracy"),
        "best_brier_ablation_id": best_brier.get("ablation_id"),
        "best_brier_score": best_brier.get("brier_score"),
        "most_damaging_accuracy_drop_ablation_id": worst_delta.get("ablation_id"),
        "most_damaging_accuracy_delta": worst_delta.get("accuracy_delta_vs_full_nearest_centroid"),
    }


def build_feature_ablation_observer(*, dataset: dict[str, Any], split_contract: dict[str, Any], baseline_report: dict[str, Any]) -> dict[str, Any]:
    dataset_validation = validate_feature_dataset(dataset)
    if not dataset_validation["valid"]:
        raise ValueError(f"invalid feature dataset: {dataset_validation['errors']}")
    split_validation = validate_feature_split_contract(split_contract)
    if not split_validation["valid"]:
        raise ValueError(f"invalid split contract: {split_validation['errors']}")
    baseline_validation = validate_feature_baseline_observer(baseline_report)
    if not baseline_validation["valid"]:
        raise ValueError(f"invalid baseline report: {baseline_validation['errors']}")
    if dataset.get("schema_version") != FEATURE_DATASET_SCHEMA_VERSION or split_contract.get("schema_version") != SPLIT_CONTRACT_SCHEMA_VERSION or baseline_report.get("schema_version") != BASELINE_SCHEMA_VERSION:
        raise ValueError("unsupported dataset, split, or baseline schema")
    rows = _attach_splits(dataset, split_contract)
    by_split = _split_rows(rows)
    train_rows = by_split.get("TRAIN", [])
    dev_rows = by_split.get("DEV_HELDOUT_MODEL", [])
    test_rows = by_split.get("TEST_HELDOUT_MODEL", [])
    allowed = split_contract.get("feature_policy", {}).get("allowed_input_features", {})
    allowed_features = allowed if isinstance(allowed, dict) else {}
    specs = _ablation_specs(allowed_features)
    dev_reports = [_run_ablation(train_rows, dev_rows, spec["allowed"], ablation_id=spec["ablation_id"], baseline_nearest=_baseline_nearest(baseline_report, "dev_heldout_model")) for spec in specs]
    test_reports = [_run_ablation(train_rows, test_rows, spec["allowed"], ablation_id=spec["ablation_id"], baseline_nearest=_baseline_nearest(baseline_report, "test_heldout_model")) for spec in specs]
    return {
        "schema_version": FEATURE_ABLATION_SCHEMA_VERSION,
        "created_at": utc_timestamp(),
        "evidence_class": FEATURE_ABLATION_EVIDENCE_CLASS,
        "claim_classification": FEATURE_ABLATION_CLAIM_CLASSIFICATION,
        "source_dataset_schema_version": dataset.get("schema_version"),
        "source_split_contract_schema_version": split_contract.get("schema_version"),
        "source_baseline_schema_version": baseline_report.get("schema_version"),
        "source_row_count": dataset.get("row_count"),
        "target": "passed_exploratory_gate",
        "observer_family": "nearest_centroid_feature_family_ablation",
        "evaluation_reports": {"dev_heldout_model": dev_reports, "test_heldout_model": test_reports},
        "summary": {"dev_heldout_model": _summarize(dev_reports), "test_heldout_model": _summarize(test_reports)},
        "feature_policy": {
            "ablation_count": len(specs),
            "forbidden_input_features": split_contract.get("feature_policy", {}).get("forbidden_input_features", []),
            "excluded_by_default_pending_ablation": split_contract.get("feature_policy", {}).get("excluded_by_default_pending_ablation", []),
            "raw_feature_vectors_rendered": False,
        },
        "limitations": [
            "diagnostic ablation over aggregate tomographic feature rows only",
            "held-out TinyLlama evaluates public Llama-architecture plumbing generalization, not Meta Llama scientific validity",
            "does not render raw rows, raw feature vectors, prompts, activations, logits, distance matrices, or model weights",
            "does not validate SNO, topology recovery, arithmetic mechanisms, behavior alignment, steering, or production readiness",
        ],
    }


def validate_feature_ablation_observer(report: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    if report.get("schema_version") != FEATURE_ABLATION_SCHEMA_VERSION:
        errors.append("invalid_schema_version")
    if report.get("evidence_class") != FEATURE_ABLATION_EVIDENCE_CLASS:
        errors.append("invalid_evidence_class")
    if report.get("claim_classification") != FEATURE_ABLATION_CLAIM_CLASSIFICATION:
        errors.append("invalid_claim_classification")
    evals = report.get("evaluation_reports") if isinstance(report.get("evaluation_reports"), dict) else {}
    test_reports = evals.get("test_heldout_model", [])
    if not isinstance(test_reports, list) or len(test_reports) < 8:
        errors.append("missing_test_ablation_reports")
    else:
        ablation_ids = {item.get("ablation_id") for item in test_reports if isinstance(item, dict)}
        for required in {"all_allowed_features", "distance_geometry_only", "activation_summary_only", "categorical_only", "numeric_only"}:
            if required not in ablation_ids:
                errors.append(f"missing_ablation:{required}")
    policy = report.get("feature_policy") if isinstance(report.get("feature_policy"), dict) else {}
    if policy.get("raw_feature_vectors_rendered") is not False:
        errors.append("raw_feature_vectors_rendered")
    serialized = json.dumps(report, sort_keys=True).lower()
    for marker in ["prompt_text", ".safetensors", "validated sno", "production ready", "steering safe", "raw activations"]:
        if marker in serialized:
            errors.append(f"prohibited_marker:{marker}")
    return {
        "schema_version": "sno.tomographic_feature_ablation_observer_validation.v0",
        "valid": not errors,
        "errors": sorted(set(errors)),
        "source_row_count": report.get("source_row_count"),
        "test_summary": report.get("summary", {}).get("test_heldout_model", {}),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run feature-family ablations for the tomographic aggregate-feature nearest-centroid observer.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--split-contract", required=True, type=Path)
    parser.add_argument("--baseline-report", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    output = args.output.expanduser().resolve()
    assert_path_outside_repo(output, args.repo_root.resolve())
    report = build_feature_ablation_observer(dataset=json.loads(args.dataset.read_text()), split_contract=json.loads(args.split_contract.read_text()), baseline_report=json.loads(args.baseline_report.read_text()))
    validation = validate_feature_ablation_observer(report)
    if not validation["valid"]:
        raise ValueError(f"invalid tomographic feature ablation observer: {validation['errors']}")
    write_json(output, report)
    print(json.dumps({"output": str(output), "validation": validation}, indent=2, sort_keys=True))


def validate_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate tomographic feature-family ablation observer report.")
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args(argv)
    emit_validation_result(validate_feature_ablation_observer(json.loads(args.report.read_text())))
