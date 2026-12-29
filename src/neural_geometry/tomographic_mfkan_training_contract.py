from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from neural_geometry.cli_validation import emit_validation_result
from neural_geometry.smoke_gpt2 import assert_path_outside_repo, utc_timestamp
from neural_geometry.tomographic_scan import write_json
from neural_geometry.tomographic_surrogate_baseline import BASELINE_SCHEMA_VERSION, validate_baseline_observer
from neural_geometry.tomographic_surrogate_dataset import DATASET_SCHEMA_VERSION, validate_surrogate_dataset


CONTRACT_SCHEMA_VERSION = "sno.tomographic_mfkan_training_contract.v0"
CONTRACT_EVIDENCE_CLASS = "DIAGNOSTIC_MFKAN_TRAINING_CONTRACT"
CONTRACT_CLAIM_CLASSIFICATION = "tomographic_mfkan_training_contract_not_model_evidence"


def _class_balance(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts = Counter("pass" if row["passed_exploratory_gate"] else "fail" for row in rows)
    return dict(sorted(counts.items()))


def _field_counts(rows: list[dict[str, Any]], field: str) -> dict[str, int]:
    return dict(sorted(Counter(str(row.get(field)) for row in rows).items()))


def _baseline_summary(report: dict[str, Any]) -> dict[str, Any]:
    observers = report.get("observer_reports", [])
    by_name = {observer["observer_name"]: observer for observer in observers}
    return {
        "observer_count": len(observers),
        "required_baselines_present": sorted(by_name),
        "role_rate_accuracy": by_name.get("role_rate", {}).get("accuracy"),
        "majority_accuracy": by_name.get("majority_pass_rate", {}).get("accuracy"),
        "nearest_centroid_accuracy": by_name.get("nearest_centroid_numeric", {}).get("accuracy"),
        "leakage_warning": "role_rate is expected to be a strong leakage-sensitive baseline; MFKAN must beat it under grouped splits, not only in-sample.",
    }


def build_training_contract(*, dataset: dict[str, Any], baseline_report: dict[str, Any]) -> dict[str, Any]:
    validate_surrogate_dataset(dataset)
    validate_baseline_observer(baseline_report)
    if baseline_report.get("schema_version") != BASELINE_SCHEMA_VERSION:
        raise ValueError("unsupported baseline report schema")
    rows = list(dataset["rows"])
    model_keys = sorted({str(row["model_key"]) for row in rows})
    prompt_sets = sorted({str(row["prompt_set_id"]) for row in rows})
    return {
        "schema_version": CONTRACT_SCHEMA_VERSION,
        "created_at": utc_timestamp(),
        "evidence_class": CONTRACT_EVIDENCE_CLASS,
        "claim_classification": CONTRACT_CLAIM_CLASSIFICATION,
        "source_dataset_schema_version": dataset.get("schema_version"),
        "source_baseline_schema_version": baseline_report.get("schema_version"),
        "source_scan_ids": dataset.get("source_scan_ids", []),
        "row_count": len(rows),
        "model_count": len(model_keys),
        "prompt_set_count": len(prompt_sets),
        "class_balance": _class_balance(rows),
        "model_counts": _field_counts(rows, "model_key"),
        "role_counts": _field_counts(rows, "role"),
        "panel_family_counts": _field_counts(rows, "panel_family"),
        "zoom_priority_counts": _field_counts(rows, "zoom_priority"),
        "input_features": {
            "categorical": ["model_key", "model_family", "prompt_set_id", "panel_family", "role", "metric", "resolution_level", "zoom_priority"],
            "numeric": ["model_scale_rank", "hidden_state_tensor_count", "best_layer_index", "normalized_layer_depth", "permutation_percentile", "paired_control_passed"],
            "excluded_leakage_sensitive_by_default": ["observed_spearman", "passed_exploratory_gate", "zoom_target_membership"],
        },
        "targets": {
            "primary": "passed_exploratory_gate",
            "secondary": ["observed_spearman", "zoom_priority"],
        },
        "mfkan_architecture_contract": {
            "model_family": "multiresolution_additive_basis_surrogate_observer",
            "role": "DSSM-style surrogate over tomographic observer-frame rows",
            "basis_groups": [
                "model_scale_basis",
                "normalized_layer_depth_basis",
                "panel_family_basis",
                "role_control_basis",
                "metric_basis",
                "resolution_basis",
                "scale_layer_interaction_residual",
                "panel_layer_interaction_residual",
            ],
            "outputs": ["pass_probability", "spearman_estimate", "abstention_uncertainty", "zoom_priority_score"],
            "minimum_required_baselines": [
                "majority_pass_rate",
                "role_rate",
                "panel_family_rate",
                "zoom_priority_rate",
                "nearest_centroid_numeric",
            ],
            "escalation_rule": "Do not interpret MFKAN unless it improves over role_rate and panel_family_rate under grouped splits and preserves operation-null uncertainty.",
        },
        "split_plan": {
            "required": ["leave_one_model_out", "leave_one_prompt_panel_out", "train_z1_test_z2_when_available"],
            "blocked_claims_if_missing": ["scale generalization", "panel generalization", "resolution generalization"],
        },
        "metrics": {
            "classification": ["accuracy", "brier_score", "auroc_if_class_balance_allows", "calibration_bins", "abstention_coverage_error"],
            "regression": ["spearman_mae", "spearman_rmse", "rank_correlation"],
            "decision_quality": ["top_k_zoom_target_recall", "false_positive_zoom_rate", "null_region_preservation"],
        },
        "baseline_summary": _baseline_summary(baseline_report),
        "readiness": {
            "contract_ready_for_runner": True,
            "runner_implemented": False,
            "neural_claims_allowed": False,
        },
        "limitations": [
            "training contract only; no MFKAN model is trained here",
            "MFKAN is a surrogate observer over tomographic atlas rows, not a source of geometric truth",
            "small row counts and role leakage make grouped-split baselines mandatory",
            "does not validate SNO, topology recovery, arithmetic mechanisms, behavior alignment, steering, or production readiness",
        ],
    }


def validate_training_contract(contract: dict[str, Any]) -> dict[str, Any]:
    if contract.get("schema_version") != CONTRACT_SCHEMA_VERSION:
        raise ValueError("unsupported tomographic MFKAN training contract schema")
    if contract.get("evidence_class") != CONTRACT_EVIDENCE_CLASS:
        raise ValueError("invalid MFKAN contract evidence_class")
    if contract.get("claim_classification") != CONTRACT_CLAIM_CLASSIFICATION:
        raise ValueError("invalid MFKAN contract claim_classification")
    if contract.get("readiness", {}).get("runner_implemented") is not False:
        raise ValueError("training contract must not claim runner implementation")
    required = set(contract.get("mfkan_architecture_contract", {}).get("minimum_required_baselines", []))
    present = set(contract.get("baseline_summary", {}).get("required_baselines_present", []))
    missing = sorted(required - present)
    if missing:
        raise ValueError(f"MFKAN contract missing required baselines: {missing}")
    if contract.get("row_count", 0) < 1:
        raise ValueError("MFKAN contract requires at least one surrogate row")
    serialized = json.dumps(contract, sort_keys=True).lower()
    prohibited = ["validated sno", "production ready", "steering safe"]
    leaked = [marker for marker in prohibited if marker in serialized]
    if leaked:
        raise ValueError(f"MFKAN contract contains prohibited claim text: {leaked}")
    return {
        "schema_version": "sno.tomographic_mfkan_training_contract_validation.v0",
        "valid": True,
        "row_count": contract.get("row_count"),
        "model_count": contract.get("model_count"),
        "prompt_set_count": contract.get("prompt_set_count"),
        "runner_implemented": contract.get("readiness", {}).get("runner_implemented"),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build a metadata-only MFKAN training contract for tomographic surrogate rows.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--baseline-report", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    output = args.output.expanduser().resolve()
    assert_path_outside_repo(output, args.repo_root.resolve())
    contract = build_training_contract(
        dataset=json.loads(args.dataset.read_text()),
        baseline_report=json.loads(args.baseline_report.read_text()),
    )
    validation = validate_training_contract(contract)
    write_json(output, contract)
    print(json.dumps({"output": str(output), "validation": validation}, indent=2, sort_keys=True))


def validate_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate tomographic MFKAN training contract.")
    parser.add_argument("--contract", required=True, type=Path)
    args = parser.parse_args(argv)
    emit_validation_result(validate_training_contract(json.loads(args.contract.read_text())))
