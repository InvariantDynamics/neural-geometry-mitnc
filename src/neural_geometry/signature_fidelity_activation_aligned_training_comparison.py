from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from neural_geometry.cyclic_benchmark_gates import load_json, write_json
from neural_geometry.cyclic_tomography_atlas import PROHIBITED_RENDERED_SUBSTRINGS
from neural_geometry.signature_fidelity_activation_aligned_baseline_observer import (
    ALIGNED_BASELINE_OBSERVER_CLAIM_CLASSIFICATION,
    ALIGNED_BASELINE_OBSERVER_SCHEMA_VERSION,
    validate_aligned_activation_baseline_observer_report,
)
from neural_geometry.signature_fidelity_activation_aligned_rows import ALIGNED_ROWS_DATASET_CLAIM_CLASSIFICATION, validate_activation_aligned_rows_dataset
from neural_geometry.signature_fidelity_activation_aligned_rows_contract import ALIGNED_ROWS_OUTPUT_SCHEMA_VERSION
from neural_geometry.signature_fidelity_activation_aligned_comparison import metric_delta, metric_summary
from neural_geometry.signature_fidelity_activation_aligned_training_contract import (
    ALIGNED_TRAINING_CONTRACT_CLAIM_CLASSIFICATION,
    ALIGNED_TRAINING_CONTRACT_SCHEMA_VERSION,
    validate_aligned_activation_training_contract,
)
from neural_geometry.signature_fidelity_activation_aligned_training_runner import (
    ALIGNED_TRAINING_RUN_CLAIM_CLASSIFICATION,
    ALIGNED_TRAINING_RUN_SCHEMA_VERSION,
    build_aligned_activation_training_run,
    validate_aligned_activation_training_run,
)
from neural_geometry.signature_fidelity_surrogate_comparison import walk_for_prohibited_keys
from neural_geometry.smoke_gpt2 import assert_path_outside_repo, utc_timestamp


ALIGNED_TRAINING_COMPARISON_SCHEMA_VERSION = "sno.signature_fidelity_activation_aligned_training_comparison.v0"
ALIGNED_TRAINING_COMPARISON_EVIDENCE_CLASS = "SIGNATURE_FIDELITY_ACTIVATION_ALIGNED_TRAINING_COMPARISON_DIAGNOSTIC"
ALIGNED_TRAINING_COMPARISON_CLAIM_CLASSIFICATION = "activation_aligned_training_comparison_not_benchmark_claim"
ALIGNED_TRAINING_COMPARISON_VALIDATION_SCHEMA_VERSION = "sno.signature_fidelity_activation_aligned_training_comparison_validation.v0"
ALIGNED_TRAINING_COMPARISON_VALIDATION_EVIDENCE_CLASS = "SIGNATURE_FIDELITY_ACTIVATION_ALIGNED_TRAINING_COMPARISON_VALIDATION"
ALIGNED_TRAINING_COMPARISON_VALIDATION_CLAIM_CLASSIFICATION = "activation_aligned_training_comparison_validation_not_benchmark_claim"
ALIGNED_TRAINING_COMPARISON_PACKAGE_SCHEMA_VERSION = "sno.signature_fidelity_activation_aligned_training_comparison_package.v0"
ALIGNED_TRAINING_COMPARISON_PACKAGE_EVIDENCE_CLASS = "SIGNATURE_FIDELITY_ACTIVATION_ALIGNED_TRAINING_COMPARISON_PACKAGE"
ALIGNED_TRAINING_COMPARISON_PACKAGE_CLAIM_CLASSIFICATION = "activation_aligned_training_comparison_package_not_benchmark_claim"
ALIGNED_TRAINING_COMPARISON_PACKAGE_VALIDATION_SCHEMA_VERSION = "sno.signature_fidelity_activation_aligned_training_comparison_package_validation.v0"
ALIGNED_TRAINING_COMPARISON_PACKAGE_VALIDATION_EVIDENCE_CLASS = "SIGNATURE_FIDELITY_ACTIVATION_ALIGNED_TRAINING_COMPARISON_PACKAGE_VALIDATION"
ALIGNED_TRAINING_COMPARISON_PACKAGE_VALIDATION_CLAIM_CLASSIFICATION = "activation_aligned_training_comparison_package_validation_not_benchmark_claim"
ALIGNED_TRAINING_SENSITIVITY_SCHEMA_VERSION = "sno.signature_fidelity_activation_aligned_training_sensitivity.v0"
ALIGNED_TRAINING_SENSITIVITY_EVIDENCE_CLASS = "SIGNATURE_FIDELITY_ACTIVATION_ALIGNED_TRAINING_SENSITIVITY_DIAGNOSTIC"
ALIGNED_TRAINING_SENSITIVITY_CLAIM_CLASSIFICATION = "activation_aligned_training_sensitivity_not_benchmark_claim"
ALIGNED_TRAINING_SENSITIVITY_VALIDATION_SCHEMA_VERSION = "sno.signature_fidelity_activation_aligned_training_sensitivity_validation.v0"
ALIGNED_TRAINING_SENSITIVITY_VALIDATION_EVIDENCE_CLASS = "SIGNATURE_FIDELITY_ACTIVATION_ALIGNED_TRAINING_SENSITIVITY_VALIDATION"
ALIGNED_TRAINING_SENSITIVITY_VALIDATION_CLAIM_CLASSIFICATION = "activation_aligned_training_sensitivity_validation_not_benchmark_claim"
ALIGNED_TRAINING_SENSITIVITY_PACKAGE_SCHEMA_VERSION = "sno.signature_fidelity_activation_aligned_training_sensitivity_package.v0"
ALIGNED_TRAINING_SENSITIVITY_PACKAGE_EVIDENCE_CLASS = "SIGNATURE_FIDELITY_ACTIVATION_ALIGNED_TRAINING_SENSITIVITY_PACKAGE"
ALIGNED_TRAINING_SENSITIVITY_PACKAGE_CLAIM_CLASSIFICATION = "activation_aligned_training_sensitivity_package_not_benchmark_claim"
ALIGNED_TRAINING_SENSITIVITY_PACKAGE_VALIDATION_SCHEMA_VERSION = "sno.signature_fidelity_activation_aligned_training_sensitivity_package_validation.v0"
ALIGNED_TRAINING_SENSITIVITY_PACKAGE_VALIDATION_EVIDENCE_CLASS = "SIGNATURE_FIDELITY_ACTIVATION_ALIGNED_TRAINING_SENSITIVITY_PACKAGE_VALIDATION"
ALIGNED_TRAINING_SENSITIVITY_PACKAGE_VALIDATION_CLAIM_CLASSIFICATION = "activation_aligned_training_sensitivity_package_validation_not_benchmark_claim"

REQUIRED_CANDIDATE_IDS = {
    "aligned_activation_majority_class",
    "aligned_activation_linear_ridge",
    "aligned_activation_nearest_centroid",
    "aligned_activation_neural_runner",
}
REQUIRED_CONTROL_IDS = {"shuffled_training_labels", "randomized_activation_features", "feature_family_ablation"}


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def baseline_by_id(report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(row.get("baseline_id")): row for row in report.get("baselines", []) if isinstance(row, dict)}


def control_by_id(report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(row.get("control_id")): row for row in report.get("negative_controls", []) if isinstance(row, dict)}


def as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def as_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def accuracy_value(metrics: dict[str, Any]) -> float | None:
    value = metrics.get("accuracy")
    return float(value) if isinstance(value, int | float) else None


def brier_value(metrics: dict[str, Any]) -> float | None:
    value = metrics.get("multiclass_brier_score")
    return float(value) if isinstance(value, int | float) else None


def grouped_split_ready(report: dict[str, Any]) -> bool:
    raw_scope = report.get("scope")
    scope = raw_scope if isinstance(raw_scope, dict) else {}
    return scope.get("mode") == "declared_train_eval_split" and scope.get("random_row_splits_used") is False and not scope.get("leakage_group_overlap")


def control_metrics(training_run: dict[str, Any], control_id: str) -> dict[str, Any]:
    control = control_by_id(training_run).get(control_id, {})
    raw_evaluation = control.get("evaluation") if isinstance(control, dict) else {}
    return raw_evaluation if isinstance(raw_evaluation, dict) else {}


def parse_csv_ints(value: str) -> list[int]:
    parsed = [int(part.strip()) for part in value.split(",") if part.strip()]
    if not parsed:
        raise ValueError("expected at least one integer")
    return parsed


def parse_csv_strings(value: str) -> list[str]:
    parsed = [part.strip() for part in value.split(",") if part.strip()]
    if not parsed:
        raise ValueError("expected at least one seed")
    return parsed


def gate_status(*, evaluation_rows: int, runner: dict[str, Any], linear: dict[str, Any], centroid: dict[str, Any], shuffled: dict[str, Any], randomized: dict[str, Any]) -> dict[str, Any]:
    runner_accuracy = accuracy_value(runner)
    linear_accuracy = accuracy_value(linear)
    centroid_accuracy = accuracy_value(centroid)
    shuffled_accuracy = accuracy_value(shuffled)
    randomized_accuracy = accuracy_value(randomized)
    runner_brier = brier_value(runner)
    linear_brier = brier_value(linear)
    centroid_brier = brier_value(centroid)
    failed: list[str] = []
    if evaluation_rows < 2:
        failed.append("insufficient_rows")
    if runner_accuracy is None or linear_accuracy is None or centroid_accuracy is None:
        failed.append("missing_comparable_accuracy")
    elif runner_accuracy <= max(linear_accuracy, centroid_accuracy):
        failed.append("fail_no_aligned_baseline_improvement")
    if runner_brier is None or linear_brier is None or centroid_brier is None:
        failed.append("missing_comparable_brier")
    elif runner_brier >= min(linear_brier, centroid_brier):
        failed.append("fail_no_aligned_brier_improvement")
    if runner_accuracy is None or shuffled_accuracy is None or randomized_accuracy is None:
        failed.append("missing_control_accuracy")
    elif max(shuffled_accuracy, randomized_accuracy) >= runner_accuracy:
        failed.append("fail_control_not_degraded")
    return {
        "status": "pass_diagnostic_gate" if not failed else failed[0],
        "passed": not failed,
        "failed_conditions": failed,
        "criteria": {
            "minimum_evaluation_rows": 2,
            "runner_accuracy_must_exceed_aligned_linear_and_centroid": True,
            "runner_brier_must_be_lower_than_aligned_linear_and_centroid": True,
            "shuffled_and_randomized_controls_must_have_lower_accuracy_than_runner": True,
        },
    }


def build_aligned_activation_training_comparison(*, aligned_activation_baseline_report: dict[str, Any], aligned_activation_training_run: dict[str, Any]) -> dict[str, Any]:
    baseline_validation = validate_aligned_activation_baseline_observer_report(aligned_activation_baseline_report)
    training_validation = validate_aligned_activation_training_run(aligned_activation_training_run)
    baselines = baseline_by_id(aligned_activation_baseline_report)
    majority = baselines.get("majority_class", {}).get("result", {})
    linear = baselines.get("linear_ridge_ovr_aligned", {}).get("result", {})
    centroid = baselines.get("nearest_centroid_activation_aligned", {}).get("result", {})
    runner = aligned_activation_training_run.get("evaluation", {}) if isinstance(aligned_activation_training_run.get("evaluation"), dict) else {}
    shuffled = control_metrics(aligned_activation_training_run, "shuffled_training_labels")
    randomized = control_metrics(aligned_activation_training_run, "randomized_activation_features")
    gate = gate_status(
        evaluation_rows=int(runner.get("row_count") or 0),
        runner=runner,
        linear=linear,
        centroid=centroid,
        shuffled=shuffled,
        randomized=randomized,
    )
    return {
        "schema_version": ALIGNED_TRAINING_COMPARISON_SCHEMA_VERSION,
        "created_at": utc_timestamp(),
        "evidence_class": ALIGNED_TRAINING_COMPARISON_EVIDENCE_CLASS,
        "claim_classification": ALIGNED_TRAINING_COMPARISON_CLAIM_CLASSIFICATION,
        "source_reports": {
            "aligned_activation_baseline_schema_version": aligned_activation_baseline_report.get("schema_version"),
            "aligned_activation_baseline_claim_classification": aligned_activation_baseline_report.get("claim_classification"),
            "aligned_activation_training_run_schema_version": aligned_activation_training_run.get("schema_version"),
            "aligned_activation_training_run_claim_classification": aligned_activation_training_run.get("claim_classification"),
        },
        "source_validations": {
            "aligned_activation_baseline_valid": bool(baseline_validation.get("valid")),
            "aligned_activation_training_run_valid": bool(training_validation.get("valid")),
        },
        "scope": {
            "aligned_baseline": aligned_activation_baseline_report.get("scope"),
            "training_run": aligned_activation_training_run.get("scope"),
            "grouped_split_ready": grouped_split_ready(aligned_activation_baseline_report) and grouped_split_ready(aligned_activation_training_run),
        },
        "candidates": [
            {"candidate_id": "aligned_activation_majority_class", "candidate_kind": "constant_aligned_activation_baseline", "metrics": metric_summary(majority)},
            {"candidate_id": "aligned_activation_linear_ridge", "candidate_kind": "simple_aligned_activation_baseline", "metrics": metric_summary(linear)},
            {"candidate_id": "aligned_activation_nearest_centroid", "candidate_kind": "simple_aligned_activation_baseline", "metrics": metric_summary(centroid)},
            {"candidate_id": "aligned_activation_neural_runner", "candidate_kind": "diagnostic_neural_basis_classifier", "metrics": metric_summary(runner)},
        ],
        "deltas": {
            "runner_vs_aligned_linear_ridge": metric_delta(runner, linear, baseline_id="linear_ridge_ovr_aligned"),
            "runner_vs_aligned_nearest_centroid": metric_delta(runner, centroid, baseline_id="nearest_centroid_activation_aligned"),
            "runner_vs_shuffled_training_labels": metric_delta(runner, shuffled, baseline_id="shuffled_training_labels"),
            "runner_vs_randomized_activation_features": metric_delta(runner, randomized, baseline_id="randomized_activation_features"),
        },
        "controls": {
            "baseline_negative_controls": [
                {"control_id": str(control.get("control_id")), "status": control.get("status")}
                for control in aligned_activation_baseline_report.get("negative_controls", [])
                if isinstance(control, dict)
            ],
            "training_run_negative_controls": [
                {"control_id": str(control.get("control_id")), "status": control.get("status")}
                for control in aligned_activation_training_run.get("negative_controls", [])
                if isinstance(control, dict)
            ],
            "training_controls_ready": all(control_by_id(aligned_activation_training_run).get(control_id, {}).get("status") == "run" for control_id in REQUIRED_CONTROL_IDS),
        },
        "gate": gate,
        "decision_boundary": {
            "status": "diagnostic_only",
            "gate_status": gate["status"],
            "claim_boundary": "compares an aligned activation neural diagnostic runner against aligned activation aggregate-feature baselines only; it does not upgrade scientific or benchmark claims",
        },
        "limitations": [
            "aligned activation training comparison report; not benchmark evidence",
            "targets are metadata-transferred diagnostic signature/fidelity labels, not true latent geometry labels",
            "diagnostic gate is a local triage rule and does not establish activation-backed improvement without larger grouped splits and repeated controls",
            "does not render raw rows, raw feature vectors, tensor values, weights, activations, logits, prompts, model outputs, or raw payloads",
            "does not validate SNO, topology recovery, DSSM behavior, behavior alignment, H1, H2, steering, or production readiness",
        ],
    }


def condition_row(comparison: dict[str, Any], *, seed: str, hidden_units: int, epochs: int) -> dict[str, Any]:
    candidates = {str(row.get("candidate_id")): row.get("metrics", {}) for row in comparison.get("candidates", []) if isinstance(row, dict)}
    runner = as_dict(candidates.get("aligned_activation_neural_runner"))
    linear = as_dict(candidates.get("aligned_activation_linear_ridge"))
    centroid = as_dict(candidates.get("aligned_activation_nearest_centroid"))
    gate = as_dict(comparison.get("gate"))
    decision = as_dict(comparison.get("decision_boundary"))
    return {
        "seed": seed,
        "hidden_units": hidden_units,
        "epochs": epochs,
        "gate_status": gate.get("status"),
        "gate_passed": bool(gate.get("passed")),
        "runner_accuracy": runner.get("accuracy"),
        "runner_brier": runner.get("multiclass_brier_score"),
        "linear_ridge_accuracy": linear.get("accuracy"),
        "nearest_centroid_accuracy": centroid.get("accuracy"),
        "decision_boundary_status": decision.get("status"),
    }


def build_aligned_activation_training_sensitivity_summary(
    *,
    aligned_rows_dataset: dict[str, Any],
    aligned_training_contract: dict[str, Any],
    aligned_activation_baseline_report: dict[str, Any],
    seeds: list[str] | None = None,
    hidden_units: list[int] | None = None,
    epochs: int = 40,
    learning_rate: float = 0.01,
    weight_decay: float = 0.001,
) -> dict[str, Any]:
    seeds = seeds or ["aligned_activation_training_sensitivity_a", "aligned_activation_training_sensitivity_b"]
    hidden_units = hidden_units or [8, 16]
    dataset_validation = validate_activation_aligned_rows_dataset(aligned_rows_dataset)
    contract_validation = validate_aligned_activation_training_contract(aligned_training_contract)
    baseline_validation = validate_aligned_activation_baseline_observer_report(aligned_activation_baseline_report)
    conditions: list[dict[str, Any]] = []
    validation_errors: list[str] = []
    for seed in seeds:
        for units in hidden_units:
            if units < 1:
                raise ValueError("hidden_units must be at least 1")
            training_run = build_aligned_activation_training_run(
                aligned_rows_dataset=aligned_rows_dataset,
                aligned_training_contract=aligned_training_contract,
                hidden_units=units,
                epochs=epochs,
                learning_rate=learning_rate,
                weight_decay=weight_decay,
                seed=seed,
            )
            run_validation = validate_aligned_activation_training_run(training_run)
            comparison = build_aligned_activation_training_comparison(
                aligned_activation_baseline_report=aligned_activation_baseline_report,
                aligned_activation_training_run=training_run,
            )
            comparison_validation = validate_aligned_activation_training_comparison(comparison)
            if not run_validation.get("valid"):
                validation_errors.extend(str(error) for error in run_validation.get("errors", []))
            if not comparison_validation.get("valid"):
                validation_errors.extend(str(error) for error in comparison_validation.get("errors", []))
            condition = condition_row(comparison, seed=seed, hidden_units=units, epochs=epochs)
            condition["training_run_valid"] = bool(run_validation.get("valid"))
            condition["comparison_valid"] = bool(comparison_validation.get("valid"))
            conditions.append(condition)
    gate_status_counts: dict[str, int] = {}
    for condition in conditions:
        status = str(condition.get("gate_status"))
        gate_status_counts[status] = gate_status_counts.get(status, 0) + 1
    valid_conditions = [condition for condition in conditions if condition.get("training_run_valid") is True and condition.get("comparison_valid") is True]
    return {
        "schema_version": ALIGNED_TRAINING_SENSITIVITY_SCHEMA_VERSION,
        "created_at": utc_timestamp(),
        "evidence_class": ALIGNED_TRAINING_SENSITIVITY_EVIDENCE_CLASS,
        "claim_classification": ALIGNED_TRAINING_SENSITIVITY_CLAIM_CLASSIFICATION,
        "source_dataset": {
            "dataset_id": aligned_rows_dataset.get("dataset_id"),
            "schema_version": aligned_rows_dataset.get("schema_version"),
            "claim_classification": aligned_rows_dataset.get("claim_classification"),
            "row_count": aligned_rows_dataset.get("row_count"),
        },
        "source_contract": {
            "schema_version": aligned_training_contract.get("schema_version"),
            "claim_classification": aligned_training_contract.get("claim_classification"),
        },
        "source_baseline": {
            "schema_version": aligned_activation_baseline_report.get("schema_version"),
            "claim_classification": aligned_activation_baseline_report.get("claim_classification"),
        },
        "validations": {
            "dataset_valid": bool(dataset_validation.get("valid")),
            "contract_valid": bool(contract_validation.get("valid")),
            "baseline_valid": bool(baseline_validation.get("valid")),
        },
        "seeds": seeds,
        "hidden_units": hidden_units,
        "epochs": epochs,
        "condition_count": len(conditions),
        "valid_condition_count": len(valid_conditions),
        "invalid_condition_count": len(conditions) - len(valid_conditions),
        "passed": len(conditions) > 0 and len(valid_conditions) == len(conditions) and not validation_errors,
        "gate_status_counts": gate_status_counts,
        "conditions": conditions,
        "validation_errors": sorted(set(validation_errors)),
        "decision_boundary": {
            "status": "aligned_activation_training_sensitivity_only",
            "claim_boundary": "aligned activation training sensitivity over seed and hidden-unit conditions only; gate variation is diagnostic signal, not benchmark evidence or scientific claim escalation",
        },
        "limitations": [
            "aligned activation training sensitivity over aggregate activation summaries; not benchmark evidence",
            "aggregate pass means reports validate and exclude raw payloads, not that scientific claims are confirmed",
            "targets are metadata-transferred diagnostic labels, not true latent geometry labels",
            "does not validate SNO, topology recovery, DSSM behavior, behavior alignment, H1, H2, steering, or production readiness",
            "does not include raw prompt text, logits, activations, hidden states, tensors, top-token rows, raw feature vectors, metric arrays, or model weights",
        ],
    }


def validate_aligned_activation_training_comparison(report: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    if report.get("schema_version") != ALIGNED_TRAINING_COMPARISON_SCHEMA_VERSION:
        errors.append("invalid_schema_version")
    if report.get("evidence_class") != ALIGNED_TRAINING_COMPARISON_EVIDENCE_CLASS:
        errors.append("invalid_evidence_class")
    if report.get("claim_classification") != ALIGNED_TRAINING_COMPARISON_CLAIM_CLASSIFICATION:
        errors.append("invalid_claim_classification")
    raw_sources = report.get("source_reports")
    sources = raw_sources if isinstance(raw_sources, dict) else {}
    expected_sources = {
        "aligned_activation_baseline_schema_version": ALIGNED_BASELINE_OBSERVER_SCHEMA_VERSION,
        "aligned_activation_baseline_claim_classification": ALIGNED_BASELINE_OBSERVER_CLAIM_CLASSIFICATION,
        "aligned_activation_training_run_schema_version": ALIGNED_TRAINING_RUN_SCHEMA_VERSION,
        "aligned_activation_training_run_claim_classification": ALIGNED_TRAINING_RUN_CLAIM_CLASSIFICATION,
    }
    for key, expected in expected_sources.items():
        if sources.get(key) != expected:
            errors.append(f"invalid_{key}")
    raw_validations = report.get("source_validations")
    validations = raw_validations if isinstance(raw_validations, dict) else {}
    if validations.get("aligned_activation_baseline_valid") is not True or validations.get("aligned_activation_training_run_valid") is not True:
        errors.append("source_report_validation_not_valid")
    raw_scope = report.get("scope")
    scope = raw_scope if isinstance(raw_scope, dict) else {}
    if scope.get("grouped_split_ready") is not True:
        errors.append("grouped_split_not_ready")
    candidate_ids = {row.get("candidate_id") for row in report.get("candidates", []) if isinstance(row, dict)}
    if REQUIRED_CANDIDATE_IDS - candidate_ids:
        errors.append("missing_required_candidate")
    raw_controls = report.get("controls")
    controls = raw_controls if isinstance(raw_controls, dict) else {}
    if controls.get("training_controls_ready") is not True or not controls.get("baseline_negative_controls") or not controls.get("training_run_negative_controls"):
        errors.append("required_controls_not_ready")
    raw_gate = report.get("gate")
    gate = raw_gate if isinstance(raw_gate, dict) else {}
    allowed_gate_statuses = {
        "pass_diagnostic_gate",
        "insufficient_rows",
        "missing_comparable_accuracy",
        "fail_no_aligned_baseline_improvement",
        "missing_comparable_brier",
        "fail_no_aligned_brier_improvement",
        "missing_control_accuracy",
        "fail_control_not_degraded",
    }
    if gate.get("status") not in allowed_gate_statuses:
        errors.append("invalid_gate_status")
    limitations = "\n".join(str(item) for item in report.get("limitations", [])).lower()
    for required_text in ["not benchmark evidence", "metadata-transferred", "does not validate sno", "production readiness"]:
        if required_text not in limitations:
            errors.append("missing_required_claim_boundary_limitations")
    prohibited_keys = walk_for_prohibited_keys(report)
    combined = json.dumps(report, sort_keys=True).lower()
    prohibited_substrings = [text for text in PROHIBITED_RENDERED_SUBSTRINGS if text in combined]
    if prohibited_keys or prohibited_substrings:
        errors.append("prohibited_raw_payload_or_claim_marker_present")
    return {
        "schema_version": ALIGNED_TRAINING_COMPARISON_VALIDATION_SCHEMA_VERSION,
        "evidence_class": ALIGNED_TRAINING_COMPARISON_VALIDATION_EVIDENCE_CLASS,
        "claim_classification": ALIGNED_TRAINING_COMPARISON_VALIDATION_CLAIM_CLASSIFICATION,
        "valid": not errors,
        "errors": sorted(set(errors)),
        "candidate_count": len(report.get("candidates", [])) if isinstance(report.get("candidates"), list) else 0,
        "gate_status": gate.get("status"),
        "prohibited_key_paths": prohibited_keys,
        "prohibited_substrings_present": prohibited_substrings,
        "limitations": [
            "validates aligned activation training comparison shape, source validations, grouped split policy, controls, gate status, and raw-payload exclusion only",
            "does not validate benchmark evidence, calibration, SNO, DSSM behavior, steering, or production readiness",
        ],
    }


def validate_aligned_activation_training_sensitivity_summary(report: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    if report.get("schema_version") != ALIGNED_TRAINING_SENSITIVITY_SCHEMA_VERSION:
        errors.append("invalid_schema_version")
    if report.get("evidence_class") != ALIGNED_TRAINING_SENSITIVITY_EVIDENCE_CLASS:
        errors.append("invalid_evidence_class")
    if report.get("claim_classification") != ALIGNED_TRAINING_SENSITIVITY_CLAIM_CLASSIFICATION:
        errors.append("invalid_claim_classification")
    source_dataset = as_dict(report.get("source_dataset"))
    if source_dataset.get("schema_version") != ALIGNED_ROWS_OUTPUT_SCHEMA_VERSION:
        errors.append("invalid_source_dataset_schema_version")
    if source_dataset.get("claim_classification") != ALIGNED_ROWS_DATASET_CLAIM_CLASSIFICATION:
        errors.append("invalid_source_dataset_claim_classification")
    source_contract = as_dict(report.get("source_contract"))
    if source_contract.get("schema_version") != ALIGNED_TRAINING_CONTRACT_SCHEMA_VERSION:
        errors.append("invalid_source_contract_schema_version")
    if source_contract.get("claim_classification") != ALIGNED_TRAINING_CONTRACT_CLAIM_CLASSIFICATION:
        errors.append("invalid_source_contract_claim_classification")
    source_baseline = as_dict(report.get("source_baseline"))
    if source_baseline.get("schema_version") != ALIGNED_BASELINE_OBSERVER_SCHEMA_VERSION:
        errors.append("invalid_source_baseline_schema_version")
    if source_baseline.get("claim_classification") != ALIGNED_BASELINE_OBSERVER_CLAIM_CLASSIFICATION:
        errors.append("invalid_source_baseline_claim_classification")
    validations = as_dict(report.get("validations"))
    if validations.get("dataset_valid") is not True or validations.get("contract_valid") is not True or validations.get("baseline_valid") is not True:
        errors.append("source_validation_not_valid")
    conditions = as_list(report.get("conditions"))
    if not conditions:
        errors.append("missing_conditions")
    if report.get("condition_count") != len(conditions):
        errors.append("condition_count_mismatch")
    seeds = as_list(report.get("seeds"))
    hidden_unit_grid = as_list(report.get("hidden_units"))
    expected_pairs = {(seed, units) for seed in seeds for units in hidden_unit_grid}
    observed_pairs = {(row.get("seed"), row.get("hidden_units")) for row in conditions if isinstance(row, dict)}
    if expected_pairs != observed_pairs:
        errors.append("condition_grid_mismatch")
    allowed_gate_statuses = {
        "pass_diagnostic_gate",
        "insufficient_rows",
        "missing_comparable_accuracy",
        "fail_no_aligned_baseline_improvement",
        "missing_comparable_brier",
        "fail_no_aligned_brier_improvement",
        "missing_control_accuracy",
        "fail_control_not_degraded",
    }
    for row in conditions:
        condition = as_dict(row)
        if condition.get("training_run_valid") is not True or condition.get("comparison_valid") is not True:
            errors.append("condition_report_invalid")
        if condition.get("gate_status") not in allowed_gate_statuses:
            errors.append("invalid_condition_gate_status")
        if condition.get("runner_accuracy") is None or condition.get("linear_ridge_accuracy") is None or condition.get("nearest_centroid_accuracy") is None:
            errors.append("missing_condition_metrics")
    expected_passed = len(conditions) > 0 and all(isinstance(row, dict) and row.get("training_run_valid") is True and row.get("comparison_valid") is True for row in conditions) and not report.get("validation_errors")
    if report.get("passed") is not expected_passed:
        errors.append("passed_flag_mismatch")
    prohibited_keys = walk_for_prohibited_keys(report)
    combined = json.dumps(report, sort_keys=True).lower()
    prohibited_substrings = [text for text in PROHIBITED_RENDERED_SUBSTRINGS if text in combined]
    if prohibited_keys or prohibited_substrings:
        errors.append("prohibited_raw_payload_or_claim_marker_present")
    return {
        "schema_version": ALIGNED_TRAINING_SENSITIVITY_VALIDATION_SCHEMA_VERSION,
        "evidence_class": ALIGNED_TRAINING_SENSITIVITY_VALIDATION_EVIDENCE_CLASS,
        "claim_classification": ALIGNED_TRAINING_SENSITIVITY_VALIDATION_CLAIM_CLASSIFICATION,
        "valid": not errors,
        "errors": sorted(set(errors)),
        "passed": report.get("passed"),
        "condition_count": len(conditions),
        "gate_status_counts": report.get("gate_status_counts"),
        "prohibited_key_paths": prohibited_keys,
        "prohibited_substrings_present": prohibited_substrings,
        "limitations": [
            "validates aligned activation training sensitivity shape and raw-payload exclusion only",
            "does not validate benchmark evidence, activation geometry, SNO, DSSM behavior, or production readiness",
        ],
    }


def render_sensitivity_markdown(report: dict[str, Any], validation: dict[str, Any]) -> str:
    source_dataset = as_dict(report.get("source_dataset"))
    rows = as_list(report.get("conditions"))
    lines = [
        "# Signature/Fidelity Aligned Activation Training Sensitivity Package",
        "",
        "## Claim Classification",
        "",
        f"- Evidence class: `{report.get('evidence_class')}`",
        f"- Claim classification: `{report.get('claim_classification')}`",
        "- Boundary: aligned activation aggregate-feature training sensitivity only; not benchmark evidence, SNO validation, DSSM behavior, mechanism, steering, or production readiness.",
        "",
        "## Source Dataset",
        "",
        f"- Dataset ID: `{source_dataset.get('dataset_id')}`",
        f"- Row count: `{source_dataset.get('row_count')}`",
        "",
        "## Sensitivity Grid",
        "",
        f"- Seeds: `{report.get('seeds')}`",
        f"- Hidden units: `{report.get('hidden_units')}`",
        f"- Epochs: `{report.get('epochs')}`",
        f"- Conditions: `{report.get('condition_count')}`",
        f"- Gate status counts: `{report.get('gate_status_counts')}`",
        "",
        "| Seed | Hidden Units | Gate Status | Training Valid | Comparison Valid | Runner Accuracy | Linear Accuracy | Centroid Accuracy |",
        "| --- | ---: | --- | --- | --- | ---: | ---: | ---: |",
    ]
    for row in rows:
        condition = as_dict(row)
        lines.append(
            "| "
            f"`{condition.get('seed')}` | "
            f"{condition.get('hidden_units')} | "
            f"`{condition.get('gate_status')}` | "
            f"{condition.get('training_run_valid')} | "
            f"{condition.get('comparison_valid')} | "
            f"{condition.get('runner_accuracy')} | "
            f"{condition.get('linear_ridge_accuracy')} | "
            f"{condition.get('nearest_centroid_accuracy')} |"
        )
    lines.extend(
        [
            "",
            "## Validation",
            "",
            f"- Valid: `{validation.get('valid')}`",
            f"- Errors: `{validation.get('errors')}`",
            f"- Aggregate passed: `{report.get('passed')}`",
            "",
            "## Raw Payload Policy",
            "",
            "This package must not render prompt text, logits, activations, hidden states, tensors, top-token rows, raw feature vectors, metric arrays, or model weights.",
            "",
            "## Limitations",
            "",
        ]
    )
    lines.extend([f"- {limitation}" for limitation in report.get("limitations", [])])
    lines.append("")
    return "\n".join(lines)


def write_aligned_activation_training_sensitivity_package(report: dict[str, Any], output_dir: Path) -> dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    validation = validate_aligned_activation_training_sensitivity_summary(report)
    report_path = output_dir / "aligned_activation_training_sensitivity.json"
    validation_path = output_dir / "validation.json"
    summary_path = output_dir / "summary.md"
    manifest_path = output_dir / "manifest.json"
    write_json(report_path, report)
    write_json(validation_path, validation)
    summary_path.write_text(render_sensitivity_markdown(report, validation))
    manifest = {
        "schema_version": ALIGNED_TRAINING_SENSITIVITY_PACKAGE_SCHEMA_VERSION,
        "created_at": utc_timestamp(),
        "evidence_class": ALIGNED_TRAINING_SENSITIVITY_PACKAGE_EVIDENCE_CLASS,
        "claim_classification": ALIGNED_TRAINING_SENSITIVITY_PACKAGE_CLAIM_CLASSIFICATION,
        "source_report_schema_version": report.get("schema_version"),
        "source_report_claim_classification": report.get("claim_classification"),
        "validation_valid": bool(validation.get("valid")),
        "files": {
            "aligned_activation_training_sensitivity": {"path": report_path.name, "sha256": file_sha256(report_path)},
            "validation": {"path": validation_path.name, "sha256": file_sha256(validation_path)},
            "summary": {"path": summary_path.name, "sha256": file_sha256(summary_path)},
        },
        "limitations": [
            "metadata-only aligned activation training sensitivity package; not benchmark evidence",
            "does not validate activation improvement, SNO, DSSM behavior, steering, mechanism, or production readiness",
        ],
    }
    write_json(manifest_path, manifest)
    return {"aligned_activation_training_sensitivity": str(report_path), "validation": str(validation_path), "summary": str(summary_path), "manifest": str(manifest_path)}


def validate_aligned_activation_training_sensitivity_package(report_dir: Path) -> dict[str, Any]:
    report_path = report_dir / "aligned_activation_training_sensitivity.json"
    validation_path = report_dir / "validation.json"
    summary_path = report_dir / "summary.md"
    manifest_path = report_dir / "manifest.json"
    errors: list[str] = []
    for path in [report_path, validation_path, summary_path, manifest_path]:
        if not path.exists():
            errors.append(f"missing_{path.name}")
    if errors:
        return {
            "schema_version": ALIGNED_TRAINING_SENSITIVITY_PACKAGE_VALIDATION_SCHEMA_VERSION,
            "evidence_class": ALIGNED_TRAINING_SENSITIVITY_PACKAGE_VALIDATION_EVIDENCE_CLASS,
            "claim_classification": ALIGNED_TRAINING_SENSITIVITY_PACKAGE_VALIDATION_CLAIM_CLASSIFICATION,
            "report_dir": str(report_dir),
            "valid": False,
            "errors": sorted(set(errors)),
        }
    report = load_json(report_path)
    validation = load_json(validation_path)
    manifest = load_json(manifest_path)
    summary = summary_path.read_text()
    report_validation = validate_aligned_activation_training_sensitivity_summary(report)
    if validation != report_validation:
        errors.append("validation_file_mismatch")
    if not report_validation.get("valid"):
        errors.append("sensitivity_report_invalid")
    if manifest.get("schema_version") != ALIGNED_TRAINING_SENSITIVITY_PACKAGE_SCHEMA_VERSION:
        errors.append("invalid_manifest_schema_version")
    if manifest.get("evidence_class") != ALIGNED_TRAINING_SENSITIVITY_PACKAGE_EVIDENCE_CLASS:
        errors.append("invalid_manifest_evidence_class")
    if manifest.get("claim_classification") != ALIGNED_TRAINING_SENSITIVITY_PACKAGE_CLAIM_CLASSIFICATION:
        errors.append("invalid_manifest_claim_classification")
    if manifest.get("validation_valid") is not True:
        errors.append("manifest_validation_not_valid")
    expected_files = {
        "aligned_activation_training_sensitivity": report_path,
        "validation": validation_path,
        "summary": summary_path,
    }
    files = as_dict(manifest.get("files"))
    for name, path in expected_files.items():
        entry = as_dict(files.get(name))
        if entry.get("path") != path.name:
            errors.append(f"invalid_manifest_path_{name}")
        if entry.get("sha256") != file_sha256(path):
            errors.append(f"invalid_manifest_sha256_{name}")
    required_sections = [
        "# Signature/Fidelity Aligned Activation Training Sensitivity Package",
        "## Claim Classification",
        "## Source Dataset",
        "## Sensitivity Grid",
        "## Validation",
        "## Raw Payload Policy",
        "## Limitations",
    ]
    if any(section not in summary for section in required_sections):
        errors.append("missing_required_summary_sections")
    combined = f"{json.dumps(report, sort_keys=True).lower()}\n{json.dumps(validation, sort_keys=True).lower()}\n{json.dumps(manifest, sort_keys=True).lower()}\n{summary.lower()}"
    prohibited_keys = walk_for_prohibited_keys({"report": report, "validation": validation, "manifest": manifest})
    prohibited_substrings = [text for text in PROHIBITED_RENDERED_SUBSTRINGS if text in combined]
    if prohibited_keys or prohibited_substrings:
        errors.append("prohibited_raw_payload_or_claim_marker_present")
    return {
        "schema_version": ALIGNED_TRAINING_SENSITIVITY_PACKAGE_VALIDATION_SCHEMA_VERSION,
        "evidence_class": ALIGNED_TRAINING_SENSITIVITY_PACKAGE_VALIDATION_EVIDENCE_CLASS,
        "claim_classification": ALIGNED_TRAINING_SENSITIVITY_PACKAGE_VALIDATION_CLAIM_CLASSIFICATION,
        "report_dir": str(report_dir),
        "valid": not errors,
        "errors": sorted(set(errors)),
        "passed": report_validation.get("passed"),
        "condition_count": report_validation.get("condition_count"),
        "validation_valid": validation.get("valid"),
        "prohibited_key_paths": prohibited_keys,
        "prohibited_substrings_present": prohibited_substrings,
    }
def render_markdown(report: dict[str, Any], validation: dict[str, Any]) -> str:
    candidates = {str(row.get("candidate_id")): row for row in report.get("candidates", []) if isinstance(row, dict)}
    raw_gate = report.get("gate")
    gate = raw_gate if isinstance(raw_gate, dict) else {}
    lines = [
        "# Signature/Fidelity Aligned Activation Training Comparison Package",
        "",
        "## Claim Classification",
        "",
        f"`{report.get('claim_classification')}`",
        "",
        "## Evidence Class",
        "",
        f"`{report.get('evidence_class')}`",
        "",
        "## Validation",
        "",
        f"- Valid: `{str(validation.get('valid')).lower()}`",
        f"- Errors: `{json.dumps(validation.get('errors', []), sort_keys=True)}`",
        "",
        "## Candidates",
        "",
        "| Candidate | Accuracy | Macro-F1 | Brier | Rows |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for candidate_id in sorted(REQUIRED_CANDIDATE_IDS):
        raw_metrics = candidates.get(candidate_id, {}).get("metrics")
        metrics = raw_metrics if isinstance(raw_metrics, dict) else {}
        lines.append(f"| {candidate_id} | {metrics.get('accuracy')} | {metrics.get('macro_f1')} | {metrics.get('multiclass_brier_score')} | {metrics.get('row_count')} |")
    lines.extend(
        [
            "",
            "## Diagnostic Gate",
            "",
            f"- Status: `{gate.get('status')}`",
            f"- Passed: `{str(gate.get('passed')).lower()}`",
            f"- Failed conditions: `{json.dumps(gate.get('failed_conditions', []), sort_keys=True)}`",
            "",
            "## Controls",
            "",
            f"- Training controls ready: `{str(report.get('controls', {}).get('training_controls_ready')).lower()}`",
            "",
            "## Raw Payload Policy",
            "",
            "- Raw rows rendered: `false`",
            "- Raw feature vectors rendered: `false`",
            "- Tensor values rendered: `false`",
            "- Model weights rendered: `false`",
            "",
            "## Limitations",
            "",
        ]
    )
    lines.extend([f"- {limitation}" for limitation in report.get("limitations", [])])
    lines.append("")
    return "\n".join(lines)


def package_manifest(report: dict[str, Any], validation: dict[str, Any], files: dict[str, Path]) -> dict[str, Any]:
    return {
        "schema_version": ALIGNED_TRAINING_COMPARISON_PACKAGE_SCHEMA_VERSION,
        "created_at": utc_timestamp(),
        "evidence_class": ALIGNED_TRAINING_COMPARISON_PACKAGE_EVIDENCE_CLASS,
        "claim_classification": ALIGNED_TRAINING_COMPARISON_PACKAGE_CLAIM_CLASSIFICATION,
        "source_report_schema_version": report.get("schema_version"),
        "source_report_claim_classification": report.get("claim_classification"),
        "validation_valid": bool(validation.get("valid")),
        "files": {name: {"path": path.name, "sha256": file_sha256(path)} for name, path in sorted(files.items())},
        "limitations": [
            "metadata-only aligned activation training comparison package; not benchmark evidence",
            "does not validate activation improvement, neural surrogate quality, calibration, SNO, behavior alignment, steering, or production readiness",
        ],
    }


def write_aligned_activation_training_comparison_package(report: dict[str, Any], output_dir: Path) -> dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    validation = validate_aligned_activation_training_comparison(report)
    report_path = output_dir / "aligned_activation_training_comparison_report.json"
    validation_path = output_dir / "validation.json"
    summary_path = output_dir / "summary.md"
    manifest_path = output_dir / "manifest.json"
    write_json(report_path, report)
    write_json(validation_path, validation)
    summary_path.write_text(render_markdown(report, validation))
    manifest = package_manifest(report, validation, {"aligned_activation_training_comparison_report": report_path, "validation": validation_path, "summary": summary_path})
    write_json(manifest_path, manifest)
    return {"aligned_activation_training_comparison_report": str(report_path), "validation": str(validation_path), "summary": str(summary_path), "manifest": str(manifest_path)}


def validate_aligned_activation_training_comparison_package(report_dir: Path) -> dict[str, Any]:
    report_path = report_dir / "aligned_activation_training_comparison_report.json"
    validation_path = report_dir / "validation.json"
    summary_path = report_dir / "summary.md"
    manifest_path = report_dir / "manifest.json"
    errors: list[str] = []
    for path in [report_path, validation_path, summary_path, manifest_path]:
        if not path.exists():
            errors.append(f"missing_{path.name}")
    if errors:
        return {"schema_version": ALIGNED_TRAINING_COMPARISON_PACKAGE_VALIDATION_SCHEMA_VERSION, "valid": False, "errors": errors}
    report = load_json(report_path)
    validation = load_json(validation_path)
    summary = summary_path.read_text()
    manifest = load_json(manifest_path)
    report_validation = validate_aligned_activation_training_comparison(report)
    if validation != report_validation:
        errors.append("validation_file_mismatch")
    if not report_validation.get("valid"):
        errors.append("training_comparison_report_invalid")
    if manifest.get("schema_version") != ALIGNED_TRAINING_COMPARISON_PACKAGE_SCHEMA_VERSION:
        errors.append("invalid_manifest_schema_version")
    if manifest.get("evidence_class") != ALIGNED_TRAINING_COMPARISON_PACKAGE_EVIDENCE_CLASS:
        errors.append("invalid_manifest_evidence_class")
    if manifest.get("claim_classification") != ALIGNED_TRAINING_COMPARISON_PACKAGE_CLAIM_CLASSIFICATION:
        errors.append("invalid_manifest_claim_classification")
    if manifest.get("validation_valid") is not True:
        errors.append("manifest_validation_not_valid")
    expected_files = {
        "aligned_activation_training_comparison_report": report_path,
        "validation": validation_path,
        "summary": summary_path,
    }
    raw_files = manifest.get("files")
    files = raw_files if isinstance(raw_files, dict) else {}
    for name, path in expected_files.items():
        raw_entry = files.get(name)
        entry = raw_entry if isinstance(raw_entry, dict) else {}
        if entry.get("path") != path.name:
            errors.append(f"invalid_manifest_path_{name}")
        if entry.get("sha256") != file_sha256(path):
            errors.append(f"invalid_manifest_sha256_{name}")
    required_sections = [
        "# Signature/Fidelity Aligned Activation Training Comparison Package",
        "## Claim Classification",
        "## Evidence Class",
        "## Validation",
        "## Candidates",
        "## Diagnostic Gate",
        "## Controls",
        "## Raw Payload Policy",
        "## Limitations",
    ]
    if any(section not in summary for section in required_sections):
        errors.append("missing_required_summary_sections")
    combined = f"{json.dumps(report, sort_keys=True).lower()}\n{json.dumps(validation, sort_keys=True).lower()}\n{json.dumps(manifest, sort_keys=True).lower()}\n{summary.lower()}"
    prohibited_keys = walk_for_prohibited_keys({"report": report, "validation": validation, "manifest": manifest})
    prohibited_substrings = [text for text in PROHIBITED_RENDERED_SUBSTRINGS if text in combined]
    if prohibited_keys or prohibited_substrings:
        errors.append("prohibited_raw_payload_or_claim_marker_present")
    return {
        "schema_version": ALIGNED_TRAINING_COMPARISON_PACKAGE_VALIDATION_SCHEMA_VERSION,
        "evidence_class": ALIGNED_TRAINING_COMPARISON_PACKAGE_VALIDATION_EVIDENCE_CLASS,
        "claim_classification": ALIGNED_TRAINING_COMPARISON_PACKAGE_VALIDATION_CLAIM_CLASSIFICATION,
        "report_dir": str(report_dir),
        "valid": not errors,
        "errors": sorted(set(errors)),
        "gate_status": report_validation.get("gate_status"),
        "validation_valid": validation.get("valid"),
        "prohibited_key_paths": prohibited_keys,
        "prohibited_substrings_present": prohibited_substrings,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build a diagnostic aligned activation training comparison report.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--aligned-activation-baseline-report", required=True, type=Path)
    parser.add_argument("--aligned-activation-training-run", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    repo_root = Path(args.repo_root).resolve()
    output = Path(args.output).resolve()
    assert_path_outside_repo(output, repo_root)
    report = build_aligned_activation_training_comparison(
        aligned_activation_baseline_report=load_json(Path(args.aligned_activation_baseline_report).resolve()),
        aligned_activation_training_run=load_json(Path(args.aligned_activation_training_run).resolve()),
    )
    write_json(output, report)
    validation = validate_aligned_activation_training_comparison(report)
    print(json.dumps({"report": str(output), "validation": validation}, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


def validate_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate a diagnostic aligned activation training comparison report.")
    parser.add_argument("--report", required=True, type=Path)
    report = load_json(Path(parser.parse_args(argv).report).resolve())
    validation = validate_aligned_activation_training_comparison(report)
    print(json.dumps(validation, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


def package_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build a diagnostic aligned activation training comparison package.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--aligned-activation-baseline-report", required=True, type=Path)
    parser.add_argument("--aligned-activation-training-run", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    repo_root = Path(args.repo_root).resolve()
    output_dir = Path(args.output_dir).resolve()
    assert_path_outside_repo(output_dir, repo_root)
    report = build_aligned_activation_training_comparison(
        aligned_activation_baseline_report=load_json(Path(args.aligned_activation_baseline_report).resolve()),
        aligned_activation_training_run=load_json(Path(args.aligned_activation_training_run).resolve()),
    )
    paths = write_aligned_activation_training_comparison_package(report, output_dir)
    validation = validate_aligned_activation_training_comparison_package(output_dir)
    print(json.dumps({"paths": paths, "validation": validation}, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


def validate_package_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate a diagnostic aligned activation training comparison package.")
    parser.add_argument("--report-dir", required=True, type=Path)
    validation = validate_aligned_activation_training_comparison_package(Path(parser.parse_args(argv).report_dir).resolve())
    print(json.dumps(validation, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


def sensitivity_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build a diagnostic aligned activation training sensitivity summary.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--aligned-rows-dataset", required=True, type=Path)
    parser.add_argument("--aligned-training-contract", required=True, type=Path)
    parser.add_argument("--aligned-activation-baseline-report", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seeds", default="aligned-activation-sensitivity-a,aligned-activation-sensitivity-b")
    parser.add_argument("--hidden-units", default="8,16")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--weight-decay", type=float, default=0.001)
    args = parser.parse_args(argv)
    repo_root = Path(args.repo_root).resolve()
    output = Path(args.output).resolve()
    assert_path_outside_repo(output, repo_root)
    report = build_aligned_activation_training_sensitivity_summary(
        aligned_rows_dataset=load_json(Path(args.aligned_rows_dataset).resolve()),
        aligned_training_contract=load_json(Path(args.aligned_training_contract).resolve()),
        aligned_activation_baseline_report=load_json(Path(args.aligned_activation_baseline_report).resolve()),
        seeds=parse_csv_strings(str(args.seeds)),
        hidden_units=parse_csv_ints(str(args.hidden_units)),
        epochs=int(args.epochs),
        learning_rate=float(args.learning_rate),
        weight_decay=float(args.weight_decay),
    )
    write_json(output, report)
    validation = validate_aligned_activation_training_sensitivity_summary(report)
    print(json.dumps({"report": str(output), "validation": validation}, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


def validate_sensitivity_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate a diagnostic aligned activation training sensitivity summary.")
    parser.add_argument("--report", required=True, type=Path)
    report = load_json(Path(parser.parse_args(argv).report).resolve())
    validation = validate_aligned_activation_training_sensitivity_summary(report)
    print(json.dumps(validation, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


def sensitivity_package_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build a diagnostic aligned activation training sensitivity package.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--aligned-rows-dataset", required=True, type=Path)
    parser.add_argument("--aligned-training-contract", required=True, type=Path)
    parser.add_argument("--aligned-activation-baseline-report", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--seeds", default="aligned-activation-sensitivity-a,aligned-activation-sensitivity-b")
    parser.add_argument("--hidden-units", default="8,16")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--weight-decay", type=float, default=0.001)
    args = parser.parse_args(argv)
    repo_root = Path(args.repo_root).resolve()
    output_dir = Path(args.output_dir).resolve()
    assert_path_outside_repo(output_dir, repo_root)
    report = build_aligned_activation_training_sensitivity_summary(
        aligned_rows_dataset=load_json(Path(args.aligned_rows_dataset).resolve()),
        aligned_training_contract=load_json(Path(args.aligned_training_contract).resolve()),
        aligned_activation_baseline_report=load_json(Path(args.aligned_activation_baseline_report).resolve()),
        seeds=parse_csv_strings(str(args.seeds)),
        hidden_units=parse_csv_ints(str(args.hidden_units)),
        epochs=int(args.epochs),
        learning_rate=float(args.learning_rate),
        weight_decay=float(args.weight_decay),
    )
    paths = write_aligned_activation_training_sensitivity_package(report, output_dir)
    validation = validate_aligned_activation_training_sensitivity_package(output_dir)
    print(json.dumps({"paths": paths, "validation": validation}, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


def validate_sensitivity_package_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate a diagnostic aligned activation training sensitivity package.")
    parser.add_argument("--report-dir", required=True, type=Path)
    validation = validate_aligned_activation_training_sensitivity_package(Path(parser.parse_args(argv).report_dir).resolve())
    print(json.dumps(validation, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
