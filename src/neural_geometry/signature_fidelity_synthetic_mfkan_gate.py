from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from neural_geometry.cyclic_benchmark_gates import load_json, write_json
from neural_geometry.cyclic_tomography_atlas import PROHIBITED_RENDERED_SUBSTRINGS
from neural_geometry.signature_fidelity_mfkan_training_comparison import (
    MFKAN_TRAINING_COMPARISON_CLAIM_CLASSIFICATION,
    MFKAN_TRAINING_COMPARISON_SCHEMA_VERSION,
    build_mfkan_training_comparison,
    validate_comparison_package,
    validate_mfkan_training_comparison,
    write_comparison_package,
)
from neural_geometry.signature_fidelity_surrogate_comparison import walk_for_prohibited_keys
from neural_geometry.signature_fidelity_synthetic_dataset import (
    SYNTHETIC_SIGNATURE_FIDELITY_CLAIM_CLASSIFICATION,
    SYNTHETIC_SIGNATURE_FIDELITY_SCHEMA_VERSION,
    build_synthetic_signature_fidelity_dataset,
    validate_synthetic_signature_fidelity_dataset,
)
from neural_geometry.smoke_gpt2 import assert_path_outside_repo, utc_timestamp


SYNTHETIC_MFKAN_GATE_SCHEMA_VERSION = "sno.signature_fidelity_synthetic_mfkan_gate.v0"
SYNTHETIC_MFKAN_GATE_EVIDENCE_CLASS = "SIGNATURE_FIDELITY_SYNTHETIC_MFKAN_GATE_DIAGNOSTIC"
SYNTHETIC_MFKAN_GATE_CLAIM_CLASSIFICATION = "synthetic_metadata_mfkan_gate_not_benchmark_claim"
SYNTHETIC_MFKAN_GATE_VALIDATION_SCHEMA_VERSION = "sno.signature_fidelity_synthetic_mfkan_gate_validation.v0"
SYNTHETIC_MFKAN_GATE_VALIDATION_EVIDENCE_CLASS = "SIGNATURE_FIDELITY_SYNTHETIC_MFKAN_GATE_VALIDATION"
SYNTHETIC_MFKAN_GATE_VALIDATION_CLAIM_CLASSIFICATION = "synthetic_metadata_mfkan_gate_validation_not_benchmark_claim"
SYNTHETIC_MFKAN_SENSITIVITY_SCHEMA_VERSION = "sno.signature_fidelity_synthetic_mfkan_sensitivity.v0"
SYNTHETIC_MFKAN_SENSITIVITY_EVIDENCE_CLASS = "SIGNATURE_FIDELITY_SYNTHETIC_MFKAN_SENSITIVITY_DIAGNOSTIC"
SYNTHETIC_MFKAN_SENSITIVITY_CLAIM_CLASSIFICATION = "synthetic_metadata_mfkan_sensitivity_not_benchmark_claim"
SYNTHETIC_MFKAN_SENSITIVITY_VALIDATION_SCHEMA_VERSION = "sno.signature_fidelity_synthetic_mfkan_sensitivity_validation.v0"
SYNTHETIC_MFKAN_SENSITIVITY_VALIDATION_EVIDENCE_CLASS = "SIGNATURE_FIDELITY_SYNTHETIC_MFKAN_SENSITIVITY_VALIDATION"
SYNTHETIC_MFKAN_SENSITIVITY_VALIDATION_CLAIM_CLASSIFICATION = "synthetic_metadata_mfkan_sensitivity_validation_not_benchmark_claim"


def candidate_metrics_by_id(comparison: dict[str, Any]) -> dict[str, Any]:
    return {
        str(candidate.get("candidate_id")): candidate.get("metrics", {})
        for candidate in comparison.get("candidates", [])
        if isinstance(candidate, dict)
    }


def accuracy(metrics: Any) -> float | None:
    if not isinstance(metrics, dict):
        return None
    value = metrics.get("accuracy")
    return float(value) if isinstance(value, int | float) else None


def synthetic_gate_status(*, dataset_validation: dict[str, Any], comparison_validation: dict[str, Any], metrics: dict[str, Any], comparison_gate: dict[str, Any], deltas: dict[str, Any]) -> dict[str, Any]:
    failed: list[str] = []
    runner_accuracy = accuracy(metrics.get("mfkan_basis_torch_mlp_v0"))
    centroid_accuracy = accuracy(metrics.get("nearest_centroid_metadata"))
    metadata_accuracy = accuracy(metrics.get("mfkan_metadata_basis_ridge_v0"))
    control_delta = deltas.get("training_run_vs_shuffled_label_control", {}) if isinstance(deltas.get("training_run_vs_shuffled_label_control"), dict) else {}
    control_accuracy_delta = control_delta.get("accuracy_delta")
    control_brier_delta = control_delta.get("brier_delta")
    if dataset_validation.get("valid") is not True:
        failed.append("synthetic_dataset_invalid")
    if comparison_validation.get("valid") is not True:
        failed.append("comparison_invalid")
    if runner_accuracy is None or int(metrics.get("mfkan_basis_torch_mlp_v0", {}).get("row_count") or 0) < 2:
        failed.append("missing_or_insufficient_runner_evaluation")
    if centroid_accuracy is None or metadata_accuracy is None or max(centroid_accuracy, metadata_accuracy) < 0.5:
        failed.append("fail_no_injected_metadata_signal")
    control_degraded = (isinstance(control_accuracy_delta, int | float) and float(control_accuracy_delta) > 0.0) or (isinstance(control_brier_delta, int | float) and float(control_brier_delta) < 0.0)
    if runner_accuracy is None or not control_degraded:
        failed.append("fail_training_control_not_degraded")
    return {
        "status": "pass_synthetic_signal_gate" if not failed else failed[0],
        "passed": not failed,
        "failed_conditions": failed,
        "comparison_gate_status": comparison_gate.get("status"),
        "comparison_gate_passed": comparison_gate.get("passed"),
        "criteria": {
            "synthetic_dataset_and_comparison_must_validate": True,
            "nearest_centroid_or_metadata_ridge_accuracy_at_least": 0.5,
            "training_run_must_exceed_or_have_lower_brier_than_shuffled_label_control": True,
            "training_run_need_not_exceed_ceiling_simple_baselines_on_intentionally_separable_synthetic_data": True,
        },
    }


def build_synthetic_mfkan_gate_summary(
    *,
    count_per_label: int = 12,
    seed: str = "synthetic_signature_fidelity_mfkan_gate_v0",
    ridge: float = 1.0,
    point_field_k: int = 3,
    hidden_units: int = 16,
    epochs: int = 80,
    comparison_package_dir: Path | None = None,
) -> dict[str, Any]:
    dataset = build_synthetic_signature_fidelity_dataset(count_per_label=count_per_label, seed=seed, assign_splits=True)
    dataset_validation = validate_synthetic_signature_fidelity_dataset(dataset)
    comparison = build_mfkan_training_comparison(
        dataset,
        ridge=ridge,
        point_field_k=point_field_k,
        hidden_units=hidden_units,
        epochs=epochs,
        seed=f"{seed}::mfkan_training_comparison",
    )
    comparison_validation = validate_mfkan_training_comparison(comparison)
    package: dict[str, Any] | None = None
    if comparison_package_dir is not None:
        paths = write_comparison_package(comparison, comparison_package_dir)
        package_validation = validate_comparison_package(comparison_package_dir)
        package = {"paths": paths, "validation": package_validation}
    metrics = candidate_metrics_by_id(comparison)
    comparison_gate = comparison.get("gate") if isinstance(comparison.get("gate"), dict) else {}
    deltas = comparison.get("deltas", {}) if isinstance(comparison.get("deltas"), dict) else {}
    gate = synthetic_gate_status(dataset_validation=dataset_validation, comparison_validation=comparison_validation, metrics=metrics, comparison_gate=comparison_gate, deltas=deltas)
    return {
        "schema_version": SYNTHETIC_MFKAN_GATE_SCHEMA_VERSION,
        "created_at": utc_timestamp(),
        "evidence_class": SYNTHETIC_MFKAN_GATE_EVIDENCE_CLASS,
        "claim_classification": SYNTHETIC_MFKAN_GATE_CLAIM_CLASSIFICATION,
        "source_dataset": {
            "dataset_id": dataset.get("dataset_id"),
            "row_count": dataset.get("row_count"),
            "synthetic_control_schema_version": dataset.get("synthetic_control", {}).get("schema_version"),
            "synthetic_control_claim_classification": dataset.get("synthetic_control", {}).get("claim_classification"),
            "count_per_label": count_per_label,
            "seed": seed,
            "split_assignment_present": "split_assignment" in dataset,
        },
        "source_comparison": {
            "schema_version": comparison.get("schema_version"),
            "claim_classification": comparison.get("claim_classification"),
            "source_dataset_id": comparison.get("source_dataset_id"),
        },
        "validations": {
            "synthetic_dataset_valid": bool(dataset_validation.get("valid")),
            "mfkan_training_comparison_valid": bool(comparison_validation.get("valid")),
            "comparison_package_valid": None if package is None else bool(package.get("validation", {}).get("valid")),
        },
        "candidate_metrics": {
            "nearest_centroid_metadata": metrics.get("nearest_centroid_metadata"),
            "mfkan_metadata_basis_ridge_v0": metrics.get("mfkan_metadata_basis_ridge_v0"),
            "mfkan_point_field_basis_ridge_v0": metrics.get("mfkan_point_field_basis_ridge_v0"),
            "mfkan_basis_torch_mlp_v0": metrics.get("mfkan_basis_torch_mlp_v0"),
        },
        "deltas": deltas,
        "gate": gate,
        "comparison_gate": comparison_gate,
        "decision_boundary": {
            "status": "synthetic_positive_control_only",
            "gate_status": gate.get("status"),
            "comparison_gate_status": comparison_gate.get("status"),
            "claim_boundary": "synthetic metadata control confirms gate plumbing and negative-control separation only; it does not establish activation geometry, topology recovery, DSSM behavior, mechanism, or benchmark evidence",
        },
        "comparison_package": package,
        "limitations": [
            "synthetic metadata-only positive/control gate; not benchmark evidence",
            "feature separability is intentionally injected and must not be treated as model-activation evidence",
            "diagnostic gate status is a plumbing and sensitivity signal, not a scientific claim upgrade",
            "does not validate SNO, topology recovery, DSSM behavior, H1, H2, steering, or production readiness",
            "does not include raw prompt text, logits, activations, hidden states, tensors, top-token rows, distance matrices, metric arrays, W&B internals, or model weights",
        ],
    }


def validate_synthetic_mfkan_gate_summary(report: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    if report.get("schema_version") != SYNTHETIC_MFKAN_GATE_SCHEMA_VERSION:
        errors.append("invalid_schema_version")
    if report.get("evidence_class") != SYNTHETIC_MFKAN_GATE_EVIDENCE_CLASS:
        errors.append("invalid_evidence_class")
    if report.get("claim_classification") != SYNTHETIC_MFKAN_GATE_CLAIM_CLASSIFICATION:
        errors.append("invalid_claim_classification")
    source_dataset = report.get("source_dataset") if isinstance(report.get("source_dataset"), dict) else {}
    if source_dataset.get("synthetic_control_schema_version") != SYNTHETIC_SIGNATURE_FIDELITY_SCHEMA_VERSION:
        errors.append("invalid_synthetic_control_schema_version")
    if source_dataset.get("synthetic_control_claim_classification") != SYNTHETIC_SIGNATURE_FIDELITY_CLAIM_CLASSIFICATION:
        errors.append("invalid_synthetic_control_claim_classification")
    if source_dataset.get("split_assignment_present") is not True:
        errors.append("missing_grouped_split_assignment")
    source_comparison = report.get("source_comparison") if isinstance(report.get("source_comparison"), dict) else {}
    if source_comparison.get("schema_version") != MFKAN_TRAINING_COMPARISON_SCHEMA_VERSION:
        errors.append("invalid_comparison_schema_version")
    if source_comparison.get("claim_classification") != MFKAN_TRAINING_COMPARISON_CLAIM_CLASSIFICATION:
        errors.append("invalid_comparison_claim_classification")
    validations = report.get("validations") if isinstance(report.get("validations"), dict) else {}
    if validations.get("synthetic_dataset_valid") is not True:
        errors.append("synthetic_dataset_validation_not_valid")
    if validations.get("mfkan_training_comparison_valid") is not True:
        errors.append("comparison_validation_not_valid")
    if validations.get("comparison_package_valid") is False:
        errors.append("comparison_package_validation_not_valid")
    gate = report.get("gate") if isinstance(report.get("gate"), dict) else {}
    allowed_gate_statuses = {"pass_synthetic_signal_gate", "synthetic_dataset_invalid", "comparison_invalid", "missing_or_insufficient_runner_evaluation", "fail_no_injected_metadata_signal", "fail_training_control_not_degraded"}
    if gate.get("status") not in allowed_gate_statuses:
        errors.append("invalid_gate_status")
    comparison_gate = report.get("comparison_gate") if isinstance(report.get("comparison_gate"), dict) else {}
    allowed_comparison_gate_statuses = {"pass_diagnostic_gate", "insufficient_rows", "fail_no_baseline_improvement", "fail_control_not_degraded", "missing_comparable_accuracy", "missing_control_accuracy"}
    if comparison_gate.get("status") not in allowed_comparison_gate_statuses:
        errors.append("invalid_comparison_gate_status")
    candidate_metrics = report.get("candidate_metrics") if isinstance(report.get("candidate_metrics"), dict) else {}
    required_candidates = {"nearest_centroid_metadata", "mfkan_metadata_basis_ridge_v0", "mfkan_point_field_basis_ridge_v0", "mfkan_basis_torch_mlp_v0"}
    if required_candidates - set(candidate_metrics):
        errors.append("missing_required_candidate_metrics")
    prohibited_keys = walk_for_prohibited_keys(report)
    combined = json.dumps(report, sort_keys=True).lower()
    prohibited_substrings = [text for text in PROHIBITED_RENDERED_SUBSTRINGS if text in combined]
    if prohibited_keys or prohibited_substrings:
        errors.append("prohibited_raw_payload_or_claim_marker_present")
    return {
        "schema_version": SYNTHETIC_MFKAN_GATE_VALIDATION_SCHEMA_VERSION,
        "evidence_class": SYNTHETIC_MFKAN_GATE_VALIDATION_EVIDENCE_CLASS,
        "claim_classification": SYNTHETIC_MFKAN_GATE_VALIDATION_CLAIM_CLASSIFICATION,
        "valid": not errors,
        "errors": sorted(set(errors)),
        "gate_status": gate.get("status"),
        "gate_passed": gate.get("passed"),
        "prohibited_key_paths": prohibited_keys,
        "prohibited_substrings_present": prohibited_substrings,
        "limitations": [
            "validates synthetic metadata gate summary shape and raw-payload exclusion only",
            "does not validate benchmark evidence, activation geometry, SNO, DSSM behavior, or production readiness",
        ],
    }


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


def condition_row(report: dict[str, Any]) -> dict[str, Any]:
    metrics = report.get("candidate_metrics") if isinstance(report.get("candidate_metrics"), dict) else {}
    runner = metrics.get("mfkan_basis_torch_mlp_v0") if isinstance(metrics.get("mfkan_basis_torch_mlp_v0"), dict) else {}
    centroid = metrics.get("nearest_centroid_metadata") if isinstance(metrics.get("nearest_centroid_metadata"), dict) else {}
    metadata = metrics.get("mfkan_metadata_basis_ridge_v0") if isinstance(metrics.get("mfkan_metadata_basis_ridge_v0"), dict) else {}
    gate = report.get("gate") if isinstance(report.get("gate"), dict) else {}
    source = report.get("source_dataset") if isinstance(report.get("source_dataset"), dict) else {}
    control_delta = report.get("deltas", {}).get("training_run_vs_shuffled_label_control", {}) if isinstance(report.get("deltas"), dict) else {}
    return {
        "count_per_label": source.get("count_per_label"),
        "seed": source.get("seed"),
        "row_count": source.get("row_count"),
        "gate_status": gate.get("status"),
        "gate_passed": bool(gate.get("passed")),
        "comparison_gate_status": gate.get("comparison_gate_status"),
        "runner_accuracy": runner.get("accuracy"),
        "runner_brier": runner.get("multiclass_brier_score"),
        "nearest_centroid_accuracy": centroid.get("accuracy"),
        "metadata_ridge_accuracy": metadata.get("accuracy"),
        "control_accuracy_delta": control_delta.get("accuracy_delta") if isinstance(control_delta, dict) else None,
        "control_brier_delta": control_delta.get("brier_delta") if isinstance(control_delta, dict) else None,
    }


def build_synthetic_mfkan_sensitivity_summary(
    *,
    counts: list[int] | None = None,
    seeds: list[str] | None = None,
    ridge: float = 1.0,
    point_field_k: int = 3,
    hidden_units: int = 16,
    epochs: int = 80,
) -> dict[str, Any]:
    counts = counts or [8, 12]
    seeds = seeds or ["synthetic_signature_fidelity_mfkan_sensitivity_a", "synthetic_signature_fidelity_mfkan_sensitivity_b"]
    conditions: list[dict[str, Any]] = []
    validation_errors: list[str] = []
    for count in counts:
        if count < 2:
            raise ValueError("counts must be at least 2")
        for seed in seeds:
            report = build_synthetic_mfkan_gate_summary(count_per_label=count, seed=seed, ridge=ridge, point_field_k=point_field_k, hidden_units=hidden_units, epochs=epochs)
            validation = validate_synthetic_mfkan_gate_summary(report)
            if not validation.get("valid"):
                validation_errors.extend(str(error) for error in validation.get("errors", []))
            row = condition_row(report)
            row["report_valid"] = bool(validation.get("valid"))
            conditions.append(row)
    passed_conditions = [row for row in conditions if row.get("gate_passed") is True and row.get("report_valid") is True]
    failed_conditions = [row for row in conditions if row.get("gate_passed") is not True or row.get("report_valid") is not True]
    gate_status_counts: dict[str, int] = {}
    for row in conditions:
        status = str(row.get("gate_status"))
        gate_status_counts[status] = gate_status_counts.get(status, 0) + 1
    return {
        "schema_version": SYNTHETIC_MFKAN_SENSITIVITY_SCHEMA_VERSION,
        "created_at": utc_timestamp(),
        "evidence_class": SYNTHETIC_MFKAN_SENSITIVITY_EVIDENCE_CLASS,
        "claim_classification": SYNTHETIC_MFKAN_SENSITIVITY_CLAIM_CLASSIFICATION,
        "counts": counts,
        "seeds": seeds,
        "condition_count": len(conditions),
        "passed_condition_count": len(passed_conditions),
        "failed_condition_count": len(failed_conditions),
        "passed": len(conditions) > 0 and not failed_conditions and not validation_errors,
        "gate_status_counts": gate_status_counts,
        "conditions": conditions,
        "validation_errors": sorted(set(validation_errors)),
        "decision_boundary": {
            "status": "synthetic_sensitivity_only",
            "claim_boundary": "sensitivity summary checks synthetic metadata gate stability across count and seed conditions only; it does not establish activation geometry, topology recovery, DSSM behavior, mechanism, or benchmark evidence",
        },
        "limitations": [
            "synthetic metadata-only sensitivity diagnostic; not benchmark evidence",
            "condition rows are required because aggregate pass is not a standalone scientific claim",
            "feature separability is intentionally injected and must not be treated as model-activation evidence",
            "does not validate SNO, topology recovery, DSSM behavior, H1, H2, steering, or production readiness",
            "does not include raw prompt text, logits, activations, hidden states, tensors, top-token rows, distance matrices, metric arrays, W&B internals, or model weights",
        ],
    }


def validate_synthetic_mfkan_sensitivity_summary(report: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    if report.get("schema_version") != SYNTHETIC_MFKAN_SENSITIVITY_SCHEMA_VERSION:
        errors.append("invalid_schema_version")
    if report.get("evidence_class") != SYNTHETIC_MFKAN_SENSITIVITY_EVIDENCE_CLASS:
        errors.append("invalid_evidence_class")
    if report.get("claim_classification") != SYNTHETIC_MFKAN_SENSITIVITY_CLAIM_CLASSIFICATION:
        errors.append("invalid_claim_classification")
    conditions = report.get("conditions") if isinstance(report.get("conditions"), list) else []
    if not conditions:
        errors.append("missing_conditions")
    if report.get("condition_count") != len(conditions):
        errors.append("condition_count_mismatch")
    expected_pairs = {(count, seed) for count in report.get("counts", []) for seed in report.get("seeds", [])}
    observed_pairs = {(row.get("count_per_label"), row.get("seed")) for row in conditions if isinstance(row, dict)}
    if expected_pairs != observed_pairs:
        errors.append("condition_grid_mismatch")
    for row in conditions:
        condition = row if isinstance(row, dict) else {}
        if condition.get("report_valid") is not True:
            errors.append("condition_report_invalid")
        if condition.get("gate_status") not in {"pass_synthetic_signal_gate", "synthetic_dataset_invalid", "comparison_invalid", "missing_or_insufficient_runner_evaluation", "fail_no_injected_metadata_signal", "fail_training_control_not_degraded"}:
            errors.append("invalid_condition_gate_status")
        if condition.get("runner_accuracy") is None or condition.get("nearest_centroid_accuracy") is None:
            errors.append("missing_condition_metrics")
    if report.get("passed") is not (len(conditions) > 0 and all(isinstance(row, dict) and row.get("gate_passed") is True and row.get("report_valid") is True for row in conditions) and not report.get("validation_errors")):
        errors.append("passed_flag_mismatch")
    prohibited_keys = walk_for_prohibited_keys(report)
    combined = json.dumps(report, sort_keys=True).lower()
    prohibited_substrings = [text for text in PROHIBITED_RENDERED_SUBSTRINGS if text in combined]
    if prohibited_keys or prohibited_substrings:
        errors.append("prohibited_raw_payload_or_claim_marker_present")
    return {
        "schema_version": SYNTHETIC_MFKAN_SENSITIVITY_VALIDATION_SCHEMA_VERSION,
        "evidence_class": SYNTHETIC_MFKAN_SENSITIVITY_VALIDATION_EVIDENCE_CLASS,
        "claim_classification": SYNTHETIC_MFKAN_SENSITIVITY_VALIDATION_CLAIM_CLASSIFICATION,
        "valid": not errors,
        "errors": sorted(set(errors)),
        "passed": report.get("passed"),
        "condition_count": len(conditions),
        "gate_status_counts": report.get("gate_status_counts"),
        "prohibited_key_paths": prohibited_keys,
        "prohibited_substrings_present": prohibited_substrings,
        "limitations": [
            "validates synthetic metadata sensitivity summary shape and raw-payload exclusion only",
            "does not validate benchmark evidence, activation geometry, SNO, DSSM behavior, or production readiness",
        ],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build a synthetic metadata-only MFKAN gate summary.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--comparison-package-dir", type=Path)
    parser.add_argument("--count-per-label", type=int, default=12)
    parser.add_argument("--seed", default="synthetic_signature_fidelity_mfkan_gate_v0")
    parser.add_argument("--ridge", type=float, default=1.0)
    parser.add_argument("--point-field-k", type=int, default=3)
    parser.add_argument("--hidden-units", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=80)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    repo_root = Path(args.repo_root).resolve()
    output = Path(args.output).resolve()
    assert_path_outside_repo(output, repo_root)
    package_dir = Path(args.comparison_package_dir).resolve() if args.comparison_package_dir else None
    if package_dir is not None:
        assert_path_outside_repo(package_dir, repo_root)
    report = build_synthetic_mfkan_gate_summary(
        count_per_label=int(args.count_per_label),
        seed=str(args.seed),
        ridge=float(args.ridge),
        point_field_k=int(args.point_field_k),
        hidden_units=int(args.hidden_units),
        epochs=int(args.epochs),
        comparison_package_dir=package_dir,
    )
    write_json(output, report)
    validation = validate_synthetic_mfkan_gate_summary(report)
    print(json.dumps({"report": str(output), "validation": validation}, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


def validate_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate a synthetic metadata-only MFKAN gate summary.")
    parser.add_argument("--report", required=True, type=Path)
    report = load_json(Path(parser.parse_args(argv).report).resolve())
    validation = validate_synthetic_mfkan_gate_summary(report)
    print(json.dumps(validation, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


def sensitivity_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build a synthetic metadata-only MFKAN gate sensitivity summary.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--counts", default="8,12")
    parser.add_argument("--seeds", default="synthetic_signature_fidelity_mfkan_sensitivity_a,synthetic_signature_fidelity_mfkan_sensitivity_b")
    parser.add_argument("--ridge", type=float, default=1.0)
    parser.add_argument("--point-field-k", type=int, default=3)
    parser.add_argument("--hidden-units", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=80)
    args = parser.parse_args(argv)
    output = Path(args.output).resolve()
    assert_path_outside_repo(output, Path(args.repo_root).resolve())
    report = build_synthetic_mfkan_sensitivity_summary(
        counts=parse_csv_ints(str(args.counts)),
        seeds=parse_csv_strings(str(args.seeds)),
        ridge=float(args.ridge),
        point_field_k=int(args.point_field_k),
        hidden_units=int(args.hidden_units),
        epochs=int(args.epochs),
    )
    write_json(output, report)
    validation = validate_synthetic_mfkan_sensitivity_summary(report)
    print(json.dumps({"report": str(output), "validation": validation}, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


def validate_sensitivity_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate a synthetic metadata-only MFKAN gate sensitivity summary.")
    parser.add_argument("--report", required=True, type=Path)
    report = load_json(Path(parser.parse_args(argv).report).resolve())
    validation = validate_synthetic_mfkan_sensitivity_summary(report)
    print(json.dumps(validation, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
