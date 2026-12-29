from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from neural_geometry.cyclic_benchmark_gates import load_json, write_json
from neural_geometry.cyclic_tomography_atlas import PROHIBITED_RENDERED_SUBSTRINGS
from neural_geometry.signature_fidelity_dataset import (
    SIGNATURE_FIDELITY_DATASET_CLAIM_CLASSIFICATION,
    SIGNATURE_FIDELITY_DATASET_SCHEMA_VERSION,
    validate_signature_fidelity_dataset,
)
from neural_geometry.signature_fidelity_baseline_observer import file_sha256
from neural_geometry.signature_fidelity_mfkan_training_comparison import (
    MFKAN_TRAINING_COMPARISON_CLAIM_CLASSIFICATION,
    MFKAN_TRAINING_COMPARISON_SCHEMA_VERSION,
    build_mfkan_training_comparison,
    validate_comparison_package,
    validate_mfkan_training_comparison,
    write_comparison_package,
)
from neural_geometry.signature_fidelity_surrogate_comparison import walk_for_prohibited_keys
from neural_geometry.signature_fidelity_synthetic_mfkan_gate import candidate_metrics_by_id, parse_csv_ints, parse_csv_strings
from neural_geometry.smoke_gpt2 import assert_path_outside_repo, utc_timestamp


MFKAN_REPLAY_SCHEMA_VERSION = "sno.signature_fidelity_mfkan_replay.v0"
MFKAN_REPLAY_EVIDENCE_CLASS = "SIGNATURE_FIDELITY_REAL_METADATA_MFKAN_REPLAY_DIAGNOSTIC"
MFKAN_REPLAY_CLAIM_CLASSIFICATION = "real_metadata_mfkan_replay_not_benchmark_claim"
MFKAN_REPLAY_VALIDATION_SCHEMA_VERSION = "sno.signature_fidelity_mfkan_replay_validation.v0"
MFKAN_REPLAY_VALIDATION_EVIDENCE_CLASS = "SIGNATURE_FIDELITY_REAL_METADATA_MFKAN_REPLAY_VALIDATION"
MFKAN_REPLAY_VALIDATION_CLAIM_CLASSIFICATION = "real_metadata_mfkan_replay_validation_not_benchmark_claim"
MFKAN_REPLAY_SENSITIVITY_SCHEMA_VERSION = "sno.signature_fidelity_mfkan_replay_sensitivity.v0"
MFKAN_REPLAY_SENSITIVITY_EVIDENCE_CLASS = "SIGNATURE_FIDELITY_REAL_METADATA_MFKAN_REPLAY_SENSITIVITY_DIAGNOSTIC"
MFKAN_REPLAY_SENSITIVITY_CLAIM_CLASSIFICATION = "real_metadata_mfkan_replay_sensitivity_not_benchmark_claim"
MFKAN_REPLAY_SENSITIVITY_VALIDATION_SCHEMA_VERSION = "sno.signature_fidelity_mfkan_replay_sensitivity_validation.v0"
MFKAN_REPLAY_SENSITIVITY_VALIDATION_EVIDENCE_CLASS = "SIGNATURE_FIDELITY_REAL_METADATA_MFKAN_REPLAY_SENSITIVITY_VALIDATION"
MFKAN_REPLAY_SENSITIVITY_VALIDATION_CLAIM_CLASSIFICATION = "real_metadata_mfkan_replay_sensitivity_validation_not_benchmark_claim"
MFKAN_REPLAY_SENSITIVITY_PACKAGE_SCHEMA_VERSION = "sno.signature_fidelity_mfkan_replay_sensitivity_package.v0"
MFKAN_REPLAY_SENSITIVITY_PACKAGE_EVIDENCE_CLASS = "SIGNATURE_FIDELITY_REAL_METADATA_MFKAN_REPLAY_SENSITIVITY_PACKAGE"
MFKAN_REPLAY_SENSITIVITY_PACKAGE_CLAIM_CLASSIFICATION = "real_metadata_mfkan_replay_sensitivity_package_not_benchmark_claim"
MFKAN_REPLAY_SENSITIVITY_PACKAGE_VALIDATION_SCHEMA_VERSION = "sno.signature_fidelity_mfkan_replay_sensitivity_package_validation.v0"
MFKAN_REPLAY_SENSITIVITY_PACKAGE_VALIDATION_EVIDENCE_CLASS = "SIGNATURE_FIDELITY_REAL_METADATA_MFKAN_REPLAY_SENSITIVITY_PACKAGE_VALIDATION"
MFKAN_REPLAY_SENSITIVITY_PACKAGE_VALIDATION_CLAIM_CLASSIFICATION = "real_metadata_mfkan_replay_sensitivity_package_validation_not_benchmark_claim"


def split_role_counts(dataset: dict[str, Any]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in dataset.get("rows", []):
        if isinstance(row, dict):
            role = str(row.get("split_role"))
            counts[role] = counts.get(role, 0) + 1
    return dict(sorted(counts.items()))


def build_mfkan_replay_summary(
    dataset: dict[str, Any],
    *,
    ridge: float = 1.0,
    point_field_k: int = 3,
    hidden_units: int = 16,
    epochs: int = 80,
    seed: str = "signature_fidelity_real_metadata_mfkan_replay_v0",
    comparison_package_dir: Path | None = None,
) -> dict[str, Any]:
    dataset_validation = validate_signature_fidelity_dataset(dataset)
    comparison = build_mfkan_training_comparison(
        dataset,
        ridge=ridge,
        point_field_k=point_field_k,
        hidden_units=hidden_units,
        epochs=epochs,
        seed=seed,
    )
    comparison_validation = validate_mfkan_training_comparison(comparison)
    package: dict[str, Any] | None = None
    if comparison_package_dir is not None:
        paths = write_comparison_package(comparison, comparison_package_dir)
        package_validation = validate_comparison_package(comparison_package_dir)
        package = {"paths": paths, "validation": package_validation}
    metrics = candidate_metrics_by_id(comparison)
    gate = comparison.get("gate") if isinstance(comparison.get("gate"), dict) else {}
    return {
        "schema_version": MFKAN_REPLAY_SCHEMA_VERSION,
        "created_at": utc_timestamp(),
        "evidence_class": MFKAN_REPLAY_EVIDENCE_CLASS,
        "claim_classification": MFKAN_REPLAY_CLAIM_CLASSIFICATION,
        "source_dataset": {
            "dataset_id": dataset.get("dataset_id"),
            "schema_version": dataset.get("schema_version"),
            "claim_classification": dataset.get("claim_classification"),
            "row_count": dataset.get("row_count"),
            "split_role_counts": split_role_counts(dataset),
            "source_registry_sha256": dataset.get("source_registry_sha256"),
            "seed": seed,
            "hidden_units": hidden_units,
            "epochs": epochs,
            "point_field_k": point_field_k,
        },
        "source_comparison": {
            "schema_version": comparison.get("schema_version"),
            "claim_classification": comparison.get("claim_classification"),
            "source_dataset_id": comparison.get("source_dataset_id"),
        },
        "validations": {
            "dataset_valid": bool(dataset_validation.get("valid")),
            "mfkan_training_comparison_valid": bool(comparison_validation.get("valid")),
            "comparison_package_valid": None if package is None else bool(package.get("validation", {}).get("valid")),
        },
        "candidate_metrics": {
            "scalar_threshold": metrics.get("scalar_threshold"),
            "nearest_centroid_metadata": metrics.get("nearest_centroid_metadata"),
            "mfkan_metadata_basis_ridge_v0": metrics.get("mfkan_metadata_basis_ridge_v0"),
            "mfkan_point_field_basis_ridge_v0": metrics.get("mfkan_point_field_basis_ridge_v0"),
            "mfkan_basis_torch_mlp_v0": metrics.get("mfkan_basis_torch_mlp_v0"),
        },
        "deltas": comparison.get("deltas", {}),
        "gate": gate,
        "scope": comparison.get("scope"),
        "comparison_package": package,
        "decision_boundary": {
            "status": "real_metadata_replay_only",
            "gate_status": gate.get("status"),
            "claim_boundary": "real OSTR-derived metadata replay only; not activation geometry, not benchmark evidence, not DSSM behavior, not mechanism, and not a scientific claim upgrade",
        },
        "limitations": [
            "real metadata-only replay over signature/fidelity rows; not benchmark evidence",
            "targets are OSTR-derived epistemic labels, not true latent geometry labels",
            "diagnostic gate is a local triage rule and may be unstable under small split sizes",
            "does not validate SNO, topology recovery, DSSM behavior, H1, H2, steering, or production readiness",
            "does not include raw prompt text, logits, activations, hidden states, tensors, top-token rows, distance matrices, metric arrays, W&B internals, or model weights",
        ],
    }


def validate_mfkan_replay_summary(report: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    if report.get("schema_version") != MFKAN_REPLAY_SCHEMA_VERSION:
        errors.append("invalid_schema_version")
    if report.get("evidence_class") != MFKAN_REPLAY_EVIDENCE_CLASS:
        errors.append("invalid_evidence_class")
    if report.get("claim_classification") != MFKAN_REPLAY_CLAIM_CLASSIFICATION:
        errors.append("invalid_claim_classification")
    source_dataset = report.get("source_dataset") if isinstance(report.get("source_dataset"), dict) else {}
    if source_dataset.get("schema_version") != SIGNATURE_FIDELITY_DATASET_SCHEMA_VERSION:
        errors.append("invalid_source_dataset_schema_version")
    if source_dataset.get("claim_classification") != SIGNATURE_FIDELITY_DATASET_CLAIM_CLASSIFICATION:
        errors.append("invalid_source_dataset_claim_classification")
    if not isinstance(source_dataset.get("split_role_counts"), dict) or not source_dataset.get("split_role_counts"):
        errors.append("missing_split_role_counts")
    source_comparison = report.get("source_comparison") if isinstance(report.get("source_comparison"), dict) else {}
    if source_comparison.get("schema_version") != MFKAN_TRAINING_COMPARISON_SCHEMA_VERSION:
        errors.append("invalid_comparison_schema_version")
    if source_comparison.get("claim_classification") != MFKAN_TRAINING_COMPARISON_CLAIM_CLASSIFICATION:
        errors.append("invalid_comparison_claim_classification")
    validations = report.get("validations") if isinstance(report.get("validations"), dict) else {}
    if validations.get("dataset_valid") is not True:
        errors.append("dataset_validation_not_valid")
    if validations.get("mfkan_training_comparison_valid") is not True:
        errors.append("comparison_validation_not_valid")
    if validations.get("comparison_package_valid") is False:
        errors.append("comparison_package_validation_not_valid")
    candidate_metrics = report.get("candidate_metrics") if isinstance(report.get("candidate_metrics"), dict) else {}
    required_candidates = {"scalar_threshold", "nearest_centroid_metadata", "mfkan_metadata_basis_ridge_v0", "mfkan_point_field_basis_ridge_v0", "mfkan_basis_torch_mlp_v0"}
    if required_candidates - set(candidate_metrics):
        errors.append("missing_required_candidate_metrics")
    gate = report.get("gate") if isinstance(report.get("gate"), dict) else {}
    if gate.get("status") not in {"pass_diagnostic_gate", "insufficient_rows", "fail_no_baseline_improvement", "fail_control_not_degraded", "missing_comparable_accuracy", "missing_control_accuracy"}:
        errors.append("invalid_gate_status")
    prohibited_keys = walk_for_prohibited_keys(report)
    combined = json.dumps(report, sort_keys=True).lower()
    prohibited_substrings = [text for text in PROHIBITED_RENDERED_SUBSTRINGS if text in combined]
    if prohibited_keys or prohibited_substrings:
        errors.append("prohibited_raw_payload_or_claim_marker_present")
    return {
        "schema_version": MFKAN_REPLAY_VALIDATION_SCHEMA_VERSION,
        "evidence_class": MFKAN_REPLAY_VALIDATION_EVIDENCE_CLASS,
        "claim_classification": MFKAN_REPLAY_VALIDATION_CLAIM_CLASSIFICATION,
        "valid": not errors,
        "errors": sorted(set(errors)),
        "gate_status": gate.get("status"),
        "gate_passed": gate.get("passed"),
        "prohibited_key_paths": prohibited_keys,
        "prohibited_substrings_present": prohibited_substrings,
        "limitations": [
            "validates real metadata replay summary shape and raw-payload exclusion only",
            "does not validate benchmark evidence, activation geometry, SNO, DSSM behavior, or production readiness",
        ],
    }


def replay_condition_row(report: dict[str, Any]) -> dict[str, Any]:
    metrics = report.get("candidate_metrics") if isinstance(report.get("candidate_metrics"), dict) else {}
    runner = metrics.get("mfkan_basis_torch_mlp_v0") if isinstance(metrics.get("mfkan_basis_torch_mlp_v0"), dict) else {}
    centroid = metrics.get("nearest_centroid_metadata") if isinstance(metrics.get("nearest_centroid_metadata"), dict) else {}
    metadata = metrics.get("mfkan_metadata_basis_ridge_v0") if isinstance(metrics.get("mfkan_metadata_basis_ridge_v0"), dict) else {}
    source = report.get("source_dataset") if isinstance(report.get("source_dataset"), dict) else {}
    gate = report.get("gate") if isinstance(report.get("gate"), dict) else {}
    return {
        "seed": source.get("seed"),
        "hidden_units": source.get("hidden_units"),
        "epochs": source.get("epochs"),
        "point_field_k": source.get("point_field_k"),
        "row_count": source.get("row_count"),
        "split_role_counts": source.get("split_role_counts"),
        "gate_status": gate.get("status"),
        "gate_passed": bool(gate.get("passed")),
        "runner_accuracy": runner.get("accuracy"),
        "runner_brier": runner.get("multiclass_brier_score"),
        "nearest_centroid_accuracy": centroid.get("accuracy"),
        "metadata_ridge_accuracy": metadata.get("accuracy"),
        "decision_boundary_status": report.get("decision_boundary", {}).get("status") if isinstance(report.get("decision_boundary"), dict) else None,
    }


def build_mfkan_replay_sensitivity_summary(
    dataset: dict[str, Any],
    *,
    seeds: list[str] | None = None,
    hidden_units: list[int] | None = None,
    ridge: float = 1.0,
    point_field_k: int = 3,
    epochs: int = 80,
) -> dict[str, Any]:
    seeds = seeds or ["signature_fidelity_real_metadata_mfkan_replay_a", "signature_fidelity_real_metadata_mfkan_replay_b"]
    hidden_units = hidden_units or [8, 16]
    conditions: list[dict[str, Any]] = []
    validation_errors: list[str] = []
    for seed in seeds:
        for units in hidden_units:
            if units < 1:
                raise ValueError("hidden_units must be at least 1")
            report = build_mfkan_replay_summary(dataset, ridge=ridge, point_field_k=point_field_k, hidden_units=units, epochs=epochs, seed=seed)
            validation = validate_mfkan_replay_summary(report)
            if not validation.get("valid"):
                validation_errors.extend(str(error) for error in validation.get("errors", []))
            condition = replay_condition_row(report)
            condition["report_valid"] = bool(validation.get("valid"))
            conditions.append(condition)
    gate_status_counts: dict[str, int] = {}
    for condition in conditions:
        status = str(condition.get("gate_status"))
        gate_status_counts[status] = gate_status_counts.get(status, 0) + 1
    valid_conditions = [condition for condition in conditions if condition.get("report_valid") is True]
    return {
        "schema_version": MFKAN_REPLAY_SENSITIVITY_SCHEMA_VERSION,
        "created_at": utc_timestamp(),
        "evidence_class": MFKAN_REPLAY_SENSITIVITY_EVIDENCE_CLASS,
        "claim_classification": MFKAN_REPLAY_SENSITIVITY_CLAIM_CLASSIFICATION,
        "source_dataset": {
            "dataset_id": dataset.get("dataset_id"),
            "schema_version": dataset.get("schema_version"),
            "claim_classification": dataset.get("claim_classification"),
            "row_count": dataset.get("row_count"),
            "split_role_counts": split_role_counts(dataset),
        },
        "seeds": seeds,
        "hidden_units": hidden_units,
        "epochs": epochs,
        "point_field_k": point_field_k,
        "condition_count": len(conditions),
        "valid_condition_count": len(valid_conditions),
        "invalid_condition_count": len(conditions) - len(valid_conditions),
        "passed": len(conditions) > 0 and len(valid_conditions) == len(conditions) and not validation_errors,
        "gate_status_counts": gate_status_counts,
        "conditions": conditions,
        "validation_errors": sorted(set(validation_errors)),
        "decision_boundary": {
            "status": "real_metadata_replay_sensitivity_only",
            "claim_boundary": "real OSTR-derived metadata replay sensitivity only; gate variation is diagnostic signal, not activation geometry, benchmark evidence, DSSM behavior, or mechanism",
        },
        "limitations": [
            "real metadata-only replay sensitivity over seed and hidden-unit conditions; not benchmark evidence",
            "aggregate pass means reports validate and exclude raw payloads, not that scientific claims are confirmed",
            "targets are OSTR-derived epistemic labels, not true latent geometry labels",
            "does not validate SNO, topology recovery, DSSM behavior, H1, H2, steering, or production readiness",
            "does not include raw prompt text, logits, activations, hidden states, tensors, top-token rows, distance matrices, metric arrays, W&B internals, or model weights",
        ],
    }


def validate_mfkan_replay_sensitivity_summary(report: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    if report.get("schema_version") != MFKAN_REPLAY_SENSITIVITY_SCHEMA_VERSION:
        errors.append("invalid_schema_version")
    if report.get("evidence_class") != MFKAN_REPLAY_SENSITIVITY_EVIDENCE_CLASS:
        errors.append("invalid_evidence_class")
    if report.get("claim_classification") != MFKAN_REPLAY_SENSITIVITY_CLAIM_CLASSIFICATION:
        errors.append("invalid_claim_classification")
    source_dataset = report.get("source_dataset") if isinstance(report.get("source_dataset"), dict) else {}
    if source_dataset.get("schema_version") != SIGNATURE_FIDELITY_DATASET_SCHEMA_VERSION:
        errors.append("invalid_source_dataset_schema_version")
    if source_dataset.get("claim_classification") != SIGNATURE_FIDELITY_DATASET_CLAIM_CLASSIFICATION:
        errors.append("invalid_source_dataset_claim_classification")
    conditions = report.get("conditions") if isinstance(report.get("conditions"), list) else []
    if not conditions:
        errors.append("missing_conditions")
    if report.get("condition_count") != len(conditions):
        errors.append("condition_count_mismatch")
    expected_pairs = {(seed, units) for seed in report.get("seeds", []) for units in report.get("hidden_units", [])}
    observed_pairs = {(row.get("seed"), row.get("hidden_units")) for row in conditions if isinstance(row, dict)}
    if expected_pairs != observed_pairs:
        errors.append("condition_grid_mismatch")
    for row in conditions:
        condition = row if isinstance(row, dict) else {}
        if condition.get("report_valid") is not True:
            errors.append("condition_report_invalid")
        if condition.get("gate_status") not in {"pass_diagnostic_gate", "insufficient_rows", "fail_no_baseline_improvement", "fail_control_not_degraded", "missing_comparable_accuracy", "missing_control_accuracy"}:
            errors.append("invalid_condition_gate_status")
        if condition.get("runner_accuracy") is None or condition.get("nearest_centroid_accuracy") is None:
            errors.append("missing_condition_metrics")
    if report.get("passed") is not (len(conditions) > 0 and all(isinstance(row, dict) and row.get("report_valid") is True for row in conditions) and not report.get("validation_errors")):
        errors.append("passed_flag_mismatch")
    prohibited_keys = walk_for_prohibited_keys(report)
    combined = json.dumps(report, sort_keys=True).lower()
    prohibited_substrings = [text for text in PROHIBITED_RENDERED_SUBSTRINGS if text in combined]
    if prohibited_keys or prohibited_substrings:
        errors.append("prohibited_raw_payload_or_claim_marker_present")
    return {
        "schema_version": MFKAN_REPLAY_SENSITIVITY_VALIDATION_SCHEMA_VERSION,
        "evidence_class": MFKAN_REPLAY_SENSITIVITY_VALIDATION_EVIDENCE_CLASS,
        "claim_classification": MFKAN_REPLAY_SENSITIVITY_VALIDATION_CLAIM_CLASSIFICATION,
        "valid": not errors,
        "errors": sorted(set(errors)),
        "passed": report.get("passed"),
        "condition_count": len(conditions),
        "gate_status_counts": report.get("gate_status_counts"),
        "prohibited_key_paths": prohibited_keys,
        "prohibited_substrings_present": prohibited_substrings,
        "limitations": [
            "validates real metadata replay sensitivity summary shape and raw-payload exclusion only",
            "does not validate benchmark evidence, activation geometry, SNO, DSSM behavior, or production readiness",
        ],
    }


def render_replay_sensitivity_markdown(report: dict[str, Any], validation: dict[str, Any]) -> str:
    source_dataset = report.get("source_dataset") if isinstance(report.get("source_dataset"), dict) else {}
    rows = report.get("conditions") if isinstance(report.get("conditions"), list) else []
    lines = [
        "# Real Metadata MFKAN Replay Sensitivity Package",
        "",
        "## Claim Classification",
        "",
        f"- Evidence class: `{report.get('evidence_class')}`",
        f"- Claim classification: `{report.get('claim_classification')}`",
        "- Boundary: metadata-only replay sensitivity over OSTR-derived signature/fidelity rows; not benchmark evidence, activation geometry, DSSM behavior, mechanism, steering, or production readiness.",
        "",
        "## Source Dataset",
        "",
        f"- Dataset ID: `{source_dataset.get('dataset_id')}`",
        f"- Row count: `{source_dataset.get('row_count')}`",
        f"- Split role counts: `{source_dataset.get('split_role_counts')}`",
        "",
        "## Sensitivity Grid",
        "",
        f"- Seeds: `{report.get('seeds')}`",
        f"- Hidden units: `{report.get('hidden_units')}`",
        f"- Epochs: `{report.get('epochs')}`",
        f"- Point-field k: `{report.get('point_field_k')}`",
        f"- Conditions: `{report.get('condition_count')}`",
        f"- Gate status counts: `{report.get('gate_status_counts')}`",
        "",
        "| Seed | Hidden Units | Gate Status | Report Valid | Runner Accuracy | Nearest Centroid Accuracy | Metadata Ridge Accuracy |",
        "| --- | ---: | --- | --- | ---: | ---: | ---: |",
    ]
    for row in rows:
        condition = row if isinstance(row, dict) else {}
        lines.append(
            "| "
            f"`{condition.get('seed')}` | "
            f"{condition.get('hidden_units')} | "
            f"`{condition.get('gate_status')}` | "
            f"{condition.get('report_valid')} | "
            f"{condition.get('runner_accuracy')} | "
            f"{condition.get('nearest_centroid_accuracy')} | "
            f"{condition.get('metadata_ridge_accuracy')} |"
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
            "This package must not render prompt text, logits, activations, hidden states, tensors, top-token rows, distance matrices, metric arrays, W&B internals, or model weights.",
            "",
            "## Limitations",
            "",
        ]
    )
    for limitation in report.get("limitations", []):
        lines.append(f"- {limitation}")
    lines.append("")
    return "\n".join(lines)


def write_replay_sensitivity_package(report: dict[str, Any], output_dir: Path) -> dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    validation = validate_mfkan_replay_sensitivity_summary(report)
    report_path = output_dir / "mfkan_replay_sensitivity.json"
    validation_path = output_dir / "validation.json"
    summary_path = output_dir / "summary.md"
    manifest_path = output_dir / "manifest.json"
    write_json(report_path, report)
    write_json(validation_path, validation)
    summary_path.write_text(render_replay_sensitivity_markdown(report, validation))
    manifest = {
        "schema_version": MFKAN_REPLAY_SENSITIVITY_PACKAGE_SCHEMA_VERSION,
        "created_at": utc_timestamp(),
        "evidence_class": MFKAN_REPLAY_SENSITIVITY_PACKAGE_EVIDENCE_CLASS,
        "claim_classification": MFKAN_REPLAY_SENSITIVITY_PACKAGE_CLAIM_CLASSIFICATION,
        "source_report_schema_version": report.get("schema_version"),
        "source_report_claim_classification": report.get("claim_classification"),
        "validation_valid": bool(validation.get("valid")),
        "files": {
            "mfkan_replay_sensitivity": {"path": report_path.name, "sha256": file_sha256(report_path)},
            "validation": {"path": validation_path.name, "sha256": file_sha256(validation_path)},
            "summary": {"path": summary_path.name, "sha256": file_sha256(summary_path)},
        },
        "limitations": [
            "metadata-only real replay sensitivity package; not benchmark evidence",
            "does not validate SNO, DSSM behavior, steering, mechanism, or production readiness",
        ],
    }
    write_json(manifest_path, manifest)
    return {"mfkan_replay_sensitivity": str(report_path), "validation": str(validation_path), "summary": str(summary_path), "manifest": str(manifest_path)}


def validate_replay_sensitivity_package(report_dir: Path) -> dict[str, Any]:
    report_path = report_dir / "mfkan_replay_sensitivity.json"
    validation_path = report_dir / "validation.json"
    summary_path = report_dir / "summary.md"
    manifest_path = report_dir / "manifest.json"
    errors: list[str] = []
    for path in [report_path, validation_path, summary_path, manifest_path]:
        if not path.exists():
            errors.append(f"missing_{path.name}")
    if errors:
        return {
            "schema_version": MFKAN_REPLAY_SENSITIVITY_PACKAGE_VALIDATION_SCHEMA_VERSION,
            "evidence_class": MFKAN_REPLAY_SENSITIVITY_PACKAGE_VALIDATION_EVIDENCE_CLASS,
            "claim_classification": MFKAN_REPLAY_SENSITIVITY_PACKAGE_VALIDATION_CLAIM_CLASSIFICATION,
            "report_dir": str(report_dir),
            "valid": False,
            "errors": sorted(set(errors)),
        }
    report = load_json(report_path)
    validation = load_json(validation_path)
    manifest = load_json(manifest_path)
    summary = summary_path.read_text()
    report_validation = validate_mfkan_replay_sensitivity_summary(report)
    if validation != report_validation:
        errors.append("validation_file_mismatch")
    if not report_validation.get("valid"):
        errors.append("sensitivity_report_invalid")
    if manifest.get("schema_version") != MFKAN_REPLAY_SENSITIVITY_PACKAGE_SCHEMA_VERSION:
        errors.append("invalid_manifest_schema_version")
    if manifest.get("evidence_class") != MFKAN_REPLAY_SENSITIVITY_PACKAGE_EVIDENCE_CLASS:
        errors.append("invalid_manifest_evidence_class")
    if manifest.get("claim_classification") != MFKAN_REPLAY_SENSITIVITY_PACKAGE_CLAIM_CLASSIFICATION:
        errors.append("invalid_manifest_claim_classification")
    raw_files = manifest.get("files")
    files: dict[str, Any] = raw_files if isinstance(raw_files, dict) else {}
    expected = {"mfkan_replay_sensitivity": report_path, "validation": validation_path, "summary": summary_path}
    for name, path in expected.items():
        raw_entry = files.get(name)
        entry: dict[str, Any] = raw_entry if isinstance(raw_entry, dict) else {}
        if entry.get("path") != path.name:
            errors.append(f"invalid_manifest_path_{name}")
        if entry.get("sha256") != file_sha256(path):
            errors.append(f"invalid_manifest_sha256_{name}")
    for section in ["## Claim Classification", "## Source Dataset", "## Sensitivity Grid", "## Validation", "## Raw Payload Policy", "## Limitations"]:
        if section not in summary:
            errors.append("missing_required_summary_sections")
            break
    combined = f"{json.dumps(report, sort_keys=True).lower()}\n{json.dumps(validation, sort_keys=True).lower()}\n{json.dumps(manifest, sort_keys=True).lower()}\n{summary.lower()}"
    prohibited_keys = walk_for_prohibited_keys({"report": report, "validation": validation, "manifest": manifest})
    prohibited_substrings = [text for text in PROHIBITED_RENDERED_SUBSTRINGS if text in combined]
    if prohibited_keys or prohibited_substrings:
        errors.append("prohibited_raw_payload_or_claim_marker_present")
    return {
        "schema_version": MFKAN_REPLAY_SENSITIVITY_PACKAGE_VALIDATION_SCHEMA_VERSION,
        "evidence_class": MFKAN_REPLAY_SENSITIVITY_PACKAGE_VALIDATION_EVIDENCE_CLASS,
        "claim_classification": MFKAN_REPLAY_SENSITIVITY_PACKAGE_VALIDATION_CLAIM_CLASSIFICATION,
        "report_dir": str(report_dir),
        "valid": not errors,
        "errors": sorted(set(errors)),
        "condition_count": report_validation.get("condition_count"),
        "gate_status_counts": report_validation.get("gate_status_counts"),
        "prohibited_key_paths": prohibited_keys,
        "prohibited_substrings_present": prohibited_substrings,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build a real metadata-only signature/fidelity MFKAN replay summary.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--comparison-package-dir", type=Path)
    parser.add_argument("--ridge", type=float, default=1.0)
    parser.add_argument("--point-field-k", type=int, default=3)
    parser.add_argument("--hidden-units", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--seed", default="signature_fidelity_real_metadata_mfkan_replay_v0")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    repo_root = Path(args.repo_root).resolve()
    output = Path(args.output).resolve()
    assert_path_outside_repo(output, repo_root)
    package_dir = Path(args.comparison_package_dir).resolve() if args.comparison_package_dir else None
    if package_dir is not None:
        assert_path_outside_repo(package_dir, repo_root)
    report = build_mfkan_replay_summary(
        load_json(Path(args.dataset).resolve()),
        ridge=float(args.ridge),
        point_field_k=int(args.point_field_k),
        hidden_units=int(args.hidden_units),
        epochs=int(args.epochs),
        seed=str(args.seed),
        comparison_package_dir=package_dir,
    )
    write_json(output, report)
    validation = validate_mfkan_replay_summary(report)
    print(json.dumps({"report": str(output), "validation": validation}, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


def validate_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate a real metadata-only signature/fidelity MFKAN replay summary.")
    parser.add_argument("--report", required=True, type=Path)
    report = load_json(Path(parser.parse_args(argv).report).resolve())
    validation = validate_mfkan_replay_summary(report)
    print(json.dumps(validation, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


def sensitivity_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build a real metadata-only signature/fidelity MFKAN replay sensitivity summary.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seeds", default="signature_fidelity_real_metadata_mfkan_replay_a,signature_fidelity_real_metadata_mfkan_replay_b")
    parser.add_argument("--hidden-units", default="8,16")
    parser.add_argument("--ridge", type=float, default=1.0)
    parser.add_argument("--point-field-k", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=80)
    args = parser.parse_args(argv)
    output = Path(args.output).resolve()
    assert_path_outside_repo(output, Path(args.repo_root).resolve())
    report = build_mfkan_replay_sensitivity_summary(
        load_json(Path(args.dataset).resolve()),
        seeds=parse_csv_strings(str(args.seeds)),
        hidden_units=parse_csv_ints(str(args.hidden_units)),
        ridge=float(args.ridge),
        point_field_k=int(args.point_field_k),
        epochs=int(args.epochs),
    )
    write_json(output, report)
    validation = validate_mfkan_replay_sensitivity_summary(report)
    print(json.dumps({"report": str(output), "validation": validation}, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


def validate_sensitivity_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate a real metadata-only signature/fidelity MFKAN replay sensitivity summary.")
    parser.add_argument("--report", required=True, type=Path)
    report = load_json(Path(parser.parse_args(argv).report).resolve())
    validation = validate_mfkan_replay_sensitivity_summary(report)
    print(json.dumps(validation, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


def sensitivity_package_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build a real metadata-only signature/fidelity MFKAN replay sensitivity package.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--sensitivity-report", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    repo_root = Path(args.repo_root).resolve()
    output_dir = Path(args.output_dir).resolve()
    assert_path_outside_repo(output_dir, repo_root)
    paths = write_replay_sensitivity_package(load_json(Path(args.sensitivity_report).resolve()), output_dir)
    validation = validate_replay_sensitivity_package(output_dir)
    print(json.dumps({"paths": paths, "validation": validation}, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


def validate_sensitivity_package_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate a real metadata-only signature/fidelity MFKAN replay sensitivity package.")
    parser.add_argument("--report-dir", required=True, type=Path)
    validation = validate_replay_sensitivity_package(Path(parser.parse_args(argv).report_dir).resolve())
    print(json.dumps(validation, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
