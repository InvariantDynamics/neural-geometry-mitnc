from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from neural_geometry.cyclic_benchmark_gates import load_json, write_json
from neural_geometry.cyclic_tomography_atlas import PROHIBITED_RENDERED_SUBSTRINGS
from neural_geometry.signature_fidelity_baseline_observer import (
    BASELINE_OBSERVER_CLAIM_CLASSIFICATION,
    BASELINE_OBSERVER_SCHEMA_VERSION,
    TARGET_LABELS,
    baseline_by_id,
    build_baseline_observer_report,
    file_sha256,
    validate_baseline_observer_report,
)
from neural_geometry.signature_fidelity_dataset import (
    PROHIBITED_DATASET_KEYS,
    SIGNATURE_FIDELITY_DATASET_CLAIM_CLASSIFICATION,
    SIGNATURE_FIDELITY_DATASET_SCHEMA_VERSION,
    validate_signature_fidelity_dataset,
)
from neural_geometry.signature_fidelity_mfkan_surrogate import (
    MFKAN_SURROGATE_CLAIM_CLASSIFICATION,
    MFKAN_SURROGATE_SCHEMA_VERSION,
    build_mfkan_surrogate_report,
    validate_mfkan_surrogate_report,
)
from neural_geometry.signature_fidelity_mfkan_training_runner import (
    MFKAN_TRAINING_RUN_CLAIM_CLASSIFICATION,
    MFKAN_TRAINING_RUN_SCHEMA_VERSION,
    build_mfkan_training_run,
    validate_mfkan_training_run,
)
from neural_geometry.signature_fidelity_surrogate_comparison import metric_delta, metric_summary, walk_for_prohibited_keys
from neural_geometry.smoke_gpt2 import assert_path_outside_repo, utc_timestamp


MFKAN_TRAINING_COMPARISON_SCHEMA_VERSION = "sno.signature_fidelity_mfkan_training_comparison.v0"
MFKAN_TRAINING_COMPARISON_EVIDENCE_CLASS = "SIGNATURE_FIDELITY_MFKAN_TRAINING_COMPARISON_DIAGNOSTIC"
MFKAN_TRAINING_COMPARISON_CLAIM_CLASSIFICATION = "metadata_mfkan_training_comparison_not_benchmark_claim"
MFKAN_TRAINING_COMPARISON_VALIDATION_SCHEMA_VERSION = "sno.signature_fidelity_mfkan_training_comparison_validation.v0"
MFKAN_TRAINING_COMPARISON_VALIDATION_EVIDENCE_CLASS = "SIGNATURE_FIDELITY_MFKAN_TRAINING_COMPARISON_VALIDATION"
MFKAN_TRAINING_COMPARISON_VALIDATION_CLAIM_CLASSIFICATION = "metadata_mfkan_training_comparison_validation_not_benchmark_claim"
MFKAN_TRAINING_COMPARISON_PACKAGE_SCHEMA_VERSION = "sno.signature_fidelity_mfkan_training_comparison_package.v0"
MFKAN_TRAINING_COMPARISON_PACKAGE_EVIDENCE_CLASS = "SIGNATURE_FIDELITY_MFKAN_TRAINING_COMPARISON_PACKAGE"
MFKAN_TRAINING_COMPARISON_PACKAGE_CLAIM_CLASSIFICATION = "metadata_mfkan_training_comparison_package_not_benchmark_claim"
MFKAN_TRAINING_COMPARISON_PACKAGE_VALIDATION_SCHEMA_VERSION = "sno.signature_fidelity_mfkan_training_comparison_package_validation.v0"
MFKAN_TRAINING_COMPARISON_PACKAGE_VALIDATION_EVIDENCE_CLASS = "SIGNATURE_FIDELITY_MFKAN_TRAINING_COMPARISON_PACKAGE_VALIDATION"
MFKAN_TRAINING_COMPARISON_PACKAGE_VALIDATION_CLAIM_CLASSIFICATION = "metadata_mfkan_training_comparison_package_validation_not_benchmark_claim"


def accuracy_value(metrics: dict[str, Any]) -> float | None:
    value = metrics.get("accuracy")
    return float(value) if isinstance(value, int | float) else None


def control_metrics(training_run: dict[str, Any]) -> dict[str, Any]:
    controls = training_run.get("negative_controls", [])
    if not isinstance(controls, list) or not controls:
        return {}
    raw_evaluation = controls[0].get("evaluation") if isinstance(controls[0], dict) else {}
    return raw_evaluation if isinstance(raw_evaluation, dict) else {}


def gate_status(*, evaluation_rows: int, nearest_centroid: dict[str, Any], metadata_surrogate: dict[str, Any], training_run: dict[str, Any], control: dict[str, Any]) -> dict[str, Any]:
    runner_accuracy = accuracy_value(training_run)
    centroid_accuracy = accuracy_value(nearest_centroid)
    metadata_accuracy = accuracy_value(metadata_surrogate)
    control_accuracy = accuracy_value(control)
    failed: list[str] = []
    if evaluation_rows < 2:
        failed.append("insufficient_rows")
    if runner_accuracy is None or centroid_accuracy is None or metadata_accuracy is None:
        failed.append("missing_comparable_accuracy")
    elif runner_accuracy <= max(centroid_accuracy, metadata_accuracy):
        failed.append("fail_no_baseline_improvement")
    if runner_accuracy is None or control_accuracy is None:
        failed.append("missing_control_accuracy")
    elif control_accuracy >= runner_accuracy:
        failed.append("fail_control_not_degraded")
    return {
        "status": "pass_diagnostic_gate" if not failed else failed[0],
        "passed": not failed,
        "failed_conditions": failed,
        "criteria": {
            "minimum_evaluation_rows": 2,
            "runner_must_exceed_nearest_centroid_and_metadata_ridge_accuracy": True,
            "shuffled_label_control_accuracy_must_be_lower_than_runner_accuracy": True,
        },
    }


def build_mfkan_training_comparison(dataset: dict[str, Any], *, ridge: float = 1.0, point_field_k: int = 3, hidden_units: int = 16, epochs: int = 80, learning_rate: float = 0.01, weight_decay: float = 0.001, seed: str = "signature_fidelity_mfkan_training_comparison_v0") -> dict[str, Any]:
    dataset_validation = validate_signature_fidelity_dataset(dataset)
    baseline_report = build_baseline_observer_report(dataset)
    baseline_validation = validate_baseline_observer_report(baseline_report)
    metadata_surrogate = build_mfkan_surrogate_report(dataset, ridge=ridge, include_point_field=False, point_field_k=point_field_k)
    metadata_validation = validate_mfkan_surrogate_report(metadata_surrogate)
    point_field_surrogate = build_mfkan_surrogate_report(dataset, ridge=ridge, include_point_field=True, point_field_k=point_field_k)
    point_field_validation = validate_mfkan_surrogate_report(point_field_surrogate)
    training_run = build_mfkan_training_run(
        dataset,
        include_point_field=True,
        point_field_k=point_field_k,
        hidden_units=hidden_units,
        epochs=epochs,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        seed=seed,
    )
    training_validation = validate_mfkan_training_run(training_run)
    baselines = baseline_by_id(baseline_report)
    scalar_result = baselines.get("scalar_threshold", {}).get("result", {})
    centroid_result = baselines.get("nearest_centroid_metadata", {}).get("result", {})
    metadata_result = metadata_surrogate.get("evaluation", {})
    point_field_result = point_field_surrogate.get("evaluation", {})
    training_result = training_run.get("evaluation", {}) if isinstance(training_run.get("evaluation"), dict) else {}
    control_result = control_metrics(training_run)
    gate = gate_status(
        evaluation_rows=int(training_result.get("row_count") or 0),
        nearest_centroid=centroid_result,
        metadata_surrogate=metadata_result,
        training_run=training_result,
        control=control_result,
    )
    return {
        "schema_version": MFKAN_TRAINING_COMPARISON_SCHEMA_VERSION,
        "created_at": utc_timestamp(),
        "evidence_class": MFKAN_TRAINING_COMPARISON_EVIDENCE_CLASS,
        "claim_classification": MFKAN_TRAINING_COMPARISON_CLAIM_CLASSIFICATION,
        "source_dataset_schema_version": dataset.get("schema_version"),
        "source_dataset_claim_classification": dataset.get("claim_classification"),
        "source_dataset_id": dataset.get("dataset_id"),
        "dataset_validation_valid": bool(dataset_validation.get("valid")),
        "source_reports": {
            "baseline_observer_schema_version": baseline_report.get("schema_version"),
            "baseline_observer_claim_classification": baseline_report.get("claim_classification"),
            "metadata_surrogate_schema_version": metadata_surrogate.get("schema_version"),
            "metadata_surrogate_claim_classification": metadata_surrogate.get("claim_classification"),
            "point_field_surrogate_schema_version": point_field_surrogate.get("schema_version"),
            "point_field_surrogate_claim_classification": point_field_surrogate.get("claim_classification"),
            "training_run_schema_version": training_run.get("schema_version"),
            "training_run_claim_classification": training_run.get("claim_classification"),
        },
        "source_validations": {
            "baseline_observer_valid": bool(baseline_validation.get("valid")),
            "metadata_surrogate_valid": bool(metadata_validation.get("valid")),
            "point_field_surrogate_valid": bool(point_field_validation.get("valid")),
            "training_run_valid": bool(training_validation.get("valid")),
        },
        "scope": training_run.get("scope"),
        "target_labels": TARGET_LABELS,
        "candidates": [
            {"candidate_id": "scalar_threshold", "candidate_kind": "deterministic_metadata_heuristic", "metrics": metric_summary(scalar_result)},
            {"candidate_id": "nearest_centroid_metadata", "candidate_kind": "simple_learned_metadata_baseline", "metrics": metric_summary(centroid_result)},
            {"candidate_id": "mfkan_metadata_basis_ridge_v0", "candidate_kind": "mfkan_inspired_metadata_basis_ridge", "metrics": metric_summary(metadata_result)},
            {"candidate_id": "mfkan_point_field_basis_ridge_v0", "candidate_kind": "mfkan_inspired_point_field_basis_ridge", "metrics": metric_summary(point_field_result)},
            {"candidate_id": "mfkan_basis_torch_mlp_v0", "candidate_kind": "diagnostic_neural_basis_classifier", "metrics": metric_summary(training_result)},
        ],
        "deltas": {
            "training_run_vs_nearest_centroid": metric_delta(training_result, centroid_result, baseline_id="nearest_centroid_metadata"),
            "training_run_vs_metadata_ridge": metric_delta(training_result, metadata_result, baseline_id="mfkan_metadata_basis_ridge_v0"),
            "training_run_vs_point_field_ridge": metric_delta(training_result, point_field_result, baseline_id="mfkan_point_field_basis_ridge_v0"),
            "training_run_vs_shuffled_label_control": metric_delta(training_result, control_result, baseline_id="shuffled_training_labels"),
        },
        "controls": {
            "baseline_negative_controls": baseline_report.get("negative_controls", []),
            "training_run_negative_controls": training_run.get("negative_controls", []),
        },
        "gate": gate,
        "decision_boundary": {
            "status": "diagnostic_only",
            "gate_status": gate["status"],
            "claim_boundary": "gate compares metadata-derived diagnostic candidates only; it does not establish activation geometry, intrinsic topology, DSSM behavior, or mechanism",
        },
        "limitations": [
            "diagnostic comparison over signature/fidelity metadata rows; not benchmark evidence",
            "neural training run uses metadata-derived features and OSTR-derived labels, not direct latent geometry labels",
            "diagnostic gate is a local triage rule, not a scientific claim upgrade",
            "small row counts can make gate status unstable and overfit-prone",
            "does not validate SNO, topology recovery, DSSM behavior, H1, H2, steering, or production readiness",
        ],
    }


def validate_mfkan_training_comparison(report: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    if report.get("schema_version") != MFKAN_TRAINING_COMPARISON_SCHEMA_VERSION:
        errors.append("invalid_schema_version")
    if report.get("evidence_class") != MFKAN_TRAINING_COMPARISON_EVIDENCE_CLASS:
        errors.append("invalid_evidence_class")
    if report.get("claim_classification") != MFKAN_TRAINING_COMPARISON_CLAIM_CLASSIFICATION:
        errors.append("invalid_claim_classification")
    if report.get("source_dataset_schema_version") != SIGNATURE_FIDELITY_DATASET_SCHEMA_VERSION:
        errors.append("invalid_source_dataset_schema_version")
    if report.get("source_dataset_claim_classification") != SIGNATURE_FIDELITY_DATASET_CLAIM_CLASSIFICATION:
        errors.append("invalid_source_dataset_claim_classification")
    if report.get("dataset_validation_valid") is not True:
        errors.append("source_dataset_validation_not_valid")
    raw_sources = report.get("source_reports")
    sources: dict[str, Any] = raw_sources if isinstance(raw_sources, dict) else {}
    expected_sources = {
        "baseline_observer_schema_version": BASELINE_OBSERVER_SCHEMA_VERSION,
        "baseline_observer_claim_classification": BASELINE_OBSERVER_CLAIM_CLASSIFICATION,
        "metadata_surrogate_schema_version": MFKAN_SURROGATE_SCHEMA_VERSION,
        "metadata_surrogate_claim_classification": MFKAN_SURROGATE_CLAIM_CLASSIFICATION,
        "point_field_surrogate_schema_version": MFKAN_SURROGATE_SCHEMA_VERSION,
        "point_field_surrogate_claim_classification": MFKAN_SURROGATE_CLAIM_CLASSIFICATION,
        "training_run_schema_version": MFKAN_TRAINING_RUN_SCHEMA_VERSION,
        "training_run_claim_classification": MFKAN_TRAINING_RUN_CLAIM_CLASSIFICATION,
    }
    for key, expected in expected_sources.items():
        if sources.get(key) != expected:
            errors.append(f"invalid_{key}")
    raw_validations = report.get("source_validations")
    validations: dict[str, Any] = raw_validations if isinstance(raw_validations, dict) else {}
    if any(validations.get(key) is not True for key in ["baseline_observer_valid", "metadata_surrogate_valid", "point_field_surrogate_valid", "training_run_valid"]):
        errors.append("source_report_validation_not_valid")
    candidate_ids = {row.get("candidate_id") for row in report.get("candidates", []) if isinstance(row, dict)}
    required = {"scalar_threshold", "nearest_centroid_metadata", "mfkan_metadata_basis_ridge_v0", "mfkan_point_field_basis_ridge_v0", "mfkan_basis_torch_mlp_v0"}
    if required - candidate_ids:
        errors.append("missing_required_candidate")
    raw_gate = report.get("gate")
    gate: dict[str, Any] = raw_gate if isinstance(raw_gate, dict) else {}
    allowed_gate_statuses = {"pass_diagnostic_gate", "insufficient_rows", "fail_no_baseline_improvement", "fail_control_not_degraded", "missing_comparable_accuracy", "missing_control_accuracy"}
    if gate.get("status") not in allowed_gate_statuses:
        errors.append("invalid_gate_status")
    raw_controls = report.get("controls")
    controls: dict[str, Any] = raw_controls if isinstance(raw_controls, dict) else {}
    if not controls.get("baseline_negative_controls") or not controls.get("training_run_negative_controls"):
        errors.append("missing_required_controls")
    prohibited_keys = walk_for_prohibited_keys(report)
    combined = json.dumps(report, sort_keys=True).lower()
    prohibited_substrings = [text for text in PROHIBITED_RENDERED_SUBSTRINGS if text in combined]
    if prohibited_keys or prohibited_substrings:
        errors.append("prohibited_raw_payload_or_claim_marker_present")
    return {
        "schema_version": MFKAN_TRAINING_COMPARISON_VALIDATION_SCHEMA_VERSION,
        "evidence_class": MFKAN_TRAINING_COMPARISON_VALIDATION_EVIDENCE_CLASS,
        "claim_classification": MFKAN_TRAINING_COMPARISON_VALIDATION_CLAIM_CLASSIFICATION,
        "valid": not errors,
        "errors": sorted(set(errors)),
        "candidate_count": len(report.get("candidates", [])) if isinstance(report.get("candidates"), list) else 0,
        "gate_status": gate.get("status"),
        "prohibited_key_paths": prohibited_keys,
        "prohibited_substrings_present": prohibited_substrings,
        "limitations": [
            "validates diagnostic training comparison shape and raw-payload exclusion only",
            "does not validate benchmark evidence, calibration, SNO, DSSM behavior, or production readiness",
        ],
    }


def render_markdown(report: dict[str, Any], validation: dict[str, Any]) -> str:
    candidates = {str(row.get("candidate_id")): row for row in report.get("candidates", []) if isinstance(row, dict)}
    raw_gate = report.get("gate")
    gate: dict[str, Any] = raw_gate if isinstance(raw_gate, dict) else {}
    lines = [
        "# Signature/Fidelity MFKAN Training Comparison Package",
        "",
        "## Claim Classification",
        "",
        f"`{report.get('claim_classification')}`",
        "",
        "## Validation",
        "",
        f"- Valid: `{str(validation.get('valid')).lower()}`",
        f"- Errors: `{json.dumps(validation.get('errors', []), sort_keys=True)}`",
        "",
        "## Candidates",
        "",
        "| Candidate | Accuracy | Brier | Rows |",
        "| --- | ---: | ---: | ---: |",
    ]
    for candidate_id in ["nearest_centroid_metadata", "mfkan_metadata_basis_ridge_v0", "mfkan_point_field_basis_ridge_v0", "mfkan_basis_torch_mlp_v0"]:
        raw_metrics = candidates.get(candidate_id, {}).get("metrics")
        metrics: dict[str, Any] = raw_metrics if isinstance(raw_metrics, dict) else {}
        lines.append(f"| {candidate_id} | {metrics.get('accuracy')} | {metrics.get('multiclass_brier_score')} | {metrics.get('row_count')} |")
    lines.extend([
        "",
        "## Diagnostic Gate",
        "",
        f"- Status: `{gate.get('status')}`",
        f"- Passed: `{str(gate.get('passed')).lower()}`",
        f"- Failed conditions: `{json.dumps(gate.get('failed_conditions', []), sort_keys=True)}`",
        "",
        "## Raw Payload Policy",
        "",
        "- Raw rows rendered: `false`",
        "- Raw feature vectors rendered: `false`",
        "- Model weights rendered: `false`",
        "",
        "## Limitations",
        "",
    ])
    lines.extend([f"- {limitation}" for limitation in report.get("limitations", [])])
    lines.append("")
    return "\n".join(lines)


def write_comparison_package(report: dict[str, Any], output_dir: Path) -> dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    validation = validate_mfkan_training_comparison(report)
    report_path = output_dir / "mfkan_training_comparison_report.json"
    validation_path = output_dir / "validation.json"
    summary_path = output_dir / "summary.md"
    manifest_path = output_dir / "manifest.json"
    write_json(report_path, report)
    write_json(validation_path, validation)
    summary_path.write_text(render_markdown(report, validation))
    manifest = {
        "schema_version": MFKAN_TRAINING_COMPARISON_PACKAGE_SCHEMA_VERSION,
        "created_at": utc_timestamp(),
        "evidence_class": MFKAN_TRAINING_COMPARISON_PACKAGE_EVIDENCE_CLASS,
        "claim_classification": MFKAN_TRAINING_COMPARISON_PACKAGE_CLAIM_CLASSIFICATION,
        "source_report_schema_version": report.get("schema_version"),
        "source_report_claim_classification": report.get("claim_classification"),
        "validation_valid": bool(validation.get("valid")),
        "files": {
            "mfkan_training_comparison_report": {"path": report_path.name, "sha256": file_sha256(report_path)},
            "validation": {"path": validation_path.name, "sha256": file_sha256(validation_path)},
            "summary": {"path": summary_path.name, "sha256": file_sha256(summary_path)},
        },
        "limitations": ["metadata-only package; not benchmark evidence", "does not validate SNO, DSSM behavior, steering, or production readiness"],
    }
    write_json(manifest_path, manifest)
    return {"mfkan_training_comparison_report": str(report_path), "validation": str(validation_path), "summary": str(summary_path), "manifest": str(manifest_path)}


def validate_comparison_package(report_dir: Path) -> dict[str, Any]:
    report_path = report_dir / "mfkan_training_comparison_report.json"
    validation_path = report_dir / "validation.json"
    summary_path = report_dir / "summary.md"
    manifest_path = report_dir / "manifest.json"
    errors: list[str] = []
    for path in [report_path, validation_path, summary_path, manifest_path]:
        if not path.exists():
            errors.append(f"missing_{path.name}")
    if errors:
        return {"schema_version": MFKAN_TRAINING_COMPARISON_PACKAGE_VALIDATION_SCHEMA_VERSION, "valid": False, "errors": errors}
    report = load_json(report_path)
    validation = load_json(validation_path)
    manifest = load_json(manifest_path)
    summary = summary_path.read_text()
    report_validation = validate_mfkan_training_comparison(report)
    if validation != report_validation:
        errors.append("validation_file_mismatch")
    if not report_validation.get("valid"):
        errors.append("comparison_report_invalid")
    if manifest.get("schema_version") != MFKAN_TRAINING_COMPARISON_PACKAGE_SCHEMA_VERSION:
        errors.append("invalid_manifest_schema_version")
    raw_files = manifest.get("files")
    files: dict[str, Any] = raw_files if isinstance(raw_files, dict) else {}
    expected = {"mfkan_training_comparison_report": report_path, "validation": validation_path, "summary": summary_path}
    for name, path in expected.items():
        raw_entry = files.get(name)
        entry: dict[str, Any] = raw_entry if isinstance(raw_entry, dict) else {}
        if entry.get("path") != path.name:
            errors.append(f"invalid_manifest_path_{name}")
        if entry.get("sha256") != file_sha256(path):
            errors.append(f"invalid_manifest_sha256_{name}")
    for section in ["## Claim Classification", "## Validation", "## Candidates", "## Diagnostic Gate", "## Raw Payload Policy", "## Limitations"]:
        if section not in summary:
            errors.append("missing_required_summary_sections")
            break
    combined = f"{json.dumps(report, sort_keys=True).lower()}\n{json.dumps(validation, sort_keys=True).lower()}\n{json.dumps(manifest, sort_keys=True).lower()}\n{summary.lower()}"
    prohibited_keys = walk_for_prohibited_keys({"report": report, "validation": validation, "manifest": manifest})
    prohibited_substrings = [text for text in PROHIBITED_RENDERED_SUBSTRINGS if text in combined]
    if prohibited_keys or prohibited_substrings:
        errors.append("prohibited_raw_payload_or_claim_marker_present")
    return {
        "schema_version": MFKAN_TRAINING_COMPARISON_PACKAGE_VALIDATION_SCHEMA_VERSION,
        "evidence_class": MFKAN_TRAINING_COMPARISON_PACKAGE_VALIDATION_EVIDENCE_CLASS,
        "claim_classification": MFKAN_TRAINING_COMPARISON_PACKAGE_VALIDATION_CLAIM_CLASSIFICATION,
        "report_dir": str(report_dir),
        "valid": not errors,
        "errors": sorted(set(errors)),
        "gate_status": report_validation.get("gate_status"),
        "prohibited_key_paths": prohibited_keys,
        "prohibited_substrings_present": prohibited_substrings,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build a diagnostic MFKAN training comparison report.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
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
    report = build_mfkan_training_comparison(load_json(Path(args.dataset).resolve()), ridge=float(args.ridge), point_field_k=int(args.point_field_k), hidden_units=int(args.hidden_units), epochs=int(args.epochs))
    write_json(output, report)
    validation = validate_mfkan_training_comparison(report)
    print(json.dumps({"report": str(output), "validation": validation}, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


def validate_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate a diagnostic MFKAN training comparison report.")
    parser.add_argument("--report", required=True, type=Path)
    report = load_json(Path(parser.parse_args(argv).report).resolve())
    validation = validate_mfkan_training_comparison(report)
    print(json.dumps(validation, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


def package_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build a diagnostic MFKAN training comparison package.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--ridge", type=float, default=1.0)
    parser.add_argument("--point-field-k", type=int, default=3)
    parser.add_argument("--hidden-units", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=80)
    args = parser.parse_args(argv)
    repo_root = Path(args.repo_root).resolve()
    output_dir = Path(args.output_dir).resolve()
    assert_path_outside_repo(output_dir, repo_root)
    report = build_mfkan_training_comparison(load_json(Path(args.dataset).resolve()), ridge=float(args.ridge), point_field_k=int(args.point_field_k), hidden_units=int(args.hidden_units), epochs=int(args.epochs))
    paths = write_comparison_package(report, output_dir)
    validation = validate_comparison_package(output_dir)
    print(json.dumps({"paths": paths, "validation": validation}, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


def validate_package_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate a diagnostic MFKAN training comparison package.")
    parser.add_argument("--report-dir", required=True, type=Path)
    validation = validate_comparison_package(Path(parser.parse_args(argv).report_dir).resolve())
    print(json.dumps(validation, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
