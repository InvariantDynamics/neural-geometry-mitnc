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
from neural_geometry.signature_fidelity_point_field_observer import (
    POINT_FIELD_CLAIM_CLASSIFICATION,
    POINT_FIELD_SCHEMA_VERSION,
    build_point_field_report,
    validate_point_field_report,
)
from neural_geometry.smoke_gpt2 import assert_path_outside_repo, utc_timestamp


SURROGATE_COMPARISON_SCHEMA_VERSION = "sno.signature_fidelity_surrogate_comparison.v0"
SURROGATE_COMPARISON_EVIDENCE_CLASS = "SIGNATURE_FIDELITY_SURROGATE_COMPARISON_DIAGNOSTIC"
SURROGATE_COMPARISON_CLAIM_CLASSIFICATION = "metadata_surrogate_comparison_not_benchmark_claim"
SURROGATE_COMPARISON_VALIDATION_SCHEMA_VERSION = "sno.signature_fidelity_surrogate_comparison_validation.v0"
SURROGATE_COMPARISON_VALIDATION_EVIDENCE_CLASS = "SIGNATURE_FIDELITY_SURROGATE_COMPARISON_VALIDATION"
SURROGATE_COMPARISON_VALIDATION_CLAIM_CLASSIFICATION = "metadata_surrogate_comparison_validation_not_benchmark_claim"
SURROGATE_COMPARISON_PACKAGE_SCHEMA_VERSION = "sno.signature_fidelity_surrogate_comparison_package.v0"
SURROGATE_COMPARISON_PACKAGE_EVIDENCE_CLASS = "SIGNATURE_FIDELITY_SURROGATE_COMPARISON_PACKAGE"
SURROGATE_COMPARISON_PACKAGE_CLAIM_CLASSIFICATION = "metadata_surrogate_comparison_package_not_benchmark_claim"
SURROGATE_COMPARISON_PACKAGE_VALIDATION_SCHEMA_VERSION = "sno.signature_fidelity_surrogate_comparison_package_validation.v0"
SURROGATE_COMPARISON_PACKAGE_VALIDATION_EVIDENCE_CLASS = "SIGNATURE_FIDELITY_SURROGATE_COMPARISON_PACKAGE_VALIDATION"
SURROGATE_COMPARISON_PACKAGE_VALIDATION_CLAIM_CLASSIFICATION = "metadata_surrogate_comparison_package_validation_not_benchmark_claim"


def metric_summary(result: dict[str, Any]) -> dict[str, Any]:
    return {
        "row_count": result.get("row_count"),
        "accuracy": result.get("accuracy"),
        "mean_confidence": result.get("mean_confidence"),
        "multiclass_brier_score": result.get("multiclass_brier_score"),
    }


def metric_delta(candidate: dict[str, Any], baseline: dict[str, Any], *, baseline_id: str) -> dict[str, Any]:
    candidate_accuracy = candidate.get("accuracy")
    baseline_accuracy = baseline.get("accuracy")
    candidate_brier = candidate.get("multiclass_brier_score")
    baseline_brier = baseline.get("multiclass_brier_score")
    return {
        "baseline_id": baseline_id,
        "accuracy_delta": None if candidate_accuracy is None or baseline_accuracy is None else candidate_accuracy - baseline_accuracy,
        "brier_delta": None if candidate_brier is None or baseline_brier is None else candidate_brier - baseline_brier,
    }


def walk_for_prohibited_keys(value: Any, path: str = "") -> list[str]:
    findings: list[str] = []
    if isinstance(value, dict):
        for key, child in value.items():
            key_text = str(key)
            child_path = f"{path}.{key_text}" if path else key_text
            if key_text.lower() in PROHIBITED_DATASET_KEYS:
                findings.append(child_path)
            findings.extend(walk_for_prohibited_keys(child, child_path))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            findings.extend(walk_for_prohibited_keys(child, f"{path}[{index}]"))
    return findings


def build_signature_fidelity_surrogate_comparison(dataset: dict[str, Any], *, ridge: float = 1.0, point_field_k: int = 3) -> dict[str, Any]:
    dataset_validation = validate_signature_fidelity_dataset(dataset)
    baseline_report = build_baseline_observer_report(dataset)
    baseline_validation = validate_baseline_observer_report(baseline_report)
    metadata_surrogate = build_mfkan_surrogate_report(dataset, ridge=ridge, include_point_field=False, point_field_k=point_field_k)
    metadata_validation = validate_mfkan_surrogate_report(metadata_surrogate)
    point_field_surrogate = build_mfkan_surrogate_report(dataset, ridge=ridge, include_point_field=True, point_field_k=point_field_k)
    point_field_surrogate_validation = validate_mfkan_surrogate_report(point_field_surrogate)
    point_field_report = build_point_field_report(dataset, k=point_field_k)
    point_field_validation = validate_point_field_report(point_field_report)
    baselines = baseline_by_id(baseline_report)
    scalar_result = baselines.get("scalar_threshold", {}).get("result", {})
    centroid_result = baselines.get("nearest_centroid_metadata", {}).get("result", {})
    metadata_result = metadata_surrogate.get("evaluation", {})
    point_field_result = point_field_surrogate.get("evaluation", {})
    return {
        "schema_version": SURROGATE_COMPARISON_SCHEMA_VERSION,
        "created_at": utc_timestamp(),
        "evidence_class": SURROGATE_COMPARISON_EVIDENCE_CLASS,
        "claim_classification": SURROGATE_COMPARISON_CLAIM_CLASSIFICATION,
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
            "point_field_observer_schema_version": point_field_report.get("schema_version"),
            "point_field_observer_claim_classification": point_field_report.get("claim_classification"),
        },
        "source_validations": {
            "baseline_observer_valid": bool(baseline_validation.get("valid")),
            "metadata_surrogate_valid": bool(metadata_validation.get("valid")),
            "point_field_surrogate_valid": bool(point_field_surrogate_validation.get("valid")),
            "point_field_observer_valid": bool(point_field_validation.get("valid")),
        },
        "scope": baseline_report.get("scope"),
        "target_labels": TARGET_LABELS,
        "candidates": [
            {"candidate_id": "scalar_threshold", "candidate_kind": "deterministic_metadata_heuristic", "metrics": metric_summary(scalar_result)},
            {"candidate_id": "nearest_centroid_metadata", "candidate_kind": "simple_learned_metadata_baseline", "metrics": metric_summary(centroid_result)},
            {"candidate_id": "mfkan_metadata_basis_ridge_v0", "candidate_kind": "mfkan_inspired_metadata_basis_ridge", "metrics": metric_summary(metadata_result)},
            {"candidate_id": "mfkan_point_field_basis_ridge_v0", "candidate_kind": "mfkan_inspired_point_field_basis_ridge", "metrics": metric_summary(point_field_result)},
        ],
        "deltas": {
            "mfkan_metadata_vs_nearest_centroid": metric_delta(metadata_result, centroid_result, baseline_id="nearest_centroid_metadata"),
            "mfkan_point_field_vs_metadata": metric_delta(point_field_result, metadata_result, baseline_id="mfkan_metadata_basis_ridge_v0"),
            "mfkan_point_field_vs_nearest_centroid": metric_delta(point_field_result, centroid_result, baseline_id="nearest_centroid_metadata"),
        },
        "controls": {
            "baseline_negative_controls": baseline_report.get("negative_controls", []),
            "point_field_negative_controls": point_field_report.get("negative_controls", []),
            "point_field_surrogate_negative_controls": point_field_surrogate.get("negative_controls", []),
        },
        "point_field_summary": point_field_report.get("field_summary"),
        "decision_boundary": {
            "status": "diagnostic_only",
            "minimum_next_gate": "candidate must beat simple baselines under grouped splits and preserve negative-control failures before neural MFKAN escalation",
            "claim_boundary": "comparison ranks metadata-only observer candidates over OSTR-derived labels; it does not establish activation geometry, intrinsic topology, behavior alignment, or mechanism",
        },
        "limitations": [
            "metadata-only surrogate comparison over signature/fidelity rows; not benchmark evidence",
            "targets are diagnostic OSTR-derived labels, not true latent geometry labels",
            "MFKAN candidates are additive-basis ridge surrogates, not real neural MFKAN implementations",
            "point-field descriptors are local metadata-field summaries, not activation point-cloud evidence",
            "does not validate SNO, topology recovery, behavior alignment, H1, H2, steering, or production readiness",
        ],
    }


def validate_signature_fidelity_surrogate_comparison(report: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    if report.get("schema_version") != SURROGATE_COMPARISON_SCHEMA_VERSION:
        errors.append("invalid_schema_version")
    if report.get("evidence_class") != SURROGATE_COMPARISON_EVIDENCE_CLASS:
        errors.append("invalid_evidence_class")
    if report.get("claim_classification") != SURROGATE_COMPARISON_CLAIM_CLASSIFICATION:
        errors.append("invalid_claim_classification")
    if report.get("source_dataset_schema_version") != SIGNATURE_FIDELITY_DATASET_SCHEMA_VERSION:
        errors.append("invalid_source_dataset_schema_version")
    if report.get("source_dataset_claim_classification") != SIGNATURE_FIDELITY_DATASET_CLAIM_CLASSIFICATION:
        errors.append("invalid_source_dataset_claim_classification")
    if report.get("dataset_validation_valid") is not True:
        errors.append("source_dataset_validation_not_valid")
    raw_source_reports = report.get("source_reports")
    source_reports: dict[str, Any] = raw_source_reports if isinstance(raw_source_reports, dict) else {}
    expected_sources = {
        "baseline_observer_schema_version": BASELINE_OBSERVER_SCHEMA_VERSION,
        "baseline_observer_claim_classification": BASELINE_OBSERVER_CLAIM_CLASSIFICATION,
        "metadata_surrogate_schema_version": MFKAN_SURROGATE_SCHEMA_VERSION,
        "metadata_surrogate_claim_classification": MFKAN_SURROGATE_CLAIM_CLASSIFICATION,
        "point_field_surrogate_schema_version": MFKAN_SURROGATE_SCHEMA_VERSION,
        "point_field_surrogate_claim_classification": MFKAN_SURROGATE_CLAIM_CLASSIFICATION,
        "point_field_observer_schema_version": POINT_FIELD_SCHEMA_VERSION,
        "point_field_observer_claim_classification": POINT_FIELD_CLAIM_CLASSIFICATION,
    }
    for key, expected in expected_sources.items():
        if source_reports.get(key) != expected:
            errors.append(f"invalid_{key}")
    raw_source_validations = report.get("source_validations")
    source_validations: dict[str, Any] = raw_source_validations if isinstance(raw_source_validations, dict) else {}
    if any(source_validations.get(key) is not True for key in ["baseline_observer_valid", "metadata_surrogate_valid", "point_field_surrogate_valid", "point_field_observer_valid"]):
        errors.append("source_report_validation_not_valid")
    candidate_ids = {row.get("candidate_id") for row in report.get("candidates", []) if isinstance(row, dict)}
    if {"scalar_threshold", "nearest_centroid_metadata", "mfkan_metadata_basis_ridge_v0", "mfkan_point_field_basis_ridge_v0"} - candidate_ids:
        errors.append("missing_required_candidate")
    raw_controls = report.get("controls")
    controls: dict[str, Any] = raw_controls if isinstance(raw_controls, dict) else {}
    if not controls.get("baseline_negative_controls") or not controls.get("point_field_negative_controls") or not controls.get("point_field_surrogate_negative_controls"):
        errors.append("missing_required_controls")
    prohibited_keys = walk_for_prohibited_keys(report)
    combined = json.dumps(report, sort_keys=True).lower()
    prohibited_substrings = [text for text in PROHIBITED_RENDERED_SUBSTRINGS if text in combined]
    if prohibited_keys or prohibited_substrings:
        errors.append("prohibited_raw_payload_or_claim_marker_present")
    return {
        "schema_version": SURROGATE_COMPARISON_VALIDATION_SCHEMA_VERSION,
        "evidence_class": SURROGATE_COMPARISON_VALIDATION_EVIDENCE_CLASS,
        "claim_classification": SURROGATE_COMPARISON_VALIDATION_CLAIM_CLASSIFICATION,
        "valid": not errors,
        "errors": sorted(set(errors)),
        "candidate_count": len(report.get("candidates", [])) if isinstance(report.get("candidates"), list) else 0,
        "prohibited_key_paths": prohibited_keys,
        "prohibited_substrings_present": prohibited_substrings,
        "limitations": [
            "validates metadata-only surrogate comparison shape and raw-payload exclusion only",
            "does not validate neural MFKAN quality, calibration, benchmark evidence, or scientific claims",
        ],
    }


def candidate_by_id(report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(row.get("candidate_id")): row for row in report.get("candidates", []) if isinstance(row, dict)}


def render_markdown(report: dict[str, Any], validation: dict[str, Any]) -> str:
    candidates = candidate_by_id(report)
    raw_deltas = report.get("deltas")
    deltas: dict[str, Any] = raw_deltas if isinstance(raw_deltas, dict) else {}
    raw_scope = report.get("scope")
    scope: dict[str, Any] = raw_scope if isinstance(raw_scope, dict) else {}
    raw_decision_boundary = report.get("decision_boundary")
    decision_boundary: dict[str, Any] = raw_decision_boundary if isinstance(raw_decision_boundary, dict) else {}
    lines = [
        "# Signature/Fidelity Surrogate Comparison Package",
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
        "## Scope",
        "",
        f"- Mode: `{scope.get('mode')}`",
        f"- Random row splits used: `{str(scope.get('random_row_splits_used')).lower()}`",
        f"- Leakage group overlap: `{json.dumps(scope.get('leakage_group_overlap', []), sort_keys=True)}`",
        "",
        "## Candidates",
        "",
        "| Candidate | Accuracy | Brier | Rows |",
        "| --- | ---: | ---: | ---: |",
    ]
    for candidate_id in ["scalar_threshold", "nearest_centroid_metadata", "mfkan_metadata_basis_ridge_v0", "mfkan_point_field_basis_ridge_v0"]:
        candidate = candidates.get(candidate_id, {})
        raw_metrics = candidate.get("metrics")
        metrics: dict[str, Any] = raw_metrics if isinstance(raw_metrics, dict) else {}
        lines.append(f"| {candidate_id} | {metrics.get('accuracy')} | {metrics.get('multiclass_brier_score')} | {metrics.get('row_count')} |")
    lines.extend(
        [
            "",
            "## Deltas",
            "",
            f"- MFKAN metadata vs nearest centroid: `{json.dumps(deltas.get('mfkan_metadata_vs_nearest_centroid', {}), sort_keys=True)}`",
            f"- MFKAN point-field vs metadata: `{json.dumps(deltas.get('mfkan_point_field_vs_metadata', {}), sort_keys=True)}`",
            f"- MFKAN point-field vs nearest centroid: `{json.dumps(deltas.get('mfkan_point_field_vs_nearest_centroid', {}), sort_keys=True)}`",
            "",
            "## Controls",
            "",
            "- Baseline negative controls rendered: `true`",
            "- Point-field observer controls rendered: `true`",
            "- Point-field surrogate controls rendered: `true`",
            "",
            "## Decision Boundary",
            "",
            f"- Status: `{decision_boundary.get('status')}`",
            f"- Minimum next gate: `{decision_boundary.get('minimum_next_gate')}`",
            "",
            "## Raw Payload Policy",
            "",
            "- Raw payload content rendered: `false`",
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
        "schema_version": SURROGATE_COMPARISON_PACKAGE_SCHEMA_VERSION,
        "created_at": utc_timestamp(),
        "evidence_class": SURROGATE_COMPARISON_PACKAGE_EVIDENCE_CLASS,
        "claim_classification": SURROGATE_COMPARISON_PACKAGE_CLAIM_CLASSIFICATION,
        "source_report_schema_version": report.get("schema_version"),
        "source_report_claim_classification": report.get("claim_classification"),
        "validation_valid": bool(validation.get("valid")),
        "files": {name: {"path": path.name, "sha256": file_sha256(path)} for name, path in sorted(files.items())},
        "limitations": [
            "metadata-only surrogate comparison package; not benchmark evidence",
            "does not validate neural MFKAN quality, calibration, SNO, behavior alignment, steering, or production readiness",
        ],
    }


def write_surrogate_comparison_package(report: dict[str, Any], output_dir: Path) -> dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    validation = validate_signature_fidelity_surrogate_comparison(report)
    report_path = output_dir / "surrogate_comparison_report.json"
    validation_path = output_dir / "validation.json"
    summary_path = output_dir / "summary.md"
    manifest_path = output_dir / "manifest.json"
    write_json(report_path, report)
    write_json(validation_path, validation)
    summary_path.write_text(render_markdown(report, validation))
    manifest = package_manifest(report, validation, {"surrogate_comparison_report": report_path, "validation": validation_path, "summary": summary_path})
    write_json(manifest_path, manifest)
    return {"surrogate_comparison_report": str(report_path), "validation": str(validation_path), "summary": str(summary_path), "manifest": str(manifest_path)}


def load_surrogate_comparison_package(report_dir: Path) -> tuple[dict[str, Any], dict[str, Any], str, dict[str, Any]]:
    report_path = report_dir / "surrogate_comparison_report.json"
    validation_path = report_dir / "validation.json"
    summary_path = report_dir / "summary.md"
    manifest_path = report_dir / "manifest.json"
    for path in [report_path, validation_path, summary_path, manifest_path]:
        if not path.exists():
            raise ValueError(f"missing {path.name} in {report_dir}")
    return load_json(report_path), load_json(validation_path), summary_path.read_text(), load_json(manifest_path)


def validate_surrogate_comparison_package(report_dir: Path) -> dict[str, Any]:
    report, validation, summary, manifest = load_surrogate_comparison_package(report_dir)
    errors: list[str] = []
    report_validation = validate_signature_fidelity_surrogate_comparison(report)
    if not report_validation.get("valid"):
        errors.append("surrogate_comparison_report_invalid")
    if validation != report_validation:
        errors.append("validation_file_mismatch")
    if manifest.get("schema_version") != SURROGATE_COMPARISON_PACKAGE_SCHEMA_VERSION:
        errors.append("invalid_manifest_schema_version")
    if manifest.get("evidence_class") != SURROGATE_COMPARISON_PACKAGE_EVIDENCE_CLASS:
        errors.append("invalid_manifest_evidence_class")
    if manifest.get("claim_classification") != SURROGATE_COMPARISON_PACKAGE_CLAIM_CLASSIFICATION:
        errors.append("invalid_manifest_claim_classification")
    if manifest.get("validation_valid") is not True:
        errors.append("manifest_validation_not_valid")
    expected_files = {
        "surrogate_comparison_report": report_dir / "surrogate_comparison_report.json",
        "validation": report_dir / "validation.json",
        "summary": report_dir / "summary.md",
    }
    raw_manifest_files = manifest.get("files")
    manifest_files: dict[str, Any] = raw_manifest_files if isinstance(raw_manifest_files, dict) else {}
    for name, path in expected_files.items():
        raw_entry = manifest_files.get(name)
        entry: dict[str, Any] = raw_entry if isinstance(raw_entry, dict) else {}
        if entry.get("path") != path.name:
            errors.append(f"invalid_manifest_path_{name}")
        if entry.get("sha256") != file_sha256(path):
            errors.append(f"invalid_manifest_sha256_{name}")
    required_summary_sections = [
        "# Signature/Fidelity Surrogate Comparison Package",
        "## Claim Classification",
        "## Evidence Class",
        "## Validation",
        "## Scope",
        "## Candidates",
        "## Deltas",
        "## Controls",
        "## Decision Boundary",
        "## Raw Payload Policy",
        "## Limitations",
    ]
    if any(section not in summary for section in required_summary_sections):
        errors.append("missing_required_summary_sections")
    required_limitations = ["metadata-only", "not real neural MFKAN", "does not validate SNO", "production readiness"]
    combined_limitations = "\n".join(str(item) for item in report.get("limitations", [])).lower()
    if any(text.lower() not in combined_limitations for text in required_limitations):
        errors.append("missing_required_claim_boundary_limitations")
    combined = f"{json.dumps(report, sort_keys=True).lower()}\n{json.dumps(validation, sort_keys=True).lower()}\n{json.dumps(manifest, sort_keys=True).lower()}\n{summary.lower()}"
    prohibited_keys = walk_for_prohibited_keys({"report": report, "validation": validation, "manifest": manifest})
    prohibited_substrings = [text for text in PROHIBITED_RENDERED_SUBSTRINGS if text in combined]
    if prohibited_keys or prohibited_substrings:
        errors.append("prohibited_raw_payload_or_claim_marker_present")
    return {
        "schema_version": SURROGATE_COMPARISON_PACKAGE_VALIDATION_SCHEMA_VERSION,
        "evidence_class": SURROGATE_COMPARISON_PACKAGE_VALIDATION_EVIDENCE_CLASS,
        "claim_classification": SURROGATE_COMPARISON_PACKAGE_VALIDATION_CLAIM_CLASSIFICATION,
        "report_dir": str(report_dir),
        "valid": not errors,
        "errors": sorted(set(errors)),
        "candidate_count": report_validation.get("candidate_count"),
        "validation_valid": validation.get("valid"),
        "prohibited_key_paths": prohibited_keys,
        "prohibited_substrings_present": prohibited_substrings,
        "limitations": [
            "validates metadata-only package completeness, manifest hashes, and raw-payload exclusion only",
            "does not validate neural MFKAN quality, calibration, benchmark evidence, or scientific claims",
        ],
    }
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build a metadata-only signature/fidelity surrogate comparison report.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--ridge", type=float, default=1.0)
    parser.add_argument("--point-field-k", type=int, default=3)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    repo_root = Path(args.repo_root).resolve()
    output = Path(args.output).resolve()
    assert_path_outside_repo(output, repo_root)
    report = build_signature_fidelity_surrogate_comparison(load_json(Path(args.dataset).resolve()), ridge=float(args.ridge), point_field_k=int(args.point_field_k))
    write_json(output, report)
    validation = validate_signature_fidelity_surrogate_comparison(report)
    print(json.dumps({"report": str(output), "validation": validation}, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


def validate_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate a metadata-only signature/fidelity surrogate comparison report.")
    parser.add_argument("--report", required=True, type=Path)
    report = load_json(Path(parser.parse_args(argv).report).resolve())
    validation = validate_signature_fidelity_surrogate_comparison(report)
    print(json.dumps(validation, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


def package_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build a metadata-only signature/fidelity surrogate comparison package.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--ridge", type=float, default=1.0)
    parser.add_argument("--point-field-k", type=int, default=3)
    args = parser.parse_args(argv)
    repo_root = Path(args.repo_root).resolve()
    output_dir = Path(args.output_dir).resolve()
    assert_path_outside_repo(output_dir, repo_root)
    report = build_signature_fidelity_surrogate_comparison(load_json(Path(args.dataset).resolve()), ridge=float(args.ridge), point_field_k=int(args.point_field_k))
    paths = write_surrogate_comparison_package(report, output_dir)
    validation = validate_surrogate_comparison_package(output_dir)
    print(json.dumps({"paths": paths, "validation": validation}, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


def validate_package_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate a metadata-only signature/fidelity surrogate comparison package.")
    parser.add_argument("--report-dir", required=True, type=Path)
    validation = validate_surrogate_comparison_package(Path(parser.parse_args(argv).report_dir).resolve())
    print(json.dumps(validation, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
