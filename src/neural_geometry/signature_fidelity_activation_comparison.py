from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from neural_geometry.cyclic_benchmark_gates import load_json, write_json
from neural_geometry.cyclic_tomography_atlas import PROHIBITED_RENDERED_SUBSTRINGS
from neural_geometry.signature_fidelity_activation_baseline_observer import (
    ACTIVATION_BASELINE_OBSERVER_CLAIM_CLASSIFICATION,
    ACTIVATION_BASELINE_OBSERVER_SCHEMA_VERSION,
    validate_activation_baseline_observer_report,
)
from neural_geometry.signature_fidelity_baseline_observer import (
    BASELINE_OBSERVER_CLAIM_CLASSIFICATION,
    BASELINE_OBSERVER_SCHEMA_VERSION,
    validate_baseline_observer_report,
)
from neural_geometry.signature_fidelity_surrogate_comparison import walk_for_prohibited_keys
from neural_geometry.smoke_gpt2 import assert_path_outside_repo, utc_timestamp


ACTIVATION_COMPARISON_SCHEMA_VERSION = "sno.signature_fidelity_activation_comparison.v0"
ACTIVATION_COMPARISON_EVIDENCE_CLASS = "SIGNATURE_FIDELITY_ACTIVATION_COMPARISON_DIAGNOSTIC"
ACTIVATION_COMPARISON_CLAIM_CLASSIFICATION = "activation_comparison_not_benchmark_claim"
ACTIVATION_COMPARISON_VALIDATION_SCHEMA_VERSION = "sno.signature_fidelity_activation_comparison_validation.v0"
ACTIVATION_COMPARISON_VALIDATION_EVIDENCE_CLASS = "SIGNATURE_FIDELITY_ACTIVATION_COMPARISON_VALIDATION"
ACTIVATION_COMPARISON_VALIDATION_CLAIM_CLASSIFICATION = "activation_comparison_validation_not_benchmark_claim"
ACTIVATION_COMPARISON_PACKAGE_SCHEMA_VERSION = "sno.signature_fidelity_activation_comparison_package.v0"
ACTIVATION_COMPARISON_PACKAGE_EVIDENCE_CLASS = "SIGNATURE_FIDELITY_ACTIVATION_COMPARISON_PACKAGE"
ACTIVATION_COMPARISON_PACKAGE_CLAIM_CLASSIFICATION = "activation_comparison_package_not_benchmark_claim"
ACTIVATION_COMPARISON_PACKAGE_VALIDATION_SCHEMA_VERSION = "sno.signature_fidelity_activation_comparison_package_validation.v0"
ACTIVATION_COMPARISON_PACKAGE_VALIDATION_EVIDENCE_CLASS = "SIGNATURE_FIDELITY_ACTIVATION_COMPARISON_PACKAGE_VALIDATION"
ACTIVATION_COMPARISON_PACKAGE_VALIDATION_CLAIM_CLASSIFICATION = "activation_comparison_package_validation_not_benchmark_claim"

REQUIRED_CANDIDATE_IDS = {
    "metadata_scalar_threshold",
    "metadata_nearest_centroid",
    "activation_scalar_threshold",
    "activation_nearest_centroid",
    "activation_linear_ridge",
}


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def baseline_by_id(report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(row.get("baseline_id")): row for row in report.get("baselines", []) if isinstance(row, dict)}


def controls_by_id(report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(row.get("control_id")): row for row in report.get("negative_controls", []) if isinstance(row, dict)}


def metric_summary(result: dict[str, Any]) -> dict[str, Any]:
    return {
        "row_count": result.get("row_count"),
        "accuracy": result.get("accuracy"),
        "macro_f1": result.get("macro_f1"),
        "mean_confidence": result.get("mean_confidence"),
        "multiclass_brier_score": result.get("multiclass_brier_score"),
    }


def metric_delta(candidate: dict[str, Any], baseline: dict[str, Any], *, baseline_id: str) -> dict[str, Any]:
    candidate_accuracy = candidate.get("accuracy")
    baseline_accuracy = baseline.get("accuracy")
    candidate_macro_f1 = candidate.get("macro_f1")
    baseline_macro_f1 = baseline.get("macro_f1")
    candidate_brier = candidate.get("multiclass_brier_score")
    baseline_brier = baseline.get("multiclass_brier_score")
    return {
        "baseline_id": baseline_id,
        "accuracy_delta": None if candidate_accuracy is None or baseline_accuracy is None else candidate_accuracy - baseline_accuracy,
        "macro_f1_delta": None if candidate_macro_f1 is None or baseline_macro_f1 is None else candidate_macro_f1 - baseline_macro_f1,
        "brier_delta": None if candidate_brier is None or baseline_brier is None else candidate_brier - baseline_brier,
    }


def blocked_delta(*, baseline_id: str) -> dict[str, Any]:
    return {
        "baseline_id": baseline_id,
        "accuracy_delta": None,
        "macro_f1_delta": None,
        "brier_delta": None,
        "blocked_reason": "label_space_mismatch",
    }


def label_space(report: dict[str, Any]) -> list[str]:
    raw_distribution = report.get("label_distribution")
    distribution = raw_distribution if isinstance(raw_distribution, dict) else {}
    labels: set[str] = set()
    for split_name in ["reference", "scoring"]:
        split_distribution = distribution.get(split_name)
        if isinstance(split_distribution, dict):
            labels.update(str(label) for label in split_distribution)
    return sorted(labels)


def control_summary(report: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {"control_id": control_id, "status": control.get("status")}
        for control_id, control in sorted(controls_by_id(report).items())
    ]


def candidate(candidate_id: str, *, source: str, baseline_id: str, report: dict[str, Any]) -> dict[str, Any]:
    raw_result = baseline_by_id(report).get(baseline_id, {}).get("result")
    result = raw_result if isinstance(raw_result, dict) else {}
    return {
        "candidate_id": candidate_id,
        "source": source,
        "source_baseline_id": baseline_id,
        "metrics": metric_summary(result),
    }


def build_activation_comparison_report(
    *,
    metadata_baseline_report: dict[str, Any],
    activation_baseline_report: dict[str, Any],
) -> dict[str, Any]:
    metadata_validation = validate_baseline_observer_report(metadata_baseline_report)
    activation_validation = validate_activation_baseline_observer_report(activation_baseline_report)
    metadata_labels = label_space(metadata_baseline_report)
    activation_labels = label_space(activation_baseline_report)
    comparable = bool(metadata_labels and metadata_labels == activation_labels)
    metadata_baselines = baseline_by_id(metadata_baseline_report)
    activation_baselines = baseline_by_id(activation_baseline_report)
    metadata_scalar = metric_summary(metadata_baselines.get("scalar_threshold", {}).get("result", {}))
    metadata_centroid = metric_summary(metadata_baselines.get("nearest_centroid_metadata", {}).get("result", {}))
    activation_scalar = metric_summary(activation_baselines.get("scalar_threshold", {}).get("result", {}))
    activation_centroid = metric_summary(activation_baselines.get("nearest_centroid_activation", {}).get("result", {}))
    activation_ridge = metric_summary(activation_baselines.get("linear_ridge_ovr", {}).get("result", {}))
    if comparable:
        deltas = {
            "activation_scalar_vs_metadata_scalar": metric_delta(activation_scalar, metadata_scalar, baseline_id="metadata_scalar_threshold"),
            "activation_nearest_centroid_vs_metadata_nearest_centroid": metric_delta(activation_centroid, metadata_centroid, baseline_id="metadata_nearest_centroid"),
            "activation_linear_ridge_vs_metadata_nearest_centroid": metric_delta(activation_ridge, metadata_centroid, baseline_id="metadata_nearest_centroid"),
        }
        decision_status = "diagnostic_comparison_available"
        minimum_next_gate = "require held-out grouped improvement plus degrading controls before neural observer escalation"
    else:
        deltas = {
            "comparison_blocked_reason": "label_space_mismatch",
            "activation_scalar_vs_metadata_scalar": blocked_delta(baseline_id="metadata_scalar_threshold"),
            "activation_nearest_centroid_vs_metadata_nearest_centroid": blocked_delta(baseline_id="metadata_nearest_centroid"),
            "activation_linear_ridge_vs_metadata_nearest_centroid": blocked_delta(baseline_id="metadata_nearest_centroid"),
        }
        decision_status = "blocked_label_space_mismatch"
        minimum_next_gate = "align metadata and activation target definitions before claiming activation-backed improvement"
    return {
        "schema_version": ACTIVATION_COMPARISON_SCHEMA_VERSION,
        "created_at": utc_timestamp(),
        "evidence_class": ACTIVATION_COMPARISON_EVIDENCE_CLASS,
        "claim_classification": ACTIVATION_COMPARISON_CLAIM_CLASSIFICATION,
        "source_reports": {
            "metadata_baseline_schema_version": metadata_baseline_report.get("schema_version"),
            "metadata_baseline_claim_classification": metadata_baseline_report.get("claim_classification"),
            "activation_baseline_schema_version": activation_baseline_report.get("schema_version"),
            "activation_baseline_claim_classification": activation_baseline_report.get("claim_classification"),
        },
        "source_validations": {
            "metadata_baseline_valid": bool(metadata_validation.get("valid")),
            "activation_baseline_valid": bool(activation_validation.get("valid")),
        },
        "label_space": {
            "metadata_labels": metadata_labels,
            "activation_labels": activation_labels,
            "comparable": comparable,
            "policy": "metric deltas are claim-blocked unless label spaces are identical",
        },
        "scope": {
            "metadata": metadata_baseline_report.get("scope"),
            "activation_backed": activation_baseline_report.get("scope"),
        },
        "candidates": [
            candidate("metadata_scalar_threshold", source="metadata_only", baseline_id="scalar_threshold", report=metadata_baseline_report),
            candidate("metadata_nearest_centroid", source="metadata_only", baseline_id="nearest_centroid_metadata", report=metadata_baseline_report),
            candidate("activation_scalar_threshold", source="activation_backed", baseline_id="scalar_threshold", report=activation_baseline_report),
            candidate("activation_nearest_centroid", source="activation_backed", baseline_id="nearest_centroid_activation", report=activation_baseline_report),
            candidate("activation_linear_ridge", source="activation_backed", baseline_id="linear_ridge_ovr", report=activation_baseline_report),
        ],
        "deltas": deltas,
        "controls": {
            "metadata_negative_controls": control_summary(metadata_baseline_report),
            "activation_negative_controls": control_summary(activation_baseline_report),
        },
        "decision_boundary": {
            "status": decision_status,
            "minimum_next_gate": minimum_next_gate,
            "claim_boundary": "compares aggregate report metrics only when target label spaces match; otherwise blocks activation-improvement claims",
        },
        "limitations": [
            "activation-backed versus metadata-only comparison report; not benchmark evidence",
            "metric deltas are invalid when label spaces differ and must remain blocked",
            "compares aggregate report summaries only and does not inspect raw rows or raw feature vectors",
            "does not train, calibrate, or certify a neural surrogate observer",
            "does not validate SNO, topology recovery, behavior alignment, H1, H2, steering, or production readiness",
        ],
    }


def candidate_by_id(report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(row.get("candidate_id")): row for row in report.get("candidates", []) if isinstance(row, dict)}


def validate_activation_comparison_report(report: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    if report.get("schema_version") != ACTIVATION_COMPARISON_SCHEMA_VERSION:
        errors.append("invalid_schema_version")
    if report.get("evidence_class") != ACTIVATION_COMPARISON_EVIDENCE_CLASS:
        errors.append("invalid_evidence_class")
    if report.get("claim_classification") != ACTIVATION_COMPARISON_CLAIM_CLASSIFICATION:
        errors.append("invalid_claim_classification")
    raw_sources = report.get("source_reports")
    sources = raw_sources if isinstance(raw_sources, dict) else {}
    expected_sources = {
        "metadata_baseline_schema_version": BASELINE_OBSERVER_SCHEMA_VERSION,
        "metadata_baseline_claim_classification": BASELINE_OBSERVER_CLAIM_CLASSIFICATION,
        "activation_baseline_schema_version": ACTIVATION_BASELINE_OBSERVER_SCHEMA_VERSION,
        "activation_baseline_claim_classification": ACTIVATION_BASELINE_OBSERVER_CLAIM_CLASSIFICATION,
    }
    for key, expected in expected_sources.items():
        if sources.get(key) != expected:
            errors.append(f"invalid_{key}")
    raw_validations = report.get("source_validations")
    validations = raw_validations if isinstance(raw_validations, dict) else {}
    if validations.get("metadata_baseline_valid") is not True or validations.get("activation_baseline_valid") is not True:
        errors.append("source_report_validation_not_valid")
    raw_label_space = report.get("label_space")
    labels = raw_label_space if isinstance(raw_label_space, dict) else {}
    comparable = labels.get("comparable") is True
    raw_decision = report.get("decision_boundary")
    decision = raw_decision if isinstance(raw_decision, dict) else {}
    raw_deltas = report.get("deltas")
    deltas = raw_deltas if isinstance(raw_deltas, dict) else {}
    if not comparable:
        if decision.get("status") != "blocked_label_space_mismatch":
            errors.append("label_space_mismatch_must_block_comparison")
        if deltas.get("comparison_blocked_reason") != "label_space_mismatch":
            errors.append("missing_label_space_mismatch_block_reason")
    candidate_ids = {row.get("candidate_id") for row in report.get("candidates", []) if isinstance(row, dict)}
    if REQUIRED_CANDIDATE_IDS - candidate_ids:
        errors.append("missing_required_candidate")
    raw_controls = report.get("controls")
    controls = raw_controls if isinstance(raw_controls, dict) else {}
    if not controls.get("metadata_negative_controls") or not controls.get("activation_negative_controls"):
        errors.append("missing_required_controls")
    limitations = "\n".join(str(item) for item in report.get("limitations", [])).lower()
    for required_text in ["not benchmark evidence", "label spaces differ", "does not train", "does not validate sno", "production readiness"]:
        if required_text not in limitations:
            errors.append("missing_required_claim_boundary_limitations")
    prohibited_keys = walk_for_prohibited_keys(report)
    combined = json.dumps(report, sort_keys=True).lower()
    prohibited_substrings = [text for text in PROHIBITED_RENDERED_SUBSTRINGS if text in combined]
    if prohibited_keys or prohibited_substrings:
        errors.append("prohibited_raw_payload_or_claim_marker_present")
    return {
        "schema_version": ACTIVATION_COMPARISON_VALIDATION_SCHEMA_VERSION,
        "evidence_class": ACTIVATION_COMPARISON_VALIDATION_EVIDENCE_CLASS,
        "claim_classification": ACTIVATION_COMPARISON_VALIDATION_CLAIM_CLASSIFICATION,
        "valid": not errors,
        "errors": sorted(set(errors)),
        "candidate_count": len(report.get("candidates", [])) if isinstance(report.get("candidates"), list) else 0,
        "label_space_comparable": comparable,
        "decision_status": decision.get("status"),
        "prohibited_key_paths": prohibited_keys,
        "prohibited_substrings_present": prohibited_substrings,
        "limitations": [
            "validates comparison report shape, source validation status, label-space blocking, required controls, and raw-payload exclusion only",
            "does not validate activation improvement, benchmark evidence, neural surrogate quality, calibration, SNO, or model behavior",
        ],
    }


def render_markdown(report: dict[str, Any], validation: dict[str, Any]) -> str:
    candidates = candidate_by_id(report)
    raw_label_space = report.get("label_space")
    labels = raw_label_space if isinstance(raw_label_space, dict) else {}
    raw_decision = report.get("decision_boundary")
    decision = raw_decision if isinstance(raw_decision, dict) else {}
    lines = [
        "# Signature/Fidelity Activation Comparison Package",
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
        "## Label Space",
        "",
        f"- Comparable: `{str(labels.get('comparable')).lower()}`",
        f"- Metadata labels: `{json.dumps(labels.get('metadata_labels', []), sort_keys=True)}`",
        f"- Activation labels: `{json.dumps(labels.get('activation_labels', []), sort_keys=True)}`",
        "",
        "## Candidates",
        "",
        "| Candidate | Accuracy | Macro-F1 | Brier | Rows |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for candidate_id in sorted(REQUIRED_CANDIDATE_IDS):
        raw_metrics = candidates.get(candidate_id, {}).get("metrics")
        metrics = raw_metrics if isinstance(raw_metrics, dict) else {}
        lines.append(
            f"| {candidate_id} | {metrics.get('accuracy')} | {metrics.get('macro_f1')} | {metrics.get('multiclass_brier_score')} | {metrics.get('row_count')} |"
        )
    lines.extend(
        [
            "",
            "## Decision Boundary",
            "",
            f"- Status: `{decision.get('status')}`",
            f"- Minimum next gate: `{decision.get('minimum_next_gate')}`",
            "",
            "## Controls",
            "",
            "- Metadata negative controls summarized: `true`",
            "- Activation negative controls summarized: `true`",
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
        "schema_version": ACTIVATION_COMPARISON_PACKAGE_SCHEMA_VERSION,
        "created_at": utc_timestamp(),
        "evidence_class": ACTIVATION_COMPARISON_PACKAGE_EVIDENCE_CLASS,
        "claim_classification": ACTIVATION_COMPARISON_PACKAGE_CLAIM_CLASSIFICATION,
        "source_report_schema_version": report.get("schema_version"),
        "source_report_claim_classification": report.get("claim_classification"),
        "validation_valid": bool(validation.get("valid")),
        "files": {name: {"path": path.name, "sha256": file_sha256(path)} for name, path in sorted(files.items())},
        "limitations": [
            "metadata-only activation comparison package; not benchmark evidence",
            "does not validate activation improvement, neural surrogate quality, calibration, SNO, behavior alignment, steering, or production readiness",
        ],
    }


def write_activation_comparison_package(report: dict[str, Any], output_dir: Path) -> dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    validation = validate_activation_comparison_report(report)
    report_path = output_dir / "activation_comparison_report.json"
    validation_path = output_dir / "validation.json"
    summary_path = output_dir / "summary.md"
    manifest_path = output_dir / "manifest.json"
    write_json(report_path, report)
    write_json(validation_path, validation)
    summary_path.write_text(render_markdown(report, validation))
    manifest = package_manifest(report, validation, {"activation_comparison_report": report_path, "validation": validation_path, "summary": summary_path})
    write_json(manifest_path, manifest)
    return {"activation_comparison_report": str(report_path), "validation": str(validation_path), "summary": str(summary_path), "manifest": str(manifest_path)}


def load_activation_comparison_package(report_dir: Path) -> tuple[dict[str, Any], dict[str, Any], str, dict[str, Any]]:
    report_path = report_dir / "activation_comparison_report.json"
    validation_path = report_dir / "validation.json"
    summary_path = report_dir / "summary.md"
    manifest_path = report_dir / "manifest.json"
    for path in [report_path, validation_path, summary_path, manifest_path]:
        if not path.exists():
            raise ValueError(f"missing {path.name} in {report_dir}")
    return load_json(report_path), load_json(validation_path), summary_path.read_text(), load_json(manifest_path)


def validate_activation_comparison_package(report_dir: Path) -> dict[str, Any]:
    report, validation, summary, manifest = load_activation_comparison_package(report_dir)
    errors: list[str] = []
    report_validation = validate_activation_comparison_report(report)
    if not report_validation.get("valid"):
        errors.append("activation_comparison_report_invalid")
    if validation != report_validation:
        errors.append("validation_file_mismatch")
    if manifest.get("schema_version") != ACTIVATION_COMPARISON_PACKAGE_SCHEMA_VERSION:
        errors.append("invalid_manifest_schema_version")
    if manifest.get("evidence_class") != ACTIVATION_COMPARISON_PACKAGE_EVIDENCE_CLASS:
        errors.append("invalid_manifest_evidence_class")
    if manifest.get("claim_classification") != ACTIVATION_COMPARISON_PACKAGE_CLAIM_CLASSIFICATION:
        errors.append("invalid_manifest_claim_classification")
    if manifest.get("validation_valid") is not True:
        errors.append("manifest_validation_not_valid")
    expected_files = {
        "activation_comparison_report": report_dir / "activation_comparison_report.json",
        "validation": report_dir / "validation.json",
        "summary": report_dir / "summary.md",
    }
    raw_manifest_files = manifest.get("files")
    manifest_files = raw_manifest_files if isinstance(raw_manifest_files, dict) else {}
    for name, path in expected_files.items():
        raw_entry = manifest_files.get(name)
        entry = raw_entry if isinstance(raw_entry, dict) else {}
        if entry.get("path") != path.name:
            errors.append(f"invalid_manifest_path_{name}")
        if entry.get("sha256") != file_sha256(path):
            errors.append(f"invalid_manifest_sha256_{name}")
    required_summary_sections = [
        "# Signature/Fidelity Activation Comparison Package",
        "## Claim Classification",
        "## Evidence Class",
        "## Validation",
        "## Label Space",
        "## Candidates",
        "## Decision Boundary",
        "## Controls",
        "## Raw Payload Policy",
        "## Limitations",
    ]
    if any(section not in summary for section in required_summary_sections):
        errors.append("missing_required_summary_sections")
    combined = f"{json.dumps(report, sort_keys=True).lower()}\n{json.dumps(validation, sort_keys=True).lower()}\n{json.dumps(manifest, sort_keys=True).lower()}\n{summary.lower()}"
    prohibited_keys = walk_for_prohibited_keys({"report": report, "validation": validation, "manifest": manifest})
    prohibited_substrings = [text for text in PROHIBITED_RENDERED_SUBSTRINGS if text in combined]
    if prohibited_keys or prohibited_substrings:
        errors.append("prohibited_raw_payload_or_claim_marker_present")
    return {
        "schema_version": ACTIVATION_COMPARISON_PACKAGE_VALIDATION_SCHEMA_VERSION,
        "evidence_class": ACTIVATION_COMPARISON_PACKAGE_VALIDATION_EVIDENCE_CLASS,
        "claim_classification": ACTIVATION_COMPARISON_PACKAGE_VALIDATION_CLAIM_CLASSIFICATION,
        "report_dir": str(report_dir),
        "valid": not errors,
        "errors": sorted(set(errors)),
        "candidate_count": report_validation.get("candidate_count"),
        "label_space_comparable": report_validation.get("label_space_comparable"),
        "validation_valid": validation.get("valid"),
        "prohibited_key_paths": prohibited_keys,
        "prohibited_substrings_present": prohibited_substrings,
        "limitations": [
            "validates metadata-only package completeness, manifest hashes, label-space boundary rendering, and raw-payload exclusion only",
            "does not validate activation improvement, neural surrogate quality, calibration, benchmark evidence, or scientific claims",
        ],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build a metadata-only activation-backed versus metadata-only baseline comparison report.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--metadata-baseline-report", required=True, type=Path)
    parser.add_argument("--activation-baseline-report", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    repo_root = Path(args.repo_root).resolve()
    output = Path(args.output).resolve()
    assert_path_outside_repo(output, repo_root)
    report = build_activation_comparison_report(
        metadata_baseline_report=load_json(Path(args.metadata_baseline_report).resolve()),
        activation_baseline_report=load_json(Path(args.activation_baseline_report).resolve()),
    )
    write_json(output, report)
    validation = validate_activation_comparison_report(report)
    print(json.dumps({"report": str(output), "validation": validation}, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


def validate_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate a metadata-only activation comparison report.")
    parser.add_argument("--report", required=True, type=Path)
    report = load_json(Path(parser.parse_args(argv).report).resolve())
    validation = validate_activation_comparison_report(report)
    print(json.dumps(validation, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


def package_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build a metadata-only activation comparison package.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--metadata-baseline-report", required=True, type=Path)
    parser.add_argument("--activation-baseline-report", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    repo_root = Path(args.repo_root).resolve()
    output_dir = Path(args.output_dir).resolve()
    assert_path_outside_repo(output_dir, repo_root)
    report = build_activation_comparison_report(
        metadata_baseline_report=load_json(Path(args.metadata_baseline_report).resolve()),
        activation_baseline_report=load_json(Path(args.activation_baseline_report).resolve()),
    )
    paths = write_activation_comparison_package(report, output_dir)
    validation = validate_activation_comparison_package(output_dir)
    print(json.dumps({"paths": paths, "validation": validation}, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


def validate_package_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate a metadata-only activation comparison package.")
    parser.add_argument("--report-dir", required=True, type=Path)
    validation = validate_activation_comparison_package(Path(parser.parse_args(argv).report_dir).resolve())
    print(json.dumps(validation, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
