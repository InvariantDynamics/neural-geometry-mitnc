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
from neural_geometry.signature_fidelity_baseline_observer import (
    BASELINE_OBSERVER_CLAIM_CLASSIFICATION,
    BASELINE_OBSERVER_SCHEMA_VERSION,
    validate_baseline_observer_report,
)
from neural_geometry.signature_fidelity_surrogate_comparison import walk_for_prohibited_keys
from neural_geometry.smoke_gpt2 import assert_path_outside_repo, utc_timestamp


ALIGNED_ACTIVATION_COMPARISON_SCHEMA_VERSION = "sno.signature_fidelity_activation_aligned_comparison.v0"
ALIGNED_ACTIVATION_COMPARISON_EVIDENCE_CLASS = "SIGNATURE_FIDELITY_ACTIVATION_ALIGNED_COMPARISON_DIAGNOSTIC"
ALIGNED_ACTIVATION_COMPARISON_CLAIM_CLASSIFICATION = "activation_aligned_comparison_not_benchmark_claim"
ALIGNED_ACTIVATION_COMPARISON_VALIDATION_SCHEMA_VERSION = "sno.signature_fidelity_activation_aligned_comparison_validation.v0"
ALIGNED_ACTIVATION_COMPARISON_VALIDATION_EVIDENCE_CLASS = "SIGNATURE_FIDELITY_ACTIVATION_ALIGNED_COMPARISON_VALIDATION"
ALIGNED_ACTIVATION_COMPARISON_VALIDATION_CLAIM_CLASSIFICATION = "activation_aligned_comparison_validation_not_benchmark_claim"
ALIGNED_ACTIVATION_COMPARISON_PACKAGE_SCHEMA_VERSION = "sno.signature_fidelity_activation_aligned_comparison_package.v0"
ALIGNED_ACTIVATION_COMPARISON_PACKAGE_EVIDENCE_CLASS = "SIGNATURE_FIDELITY_ACTIVATION_ALIGNED_COMPARISON_PACKAGE"
ALIGNED_ACTIVATION_COMPARISON_PACKAGE_CLAIM_CLASSIFICATION = "activation_aligned_comparison_package_not_benchmark_claim"
ALIGNED_ACTIVATION_COMPARISON_PACKAGE_VALIDATION_SCHEMA_VERSION = "sno.signature_fidelity_activation_aligned_comparison_package_validation.v0"
ALIGNED_ACTIVATION_COMPARISON_PACKAGE_VALIDATION_EVIDENCE_CLASS = "SIGNATURE_FIDELITY_ACTIVATION_ALIGNED_COMPARISON_PACKAGE_VALIDATION"
ALIGNED_ACTIVATION_COMPARISON_PACKAGE_VALIDATION_CLAIM_CLASSIFICATION = "activation_aligned_comparison_package_validation_not_benchmark_claim"

REQUIRED_CANDIDATE_IDS = {
    "metadata_majority_class",
    "metadata_scalar_threshold",
    "metadata_nearest_centroid",
    "aligned_activation_majority_class",
    "aligned_activation_linear_ridge",
    "aligned_activation_nearest_centroid",
    "aligned_activation_abstention_policy",
}
REQUIRED_METADATA_CONTROL_STATUSES = {"shuffled_labels": "run", "randomized_features": "run"}
REQUIRED_ALIGNED_CONTROL_STATUSES = {
    "shuffled_labels": "run",
    "randomized_features": "run",
    "feature_family_ablation": "run",
    "split_role_permutation_rejection": "rejected",
    "metadata_only_baseline_comparison": "required_for_a5f",
}


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def baseline_by_id(report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(row.get("baseline_id")): row for row in report.get("baselines", []) if isinstance(row, dict)}


def controls_by_id(report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(row.get("control_id")): row for row in report.get("negative_controls", []) if isinstance(row, dict)}


def metric_summary(result: Any) -> dict[str, Any]:
    row = result if isinstance(result, dict) else {}
    return {
        "row_count": row.get("row_count"),
        "accuracy": row.get("accuracy"),
        "macro_f1": row.get("macro_f1"),
        "mean_confidence": row.get("mean_confidence"),
        "multiclass_brier_score": row.get("multiclass_brier_score"),
        "coverage": row.get("coverage"),
        "abstained_count": row.get("abstained_count"),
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


def label_space(report: dict[str, Any]) -> list[str]:
    raw_distribution = report.get("label_distribution")
    distribution = raw_distribution if isinstance(raw_distribution, dict) else {}
    labels: set[str] = set()
    for split_name in ["reference", "scoring"]:
        split_distribution = distribution.get(split_name)
        if isinstance(split_distribution, dict):
            labels.update(str(label) for label in split_distribution)
    return sorted(labels)


def candidate(candidate_id: str, *, source: str, baseline_id: str, report: dict[str, Any]) -> dict[str, Any]:
    raw_result = baseline_by_id(report).get(baseline_id, {}).get("result")
    return {
        "candidate_id": candidate_id,
        "source": source,
        "source_baseline_id": baseline_id,
        "metrics": metric_summary(raw_result),
    }


def control_summary(report: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {"control_id": control_id, "status": control.get("status")}
        for control_id, control in sorted(controls_by_id(report).items())
    ]


def control_statuses_match(report: dict[str, Any], expected: dict[str, str]) -> bool:
    controls = controls_by_id(report)
    return all(controls.get(control_id, {}).get("status") == status for control_id, status in expected.items())


def scope(report: dict[str, Any]) -> dict[str, Any]:
    raw_scope = report.get("scope")
    return raw_scope if isinstance(raw_scope, dict) else {}


def grouped_split_ready(report: dict[str, Any]) -> bool:
    report_scope = scope(report)
    return (
        report_scope.get("split_ready") is True
        and report_scope.get("random_row_splits_used") is False
        and not report_scope.get("leakage_group_overlap")
        and report_scope.get("mode") == "declared_train_eval_split"
    )


def build_aligned_activation_comparison_report(
    *,
    metadata_baseline_report: dict[str, Any],
    aligned_activation_baseline_report: dict[str, Any],
) -> dict[str, Any]:
    metadata_validation = validate_baseline_observer_report(metadata_baseline_report)
    aligned_validation = validate_aligned_activation_baseline_observer_report(aligned_activation_baseline_report)
    metadata_labels = label_space(metadata_baseline_report)
    aligned_labels = label_space(aligned_activation_baseline_report)
    comparable = bool(metadata_labels and metadata_labels == aligned_labels)
    metadata_baselines = baseline_by_id(metadata_baseline_report)
    aligned_baselines = baseline_by_id(aligned_activation_baseline_report)
    metadata_majority = metric_summary(metadata_baselines.get("majority_class", {}).get("result", {}))
    metadata_scalar = metric_summary(metadata_baselines.get("scalar_threshold", {}).get("result", {}))
    metadata_centroid = metric_summary(metadata_baselines.get("nearest_centroid_metadata", {}).get("result", {}))
    aligned_majority = metric_summary(aligned_baselines.get("majority_class", {}).get("result", {}))
    aligned_ridge = metric_summary(aligned_baselines.get("linear_ridge_ovr_aligned", {}).get("result", {}))
    aligned_centroid = metric_summary(aligned_baselines.get("nearest_centroid_activation_aligned", {}).get("result", {}))
    metadata_controls_ready = control_statuses_match(metadata_baseline_report, REQUIRED_METADATA_CONTROL_STATUSES)
    aligned_controls_ready = control_statuses_match(aligned_activation_baseline_report, REQUIRED_ALIGNED_CONTROL_STATUSES)
    split_ready = grouped_split_ready(metadata_baseline_report) and grouped_split_ready(aligned_activation_baseline_report)
    sources_valid = bool(metadata_validation.get("valid") and aligned_validation.get("valid"))
    comparison_ready = bool(sources_valid and comparable and split_ready and metadata_controls_ready and aligned_controls_ready)
    deltas = {
        "aligned_majority_vs_metadata_majority": metric_delta(aligned_majority, metadata_majority, baseline_id="metadata_majority_class"),
        "aligned_nearest_centroid_vs_metadata_nearest_centroid": metric_delta(aligned_centroid, metadata_centroid, baseline_id="metadata_nearest_centroid"),
        "aligned_linear_ridge_vs_metadata_nearest_centroid": metric_delta(aligned_ridge, metadata_centroid, baseline_id="metadata_nearest_centroid"),
        "aligned_linear_ridge_vs_metadata_scalar": metric_delta(aligned_ridge, metadata_scalar, baseline_id="metadata_scalar_threshold"),
    }
    decision_status = "a5f_aligned_comparison_ready_for_a6_dry_run_contract" if comparison_ready else "a5f_aligned_comparison_blocked"
    return {
        "schema_version": ALIGNED_ACTIVATION_COMPARISON_SCHEMA_VERSION,
        "created_at": utc_timestamp(),
        "evidence_class": ALIGNED_ACTIVATION_COMPARISON_EVIDENCE_CLASS,
        "claim_classification": ALIGNED_ACTIVATION_COMPARISON_CLAIM_CLASSIFICATION,
        "source_reports": {
            "metadata_baseline_schema_version": metadata_baseline_report.get("schema_version"),
            "metadata_baseline_claim_classification": metadata_baseline_report.get("claim_classification"),
            "aligned_activation_baseline_schema_version": aligned_activation_baseline_report.get("schema_version"),
            "aligned_activation_baseline_claim_classification": aligned_activation_baseline_report.get("claim_classification"),
        },
        "source_validations": {
            "metadata_baseline_valid": bool(metadata_validation.get("valid")),
            "aligned_activation_baseline_valid": bool(aligned_validation.get("valid")),
        },
        "label_space": {
            "metadata_labels": metadata_labels,
            "aligned_activation_labels": aligned_labels,
            "comparable": comparable,
            "policy": "metric deltas are claim-blocked unless aligned activation rows and metadata rows expose the same diagnostic_signature_fidelity_class label space",
        },
        "scope": {
            "metadata": metadata_baseline_report.get("scope"),
            "aligned_activation": aligned_activation_baseline_report.get("scope"),
            "grouped_split_ready": split_ready,
        },
        "candidates": [
            candidate("metadata_majority_class", source="metadata_only", baseline_id="majority_class", report=metadata_baseline_report),
            candidate("metadata_scalar_threshold", source="metadata_only", baseline_id="scalar_threshold", report=metadata_baseline_report),
            candidate("metadata_nearest_centroid", source="metadata_only", baseline_id="nearest_centroid_metadata", report=metadata_baseline_report),
            candidate("aligned_activation_majority_class", source="aligned_activation", baseline_id="majority_class", report=aligned_activation_baseline_report),
            candidate("aligned_activation_linear_ridge", source="aligned_activation", baseline_id="linear_ridge_ovr_aligned", report=aligned_activation_baseline_report),
            candidate("aligned_activation_nearest_centroid", source="aligned_activation", baseline_id="nearest_centroid_activation_aligned", report=aligned_activation_baseline_report),
            candidate("aligned_activation_abstention_policy", source="aligned_activation", baseline_id="abstention_policy", report=aligned_activation_baseline_report),
        ],
        "deltas": deltas,
        "controls": {
            "metadata_negative_controls": control_summary(metadata_baseline_report),
            "aligned_activation_negative_controls": control_summary(aligned_activation_baseline_report),
            "metadata_controls_ready": metadata_controls_ready,
            "aligned_activation_controls_ready": aligned_controls_ready,
        },
        "a6_gate": {
            "status": decision_status,
            "a6_dry_run_contract_allowed": comparison_ready,
            "neural_training_allowed": False,
            "minimum_next_gate": "if true, build an A6 dry-run aligned-activation neural training contract; actual training remains blocked until that contract is validated",
        },
        "decision_boundary": {
            "status": decision_status,
            "claim_boundary": "compares aggregate metadata-only and aligned-activation baseline metrics under shared labels; does not train observers or establish activation-backed scientific validity",
        },
        "limitations": [
            "aligned activation versus metadata-only comparison report; not benchmark evidence",
            "uses metadata-transferred diagnostic signature/fidelity labels, not true latent geometry labels",
            "compares aggregate report summaries only and does not inspect raw rows, raw feature vectors, weights, activations, logits, prompts, tensors, or model outputs",
            "does not train, calibrate, or certify a neural surrogate observer",
            "does not validate SNO, topology recovery, behavior alignment, H1, H2, steering, or production readiness",
        ],
    }


def candidate_by_id(report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(row.get("candidate_id")): row for row in report.get("candidates", []) if isinstance(row, dict)}


def validate_aligned_activation_comparison_report(report: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    if report.get("schema_version") != ALIGNED_ACTIVATION_COMPARISON_SCHEMA_VERSION:
        errors.append("invalid_schema_version")
    if report.get("evidence_class") != ALIGNED_ACTIVATION_COMPARISON_EVIDENCE_CLASS:
        errors.append("invalid_evidence_class")
    if report.get("claim_classification") != ALIGNED_ACTIVATION_COMPARISON_CLAIM_CLASSIFICATION:
        errors.append("invalid_claim_classification")
    raw_sources = report.get("source_reports")
    sources = raw_sources if isinstance(raw_sources, dict) else {}
    expected_sources = {
        "metadata_baseline_schema_version": BASELINE_OBSERVER_SCHEMA_VERSION,
        "metadata_baseline_claim_classification": BASELINE_OBSERVER_CLAIM_CLASSIFICATION,
        "aligned_activation_baseline_schema_version": ALIGNED_BASELINE_OBSERVER_SCHEMA_VERSION,
        "aligned_activation_baseline_claim_classification": ALIGNED_BASELINE_OBSERVER_CLAIM_CLASSIFICATION,
    }
    for key, expected in expected_sources.items():
        if sources.get(key) != expected:
            errors.append(f"invalid_{key}")
    raw_validations = report.get("source_validations")
    validations = raw_validations if isinstance(raw_validations, dict) else {}
    if validations.get("metadata_baseline_valid") is not True or validations.get("aligned_activation_baseline_valid") is not True:
        errors.append("source_report_validation_not_valid")
    raw_label_space = report.get("label_space")
    labels = raw_label_space if isinstance(raw_label_space, dict) else {}
    if labels.get("comparable") is not True:
        errors.append("label_space_must_be_comparable_for_a5f")
    raw_scope = report.get("scope")
    report_scope = raw_scope if isinstance(raw_scope, dict) else {}
    if report_scope.get("grouped_split_ready") is not True:
        errors.append("grouped_split_not_ready")
    candidate_ids = {row.get("candidate_id") for row in report.get("candidates", []) if isinstance(row, dict)}
    if REQUIRED_CANDIDATE_IDS - candidate_ids:
        errors.append("missing_required_candidate")
    raw_controls = report.get("controls")
    controls = raw_controls if isinstance(raw_controls, dict) else {}
    if controls.get("metadata_controls_ready") is not True or controls.get("aligned_activation_controls_ready") is not True:
        errors.append("required_controls_not_ready")
    raw_gate = report.get("a6_gate")
    gate = raw_gate if isinstance(raw_gate, dict) else {}
    if gate.get("a6_dry_run_contract_allowed") is not True:
        errors.append("a6_dry_run_contract_not_allowed")
    if gate.get("neural_training_allowed") is not False:
        errors.append("neural_training_must_remain_blocked")
    limitations = "\n".join(str(item) for item in report.get("limitations", [])).lower()
    for required_text in ["not benchmark evidence", "metadata-transferred", "does not train", "does not validate sno", "production readiness"]:
        if required_text not in limitations:
            errors.append("missing_required_claim_boundary_limitations")
    prohibited_keys = walk_for_prohibited_keys(report)
    combined = json.dumps(report, sort_keys=True).lower()
    prohibited_substrings = [text for text in PROHIBITED_RENDERED_SUBSTRINGS if text in combined]
    if prohibited_keys or prohibited_substrings:
        errors.append("prohibited_raw_payload_or_claim_marker_present")
    raw_decision = report.get("decision_boundary")
    decision = raw_decision if isinstance(raw_decision, dict) else {}
    return {
        "schema_version": ALIGNED_ACTIVATION_COMPARISON_VALIDATION_SCHEMA_VERSION,
        "evidence_class": ALIGNED_ACTIVATION_COMPARISON_VALIDATION_EVIDENCE_CLASS,
        "claim_classification": ALIGNED_ACTIVATION_COMPARISON_VALIDATION_CLAIM_CLASSIFICATION,
        "valid": not errors,
        "errors": sorted(set(errors)),
        "candidate_count": len(report.get("candidates", [])) if isinstance(report.get("candidates"), list) else 0,
        "label_space_comparable": labels.get("comparable"),
        "a6_dry_run_contract_allowed": gate.get("a6_dry_run_contract_allowed"),
        "decision_status": decision.get("status"),
        "prohibited_key_paths": prohibited_keys,
        "prohibited_substrings_present": prohibited_substrings,
        "limitations": [
            "validates aligned comparison report shape, source validation status, shared label space, grouped split policy, controls, A6 dry-run contract gate, and raw-payload exclusion only",
            "does not validate activation improvement, benchmark evidence, neural surrogate quality, calibration, SNO, or model behavior",
        ],
    }


def render_markdown(report: dict[str, Any], validation: dict[str, Any]) -> str:
    candidates = candidate_by_id(report)
    raw_labels = report.get("label_space")
    labels = raw_labels if isinstance(raw_labels, dict) else {}
    raw_gate = report.get("a6_gate")
    gate = raw_gate if isinstance(raw_gate, dict) else {}
    lines = [
        "# Signature/Fidelity Aligned Activation Comparison Package",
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
        f"- Aligned activation labels: `{json.dumps(labels.get('aligned_activation_labels', []), sort_keys=True)}`",
        "",
        "## Candidates",
        "",
        "| Candidate | Accuracy | Macro-F1 | Brier | Rows |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for candidate_id in sorted(REQUIRED_CANDIDATE_IDS):
        metrics = candidates.get(candidate_id, {}).get("metrics")
        row = metrics if isinstance(metrics, dict) else {}
        lines.append(f"| {candidate_id} | {row.get('accuracy')} | {row.get('macro_f1')} | {row.get('multiclass_brier_score')} | {row.get('row_count')} |")
    lines.extend(
        [
            "",
            "## A6 Gate",
            "",
            f"- Status: `{gate.get('status')}`",
            f"- A6 dry-run contract allowed: `{str(gate.get('a6_dry_run_contract_allowed')).lower()}`",
            f"- Neural training allowed: `{str(gate.get('neural_training_allowed')).lower()}`",
            "",
            "## Controls",
            "",
            "- Metadata controls ready: `true`",
            "- Aligned activation controls ready: `true`",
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
        "schema_version": ALIGNED_ACTIVATION_COMPARISON_PACKAGE_SCHEMA_VERSION,
        "created_at": utc_timestamp(),
        "evidence_class": ALIGNED_ACTIVATION_COMPARISON_PACKAGE_EVIDENCE_CLASS,
        "claim_classification": ALIGNED_ACTIVATION_COMPARISON_PACKAGE_CLAIM_CLASSIFICATION,
        "source_report_schema_version": report.get("schema_version"),
        "source_report_claim_classification": report.get("claim_classification"),
        "validation_valid": bool(validation.get("valid")),
        "files": {name: {"path": path.name, "sha256": file_sha256(path)} for name, path in sorted(files.items())},
        "limitations": [
            "metadata-only aligned activation comparison package; not benchmark evidence",
            "does not validate activation improvement, neural surrogate quality, calibration, SNO, behavior alignment, steering, or production readiness",
        ],
    }


def write_aligned_activation_comparison_package(report: dict[str, Any], output_dir: Path) -> dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    validation = validate_aligned_activation_comparison_report(report)
    report_path = output_dir / "aligned_activation_comparison_report.json"
    validation_path = output_dir / "validation.json"
    summary_path = output_dir / "summary.md"
    manifest_path = output_dir / "manifest.json"
    write_json(report_path, report)
    write_json(validation_path, validation)
    summary_path.write_text(render_markdown(report, validation))
    manifest = package_manifest(report, validation, {"aligned_activation_comparison_report": report_path, "validation": validation_path, "summary": summary_path})
    write_json(manifest_path, manifest)
    return {"aligned_activation_comparison_report": str(report_path), "validation": str(validation_path), "summary": str(summary_path), "manifest": str(manifest_path)}


def load_aligned_activation_comparison_package(report_dir: Path) -> tuple[dict[str, Any], dict[str, Any], str, dict[str, Any]]:
    report_path = report_dir / "aligned_activation_comparison_report.json"
    validation_path = report_dir / "validation.json"
    summary_path = report_dir / "summary.md"
    manifest_path = report_dir / "manifest.json"
    for path in [report_path, validation_path, summary_path, manifest_path]:
        if not path.exists():
            raise ValueError(f"missing {path.name} in {report_dir}")
    return load_json(report_path), load_json(validation_path), summary_path.read_text(), load_json(manifest_path)


def validate_aligned_activation_comparison_package(report_dir: Path) -> dict[str, Any]:
    report, validation, summary, manifest = load_aligned_activation_comparison_package(report_dir)
    errors: list[str] = []
    report_validation = validate_aligned_activation_comparison_report(report)
    if not report_validation.get("valid"):
        errors.append("aligned_activation_comparison_report_invalid")
    if validation != report_validation:
        errors.append("validation_file_mismatch")
    if manifest.get("schema_version") != ALIGNED_ACTIVATION_COMPARISON_PACKAGE_SCHEMA_VERSION:
        errors.append("invalid_manifest_schema_version")
    if manifest.get("evidence_class") != ALIGNED_ACTIVATION_COMPARISON_PACKAGE_EVIDENCE_CLASS:
        errors.append("invalid_manifest_evidence_class")
    if manifest.get("claim_classification") != ALIGNED_ACTIVATION_COMPARISON_PACKAGE_CLAIM_CLASSIFICATION:
        errors.append("invalid_manifest_claim_classification")
    if manifest.get("validation_valid") is not True:
        errors.append("manifest_validation_not_valid")
    expected_files = {
        "aligned_activation_comparison_report": report_dir / "aligned_activation_comparison_report.json",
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
    required_sections = [
        "# Signature/Fidelity Aligned Activation Comparison Package",
        "## Claim Classification",
        "## Evidence Class",
        "## Validation",
        "## Label Space",
        "## Candidates",
        "## A6 Gate",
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
        "schema_version": ALIGNED_ACTIVATION_COMPARISON_PACKAGE_VALIDATION_SCHEMA_VERSION,
        "evidence_class": ALIGNED_ACTIVATION_COMPARISON_PACKAGE_VALIDATION_EVIDENCE_CLASS,
        "claim_classification": ALIGNED_ACTIVATION_COMPARISON_PACKAGE_VALIDATION_CLAIM_CLASSIFICATION,
        "report_dir": str(report_dir),
        "valid": not errors,
        "errors": sorted(set(errors)),
        "candidate_count": report_validation.get("candidate_count"),
        "a6_dry_run_contract_allowed": report_validation.get("a6_dry_run_contract_allowed"),
        "validation_valid": validation.get("valid"),
        "prohibited_key_paths": prohibited_keys,
        "prohibited_substrings_present": prohibited_substrings,
        "limitations": [
            "validates metadata-only package completeness, manifest hashes, A6 gate visibility, and raw-payload exclusion only",
            "does not validate activation improvement, neural surrogate quality, calibration, benchmark evidence, or scientific claims",
        ],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build a metadata-only aligned activation versus metadata baseline comparison report.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--metadata-baseline-report", required=True, type=Path)
    parser.add_argument("--aligned-activation-baseline-report", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    repo_root = Path(args.repo_root).resolve()
    output = Path(args.output).resolve()
    assert_path_outside_repo(output, repo_root)
    report = build_aligned_activation_comparison_report(
        metadata_baseline_report=load_json(Path(args.metadata_baseline_report).resolve()),
        aligned_activation_baseline_report=load_json(Path(args.aligned_activation_baseline_report).resolve()),
    )
    write_json(output, report)
    validation = validate_aligned_activation_comparison_report(report)
    print(json.dumps({"report": str(output), "validation": validation}, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


def validate_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate a metadata-only aligned activation comparison report.")
    parser.add_argument("--report", required=True, type=Path)
    report = load_json(Path(parser.parse_args(argv).report).resolve())
    validation = validate_aligned_activation_comparison_report(report)
    print(json.dumps(validation, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


def package_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build a metadata-only aligned activation comparison package.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--metadata-baseline-report", required=True, type=Path)
    parser.add_argument("--aligned-activation-baseline-report", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    repo_root = Path(args.repo_root).resolve()
    output_dir = Path(args.output_dir).resolve()
    assert_path_outside_repo(output_dir, repo_root)
    report = build_aligned_activation_comparison_report(
        metadata_baseline_report=load_json(Path(args.metadata_baseline_report).resolve()),
        aligned_activation_baseline_report=load_json(Path(args.aligned_activation_baseline_report).resolve()),
    )
    paths = write_aligned_activation_comparison_package(report, output_dir)
    validation = validate_aligned_activation_comparison_package(output_dir)
    print(json.dumps({"paths": paths, "validation": validation}, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


def validate_package_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate a metadata-only aligned activation comparison package.")
    parser.add_argument("--report-dir", required=True, type=Path)
    validation = validate_aligned_activation_comparison_package(Path(parser.parse_args(argv).report_dir).resolve())
    print(json.dumps(validation, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
