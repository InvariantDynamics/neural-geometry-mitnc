from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from neural_geometry.cli_validation import emit_validation_result
from neural_geometry.cyclic_benchmark_gates import load_json, write_json
from neural_geometry.cyclic_tomography_atlas import PROHIBITED_RENDERED_SUBSTRINGS
from neural_geometry.signature_fidelity_activation_aligned_comparison import (
    ALIGNED_ACTIVATION_COMPARISON_CLAIM_CLASSIFICATION,
    ALIGNED_ACTIVATION_COMPARISON_SCHEMA_VERSION,
    validate_aligned_activation_comparison_report,
)
from neural_geometry.signature_fidelity_activation_aligned_training_comparison import (
    ALIGNED_TRAINING_COMPARISON_CLAIM_CLASSIFICATION,
    ALIGNED_TRAINING_COMPARISON_SCHEMA_VERSION,
    ALIGNED_TRAINING_SENSITIVITY_CLAIM_CLASSIFICATION,
    ALIGNED_TRAINING_SENSITIVITY_SCHEMA_VERSION,
    validate_aligned_activation_training_comparison,
    validate_aligned_activation_training_sensitivity_summary,
)
from neural_geometry.signature_fidelity_surrogate_comparison import walk_for_prohibited_keys
from neural_geometry.smoke_gpt2 import assert_path_outside_repo, utc_timestamp


ACTIVATION_OBSERVER_GATE_SCHEMA_VERSION = "sno.signature_fidelity_activation_observer_gate.v0"
ACTIVATION_OBSERVER_GATE_EVIDENCE_CLASS = "SIGNATURE_FIDELITY_ACTIVATION_OBSERVER_GATE_DIAGNOSTIC"
ACTIVATION_OBSERVER_GATE_CLAIM_CLASSIFICATION = "activation_observer_gate_not_benchmark_claim"
ACTIVATION_OBSERVER_GATE_VALIDATION_SCHEMA_VERSION = "sno.signature_fidelity_activation_observer_gate_validation.v0"
ACTIVATION_OBSERVER_GATE_VALIDATION_EVIDENCE_CLASS = "SIGNATURE_FIDELITY_ACTIVATION_OBSERVER_GATE_VALIDATION"
ACTIVATION_OBSERVER_GATE_VALIDATION_CLAIM_CLASSIFICATION = "activation_observer_gate_validation_not_benchmark_claim"
ACTIVATION_OBSERVER_GATE_PACKAGE_SCHEMA_VERSION = "sno.signature_fidelity_activation_observer_gate_package.v0"
ACTIVATION_OBSERVER_GATE_PACKAGE_EVIDENCE_CLASS = "SIGNATURE_FIDELITY_ACTIVATION_OBSERVER_GATE_PACKAGE"
ACTIVATION_OBSERVER_GATE_PACKAGE_CLAIM_CLASSIFICATION = "activation_observer_gate_package_not_benchmark_claim"
ACTIVATION_OBSERVER_GATE_PACKAGE_VALIDATION_SCHEMA_VERSION = "sno.signature_fidelity_activation_observer_gate_package_validation.v0"
ACTIVATION_OBSERVER_GATE_PACKAGE_VALIDATION_EVIDENCE_CLASS = "SIGNATURE_FIDELITY_ACTIVATION_OBSERVER_GATE_PACKAGE_VALIDATION"
ACTIVATION_OBSERVER_GATE_PACKAGE_VALIDATION_CLAIM_CLASSIFICATION = "activation_observer_gate_package_validation_not_benchmark_claim"

REQUIRED_GATE_IDS = {
    "G1_contract_integrity",
    "G2_grouped_split_isolation",
    "G3_metadata_to_activation_baseline_improvement",
    "G4_negative_control_degradation",
    "G5_calibration_abstention_sanity",
    "G6_sensitivity_stability",
    "G7_report_completeness_claim_boundary",
}


def as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def as_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def candidate_metrics(report: dict[str, Any], candidate_id: str) -> dict[str, Any]:
    for row in as_list(report.get("candidates")):
        candidate = as_dict(row)
        if candidate.get("candidate_id") == candidate_id:
            return as_dict(candidate.get("metrics"))
    return {}


def gate_row(gate_id: str, passed: bool, *, status: str, evidence: dict[str, Any]) -> dict[str, Any]:
    return {
        "gate_id": gate_id,
        "passed": passed,
        "status": status,
        "evidence": evidence,
    }


def expected_gate_outcome(row: dict[str, Any]) -> tuple[bool | None, str | None]:
    gate_id = str(row.get("gate_id"))
    evidence = as_dict(row.get("evidence"))
    if gate_id == "G1_contract_integrity":
        passed = bool(evidence.get("aligned_comparison_valid") is True and evidence.get("training_comparison_valid") is True and evidence.get("sensitivity_valid") is True)
        return passed, "pass" if passed else "fail_source_validation"
    if gate_id == "G2_grouped_split_isolation":
        passed = bool(evidence.get("aligned_comparison_grouped_split_ready") is True and evidence.get("training_comparison_grouped_split_ready") is True)
        return passed, "pass" if passed else "fail_grouped_split_not_ready"
    if gate_id == "G3_metadata_to_activation_baseline_improvement":
        passed = bool(evidence.get("a6_dry_run_contract_allowed") is True and evidence.get("training_gate_passed") is True)
        return passed, "pass" if passed else "fail_no_baseline_or_training_improvement"
    if gate_id == "G4_negative_control_degradation":
        passed = bool(evidence.get("metadata_controls_ready") is True and evidence.get("aligned_activation_controls_ready") is True and evidence.get("training_controls_ready") is True)
        return passed, "pass" if passed else "fail_controls_not_ready"
    if gate_id == "G5_calibration_abstention_sanity":
        passed = bool(evidence.get("neural_runner_brier_present") is True and evidence.get("abstention_coverage_present") is True)
        return passed, "pass" if passed else "fail_missing_calibration_or_abstention_summary"
    if gate_id == "G6_sensitivity_stability":
        condition_count = evidence.get("condition_count")
        valid_condition_count = evidence.get("valid_condition_count")
        passed = bool(evidence.get("sensitivity_passed") is True and valid_condition_count == condition_count and isinstance(condition_count, int) and condition_count > 0)
        return passed, "pass" if passed else "fail_sensitivity_not_stable_or_not_valid"
    if gate_id == "G7_report_completeness_claim_boundary":
        required_limitations = as_list(evidence.get("required_limitations_present"))
        passed = bool(
            evidence.get("source_reports_referenced") is True
            and evidence.get("claim_boundary_present") is True
            and evidence.get("raw_payload_content_rendered") is False
            and evidence.get("gate_rows_complete") is True
            and evidence.get("decision_boundary_safe") is True
            and all(item is True for item in required_limitations)
            and len(required_limitations) >= 4
        )
        return passed, "pass" if passed else "fail_report_completeness_or_claim_boundary"
    return None, None


def build_activation_observer_gate_report(
    *,
    aligned_activation_comparison: dict[str, Any],
    aligned_training_comparison: dict[str, Any],
    aligned_training_sensitivity: dict[str, Any],
) -> dict[str, Any]:
    aligned_validation = validate_aligned_activation_comparison_report(aligned_activation_comparison)
    training_validation = validate_aligned_activation_training_comparison(aligned_training_comparison)
    sensitivity_validation = validate_aligned_activation_training_sensitivity_summary(aligned_training_sensitivity)

    aligned_gate = as_dict(aligned_activation_comparison.get("a6_gate"))
    aligned_controls = as_dict(aligned_activation_comparison.get("controls"))
    training_controls = as_dict(aligned_training_comparison.get("controls"))
    training_gate = as_dict(aligned_training_comparison.get("gate"))
    sensitivity_counts = as_dict(aligned_training_sensitivity.get("gate_status_counts"))
    neural_metrics = candidate_metrics(aligned_training_comparison, "aligned_activation_neural_runner")
    abstention_metrics = candidate_metrics(aligned_activation_comparison, "aligned_activation_abstention_policy")

    g1_passed = bool(aligned_validation.get("valid") and training_validation.get("valid") and sensitivity_validation.get("valid"))
    g2_passed = bool(as_dict(aligned_activation_comparison.get("scope")).get("grouped_split_ready") is True and as_dict(aligned_training_comparison.get("scope")).get("grouped_split_ready") is True)
    g3_passed = bool(aligned_gate.get("a6_dry_run_contract_allowed") is True and training_gate.get("passed") is True)
    g4_passed = bool(
        aligned_controls.get("metadata_controls_ready") is True
        and aligned_controls.get("aligned_activation_controls_ready") is True
        and training_controls.get("training_controls_ready") is True
    )
    g5_passed = bool(neural_metrics.get("multiclass_brier_score") is not None and abstention_metrics.get("coverage") is not None)
    g6_passed = bool(
        aligned_training_sensitivity.get("passed") is True
        and aligned_training_sensitivity.get("valid_condition_count") == aligned_training_sensitivity.get("condition_count")
        and aligned_training_sensitivity.get("condition_count", 0) > 0
    )
    limitations = [
        "activation observer gate over metadata-only and activation-aligned aggregate-feature diagnostics; not benchmark evidence",
        "targets are repository-defined diagnostic signature/fidelity labels, not true latent geometry labels",
        "gate pass would permit the next engineering slice only; it would not establish SNO, topology recovery, DSSM truth, or steering readiness",
        "failed gates are valid diagnostic outputs and must remain visible",
        "does not render raw rows, raw feature vectors, tensors, activations, logits, prompts, model outputs, behavior rows, metric arrays, model weights, or raw payloads",
    ]
    source_reports = {
        "aligned_activation_comparison_schema_version": aligned_activation_comparison.get("schema_version"),
        "aligned_activation_comparison_claim_classification": aligned_activation_comparison.get("claim_classification"),
        "aligned_training_comparison_schema_version": aligned_training_comparison.get("schema_version"),
        "aligned_training_comparison_claim_classification": aligned_training_comparison.get("claim_classification"),
        "aligned_training_sensitivity_schema_version": aligned_training_sensitivity.get("schema_version"),
        "aligned_training_sensitivity_claim_classification": aligned_training_sensitivity.get("claim_classification"),
    }
    gates = [
        gate_row(
            "G1_contract_integrity",
            g1_passed,
            status="pass" if g1_passed else "fail_source_validation",
            evidence={
                "aligned_comparison_valid": bool(aligned_validation.get("valid")),
                "training_comparison_valid": bool(training_validation.get("valid")),
                "sensitivity_valid": bool(sensitivity_validation.get("valid")),
                "validation_errors": {
                    "aligned_comparison": aligned_validation.get("errors", []),
                    "training_comparison": training_validation.get("errors", []),
                    "sensitivity": sensitivity_validation.get("errors", []),
                },
            },
        ),
        gate_row(
            "G2_grouped_split_isolation",
            g2_passed,
            status="pass" if g2_passed else "fail_grouped_split_not_ready",
            evidence={
                "aligned_comparison_grouped_split_ready": as_dict(aligned_activation_comparison.get("scope")).get("grouped_split_ready"),
                "training_comparison_grouped_split_ready": as_dict(aligned_training_comparison.get("scope")).get("grouped_split_ready"),
            },
        ),
        gate_row(
            "G3_metadata_to_activation_baseline_improvement",
            g3_passed,
            status="pass" if g3_passed else "fail_no_baseline_or_training_improvement",
            evidence={
                "a6_dry_run_contract_allowed": aligned_gate.get("a6_dry_run_contract_allowed"),
                "training_gate_status": training_gate.get("status"),
                "training_gate_passed": training_gate.get("passed"),
            },
        ),
        gate_row(
            "G4_negative_control_degradation",
            g4_passed,
            status="pass" if g4_passed else "fail_controls_not_ready",
            evidence={
                "metadata_controls_ready": aligned_controls.get("metadata_controls_ready"),
                "aligned_activation_controls_ready": aligned_controls.get("aligned_activation_controls_ready"),
                "training_controls_ready": training_controls.get("training_controls_ready"),
            },
        ),
        gate_row(
            "G5_calibration_abstention_sanity",
            g5_passed,
            status="pass" if g5_passed else "fail_missing_calibration_or_abstention_summary",
            evidence={
                "neural_runner_brier_present": neural_metrics.get("multiclass_brier_score") is not None,
                "abstention_coverage_present": abstention_metrics.get("coverage") is not None,
                "neural_runner_accuracy": neural_metrics.get("accuracy"),
                "abstention_coverage": abstention_metrics.get("coverage"),
            },
        ),
        gate_row(
            "G6_sensitivity_stability",
            g6_passed,
            status="pass" if g6_passed else "fail_sensitivity_not_stable_or_not_valid",
            evidence={
                "sensitivity_passed": aligned_training_sensitivity.get("passed"),
                "condition_count": aligned_training_sensitivity.get("condition_count"),
                "valid_condition_count": aligned_training_sensitivity.get("valid_condition_count"),
                "gate_status_counts": sensitivity_counts,
            },
        ),
    ]
    decision_claim_boundary = "gates activation-backed signature/fidelity observer diagnostics only; does not validate SNO, true latent-state recovery, topology recovery, DSSM behavior, steering, or production readiness"
    required_limitations_present = [
        "not benchmark evidence" in "\n".join(limitations).lower(),
        "diagnostic signature/fidelity labels" in "\n".join(limitations).lower(),
        "failed gates" in "\n".join(limitations).lower(),
        "does not render raw" in "\n".join(limitations).lower(),
    ]
    g7_evidence = {
        "source_reports_referenced": all(source_reports.get(key) == expected for key, expected in {
            "aligned_activation_comparison_schema_version": ALIGNED_ACTIVATION_COMPARISON_SCHEMA_VERSION,
            "aligned_activation_comparison_claim_classification": ALIGNED_ACTIVATION_COMPARISON_CLAIM_CLASSIFICATION,
            "aligned_training_comparison_schema_version": ALIGNED_TRAINING_COMPARISON_SCHEMA_VERSION,
            "aligned_training_comparison_claim_classification": ALIGNED_TRAINING_COMPARISON_CLAIM_CLASSIFICATION,
            "aligned_training_sensitivity_schema_version": ALIGNED_TRAINING_SENSITIVITY_SCHEMA_VERSION,
            "aligned_training_sensitivity_claim_classification": ALIGNED_TRAINING_SENSITIVITY_CLAIM_CLASSIFICATION,
        }.items()),
        "claim_boundary_present": "does not validate SNO" in decision_claim_boundary,
        "raw_payload_content_rendered": False,
        "gate_rows_complete": len(gates) == 6 and all(row.get("gate_id") and row.get("passed") in {True, False} and isinstance(row.get("status"), str) and isinstance(row.get("evidence"), dict) for row in gates),
        "decision_boundary_safe": "does not validate SNO" in decision_claim_boundary and "production readiness" in decision_claim_boundary,
        "required_limitations_present": required_limitations_present,
    }
    g7_passed, g7_status = expected_gate_outcome({"gate_id": "G7_report_completeness_claim_boundary", "evidence": g7_evidence})
    gates.append(
        gate_row(
            "G7_report_completeness_claim_boundary",
            bool(g7_passed),
            status=str(g7_status),
            evidence=g7_evidence,
        )
    )
    overall_passed = all(bool(row.get("passed")) for row in gates)
    return {
        "schema_version": ACTIVATION_OBSERVER_GATE_SCHEMA_VERSION,
        "created_at": utc_timestamp(),
        "evidence_class": ACTIVATION_OBSERVER_GATE_EVIDENCE_CLASS,
        "claim_classification": ACTIVATION_OBSERVER_GATE_CLAIM_CLASSIFICATION,
        "source_reports": source_reports,
        "gate_set": {
            "gate_count": len(gates),
            "passed_gate_count": sum(1 for row in gates if row.get("passed")),
            "failed_gate_count": sum(1 for row in gates if not row.get("passed")),
            "overall_passed": overall_passed,
            "overall_status": "pass_activation_observer_signal_gate" if overall_passed else "fail_activation_observer_signal_gate",
            "gates": gates,
        },
        "decision_boundary": {
            "status": "claim_blocking_diagnostic_gate",
            "next_allowed_step": "model_family_scale_up" if overall_passed else "inspect_failed_activation_observer_gates_before_scale_up",
            "claim_boundary": decision_claim_boundary,
        },
        "limitations": limitations,
    }


def validate_activation_observer_gate_report(report: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    if report.get("schema_version") != ACTIVATION_OBSERVER_GATE_SCHEMA_VERSION:
        errors.append("invalid_schema_version")
    if report.get("evidence_class") != ACTIVATION_OBSERVER_GATE_EVIDENCE_CLASS:
        errors.append("invalid_evidence_class")
    if report.get("claim_classification") != ACTIVATION_OBSERVER_GATE_CLAIM_CLASSIFICATION:
        errors.append("invalid_claim_classification")
    sources = as_dict(report.get("source_reports"))
    expected_sources = {
        "aligned_activation_comparison_schema_version": ALIGNED_ACTIVATION_COMPARISON_SCHEMA_VERSION,
        "aligned_activation_comparison_claim_classification": ALIGNED_ACTIVATION_COMPARISON_CLAIM_CLASSIFICATION,
        "aligned_training_comparison_schema_version": ALIGNED_TRAINING_COMPARISON_SCHEMA_VERSION,
        "aligned_training_comparison_claim_classification": ALIGNED_TRAINING_COMPARISON_CLAIM_CLASSIFICATION,
        "aligned_training_sensitivity_schema_version": ALIGNED_TRAINING_SENSITIVITY_SCHEMA_VERSION,
        "aligned_training_sensitivity_claim_classification": ALIGNED_TRAINING_SENSITIVITY_CLAIM_CLASSIFICATION,
    }
    for key, expected in expected_sources.items():
        if sources.get(key) != expected:
            errors.append(f"invalid_{key}")
    gate_set = as_dict(report.get("gate_set"))
    gates = [as_dict(row) for row in as_list(gate_set.get("gates"))]
    gate_ids = {str(row.get("gate_id")) for row in gates}
    if gate_ids != REQUIRED_GATE_IDS:
        errors.append("gate_set_mismatch")
    if gate_set.get("gate_count") != len(gates):
        errors.append("gate_count_mismatch")
    passed_count = sum(1 for row in gates if row.get("passed") is True)
    failed_count = sum(1 for row in gates if row.get("passed") is not True)
    if gate_set.get("passed_gate_count") != passed_count or gate_set.get("failed_gate_count") != failed_count:
        errors.append("gate_status_count_mismatch")
    if gate_set.get("overall_passed") is not (failed_count == 0):
        errors.append("overall_passed_mismatch")
    for row in gates:
        if row.get("passed") not in {True, False} or not isinstance(row.get("status"), str) or not isinstance(row.get("evidence"), dict):
            errors.append("invalid_gate_row")
            continue
        expected_passed, expected_status = expected_gate_outcome(row)
        if expected_passed is None or expected_status is None:
            errors.append("unknown_gate_for_recompute")
            continue
        if row.get("passed") is not expected_passed or row.get("status") != expected_status:
            errors.append(f"gate_recompute_mismatch_{row.get('gate_id')}")
    decision = as_dict(report.get("decision_boundary"))
    if decision.get("status") != "claim_blocking_diagnostic_gate" or "does not validate SNO" not in str(decision.get("claim_boundary")):
        errors.append("invalid_decision_boundary")
    limitations = "\n".join(str(item) for item in as_list(report.get("limitations"))).lower()
    for required_text in ["not benchmark evidence", "diagnostic signature/fidelity labels", "failed gates", "does not render raw"]:
        if required_text not in limitations:
            errors.append("missing_required_limitations")
    prohibited_keys = walk_for_prohibited_keys(report)
    combined = json.dumps(report, sort_keys=True).lower()
    prohibited_substrings = [text for text in PROHIBITED_RENDERED_SUBSTRINGS if text in combined]
    if prohibited_keys or prohibited_substrings:
        errors.append("prohibited_raw_payload_or_claim_marker_present")
    return {
        "schema_version": ACTIVATION_OBSERVER_GATE_VALIDATION_SCHEMA_VERSION,
        "evidence_class": ACTIVATION_OBSERVER_GATE_VALIDATION_EVIDENCE_CLASS,
        "claim_classification": ACTIVATION_OBSERVER_GATE_VALIDATION_CLAIM_CLASSIFICATION,
        "valid": not errors,
        "errors": sorted(set(errors)),
        "overall_status": gate_set.get("overall_status"),
        "passed_gate_count": gate_set.get("passed_gate_count"),
        "failed_gate_count": gate_set.get("failed_gate_count"),
        "prohibited_key_paths": prohibited_keys,
        "prohibited_substrings_present": prohibited_substrings,
        "limitations": [
            "validates activation observer gate report structure, source references, gate completeness, claim boundary, and raw-payload exclusion only",
            "does not validate benchmark evidence, SNO, DSSM behavior, latent-state recovery, steering, or production readiness",
        ],
    }


def render_gate_markdown(report: dict[str, Any], validation: dict[str, Any]) -> str:
    gate_set = as_dict(report.get("gate_set"))
    lines = [
        "# Signature/Fidelity Activation Observer Gate Package",
        "",
        "## Claim Classification",
        "",
        f"- Evidence class: `{report.get('evidence_class')}`",
        f"- Claim classification: `{report.get('claim_classification')}`",
        "- Boundary: claim-blocking diagnostic gate only; not benchmark evidence, SNO validation, DSSM behavior, steering, or production readiness.",
        "",
        "## Gate Summary",
        "",
        f"- Overall status: `{gate_set.get('overall_status')}`",
        f"- Overall passed: `{gate_set.get('overall_passed')}`",
        f"- Passed gates: `{gate_set.get('passed_gate_count')}`",
        f"- Failed gates: `{gate_set.get('failed_gate_count')}`",
        "",
        "| Gate | Passed | Status |",
        "| --- | --- | --- |",
    ]
    for row in as_list(gate_set.get("gates")):
        gate = as_dict(row)
        lines.append(f"| `{gate.get('gate_id')}` | `{gate.get('passed')}` | `{gate.get('status')}` |")
    lines.extend(
        [
            "",
            "## Validation",
            "",
            f"- Valid: `{validation.get('valid')}`",
            f"- Errors: `{validation.get('errors')}`",
            "",
            "## Raw Payload Policy",
            "",
            "This package must not render prompt text, logits, activations, hidden states, tensors, behavior rows, metric arrays, raw feature vectors, model outputs, model weights, or raw payloads.",
            "",
            "## Limitations",
            "",
        ]
    )
    lines.extend([f"- {limitation}" for limitation in as_list(report.get("limitations"))])
    lines.append("")
    return "\n".join(lines)


def write_activation_observer_gate_package(report: dict[str, Any], output_dir: Path) -> dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    validation = validate_activation_observer_gate_report(report)
    report_path = output_dir / "activation_observer_gate.json"
    validation_path = output_dir / "validation.json"
    summary_path = output_dir / "summary.md"
    manifest_path = output_dir / "manifest.json"
    write_json(report_path, report)
    write_json(validation_path, validation)
    summary_path.write_text(render_gate_markdown(report, validation))
    manifest = {
        "schema_version": ACTIVATION_OBSERVER_GATE_PACKAGE_SCHEMA_VERSION,
        "created_at": utc_timestamp(),
        "evidence_class": ACTIVATION_OBSERVER_GATE_PACKAGE_EVIDENCE_CLASS,
        "claim_classification": ACTIVATION_OBSERVER_GATE_PACKAGE_CLAIM_CLASSIFICATION,
        "source_report_schema_version": report.get("schema_version"),
        "source_report_claim_classification": report.get("claim_classification"),
        "validation_valid": bool(validation.get("valid")),
        "raw_payload_content_packaged": False,
        "files": {
            "activation_observer_gate": {"path": report_path.name, "sha256": file_sha256(report_path)},
            "validation": {"path": validation_path.name, "sha256": file_sha256(validation_path)},
            "summary": {"path": summary_path.name, "sha256": file_sha256(summary_path)},
        },
        "limitations": [
            "metadata-only activation observer gate package; not benchmark evidence",
            "does not validate SNO, DSSM behavior, latent-state recovery, steering, or production readiness",
        ],
    }
    write_json(manifest_path, manifest)
    return {"activation_observer_gate": str(report_path), "validation": str(validation_path), "summary": str(summary_path), "manifest": str(manifest_path)}


def validate_activation_observer_gate_package(report_dir: Path) -> dict[str, Any]:
    report_path = report_dir / "activation_observer_gate.json"
    validation_path = report_dir / "validation.json"
    summary_path = report_dir / "summary.md"
    manifest_path = report_dir / "manifest.json"
    errors: list[str] = []
    for path in [report_path, validation_path, summary_path, manifest_path]:
        if not path.exists():
            errors.append(f"missing_{path.name}")
    if errors:
        return {
            "schema_version": ACTIVATION_OBSERVER_GATE_PACKAGE_VALIDATION_SCHEMA_VERSION,
            "evidence_class": ACTIVATION_OBSERVER_GATE_PACKAGE_VALIDATION_EVIDENCE_CLASS,
            "claim_classification": ACTIVATION_OBSERVER_GATE_PACKAGE_VALIDATION_CLAIM_CLASSIFICATION,
            "report_dir": str(report_dir),
            "valid": False,
            "errors": sorted(set(errors)),
        }
    report = load_json(report_path)
    validation = load_json(validation_path)
    manifest = load_json(manifest_path)
    summary = summary_path.read_text()
    report_validation = validate_activation_observer_gate_report(report)
    if validation != report_validation:
        errors.append("validation_file_mismatch")
    if not report_validation.get("valid"):
        errors.append("gate_report_invalid")
    if manifest.get("schema_version") != ACTIVATION_OBSERVER_GATE_PACKAGE_SCHEMA_VERSION:
        errors.append("invalid_manifest_schema_version")
    if manifest.get("evidence_class") != ACTIVATION_OBSERVER_GATE_PACKAGE_EVIDENCE_CLASS:
        errors.append("invalid_manifest_evidence_class")
    if manifest.get("claim_classification") != ACTIVATION_OBSERVER_GATE_PACKAGE_CLAIM_CLASSIFICATION:
        errors.append("invalid_manifest_claim_classification")
    if manifest.get("validation_valid") is not True or manifest.get("raw_payload_content_packaged") is not False:
        errors.append("invalid_manifest_validation_or_payload_policy")
    expected_files = {"activation_observer_gate": report_path, "validation": validation_path, "summary": summary_path}
    files = as_dict(manifest.get("files"))
    for name, path in expected_files.items():
        entry = as_dict(files.get(name))
        if entry.get("path") != path.name:
            errors.append(f"invalid_manifest_path_{name}")
        if entry.get("sha256") != file_sha256(path):
            errors.append(f"invalid_manifest_sha256_{name}")
    for section in ["# Signature/Fidelity Activation Observer Gate Package", "## Claim Classification", "## Gate Summary", "## Validation", "## Raw Payload Policy", "## Limitations"]:
        if section not in summary:
            errors.append("missing_required_summary_sections")
    combined = f"{json.dumps(report, sort_keys=True).lower()}\n{json.dumps(validation, sort_keys=True).lower()}\n{json.dumps(manifest, sort_keys=True).lower()}\n{summary.lower()}"
    prohibited_keys = walk_for_prohibited_keys({"report": report, "validation": validation, "manifest": manifest})
    prohibited_substrings = [text for text in PROHIBITED_RENDERED_SUBSTRINGS if text in combined]
    if prohibited_keys or prohibited_substrings:
        errors.append("prohibited_raw_payload_or_claim_marker_present")
    return {
        "schema_version": ACTIVATION_OBSERVER_GATE_PACKAGE_VALIDATION_SCHEMA_VERSION,
        "evidence_class": ACTIVATION_OBSERVER_GATE_PACKAGE_VALIDATION_EVIDENCE_CLASS,
        "claim_classification": ACTIVATION_OBSERVER_GATE_PACKAGE_VALIDATION_CLAIM_CLASSIFICATION,
        "report_dir": str(report_dir),
        "valid": not errors,
        "errors": sorted(set(errors)),
        "overall_status": report_validation.get("overall_status"),
        "prohibited_key_paths": prohibited_keys,
        "prohibited_substrings_present": prohibited_substrings,
        "limitations": [
            "validates activation observer gate package completeness, manifest hashes, claim boundary, and raw-payload exclusion only",
            "does not validate benchmark evidence, SNO, DSSM behavior, steering, or production readiness",
        ],
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build a claim-blocking activation observer gate report.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--aligned-activation-comparison", type=Path, required=True)
    parser.add_argument("--aligned-training-comparison", type=Path, required=True)
    parser.add_argument("--aligned-training-sensitivity", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    assert_path_outside_repo(args.output, args.repo_root)
    report = build_activation_observer_gate_report(
        aligned_activation_comparison=load_json(args.aligned_activation_comparison),
        aligned_training_comparison=load_json(args.aligned_training_comparison),
        aligned_training_sensitivity=load_json(args.aligned_training_sensitivity),
    )
    write_json(args.output, report)
    print(json.dumps(validate_activation_observer_gate_report(report), indent=2, sort_keys=True))


def validate_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate an activation observer gate report.")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args(argv)
    emit_validation_result(validate_activation_observer_gate_report(load_json(args.report)))


def package_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build an activation observer gate report package.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--gate-report", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    assert_path_outside_repo(args.output_dir, args.repo_root)
    paths = write_activation_observer_gate_package(load_json(args.gate_report), args.output_dir)
    print(json.dumps(paths, indent=2, sort_keys=True))


def validate_package_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate an activation observer gate report package.")
    parser.add_argument("--report-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    emit_validation_result(validate_activation_observer_gate_package(args.report_dir))


if __name__ == "__main__":
    main()
