from __future__ import annotations

import argparse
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
from neural_geometry.signature_fidelity_activation_observer_family import (
    ACTIVATION_OBSERVER_FAMILY_CLAIM_CLASSIFICATION,
    ACTIVATION_OBSERVER_FAMILY_SCHEMA_VERSION,
    validate_activation_observer_family_scale_up,
)
from neural_geometry.signature_fidelity_activation_observer_gate import (
    ACTIVATION_OBSERVER_GATE_CLAIM_CLASSIFICATION,
    ACTIVATION_OBSERVER_GATE_SCHEMA_VERSION,
    validate_activation_observer_gate_report,
)
from neural_geometry.signature_fidelity_surrogate_comparison import walk_for_prohibited_keys
from neural_geometry.smoke_gpt2 import assert_path_outside_repo, utc_timestamp


ACTIVATION_OBSERVER_READOUT_SCHEMA_VERSION = "sno.signature_fidelity_activation_observer_readout.v0"
ACTIVATION_OBSERVER_READOUT_EVIDENCE_CLASS = "SIGNATURE_FIDELITY_ACTIVATION_OBSERVER_SCIENTIFIC_READOUT_DIAGNOSTIC"
ACTIVATION_OBSERVER_READOUT_CLAIM_CLASSIFICATION = "activation_observer_scientific_readout_not_benchmark_claim"
ACTIVATION_OBSERVER_READOUT_VALIDATION_SCHEMA_VERSION = "sno.signature_fidelity_activation_observer_readout_validation.v0"
ACTIVATION_OBSERVER_READOUT_VALIDATION_EVIDENCE_CLASS = "SIGNATURE_FIDELITY_ACTIVATION_OBSERVER_SCIENTIFIC_READOUT_VALIDATION"
ACTIVATION_OBSERVER_READOUT_VALIDATION_CLAIM_CLASSIFICATION = "activation_observer_scientific_readout_validation_not_benchmark_claim"

ALLOWED_DECISIONS = {
    "blocked_invalid_source_report",
    "blocked_failed_activation_observer_gate",
    "ready_to_build_family_readiness_report",
    "blocked_family_scale_up_readiness",
    "partial_family_scale_up_ready",
    "ready_for_controlled_family_scale_up",
}


def as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def as_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def candidate_metrics(report: dict[str, Any], candidate_id: str) -> dict[str, Any]:
    for row in as_list(report.get("candidates")):
        candidate = as_dict(row)
        if candidate.get("candidate_id") == candidate_id:
            return as_dict(candidate.get("metrics"))
    return {}


def metric_delta(report: dict[str, Any], delta_id: str) -> dict[str, Any]:
    return as_dict(as_dict(report.get("deltas")).get(delta_id))


def failed_gate_ids(gate_report: dict[str, Any]) -> list[str]:
    gate_set = as_dict(gate_report.get("gate_set"))
    return [str(row.get("gate_id")) for row in as_list(gate_set.get("gates")) if as_dict(row).get("passed") is not True]


def family_decision(family_report: dict[str, Any] | None) -> dict[str, Any]:
    if family_report is None:
        return {
            "family_report_present": False,
            "decision": "ready_to_build_family_readiness_report",
            "ready_model_count": None,
            "blocked_model_count": None,
            "scale_up_status_counts": {},
            "blocked_model_keys": [],
        }
    rows = [as_dict(row) for row in as_list(family_report.get("model_rows"))]
    blocked_rows = [row for row in rows if row.get("scale_up_status") != "ready_for_family_scale_up_execution"]
    ready_count = int(family_report.get("models_ready_for_scale_up_count") or 0)
    blocked_count = int(family_report.get("blocked_model_count") or 0)
    if ready_count == 0:
        decision = "blocked_family_scale_up_readiness"
    elif blocked_count > 0:
        decision = "partial_family_scale_up_ready"
    else:
        decision = "ready_for_controlled_family_scale_up"
    return {
        "family_report_present": True,
        "decision": decision,
        "ready_model_count": ready_count,
        "blocked_model_count": blocked_count,
        "scale_up_status_counts": as_dict(family_report.get("scale_up_status_counts")),
        "blocked_model_keys": [str(row.get("model_key")) for row in blocked_rows],
    }


def build_activation_observer_scientific_readout(
    *,
    aligned_activation_comparison: dict[str, Any],
    aligned_training_comparison: dict[str, Any],
    aligned_training_sensitivity: dict[str, Any],
    activation_observer_gate: dict[str, Any],
    family_scale_up: dict[str, Any] | None = None,
) -> dict[str, Any]:
    aligned_validation = validate_aligned_activation_comparison_report(aligned_activation_comparison)
    training_validation = validate_aligned_activation_training_comparison(aligned_training_comparison)
    sensitivity_validation = validate_aligned_activation_training_sensitivity_summary(aligned_training_sensitivity)
    gate_validation = validate_activation_observer_gate_report(activation_observer_gate)
    family_validation = validate_activation_observer_family_scale_up(family_scale_up) if family_scale_up is not None else None

    source_valid = all(
        bool(validation.get("valid"))
        for validation in [aligned_validation, training_validation, sensitivity_validation, gate_validation]
    ) and (family_validation is None or bool(family_validation.get("valid")))

    gate_set = as_dict(activation_observer_gate.get("gate_set"))
    gate_passed = gate_set.get("overall_passed") is True
    family = family_decision(family_scale_up)
    if not source_valid:
        decision = "blocked_invalid_source_report"
    elif not gate_passed:
        decision = "blocked_failed_activation_observer_gate"
    else:
        decision = str(family["decision"])

    aligned_scope = as_dict(aligned_activation_comparison.get("scope"))
    training_scope = as_dict(aligned_training_comparison.get("scope"))
    training_gate = as_dict(aligned_training_comparison.get("gate"))
    training_runner = candidate_metrics(aligned_training_comparison, "aligned_activation_neural_runner")
    linear = candidate_metrics(aligned_training_comparison, "aligned_activation_linear_ridge")
    centroid = candidate_metrics(aligned_training_comparison, "aligned_activation_nearest_centroid")

    return {
        "schema_version": ACTIVATION_OBSERVER_READOUT_SCHEMA_VERSION,
        "created_at": utc_timestamp(),
        "evidence_class": ACTIVATION_OBSERVER_READOUT_EVIDENCE_CLASS,
        "claim_classification": ACTIVATION_OBSERVER_READOUT_CLAIM_CLASSIFICATION,
        "experiment_question": "Do activation-derived aggregate features improve diagnostic prediction of repository-defined signature/fidelity labels beyond metadata-only and simple aggregate baselines under grouped splits, controls, calibration/abstention checks, and sensitivity conditions?",
        "source_reports": {
            "aligned_activation_comparison_schema_version": aligned_activation_comparison.get("schema_version"),
            "aligned_activation_comparison_claim_classification": aligned_activation_comparison.get("claim_classification"),
            "aligned_training_comparison_schema_version": aligned_training_comparison.get("schema_version"),
            "aligned_training_comparison_claim_classification": aligned_training_comparison.get("claim_classification"),
            "aligned_training_sensitivity_schema_version": aligned_training_sensitivity.get("schema_version"),
            "aligned_training_sensitivity_claim_classification": aligned_training_sensitivity.get("claim_classification"),
            "activation_observer_gate_schema_version": activation_observer_gate.get("schema_version"),
            "activation_observer_gate_claim_classification": activation_observer_gate.get("claim_classification"),
            "family_scale_up_schema_version": None if family_scale_up is None else family_scale_up.get("schema_version"),
            "family_scale_up_claim_classification": None if family_scale_up is None else family_scale_up.get("claim_classification"),
        },
        "source_validations": {
            "aligned_activation_comparison_valid": bool(aligned_validation.get("valid")),
            "aligned_training_comparison_valid": bool(training_validation.get("valid")),
            "aligned_training_sensitivity_valid": bool(sensitivity_validation.get("valid")),
            "activation_observer_gate_valid": bool(gate_validation.get("valid")),
            "family_scale_up_valid": None if family_validation is None else bool(family_validation.get("valid")),
            "errors": {
                "aligned_activation_comparison": aligned_validation.get("errors", []),
                "aligned_training_comparison": training_validation.get("errors", []),
                "aligned_training_sensitivity": sensitivity_validation.get("errors", []),
                "activation_observer_gate": gate_validation.get("errors", []),
                "family_scale_up": [] if family_validation is None else family_validation.get("errors", []),
            },
        },
        "readout_summary": {
            "decision": decision,
            "source_valid": source_valid,
            "grouped_split_ready": bool(aligned_scope.get("grouped_split_ready") and training_scope.get("grouped_split_ready")),
            "label_space_comparable": as_dict(aligned_activation_comparison.get("label_space")).get("comparable"),
            "activation_observer_gate_passed": gate_passed,
            "activation_observer_gate_status": gate_set.get("overall_status"),
            "failed_activation_observer_gates": failed_gate_ids(activation_observer_gate),
            "sensitivity_passed": aligned_training_sensitivity.get("passed"),
            "sensitivity_gate_status_counts": as_dict(aligned_training_sensitivity.get("gate_status_counts")),
            "family_scale_up": family,
        },
        "metric_readout": {
            "aligned_baseline_vs_metadata_deltas": {
                "aligned_linear_ridge_vs_metadata_nearest_centroid": metric_delta(aligned_activation_comparison, "aligned_linear_ridge_vs_metadata_nearest_centroid"),
                "aligned_linear_ridge_vs_metadata_scalar": metric_delta(aligned_activation_comparison, "aligned_linear_ridge_vs_metadata_scalar"),
                "aligned_nearest_centroid_vs_metadata_nearest_centroid": metric_delta(aligned_activation_comparison, "aligned_nearest_centroid_vs_metadata_nearest_centroid"),
            },
            "training_gate": {
                "status": training_gate.get("status"),
                "passed": training_gate.get("passed"),
                "failed_conditions": training_gate.get("failed_conditions", []),
            },
            "training_runner_metrics": training_runner,
            "simple_aligned_baseline_metrics": {
                "linear_ridge": linear,
                "nearest_centroid": centroid,
            },
            "runner_vs_simple_baseline_deltas": {
                "runner_vs_aligned_linear_ridge": metric_delta(aligned_training_comparison, "runner_vs_aligned_linear_ridge"),
                "runner_vs_aligned_nearest_centroid": metric_delta(aligned_training_comparison, "runner_vs_aligned_nearest_centroid"),
                "runner_vs_shuffled_training_labels": metric_delta(aligned_training_comparison, "runner_vs_shuffled_training_labels"),
                "runner_vs_randomized_activation_features": metric_delta(aligned_training_comparison, "runner_vs_randomized_activation_features"),
            },
        },
        "scientific_interpretation": {
            "supports": [
                "the current activation observer experiment is interpretable only as metadata-only diagnostic readout over repository-defined signature/fidelity labels",
                "passing gates would support controlled completion of the current observer experiment and family-readiness execution, not a new frame-fidelity experiment",
            ],
            "does_not_support": [
                "SNO metric validity on model activations",
                "true latent-state recovery",
                "topology recovery",
                "behavior alignment",
                "arithmetic mechanism claims",
                "DSSM truth",
                "steering or production readiness",
            ],
            "next_step_policy": "If the activation observer gate fails, inspect and remediate current-experiment baselines, controls, calibration/abstention, or sensitivity before any frame-fidelity work. If it passes and family readiness is partial or blocked, complete the missing gates/cache/model readiness path before cross-model payload execution.",
        },
        "decision_boundary": {
            "status": "current_activation_observer_experiment_readout",
            "decision": decision,
            "claim_boundary": "scientific readout for the current activation observer experiment only; does not start frame-fidelity evidence work, run inference, train observers, read raw payloads, or upgrade benchmark/SNO claims",
        },
        "limitations": [
            "activation observer scientific readout; not benchmark evidence",
            "summarizes existing A1-A10 activation observer reports only and does not introduce a new experiment",
            "targets are repository-defined diagnostic signature/fidelity labels, not true latent geometry labels",
            "failed gates and blocked family scale-up rows are valid scientific outcomes and must remain visible",
            "does not render raw rows, raw feature vectors, tensors, activations, logits, prompts, model outputs, behavior rows, metric arrays, model weights, or raw payloads",
            "does not validate SNO, topology recovery, DSSM behavior, latent-state recovery, behavior alignment, steering, or production readiness",
        ],
    }


def validate_activation_observer_scientific_readout(report: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    if report.get("schema_version") != ACTIVATION_OBSERVER_READOUT_SCHEMA_VERSION:
        errors.append("invalid_schema_version")
    if report.get("evidence_class") != ACTIVATION_OBSERVER_READOUT_EVIDENCE_CLASS:
        errors.append("invalid_evidence_class")
    if report.get("claim_classification") != ACTIVATION_OBSERVER_READOUT_CLAIM_CLASSIFICATION:
        errors.append("invalid_claim_classification")
    sources = as_dict(report.get("source_reports"))
    expected_sources = {
        "aligned_activation_comparison_schema_version": ALIGNED_ACTIVATION_COMPARISON_SCHEMA_VERSION,
        "aligned_activation_comparison_claim_classification": ALIGNED_ACTIVATION_COMPARISON_CLAIM_CLASSIFICATION,
        "aligned_training_comparison_schema_version": ALIGNED_TRAINING_COMPARISON_SCHEMA_VERSION,
        "aligned_training_comparison_claim_classification": ALIGNED_TRAINING_COMPARISON_CLAIM_CLASSIFICATION,
        "aligned_training_sensitivity_schema_version": ALIGNED_TRAINING_SENSITIVITY_SCHEMA_VERSION,
        "aligned_training_sensitivity_claim_classification": ALIGNED_TRAINING_SENSITIVITY_CLAIM_CLASSIFICATION,
        "activation_observer_gate_schema_version": ACTIVATION_OBSERVER_GATE_SCHEMA_VERSION,
        "activation_observer_gate_claim_classification": ACTIVATION_OBSERVER_GATE_CLAIM_CLASSIFICATION,
    }
    for key, expected in expected_sources.items():
        if sources.get(key) != expected:
            errors.append(f"invalid_{key}")
    family_schema = sources.get("family_scale_up_schema_version")
    family_claim = sources.get("family_scale_up_claim_classification")
    if family_schema is not None and family_schema != ACTIVATION_OBSERVER_FAMILY_SCHEMA_VERSION:
        errors.append("invalid_family_scale_up_schema_version")
    if family_claim is not None and family_claim != ACTIVATION_OBSERVER_FAMILY_CLAIM_CLASSIFICATION:
        errors.append("invalid_family_scale_up_claim_classification")
    validations = as_dict(report.get("source_validations"))
    for key in [
        "aligned_activation_comparison_valid",
        "aligned_training_comparison_valid",
        "aligned_training_sensitivity_valid",
        "activation_observer_gate_valid",
    ]:
        if validations.get(key) is not True:
            errors.append("source_report_validation_not_valid")
            break
    family_valid = validations.get("family_scale_up_valid")
    if family_valid is not None and family_valid is not True:
        errors.append("family_scale_up_validation_not_valid")
    summary = as_dict(report.get("readout_summary"))
    decision = summary.get("decision") or as_dict(report.get("decision_boundary")).get("decision")
    if decision not in ALLOWED_DECISIONS:
        errors.append("invalid_readout_decision")
    if as_dict(report.get("decision_boundary")).get("status") != "current_activation_observer_experiment_readout":
        errors.append("invalid_decision_boundary")
    if summary.get("activation_observer_gate_passed") is False and decision != "blocked_failed_activation_observer_gate":
        errors.append("failed_gate_without_blocking_decision")
    metric_readout = as_dict(report.get("metric_readout"))
    for required in ["aligned_baseline_vs_metadata_deltas", "training_gate", "training_runner_metrics", "runner_vs_simple_baseline_deltas"]:
        if required not in metric_readout:
            errors.append("missing_metric_readout")
            break
    interpretation = as_dict(report.get("scientific_interpretation"))
    if not as_list(interpretation.get("does_not_support")) or "SNO metric validity on model activations" not in as_list(interpretation.get("does_not_support")):
        errors.append("missing_non_claim_interpretation")
    limitations = "\n".join(str(item) for item in as_list(report.get("limitations"))).lower()
    for required_text in ["not benchmark evidence", "does not introduce a new experiment", "failed gates", "does not render raw", "does not validate sno"]:
        if required_text not in limitations:
            errors.append("missing_required_limitations")
    prohibited_keys = walk_for_prohibited_keys(report)
    combined = json.dumps(report, sort_keys=True).lower()
    prohibited_substrings = [text for text in PROHIBITED_RENDERED_SUBSTRINGS if text in combined]
    if prohibited_keys or prohibited_substrings:
        errors.append("prohibited_raw_payload_or_claim_marker_present")
    return {
        "schema_version": ACTIVATION_OBSERVER_READOUT_VALIDATION_SCHEMA_VERSION,
        "evidence_class": ACTIVATION_OBSERVER_READOUT_VALIDATION_EVIDENCE_CLASS,
        "claim_classification": ACTIVATION_OBSERVER_READOUT_VALIDATION_CLAIM_CLASSIFICATION,
        "valid": not errors,
        "errors": sorted(set(errors)),
        "decision": decision,
        "prohibited_key_paths": prohibited_keys,
        "prohibited_substrings_present": prohibited_substrings,
        "limitations": [
            "validates metadata-only activation observer scientific readout structure, source references, decision boundary, non-claim interpretation, and raw-payload exclusion only",
            "does not validate benchmark evidence, SNO, DSSM behavior, latent-state recovery, steering, or production readiness",
        ],
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build a metadata-only scientific readout for the current activation observer experiment.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--aligned-activation-comparison", type=Path, required=True)
    parser.add_argument("--aligned-training-comparison", type=Path, required=True)
    parser.add_argument("--aligned-training-sensitivity", type=Path, required=True)
    parser.add_argument("--activation-observer-gate", type=Path, required=True)
    parser.add_argument("--family-scale-up", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    assert_path_outside_repo(args.output, args.repo_root)
    report = build_activation_observer_scientific_readout(
        aligned_activation_comparison=load_json(args.aligned_activation_comparison),
        aligned_training_comparison=load_json(args.aligned_training_comparison),
        aligned_training_sensitivity=load_json(args.aligned_training_sensitivity),
        activation_observer_gate=load_json(args.activation_observer_gate),
        family_scale_up=None if args.family_scale_up is None else load_json(args.family_scale_up),
    )
    write_json(args.output, report)
    print(json.dumps(validate_activation_observer_scientific_readout(report), indent=2, sort_keys=True))


def validate_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate an activation observer scientific readout report.")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args(argv)
    emit_validation_result(validate_activation_observer_scientific_readout(load_json(args.report)))


if __name__ == "__main__":
    main()
