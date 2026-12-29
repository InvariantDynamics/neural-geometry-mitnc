from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from neural_geometry.cli_validation import emit_validation_result
from neural_geometry.cyclic_benchmark_gates import load_json, write_json
from neural_geometry.cyclic_tomography_atlas import PROHIBITED_RENDERED_SUBSTRINGS
from neural_geometry.signature_fidelity_mfkan_replay import (
    MFKAN_REPLAY_CLAIM_CLASSIFICATION,
    MFKAN_REPLAY_SCHEMA_VERSION,
    MFKAN_REPLAY_SENSITIVITY_CLAIM_CLASSIFICATION,
    MFKAN_REPLAY_SENSITIVITY_SCHEMA_VERSION,
    validate_mfkan_replay_sensitivity_summary,
    validate_mfkan_replay_summary,
)
from neural_geometry.signature_fidelity_mfkan_training_comparison import (
    MFKAN_TRAINING_COMPARISON_CLAIM_CLASSIFICATION,
    MFKAN_TRAINING_COMPARISON_SCHEMA_VERSION,
    validate_mfkan_training_comparison,
)
from neural_geometry.signature_fidelity_surrogate_comparison import walk_for_prohibited_keys
from neural_geometry.smoke_gpt2 import assert_path_outside_repo, utc_timestamp


MFKAN_READOUT_SCHEMA_VERSION = "sno.signature_fidelity_mfkan_readout.v0"
MFKAN_READOUT_EVIDENCE_CLASS = "SIGNATURE_FIDELITY_MFKAN_CURRENT_EXPERIMENT_READOUT_DIAGNOSTIC"
MFKAN_READOUT_CLAIM_CLASSIFICATION = "metadata_mfkan_current_experiment_readout_not_benchmark_claim"
MFKAN_READOUT_VALIDATION_SCHEMA_VERSION = "sno.signature_fidelity_mfkan_readout_validation.v0"
MFKAN_READOUT_VALIDATION_EVIDENCE_CLASS = "SIGNATURE_FIDELITY_MFKAN_CURRENT_EXPERIMENT_READOUT_VALIDATION"
MFKAN_READOUT_VALIDATION_CLAIM_CLASSIFICATION = "metadata_mfkan_current_experiment_readout_validation_not_benchmark_claim"

ALLOWED_DECISIONS = {
    "blocked_invalid_source_report",
    "redesign_features_or_labels_before_mfkan",
    "simplify_to_baselines_before_mfkan",
    "continue_metadata_mfkan_with_caution",
    "ready_to_compare_against_activation_observer_readout",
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


def accuracy(metrics: dict[str, Any]) -> float | None:
    value = metrics.get("accuracy")
    return float(value) if isinstance(value, int | float) else None


def brier(metrics: dict[str, Any]) -> float | None:
    value = metrics.get("multiclass_brier_score")
    return float(value) if isinstance(value, int | float) else None


def metric_delta(candidate: dict[str, Any], baseline: dict[str, Any]) -> dict[str, float | None]:
    candidate_accuracy = accuracy(candidate)
    baseline_accuracy = accuracy(baseline)
    candidate_brier = brier(candidate)
    baseline_brier = brier(baseline)
    return {
        "accuracy_delta": None if candidate_accuracy is None or baseline_accuracy is None else candidate_accuracy - baseline_accuracy,
        "brier_delta": None if candidate_brier is None or baseline_brier is None else candidate_brier - baseline_brier,
    }


def decision_for(*, source_valid: bool, training_gate_passed: bool, replay_gate_passed: bool, sensitivity_passed: bool, sensitivity_status_counts: dict[str, Any], mlp: dict[str, Any], centroid: dict[str, Any], metadata_ridge: dict[str, Any]) -> str:
    if not source_valid:
        return "blocked_invalid_source_report"
    if not training_gate_passed or not replay_gate_passed:
        return "redesign_features_or_labels_before_mfkan"
    if not sensitivity_passed:
        return "simplify_to_baselines_before_mfkan"
    mlp_accuracy = accuracy(mlp)
    best_simple = max(value for value in [accuracy(centroid), accuracy(metadata_ridge)] if value is not None) if any(value is not None for value in [accuracy(centroid), accuracy(metadata_ridge)]) else None
    if mlp_accuracy is None or best_simple is None or mlp_accuracy <= best_simple:
        return "simplify_to_baselines_before_mfkan"
    if set(sensitivity_status_counts) == {"pass_diagnostic_gate"}:
        return "ready_to_compare_against_activation_observer_readout"
    return "continue_metadata_mfkan_with_caution"


def build_mfkan_current_experiment_readout(*, training_comparison: dict[str, Any], replay_summary: dict[str, Any], replay_sensitivity: dict[str, Any]) -> dict[str, Any]:
    training_validation = validate_mfkan_training_comparison(training_comparison)
    replay_validation = validate_mfkan_replay_summary(replay_summary)
    sensitivity_validation = validate_mfkan_replay_sensitivity_summary(replay_sensitivity)
    source_valid = bool(training_validation.get("valid") and replay_validation.get("valid") and sensitivity_validation.get("valid"))

    training_gate = as_dict(training_comparison.get("gate"))
    replay_gate = as_dict(replay_summary.get("gate"))
    sensitivity_counts = as_dict(replay_sensitivity.get("gate_status_counts"))
    candidates = {
        "scalar_threshold": candidate_metrics(training_comparison, "scalar_threshold"),
        "nearest_centroid_metadata": candidate_metrics(training_comparison, "nearest_centroid_metadata"),
        "mfkan_metadata_basis_ridge_v0": candidate_metrics(training_comparison, "mfkan_metadata_basis_ridge_v0"),
        "mfkan_point_field_basis_ridge_v0": candidate_metrics(training_comparison, "mfkan_point_field_basis_ridge_v0"),
        "mfkan_basis_torch_mlp_v0": candidate_metrics(training_comparison, "mfkan_basis_torch_mlp_v0"),
    }
    mlp = candidates["mfkan_basis_torch_mlp_v0"]
    centroid = candidates["nearest_centroid_metadata"]
    metadata_ridge = candidates["mfkan_metadata_basis_ridge_v0"]
    decision = decision_for(
        source_valid=source_valid,
        training_gate_passed=training_gate.get("passed") is True,
        replay_gate_passed=replay_gate.get("passed") is True,
        sensitivity_passed=replay_sensitivity.get("passed") is True,
        sensitivity_status_counts=sensitivity_counts,
        mlp=mlp,
        centroid=centroid,
        metadata_ridge=metadata_ridge,
    )

    return {
        "schema_version": MFKAN_READOUT_SCHEMA_VERSION,
        "created_at": utc_timestamp(),
        "evidence_class": MFKAN_READOUT_EVIDENCE_CLASS,
        "claim_classification": MFKAN_READOUT_CLAIM_CLASSIFICATION,
        "experiment_question": "Does the metadata MFKAN-style diagnostic observer add usable signal beyond simple metadata baselines under grouped splits, shuffled-label controls, and replay sensitivity?",
        "source_reports": {
            "training_comparison_schema_version": training_comparison.get("schema_version"),
            "training_comparison_claim_classification": training_comparison.get("claim_classification"),
            "replay_summary_schema_version": replay_summary.get("schema_version"),
            "replay_summary_claim_classification": replay_summary.get("claim_classification"),
            "replay_sensitivity_schema_version": replay_sensitivity.get("schema_version"),
            "replay_sensitivity_claim_classification": replay_sensitivity.get("claim_classification"),
        },
        "source_validations": {
            "training_comparison_valid": bool(training_validation.get("valid")),
            "replay_summary_valid": bool(replay_validation.get("valid")),
            "replay_sensitivity_valid": bool(sensitivity_validation.get("valid")),
            "errors": {
                "training_comparison": training_validation.get("errors", []),
                "replay_summary": replay_validation.get("errors", []),
                "replay_sensitivity": sensitivity_validation.get("errors", []),
            },
        },
        "readout_summary": {
            "decision": decision,
            "source_valid": source_valid,
            "training_gate_status": training_gate.get("status"),
            "training_gate_passed": training_gate.get("passed"),
            "training_failed_conditions": training_gate.get("failed_conditions", []),
            "replay_gate_status": replay_gate.get("status"),
            "replay_gate_passed": replay_gate.get("passed"),
            "sensitivity_passed": replay_sensitivity.get("passed"),
            "sensitivity_condition_count": replay_sensitivity.get("condition_count"),
            "sensitivity_gate_status_counts": sensitivity_counts,
        },
        "metric_readout": {
            "candidates": candidates,
            "mlp_vs_nearest_centroid": metric_delta(mlp, centroid),
            "mlp_vs_metadata_ridge": metric_delta(mlp, metadata_ridge),
            "mlp_vs_point_field_ridge": metric_delta(mlp, candidates["mfkan_point_field_basis_ridge_v0"]),
            "replay_candidate_metrics": as_dict(replay_summary.get("candidate_metrics")),
            "replay_deltas": as_dict(replay_summary.get("deltas")),
        },
        "scientific_interpretation": {
            "supports": [
                "a metadata-only diagnostic assessment of the current MFKAN-style observer path",
                "a decision about whether to continue, simplify to baselines, or redesign features/labels before further MFKAN work",
            ],
            "does_not_support": [
                "actual MFKAN architecture validation",
                "activation geometry evidence",
                "SNO metric validity",
                "true latent-state recovery",
                "topology recovery",
                "DSSM truth",
                "behavior alignment",
                "steering or production readiness",
            ],
            "next_step_policy": "If the readout blocks or recommends simplification, do not add MFKAN complexity; inspect labels, grouped splits, feature families, and simple baselines. Only compare against activation-observer readouts after training/replay gates and sensitivity are stable.",
        },
        "decision_boundary": {
            "status": "current_metadata_mfkan_experiment_readout",
            "decision": decision,
            "claim_boundary": "metadata-only MFKAN-style experiment readout; does not run inference, train new observers, inspect raw payloads, validate actual MFKAN architecture, or upgrade benchmark/SNO claims",
        },
        "limitations": [
            "metadata MFKAN-style current experiment readout; not benchmark evidence",
            "summarizes existing MFKAN-style reports and replay sensitivity only; does not introduce a new experiment or architecture",
            "targets are OSTR-derived diagnostic signature/fidelity labels, not true latent geometry labels",
            "small row counts and grouped split scarcity can make gate status unstable and overfit-prone",
            "failed gates and replay instability are valid scientific outcomes and must remain visible",
            "does not render raw rows, raw feature vectors, tensors, activations, logits, prompts, model outputs, behavior rows, metric arrays, W&B internals, model weights, or raw payloads",
            "does not validate SNO, topology recovery, DSSM behavior, latent-state recovery, behavior alignment, steering, or production readiness",
        ],
    }


def validate_mfkan_current_experiment_readout(report: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    if report.get("schema_version") != MFKAN_READOUT_SCHEMA_VERSION:
        errors.append("invalid_schema_version")
    if report.get("evidence_class") != MFKAN_READOUT_EVIDENCE_CLASS:
        errors.append("invalid_evidence_class")
    if report.get("claim_classification") != MFKAN_READOUT_CLAIM_CLASSIFICATION:
        errors.append("invalid_claim_classification")
    sources = as_dict(report.get("source_reports"))
    expected_sources = {
        "training_comparison_schema_version": MFKAN_TRAINING_COMPARISON_SCHEMA_VERSION,
        "training_comparison_claim_classification": MFKAN_TRAINING_COMPARISON_CLAIM_CLASSIFICATION,
        "replay_summary_schema_version": MFKAN_REPLAY_SCHEMA_VERSION,
        "replay_summary_claim_classification": MFKAN_REPLAY_CLAIM_CLASSIFICATION,
        "replay_sensitivity_schema_version": MFKAN_REPLAY_SENSITIVITY_SCHEMA_VERSION,
        "replay_sensitivity_claim_classification": MFKAN_REPLAY_SENSITIVITY_CLAIM_CLASSIFICATION,
    }
    for key, expected in expected_sources.items():
        if sources.get(key) != expected:
            errors.append(f"invalid_{key}")
    validations = as_dict(report.get("source_validations"))
    if any(validations.get(key) is not True for key in ["training_comparison_valid", "replay_summary_valid", "replay_sensitivity_valid"]):
        errors.append("source_report_validation_not_valid")
    decision = as_dict(report.get("readout_summary")).get("decision") or as_dict(report.get("decision_boundary")).get("decision")
    if decision not in ALLOWED_DECISIONS:
        errors.append("invalid_readout_decision")
    if as_dict(report.get("decision_boundary")).get("status") != "current_metadata_mfkan_experiment_readout":
        errors.append("invalid_decision_boundary")
    metrics = as_dict(report.get("metric_readout"))
    candidates = as_dict(metrics.get("candidates"))
    required_candidates = {"scalar_threshold", "nearest_centroid_metadata", "mfkan_metadata_basis_ridge_v0", "mfkan_point_field_basis_ridge_v0", "mfkan_basis_torch_mlp_v0"}
    if required_candidates - set(candidates):
        errors.append("missing_required_candidate_metrics")
    interpretation = as_dict(report.get("scientific_interpretation"))
    if "actual MFKAN architecture validation" not in as_list(interpretation.get("does_not_support")):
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
        "schema_version": MFKAN_READOUT_VALIDATION_SCHEMA_VERSION,
        "evidence_class": MFKAN_READOUT_VALIDATION_EVIDENCE_CLASS,
        "claim_classification": MFKAN_READOUT_VALIDATION_CLAIM_CLASSIFICATION,
        "valid": not errors,
        "errors": sorted(set(errors)),
        "decision": decision,
        "prohibited_key_paths": prohibited_keys,
        "prohibited_substrings_present": prohibited_substrings,
        "limitations": [
            "validates metadata-only MFKAN current-experiment readout structure, source references, decision boundary, non-claim interpretation, and raw-payload exclusion only",
            "does not validate benchmark evidence, actual MFKAN architecture, SNO, DSSM behavior, latent-state recovery, steering, or production readiness",
        ],
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build a metadata-only readout for the current MFKAN-style experiment.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--training-comparison", type=Path, required=True)
    parser.add_argument("--replay-summary", type=Path, required=True)
    parser.add_argument("--replay-sensitivity", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    assert_path_outside_repo(args.output, args.repo_root)
    report = build_mfkan_current_experiment_readout(
        training_comparison=load_json(args.training_comparison),
        replay_summary=load_json(args.replay_summary),
        replay_sensitivity=load_json(args.replay_sensitivity),
    )
    write_json(args.output, report)
    print(json.dumps(validate_mfkan_current_experiment_readout(report), indent=2, sort_keys=True))


def validate_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate a metadata-only MFKAN current-experiment readout.")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args(argv)
    emit_validation_result(validate_mfkan_current_experiment_readout(load_json(args.report)))


if __name__ == "__main__":
    main()
