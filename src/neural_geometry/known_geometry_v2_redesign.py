from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable

from neural_geometry.artifact_io import canonical_json_sha256, load_json_object
from neural_geometry.cli_validation import emit_validation_result
from neural_geometry.known_geometry_analysis_spec import (
    ANALYSIS_SPEC_ID,
    ANALYSIS_SPEC_PATH,
    KNOWN_GEOMETRY_ANALYSIS_SPEC_CANONICAL_SHA256,
)
from neural_geometry.known_geometry_protocol import (
    KNOWN_GEOMETRY_PROTOCOL_CANONICAL_SHA256,
    KNOWN_GEOMETRY_PROTOCOL_ID,
)


V2_REDESIGN_SPEC_SCHEMA_VERSION = "sno.known_geometry_v2_redesign_spec.v1"
V2_REDESIGN_VALIDATION_SCHEMA_VERSION = (
    "sno.known_geometry_v2_redesign_spec_validation.v1"
)
V2_REDESIGN_SPEC_ID = "known_geometry_v2_redesign_spec_v1"
V2_REDESIGN_EVIDENCE_CLASS = "POST_FAILURE_REDESIGN_CONTRACT"
V2_REDESIGN_CLAIM_CLASSIFICATION = (
    "v2_redesign_contract_not_development_calibration_or_held_out_evidence"
)
V2_REDESIGN_SPEC_PATH = Path(
    "protocols/measurement_contracts/known_geometry_v2_redesign_spec_v1.json"
)
V1_PROTOCOL_PATH = Path(
    "protocols/measurement_contracts/known_geometry_measurement_protocol_v1.json"
)
V1_PRIMARY_EVALUATION_ID = "known_geometry_primary_evaluation_v1_ab82d17891ec4a22adae"
V1_PRIMARY_EVALUATION_CANONICAL_SHA256 = (
    "eb9e4c9ee4bdb5430523495e6b7ec492bb5b8642a507b813da0c7685059e5867"
)
V1_CALIBRATION_LOCK_ID = "known_geometry_calibration_lock_v1_21ef4ded8f86b3231e2f"
V1_CALIBRATION_LOCK_CANONICAL_SHA256 = (
    "e102fc874e34e9a521eec7abb2ddf5b58e34d3cceb4c036e203da8e5dd4ff9ff"
)
V2_REDESIGN_SPEC_CANONICAL_SHA256 = (
    "382ce9e64efc4d4310324ad8611ecc68e44ab5e4bdd11689d5424fe10751c02b"
)

PROHIBITED_V2_RESULT_OR_PAYLOAD_FIELDS = {
    "calibration_metric_records",
    "coordinates_2d",
    "development_metric_records",
    "development_results",
    "distance_matrix",
    "latent_truth",
    "observed_frame",
    "pairwise_distances",
    "primary_metric_records",
    "primary_results",
    "replication_metric_records",
    "replication_results",
    "scoring_target",
    "selected_scale",
    "selected_threshold",
    "v2_calibration_results",
    "v2_primary_results",
    "v2_replication_results",
}


def _iter_field_names(value: object) -> Iterable[str]:
    if isinstance(value, dict):
        for key, child in value.items():
            yield str(key)
            yield from _iter_field_names(child)
    elif isinstance(value, list | tuple):
        for child in value:
            yield from _iter_field_names(child)


def _seed_range(first: int, last: int) -> dict[str, int]:
    return {"first": first, "last": last, "count": last - first + 1}


def _seed_values(range_contract: dict[str, Any]) -> set[int]:
    first = range_contract.get("first")
    last = range_contract.get("last")
    count = range_contract.get("count")
    if (
        isinstance(first, bool)
        or not isinstance(first, int)
        or isinstance(last, bool)
        or not isinstance(last, int)
        or isinstance(count, bool)
        or not isinstance(count, int)
        or first <= 0
        or last < first
        or count != last - first + 1
    ):
        raise ValueError("invalid redesign seed range")
    return set(range(first, last + 1))


def _v1_seed_values(protocol: dict[str, Any]) -> set[int]:
    values: set[int] = set()
    roles = protocol.get("split_policy", {}).get("roles", [])
    if not isinstance(roles, list):
        raise ValueError("v1 protocol split roles are invalid")
    for role in roles:
        if not isinstance(role, dict) or not isinstance(role.get("seeds"), dict):
            raise ValueError("v1 protocol role seeds are invalid")
        for namespace_values in role["seeds"].values():
            if not isinstance(namespace_values, list) or any(
                isinstance(value, bool) or not isinstance(value, int)
                for value in namespace_values
            ):
                raise ValueError("v1 protocol seed namespace is invalid")
            values.update(namespace_values)
    return values


def build_known_geometry_v2_redesign_spec(
    *,
    v1_protocol: dict[str, Any],
    v1_analysis_spec: dict[str, Any],
) -> dict[str, Any]:
    if canonical_json_sha256(v1_protocol) != KNOWN_GEOMETRY_PROTOCOL_CANONICAL_SHA256:
        raise ValueError("redesign requires the frozen v1 protocol digest")
    if canonical_json_sha256(v1_analysis_spec) != (
        KNOWN_GEOMETRY_ANALYSIS_SPEC_CANONICAL_SHA256
    ):
        raise ValueError("redesign requires the frozen v1 analysis-spec digest")
    if v1_protocol.get("protocol_id") != KNOWN_GEOMETRY_PROTOCOL_ID:
        raise ValueError("redesign requires the frozen v1 protocol ID")
    if v1_analysis_spec.get("analysis_spec_id") != ANALYSIS_SPEC_ID:
        raise ValueError("redesign requires the frozen v1 analysis-spec ID")

    return {
        "schema_version": V2_REDESIGN_SPEC_SCHEMA_VERSION,
        "redesign_spec_id": V2_REDESIGN_SPEC_ID,
        "evidence_class": V2_REDESIGN_EVIDENCE_CLASS,
        "claim_classification": V2_REDESIGN_CLAIM_CLASSIFICATION,
        "scientific_claim_ready": False,
        "model_inference_required": False,
        "raw_payloads_required": False,
        "v1_source_bindings": {
            "protocol": {
                "protocol_id": KNOWN_GEOMETRY_PROTOCOL_ID,
                "canonical_sha256": canonical_json_sha256(v1_protocol),
            },
            "analysis_spec": {
                "analysis_spec_id": ANALYSIS_SPEC_ID,
                "canonical_sha256": canonical_json_sha256(v1_analysis_spec),
            },
            "calibration_lock": {
                "calibration_lock_id": V1_CALIBRATION_LOCK_ID,
                "canonical_sha256": V1_CALIBRATION_LOCK_CANONICAL_SHA256,
            },
            "primary_evaluation": {
                "primary_evaluation_id": V1_PRIMARY_EVALUATION_ID,
                "canonical_sha256": V1_PRIMARY_EVALUATION_CANONICAL_SHA256,
            },
        },
        "v1_failure_binding": {
            "outcome_status": "FAIL_CONTROLS",
            "failed_condition_id": "line_identity",
            "failed_latent_index": 0,
            "failed_expected_decision": "PRESERVE",
            "failed_actual_decision": "REJECT",
            "failed_PS_v1": 0.948257770161,
            "frozen_PS_v1_threshold": 0.956320231636,
            "threshold_excess_over_failed_preserving_score": 0.008062461475,
            "matched_decision_count": 11,
            "total_decision_count": 12,
            "replication_executed": False,
            "scale_or_threshold_refit": False,
        },
        "stage_scope": {
            "stage_id": "stage2f0_known_geometry_v2_redesign_contract",
            "contract_only": True,
            "development_payloads_read": False,
            "v1_calibration_payloads_read": False,
            "v1_primary_payloads_read": False,
            "v1_replication_payloads_read": False,
            "v2_calibration_authorized": False,
            "v2_primary_evaluation_authorized": False,
            "v2_replication_authorized": False,
            "numeric_scale_selected": False,
            "numeric_threshold_selected": False,
        },
        "evidence_use_policy": {
            "v1_primary_role": "consumed_postmortem_evidence_only",
            "v1_primary_reexecution": "forbidden",
            "v1_primary_metric_value_use_for_v2_selection": "forbidden",
            "v1_calibration_metric_value_use_for_v2_selection": "diagnostic_replay_only",
            "v1_replication_execution": "forbidden_after_failed_primary_gate",
            "complete_case_deletion": "forbidden",
            "threshold_or_scale_tuning_from_v1_primary": "forbidden",
        },
        "redesign_hypotheses": [
            {
                "hypothesis_id": "H2F0_1_zero_margin_threshold_rule",
                "status": "confirmed_contract_mechanism",
                "statement": (
                    "the v1 observed-score candidate set plus equality-preserves "
                    "semantics mechanically placed the passing threshold on the "
                    "minimum calibration preserving score with zero positive margin"
                ),
            },
            {
                "hypothesis_id": "H2F0_2_line_family_nuisance_sensitivity",
                "status": "plausible_not_confirmed",
                "statement": (
                    "fixed additive observation noise and missingness may produce "
                    "larger PS_v1 variation for shorter stochastic-line distances"
                ),
            },
        ],
        "research_question": (
            "can one global PS_v1 threshold retain a strictly positive two-sided "
            "decision margin across stochastic-line and stochastic-cycle development "
            "clusters under the declared nuisance grid"
        ),
        "development_support_plan": {
            "role": "V2_REDESIGN_DEVELOPMENT",
            "families": [
                "no_geometry",
                "stochastic_cycle",
                "stochastic_line",
                "stochastic_stratified",
            ],
            "condition_ids": [
                "cycle_axis_collapse",
                "cycle_identity",
                "line_identity",
                "line_point_collapse",
                "no_geometry_control",
                "stratified_out_of_recognition_library",
            ],
            "latent_cluster_count_per_family": 16,
            "matched_conditions_remain_with_latent_cluster": True,
            "v1_seed_reuse": "forbidden",
            "payload_generation_in_this_stage": False,
            "seed_namespaces": {
                "latent_generation": _seed_range(5001, 5016),
                "observation_noise": _seed_range(5101, 5116),
                "missingness": _seed_range(5201, 5216),
                "control_transform": _seed_range(5301, 5316),
            },
        },
        "reserved_v2_split_namespaces": {
            "CALIBRATION": {
                "latent_generation": _seed_range(6001, 6032),
                "observation_noise": _seed_range(6101, 6132),
                "missingness": _seed_range(6201, 6232),
                "control_transform": _seed_range(6301, 6332),
            },
            "PRIMARY_EVALUATION": {
                "latent_generation": _seed_range(7001, 7016),
                "observation_noise": _seed_range(7101, 7116),
                "missingness": _seed_range(7201, 7216),
                "control_transform": _seed_range(7301, 7316),
            },
            "REPLICATION": {
                "latent_generation": _seed_range(8001, 8016),
                "observation_noise": _seed_range(8101, 8116),
                "missingness": _seed_range(8201, 8216),
                "control_transform": _seed_range(8301, 8316),
            },
            "reservation_only": True,
            "payload_generation_authorized": False,
        },
        "sensitivity_design": {
            "observation_noise_amplitudes": [0.0, 0.0075, 0.015, 0.03],
            "missing_point_counts": [0, 2, 4],
            "scale_scope_candidates": [
                {
                    "scale_scope_id": "one_global_scale_across_pilot_families",
                    "eligibility": "v2_candidate",
                },
                {
                    "scale_scope_id": "one_scale_per_family",
                    "eligibility": "diagnostic_ablation_only",
                },
            ],
            "threshold_rule_candidates": [
                {
                    "threshold_rule_id": "observed_score_candidate_v1_replay",
                    "eligibility": "diagnostic_replay_only",
                    "rule": "v1_sorted_unique_scores_union_bounds",
                },
                {
                    "threshold_rule_id": "max_margin_midpoint_v2_candidate",
                    "eligibility": "v2_candidate",
                    "rule": (
                        "midpoint_of_maximum_reject_PS_v1_and_minimum_preserve_PS_v1 "
                        "when_strictly_separated"
                    ),
                },
            ],
            "primary_endpoint": "minimum_two_sided_class_margin",
            "secondary_endpoints": [
                "preserve_recall",
                "reject_recall",
                "balanced_accuracy",
                "out_of_library_abstention_rate",
                "family_specific_minimum_margin",
            ],
            "minimum_two_sided_class_margin": (
                "min(minimum_preserve_PS_v1_minus_threshold,"
                "threshold_minus_maximum_reject_PS_v1)"
            ),
            "selection_support": "V2_REDESIGN_DEVELOPMENT_only",
            "v1_primary_feedback": "forbidden",
            "condition_specific_thresholds": "forbidden",
        },
        "decision_gate": {
            "next_authorized_artifact": (
                "outside_git_v2_development_sensitivity_execution_plan"
            ),
            "development_execution_not_authorized_by_this_contract": True,
            "advance_to_v2_preregistration_only_if": [
                "all_development_nuisance_cells_satisfy_exact_control_decisions",
                "minimum_two_sided_class_margin_is_strictly_positive_in_every_cell",
                "global_threshold_candidate_selected_without_v1_primary_feedback",
                "rank_only_endpoint_remains_unexecuted_without_its_own_frozen_numeric_contract",
            ],
            "stop_conditions": [
                "no_strict_class_separation_in_any_development_nuisance_cell",
                "global_threshold_requires_condition_or_family_label_at_decision_time",
                "target_or_truth_reaches_observer_adapter",
                "any_v1_or_reserved_v2_seed_namespace_overlap",
                "any_v1_primary_metric_value_used_for_candidate_selection",
            ],
            "failed_gate_action": "stop_global_threshold_v2_path_and_preserve_outputs",
        },
        "artifact_policy": {
            "committed_spec_contains_v2_results": False,
            "generated_payload_location": "outside_git",
            "persisted_development_package": "digest_and_summary_only",
            "raw_coordinates_or_observed_frames_persisted": False,
            "failure_preservation": "required",
        },
        "limitations": [
            "contract-only post-failure redesign; no development, calibration, primary, or replication payload is generated",
            "the v1 primary failure is bound for postmortem lineage and is forbidden selection input",
            "the sensitivity grid and max-margin rule are design candidates, not validated estimators",
            "passing this contract does not authorize v2 development execution, calibration, held-out evaluation, model inference, or scientific claims",
        ],
    }


def validate_known_geometry_v2_redesign_spec(
    payload: dict[str, Any],
    *,
    v1_protocol: dict[str, Any],
    v1_analysis_spec: dict[str, Any],
) -> dict[str, Any]:
    errors: list[str] = []
    try:
        expected = build_known_geometry_v2_redesign_spec(
            v1_protocol=v1_protocol,
            v1_analysis_spec=v1_analysis_spec,
        )
    except (KeyError, TypeError, ValueError) as error:
        expected = None
        errors.append(f"upstream_binding_error:{type(error).__name__}")

    if payload.get("schema_version") != V2_REDESIGN_SPEC_SCHEMA_VERSION:
        errors.append("invalid_v2_redesign_schema_version")
    if payload.get("redesign_spec_id") != V2_REDESIGN_SPEC_ID:
        errors.append("invalid_v2_redesign_spec_id")
    if payload.get("evidence_class") != V2_REDESIGN_EVIDENCE_CLASS:
        errors.append("invalid_v2_redesign_evidence_class")
    if payload.get("claim_classification") != V2_REDESIGN_CLAIM_CLASSIFICATION:
        errors.append("invalid_v2_redesign_claim_classification")
    if payload.get("scientific_claim_ready") is not False:
        errors.append("scientific_claim_ready_must_be_false")
    if payload.get("model_inference_required") is not False:
        errors.append("model_inference_must_not_be_required")
    if payload.get("raw_payloads_required") is not False:
        errors.append("raw_payloads_must_not_be_required")

    stage_scope = payload.get("stage_scope")
    false_stage_fields = (
        "development_payloads_read",
        "v1_calibration_payloads_read",
        "v1_primary_payloads_read",
        "v1_replication_payloads_read",
        "v2_calibration_authorized",
        "v2_primary_evaluation_authorized",
        "v2_replication_authorized",
        "numeric_scale_selected",
        "numeric_threshold_selected",
    )
    if (
        not isinstance(stage_scope, dict)
        or stage_scope.get("contract_only") is not True
        or any(stage_scope.get(field) is not False for field in false_stage_fields)
    ):
        errors.append("stage2f0_must_remain_contract_only_and_payload_free")

    evidence_use = payload.get("evidence_use_policy")
    if (
        not isinstance(evidence_use, dict)
        or evidence_use.get("v1_primary_reexecution") != "forbidden"
        or evidence_use.get("v1_primary_metric_value_use_for_v2_selection")
        != "forbidden"
        or evidence_use.get("threshold_or_scale_tuning_from_v1_primary")
        != "forbidden"
    ):
        errors.append("v1_primary_quarantine_policy_mismatch")

    try:
        v1_seeds = _v1_seed_values(v1_protocol)
        development = payload["development_support_plan"]["seed_namespaces"]
        development_seeds: set[int] = set()
        for namespace in (
            "latent_generation",
            "observation_noise",
            "missingness",
            "control_transform",
        ):
            values = _seed_values(development[namespace])
            if development_seeds.intersection(values):
                errors.append("development_seed_namespaces_overlap")
            development_seeds.update(values)
        reserved = payload["reserved_v2_split_namespaces"]
        reserved_seeds: set[int] = set()
        for role in ("CALIBRATION", "PRIMARY_EVALUATION", "REPLICATION"):
            for namespace in (
                "latent_generation",
                "observation_noise",
                "missingness",
                "control_transform",
            ):
                values = _seed_values(reserved[role][namespace])
                if reserved_seeds.intersection(values):
                    errors.append("reserved_v2_split_namespaces_overlap")
                reserved_seeds.update(values)
        if v1_seeds.intersection(development_seeds | reserved_seeds):
            errors.append("v1_and_v2_seed_namespaces_overlap")
        if development_seeds.intersection(reserved_seeds):
            errors.append("development_and_reserved_v2_seed_namespaces_overlap")
    except (KeyError, TypeError, ValueError):
        errors.append("invalid_v2_seed_namespace_contract")

    prohibited = sorted(
        PROHIBITED_V2_RESULT_OR_PAYLOAD_FIELDS.intersection(_iter_field_names(payload))
    )
    if prohibited:
        errors.append("v2_redesign_spec_contains_result_or_payload_fields")

    actual_sha256 = canonical_json_sha256(payload)
    builder_sha256 = canonical_json_sha256(expected) if expected is not None else None
    if expected is not None and actual_sha256 != builder_sha256:
        errors.append("v2_redesign_spec_does_not_match_frozen_contract")
    if builder_sha256 != V2_REDESIGN_SPEC_CANONICAL_SHA256:
        errors.append("frozen_v2_redesign_builder_sha256_mismatch")
    if actual_sha256 != V2_REDESIGN_SPEC_CANONICAL_SHA256:
        errors.append("v2_redesign_spec_canonical_sha256_mismatch")

    return {
        "schema_version": V2_REDESIGN_VALIDATION_SCHEMA_VERSION,
        "evidence_class": "POST_FAILURE_REDESIGN_CONTRACT_VALIDATION",
        "claim_classification": (
            "v2_redesign_validation_not_development_calibration_or_held_out_evidence"
        ),
        "valid": not errors,
        "errors": sorted(set(errors)),
        "redesign_spec_id": payload.get("redesign_spec_id"),
        "expected_redesign_spec_sha256": V2_REDESIGN_SPEC_CANONICAL_SHA256,
        "builder_redesign_spec_sha256": builder_sha256,
        "actual_redesign_spec_sha256": actual_sha256,
        "v1_primary_evaluation_id": V1_PRIMARY_EVALUATION_ID,
        "v1_primary_reexecuted": False,
        "v1_primary_payloads_read": False,
        "v1_replication_executed": False,
        "development_payloads_read": False,
        "v2_calibration_authorized": False,
        "v2_primary_evaluation_authorized": False,
        "v2_replication_authorized": False,
        "model_inference_used": False,
        "scientific_claim_ready": False,
        "next_authorized_artifact": (
            payload.get("decision_gate", {}).get("next_authorized_artifact")
            if isinstance(payload.get("decision_gate"), dict)
            else None
        ),
        "limitations": [
            "validates a payload-free post-failure redesign contract only",
            "does not regenerate v1 support or execute v2 development, calibration, primary, or replication payloads",
        ],
    }


def _resolve(repo_root: Path, path: Path) -> Path:
    return path.resolve() if path.is_absolute() else (repo_root / path).resolve()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Validate the Stage 2F0 known-geometry v2 redesign contract."
    )
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--redesign-spec", type=Path, default=V2_REDESIGN_SPEC_PATH)
    parser.add_argument("--v1-protocol", type=Path, default=V1_PROTOCOL_PATH)
    parser.add_argument("--v1-analysis-spec", type=Path, default=ANALYSIS_SPEC_PATH)
    args = parser.parse_args(argv)
    repo_root = args.repo_root.resolve()
    try:
        payload = load_json_object(_resolve(repo_root, args.redesign_spec))
        v1_protocol = load_json_object(_resolve(repo_root, args.v1_protocol))
        v1_analysis_spec = load_json_object(_resolve(repo_root, args.v1_analysis_spec))
        validation = validate_known_geometry_v2_redesign_spec(
            payload,
            v1_protocol=v1_protocol,
            v1_analysis_spec=v1_analysis_spec,
        )
    except (OSError, RuntimeError, TypeError, ValueError, json.JSONDecodeError) as error:
        validation = {
            "schema_version": V2_REDESIGN_VALIDATION_SCHEMA_VERSION,
            "evidence_class": "POST_FAILURE_REDESIGN_CONTRACT_VALIDATION",
            "claim_classification": (
                "v2_redesign_validation_not_development_calibration_or_held_out_evidence"
            ),
            "valid": False,
            "errors": [f"v2_redesign_input_error:{type(error).__name__}:{error}"],
            "v1_primary_reexecuted": False,
            "v1_primary_payloads_read": False,
            "v1_replication_executed": False,
            "development_payloads_read": False,
            "v2_calibration_authorized": False,
            "v2_primary_evaluation_authorized": False,
            "v2_replication_authorized": False,
            "scientific_claim_ready": False,
        }
    emit_validation_result(validation)


if __name__ == "__main__":
    main()
