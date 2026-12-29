from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable

from neural_geometry.artifact_io import canonical_json_sha256, load_json_object
from neural_geometry.cli_validation import emit_validation_result
from neural_geometry.known_geometry_stage2g_generator import (
    GENERATOR_SPEC_CANONICAL_SHA256,
    GENERATOR_SPEC_ID,
    GENERATOR_SPEC_PATH,
    validate_stage2g_generator_spec,
)
from neural_geometry.known_geometry_stage2g_preregistration import (
    STAGE2G_SPEC_CANONICAL_SHA256,
    STAGE2G_SPEC_ID,
)


ANALYSIS_SCHEMA_VERSION = "sno.known_geometry_stage2g_premeasurement_analysis_spec.v1"
ANALYSIS_VALIDATION_SCHEMA_VERSION = (
    "sno.known_geometry_stage2g_premeasurement_analysis_spec_validation.v1"
)
ANALYSIS_SPEC_ID = "known_geometry_stage2g_premeasurement_analysis_spec_v1"
ANALYSIS_EVIDENCE_CLASS = "PREMEASUREMENT_ANALYSIS_SPECIFICATION"
ANALYSIS_CLAIM_CLASSIFICATION = (
    "stage2g_analysis_spec_not_measurement_model_or_scientific_evidence"
)
ANALYSIS_SPEC_PATH = Path(
    "protocols/measurement_contracts/known_geometry_stage2g_premeasurement_analysis_spec_v1.json"
)
PREREGISTRATION_PATH = Path(
    "protocols/measurement_contracts/known_geometry_stage2g_model_entry_preregistration_v1.json"
)
ANALYSIS_SPEC_CANONICAL_SHA256 = (
    "29629b3095454976a04f5c961543375ea9f41d0db5fadccfd80a401ac4e459de"
)

PROHIBITED_RESULT_OR_PAYLOAD_FIELDS = {
    "activation",
    "calibration_result",
    "case_rows",
    "coordinates",
    "hidden_state",
    "logit",
    "metric_value",
    "model_key",
    "primary_result",
    "raw_payload",
    "replication_result",
    "selected_LGD_v1_radius",
    "selected_PS_v1_scale",
    "selected_PS_v1_threshold",
    "selected_topology_adapter_parameter",
}


def _iter_field_names(value: object) -> Iterable[str]:
    if isinstance(value, dict):
        for key, child in value.items():
            yield str(key)
            yield from _iter_field_names(child)
    elif isinstance(value, list):
        for child in value:
            yield from _iter_field_names(child)


def _validate_upstream(
    *, preregistration: dict[str, Any], generator_spec: dict[str, Any]
) -> None:
    if preregistration.get("preregistration_spec_id") != STAGE2G_SPEC_ID:
        raise ValueError("unexpected Stage 2G preregistration ID")
    if canonical_json_sha256(preregistration) != STAGE2G_SPEC_CANONICAL_SHA256:
        raise ValueError("Stage 2G preregistration digest does not match the frozen contract")
    generator_validation = validate_stage2g_generator_spec(
        generator_spec, preregistration=preregistration
    )
    if generator_validation["valid"] is not True:
        raise ValueError("Stage 2G generator contract does not validate")
    if canonical_json_sha256(generator_spec) != GENERATOR_SPEC_CANONICAL_SHA256:
        raise ValueError("Stage 2G generator digest does not match the frozen contract")


def build_stage2g_analysis_spec(
    *, preregistration: dict[str, Any], generator_spec: dict[str, Any]
) -> dict[str, Any]:
    _validate_upstream(preregistration=preregistration, generator_spec=generator_spec)
    uncertainty = preregistration["held_out_gate_contract"]["uncertainty"]
    return {
        "schema_version": ANALYSIS_SCHEMA_VERSION,
        "analysis_spec_id": ANALYSIS_SPEC_ID,
        "evidence_class": ANALYSIS_EVIDENCE_CLASS,
        "claim_classification": ANALYSIS_CLAIM_CLASSIFICATION,
        "scientific_claim_ready": False,
        "upstream_bindings": {
            "preregistration": {
                "preregistration_spec_id": STAGE2G_SPEC_ID,
                "canonical_sha256": STAGE2G_SPEC_CANONICAL_SHA256,
            },
            "generator": {
                "generator_spec_id": GENERATOR_SPEC_ID,
                "canonical_sha256": GENERATOR_SPEC_CANONICAL_SHA256,
            },
        },
        "analysis_population": {
            "role_order": [
                "METRIC_TRAINING",
                "CALIBRATION",
                "PRIMARY_EVALUATION",
                "REPLICATION",
            ],
            "role_reuse": "forbidden",
            "cross_role_seed_or_case_overlap": "fail_closed",
            "latent_cluster_unit": "family_id_plus_latent_fixture_instance_seed",
            "matched_conditions_remain_with_cluster": True,
            "primary_and_replication_pooling": "forbidden",
            "out_of_library_excluded_before_metric_application": True,
        },
        "parameter_estimation": {
            "PS_v1_scale": {
                "support_role": "METRIC_TRAINING",
                "estimator": "formal_calibration_scale_v1_least_squares_through_origin",
                "eligible_frame_ids": ["identity"],
                "scope": "one_global_scale_across_recognition_families_and_nuisance_cells",
                "formal_metric_protocol_binding": "sno_formal_metrics_v1_reference_contract",
                "zero_or_nonfinite_support": "fail_closed",
                "held_out_feedback": "forbidden",
            },
            "PS_v1_threshold": {
                "support_role": "CALIBRATION",
                "candidate_rule": "sorted_unique_finite_PS_v1_values_and_adjacent_midpoints_union_closed_bounds_zero_and_one",
                "objective_order": [
                    "maximize_minimum_family_balanced_accuracy",
                    "maximize_global_balanced_accuracy",
                    "maximize_minimum_two_sided_class_margin",
                    "choose_lowest_candidate",
                ],
                "binary_rule": "PRESERVE_if_PS_v1_greater_than_or_equal_to_lock_else_REJECT",
                "scope": "one_global_threshold_across_recognition_families_frames_and_nuisance_cells",
                "eligible_decisions": ["PRESERVE", "REJECT"],
                "out_of_library_excluded_before_metric_application": True,
                "held_out_feedback": "forbidden",
            },
            "LGD_v1_local_radius": {
                "support_role": "METRIC_TRAINING",
                "estimator": "type_7_quantile_of_strictly_positive_finite_intrinsic_pairwise_distances",
                "quantile_probability": 0.25,
                "eligible_frame_ids": ["identity"],
                "scope": "one_global_radius_across_recognition_families_and_nuisance_cells",
                "minimum_local_pair_count_per_case": 1,
                "zero_empty_or_nonfinite_support": "fail_closed",
                "held_out_feedback": "forbidden",
            },
            "topology_adapter_parameter": {
                "candidate_construction_role": "METRIC_TRAINING",
                "candidate_rule": "sorted_unique_type_7_quantiles_of_positive_finite_identity_observer_distances_at_0_05_through_0_95",
                "candidate_construction_frame_ids": ["identity"],
                "selection_role": "CALIBRATION",
                "selection_frame_ids": [
                    "identity",
                    "coordinate_permutation",
                    "seeded_gaussian_random_projection",
                ],
                "objective_order": [
                    "maximize_minimum_topology_class_accuracy",
                    "maximize_macro_topology_class_accuracy",
                    "minimize_mean_edge_density",
                    "choose_lowest_candidate",
                ],
                "scope": "one_global_threshold_graph_parameter",
                "required_topology_classes": ["path_graph", "cycle_graph", "tree_graph"],
                "adapter_input_rule": "present_point_observer_distances_only_graph_edges_are_audit_metadata",
                "classification_rule": "connected_threshold_graph_signature_exactly_matches_path_cycle_or_nonpath_tree",
                "held_out_feedback": "forbidden",
            },
            "parameter_lock": {
                "all_four_parameters_required_before_primary": True,
                "metric_training_lock_fields": [
                    "selected_PS_v1_scale",
                    "selected_LGD_v1_local_radius",
                    "topology_adapter_candidate_values",
                ],
                "calibration_lock_fields": [
                    "selected_PS_v1_threshold",
                    "selected_topology_adapter_parameter",
                ],
                "canonical_digest_required": True,
                "numeric_parameters_present_in_this_spec": False,
                "post_lock_refit": "forbidden",
            },
        },
        "endpoint_semantics": {
            "PS_v1": {
                "direction": "higher_is_better",
                "role": "primary_distance_preservation_endpoint",
            },
            "PSE_v1": {
                "direction": "lower_is_better",
                "role": "companion_distance_error_endpoint",
            },
            "LGD_v1": {
                "direction": "lower_is_better",
                "role": "local_geodesic_endpoint",
            },
            "threshold_graph_signature_stage2g_v1": {
                "direction": "exact_topology_class_match",
                "role": "topology_endpoint",
            },
            "SO_v1": {
                "role": "audit_only",
                "gate_authority": False,
                "requires_all_bound_components_valid": True,
            },
        },
        "expected_condition_decisions": {
            "identity": "PRESERVE",
            "coordinate_permutation": "PRESERVE",
            "seeded_gaussian_random_projection": "PRESERVE_WITH_ORDERING_GATE",
            "edge_rewiring": "REJECT",
            "degree_preserving_rewiring": "REJECT",
            "collapse_to_point": "REJECT",
            "seeded_distance_permutation": "REJECT",
            "stochastic_grid_out_of_recognition_library": "ABSTAIN_BEFORE_METRIC_APPLICATION",
        },
        "comparison_rules": {
            "identity_coordinate_permutation": {
                "PS_v1_PSE_v1_LGD_v1_rule": "exact_equality_after_ten_decimal_rounding",
                "topology_rule": "same_expected_class",
                "failure_policy": "fail_gate",
            },
            "projection_stability": {
                "cluster_pairing": "same_family_latent_seed_and_nuisance_cell",
                "PS_v1_rule": "projection_minus_each_destructive_control",
                "PSE_v1_rule": "each_destructive_control_minus_projection",
                "LGD_v1_rule": "each_destructive_control_minus_projection",
                "topology_rule": "projection_classification_matches_family_class",
                "required_interval_rule": "cluster_bootstrap_lower_bound_strictly_greater_than_zero",
            },
            "preserving_destructive_ordering": {
                "cluster_pairing": "same_family_latent_seed_and_nuisance_cell",
                "PS_v1_rule": "minimum_preserving_minus_maximum_destructive",
                "PSE_v1_rule": "minimum_destructive_minus_maximum_preserving",
                "LGD_v1_rule": "minimum_destructive_minus_maximum_preserving",
                "required_interval_rule": "cluster_bootstrap_lower_bound_strictly_greater_than_zero",
            },
            "no_geometry": {
                "decision": "REJECT",
                "required_rate": 1.0,
            },
            "out_of_library": {
                "decision": "ABSTAIN",
                "decision_stage": "before_metric_application",
                "required_rate": 1.0,
            },
        },
        "uncertainty": {
            "method": uncertainty["method"],
            "cluster_unit": uncertainty["cluster_unit"],
            "matched_conditions_remain_with_cluster": uncertainty[
                "matched_conditions_remain_with_cluster"
            ],
            "resample_count": uncertainty["resample_count"],
            "confidence_level": uncertainty["confidence_level"],
            "primary_bootstrap_seed": uncertainty["primary_bootstrap_seed"],
            "replication_bootstrap_seed": uncertainty["replication_bootstrap_seed"],
            "quantile_definition": uncertainty["quantile_definition"],
            "primary_and_replication_resampled_separately": True,
        },
        "multiplicity_policy": {
            "formal_claim_unit": "conjunctive_whole_split_gate_only",
            "all_preregistered_family_frame_endpoint_cells_required": True,
            "individual_cell_confirmatory_claims": "forbidden",
            "cell_intervals": "diagnostic_with_declared_95_percent_level",
            "overall_pass": "logical_intersection_of_every_required_cell_and_firewall",
            "alpha_reallocation_after_failure": "forbidden",
        },
        "split_gate_logic": {
            "required_split_sequence": ["PRIMARY_EVALUATION", "REPLICATION"],
            "primary_gate": "all_required_cells_and_firewalls_pass",
            "replication_may_begin_only_after_primary_pass": True,
            "replication_gate": "all_required_cells_and_firewalls_pass_independently",
            "primary_and_replication_reported_separately": True,
            "final_stage2g_gate": "primary_pass_and_replication_pass_without_pooling",
            "any_missing_cell": "fail_closed",
            "any_nonfinite_value": "fail_closed",
            "any_parameter_refit": "invalidate_run",
        },
        "failure_and_abstention": {
            "missing_point_complete_case_deletion": "forbidden",
            "imputation": "forbidden",
            "metric_support_failure": "record_failure_and_fail_gate",
            "topology_disconnection": "record_failure_and_fail_gate",
            "out_of_library_abstention_is_not_failure": True,
            "unexpected_recognition_family_abstention": "fail_gate",
            "failed_held_out_package_preservation": "required",
            "retry_under_same_contract_and_support": "forbidden",
        },
        "aggregate_output_contract": {
            "schema_version": "sno.known_geometry_stage2g_aggregate_evaluation.v1",
            "required_top_level_fields": [
                "schema_version",
                "evaluation_id",
                "split_role",
                "upstream_bindings",
                "support_digest",
                "aggregate_endpoint_summaries",
                "gate_status",
                "blockers",
                "resource_summary",
                "runtime_boundary",
            ],
            "aggregate_endpoint_summary_keys": [
                "family_id",
                "observer_frame_id",
                "nuisance_cell_id",
                "endpoint_id",
                "cluster_count",
                "point_estimate",
                "interval_lower",
                "interval_upper",
                "decision",
            ],
            "primary_and_replication_documents": "separate",
            "raw_per_case_prompt_activation_logit_or_hidden_state_fields": "forbidden",
            "artifact_location": "outside_git",
            "exact_manifest_and_canonical_digest": "required",
            "failure_package_uses_same_schema": True,
        },
        "metric_training_lock_contract": {
            "schema_version": "sno.known_geometry_stage2g_metric_training_lock.v1",
            "exact_file_set": [
                "metric_training_lock.json",
                "report_package_manifest.json",
            ],
            "required_aggregate_fields": [
                "metric_training_lock_id",
                "support_digest",
                "selected_PS_v1_scale",
                "selected_LGD_v1_local_radius",
                "topology_adapter_candidate_values",
                "topology_adapter_candidate_digest",
                "outcome_status",
                "runtime_boundary",
            ],
            "raw_or_per_case_payloads": "forbidden",
            "failure_preservation": "required",
            "artifact_location": "outside_git",
        },
        "calibration_lock_contract": {
            "schema_version": "sno.known_geometry_stage2g_calibration_lock.v1",
            "exact_file_set": [
                "calibration_lock.json",
                "report_package_manifest.json",
            ],
            "required_aggregate_fields": [
                "calibration_lock_id",
                "metric_training_lock_binding",
                "support_digest",
                "selected_PS_v1_threshold",
                "selected_topology_adapter_parameter",
                "aggregate_cell_summaries",
                "outcome_status",
                "runtime_boundary",
            ],
            "raw_or_per_case_payloads": "forbidden",
            "failure_preservation": "required",
            "artifact_location": "outside_git",
        },
        "ui_read_model_projection": {
            "schema_is_frozen_for_ui_implementation": True,
            "allowed_sources": [
                "aggregate_output_contract",
                "artifact_ids_and_digests",
                "gate_status_and_blockers",
                "run_state_and_machine_headroom_metadata",
            ],
            "research_recomputation": "forbidden",
            "raw_case_or_model_tensor_rendering": "forbidden",
            "failed_and_missing_gate_visibility": "required",
        },
        "runtime_boundary": {
            "contract_only": True,
            "reserved_support_generated": False,
            "metric_values_read": False,
            "numeric_parameters_selected": False,
            "calibration_payloads_read": False,
            "primary_payloads_read": False,
            "replication_payloads_read": False,
            "model_inference_used": False,
            "execution_authorized": False,
        },
        "next_gate": {
            "artifact": "guarded_metric_training_and_calibration_runner_implementation",
            "execution_requires_separate_explicit_authorization": True,
            "held_out_access_remains_blocked": True,
            "model_inference_remains_blocked": True,
        },
        "limitations": [
            "premeasurement contract only; no metric value or numeric lock was read or selected",
            "the frozen aggregate schema enables UI implementation but contains no run data",
            "passing this contract authorizes neither reserved support generation nor model inference",
        ],
    }


def validate_stage2g_analysis_spec(
    payload: dict[str, Any], *, preregistration: dict[str, Any], generator_spec: dict[str, Any]
) -> dict[str, Any]:
    errors: list[str] = []
    try:
        expected = build_stage2g_analysis_spec(
            preregistration=preregistration, generator_spec=generator_spec
        )
    except (KeyError, TypeError, ValueError) as error:
        expected = None
        errors.append(f"upstream_binding_error:{type(error).__name__}")
    if payload.get("schema_version") != ANALYSIS_SCHEMA_VERSION:
        errors.append("invalid_stage2g_analysis_schema_version")
    if payload.get("analysis_spec_id") != ANALYSIS_SPEC_ID:
        errors.append("invalid_stage2g_analysis_spec_id")
    if payload.get("evidence_class") != ANALYSIS_EVIDENCE_CLASS:
        errors.append("invalid_stage2g_analysis_evidence_class")
    if payload.get("claim_classification") != ANALYSIS_CLAIM_CLASSIFICATION:
        errors.append("invalid_stage2g_analysis_claim_classification")
    if payload.get("scientific_claim_ready") is not False:
        errors.append("scientific_claim_ready_must_be_false")
    if PROHIBITED_RESULT_OR_PAYLOAD_FIELDS.intersection(_iter_field_names(payload)):
        errors.append("stage2g_analysis_contains_result_payload_parameter_or_model_fields")
    try:
        boundary = payload["runtime_boundary"]
        if boundary.get("contract_only") is not True or any(
            boundary.get(field) is not False
            for field in (
                "reserved_support_generated",
                "metric_values_read",
                "numeric_parameters_selected",
                "calibration_payloads_read",
                "primary_payloads_read",
                "replication_payloads_read",
                "model_inference_used",
                "execution_authorized",
            )
        ):
            errors.append("stage2g_analysis_must_remain_premeasurement_and_execution_blocked")
        if payload["analysis_population"]["primary_and_replication_pooling"] != "forbidden":
            errors.append("stage2g_analysis_primary_replication_pooling_forbidden")
        if payload["uncertainty"]["resample_count"] != 10000:
            errors.append("stage2g_analysis_resample_count_must_be_10000")
        if payload["aggregate_output_contract"]["primary_and_replication_documents"] != "separate":
            errors.append("stage2g_analysis_output_must_separate_primary_and_replication")
        if payload["ui_read_model_projection"]["schema_is_frozen_for_ui_implementation"] is not True:
            errors.append("stage2g_analysis_ui_output_schema_not_frozen")
    except (KeyError, TypeError):
        errors.append("invalid_stage2g_analysis_boundary_gate_or_output_contract")
    actual_sha256 = canonical_json_sha256(payload)
    expected_sha256 = canonical_json_sha256(expected) if expected is not None else None
    if expected is not None and payload != expected:
        errors.append("stage2g_analysis_spec_does_not_match_frozen_builder")
    if actual_sha256 != ANALYSIS_SPEC_CANONICAL_SHA256:
        errors.append("stage2g_analysis_spec_canonical_sha256_mismatch")
    return {
        "schema_version": ANALYSIS_VALIDATION_SCHEMA_VERSION,
        "evidence_class": ANALYSIS_EVIDENCE_CLASS,
        "claim_classification": ANALYSIS_CLAIM_CLASSIFICATION,
        "valid": not errors,
        "errors": sorted(set(errors)),
        "analysis_spec_id": payload.get("analysis_spec_id"),
        "expected_analysis_spec_sha256": expected_sha256,
        "actual_analysis_spec_sha256": actual_sha256,
        "reserved_support_generated": False,
        "metric_values_read": False,
        "numeric_parameters_selected": False,
        "model_inference_used": False,
        "execution_authorized": False,
        "scientific_claim_ready": False,
        "ui_output_schema_frozen": not errors,
        "next_step": "implement_guarded_stage2g_metric_training_and_calibration_runners",
    }


def _resolve(repo_root: Path, path: Path) -> Path:
    return path.resolve() if path.is_absolute() else (repo_root / path).resolve()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Validate the frozen payload-free Stage 2G premeasurement analysis spec."
    )
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--analysis-spec", type=Path, default=ANALYSIS_SPEC_PATH)
    parser.add_argument("--preregistration", type=Path, default=PREREGISTRATION_PATH)
    parser.add_argument("--generator-spec", type=Path, default=GENERATOR_SPEC_PATH)
    args = parser.parse_args(argv)
    repo_root = args.repo_root.resolve()
    try:
        payload = load_json_object(_resolve(repo_root, args.analysis_spec))
        preregistration = load_json_object(_resolve(repo_root, args.preregistration))
        generator_spec = load_json_object(_resolve(repo_root, args.generator_spec))
        validation = validate_stage2g_analysis_spec(
            payload,
            preregistration=preregistration,
            generator_spec=generator_spec,
        )
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as error:
        validation = {
            "schema_version": ANALYSIS_VALIDATION_SCHEMA_VERSION,
            "evidence_class": ANALYSIS_EVIDENCE_CLASS,
            "claim_classification": ANALYSIS_CLAIM_CLASSIFICATION,
            "valid": False,
            "errors": [f"stage2g_analysis_input_error:{type(error).__name__}:{error}"],
            "reserved_support_generated": False,
            "metric_values_read": False,
            "numeric_parameters_selected": False,
            "model_inference_used": False,
            "execution_authorized": False,
            "scientific_claim_ready": False,
        }
    emit_validation_result(validation)


if __name__ == "__main__":
    main()
