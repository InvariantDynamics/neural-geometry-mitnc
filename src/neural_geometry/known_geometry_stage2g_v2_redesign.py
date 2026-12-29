from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

from neural_geometry.artifact_io import canonical_json_sha256, load_json_object
from neural_geometry.cli_validation import emit_validation_result
from neural_geometry.known_geometry_protocol import (
    FORMAL_METRIC_PROTOCOL_CANONICAL_SHA256,
    FORMAL_METRIC_PROTOCOL_PATH,
)
from neural_geometry.known_geometry_stage2g_analysis_spec import (
    ANALYSIS_SPEC_CANONICAL_SHA256,
    ANALYSIS_SPEC_ID,
    ANALYSIS_SPEC_PATH,
)
from neural_geometry.known_geometry_stage2g_generator import (
    GENERATOR_SPEC_CANONICAL_SHA256,
    GENERATOR_SPEC_ID,
    GENERATOR_SPEC_PATH,
)
from neural_geometry.known_geometry_stage2g_preregistration import (
    SEED_NAMESPACES,
    STAGE2G_SPEC_CANONICAL_SHA256,
    STAGE2G_SPEC_ID,
    STAGE2G_SPEC_PATH,
)


STAGE2G_V2_REDESIGN_SCHEMA_VERSION = (
    "sno.known_geometry_stage2g_v2_redesign_spec.v1"
)
STAGE2G_V2_REDESIGN_VALIDATION_SCHEMA_VERSION = (
    "sno.known_geometry_stage2g_v2_redesign_spec_validation.v1"
)
STAGE2G_V2_REDESIGN_SPEC_ID = "known_geometry_stage2g_v2_redesign_spec_v1"
STAGE2G_V2_REDESIGN_EVIDENCE_CLASS = "POST_FAILURE_STAGE2G_V2_REDESIGN_CONTRACT"
STAGE2G_V2_REDESIGN_CLAIM_CLASSIFICATION = (
    "stage2g_v2_redesign_contract_not_development_calibration_heldout_model_or_scientific_evidence"
)
STAGE2G_V2_REDESIGN_SPEC_PATH = Path(
    "protocols/measurement_contracts/known_geometry_stage2g_v2_redesign_spec_v1.json"
)
FAILURE_REVIEW_PATH = Path(
    "docs/reviews/stage2g-known-geometry-calibration-failure-review-2026-08-02.md"
)
FAILURE_REVIEW_SHA256 = (
    "c2ff7b63b100d5c66641168e66dd8313ddeaae7366e9356974694d15a7fea467"
)
FAILURE_REVIEW_COMMIT_SHA = "03391aa923c63ae9e26372db9e2a19bac338c29c"
METRIC_TRAINING_LOCK_ID = "stage2g_metric_training_lock_9d9e7e159ca1da6eb140"
METRIC_TRAINING_LOCK_CANONICAL_SHA256 = (
    "53066503933320e47a23f9f3ce9c33a16f81ec53c0b131296b2f7bd1ebd55914"
)
CALIBRATION_LOCK_ID = "stage2g_calibration_lock_d45935d44f425f630bd8"
CALIBRATION_LOCK_CANONICAL_SHA256 = (
    "4162c003d465bdc37d618faa13d3d0c89c8d73877a9b999e93d56b8d4afda42f"
)
STAGE2G_V2_REDESIGN_SPEC_CANONICAL_SHA256 = (
    "70a2e6a193c2d34091c192456eb7ac48de656dbd9b0e241f88f051921e467351"
)

V2_SPLIT_ROLES = (
    "V2_REDESIGN_DEVELOPMENT",
    "METRIC_TRAINING",
    "CALIBRATION",
    "PRIMARY_EVALUATION",
    "REPLICATION",
)

PROHIBITED_RESULT_OR_PAYLOAD_FIELDS = {
    "PS_v1_value",
    "PSE_v1_value",
    "LGD_v1_value",
    "actual_decision",
    "activations",
    "calibration_results",
    "coordinates",
    "development_results",
    "distance_matrix",
    "gate_result",
    "hidden_states",
    "latent_truth",
    "logits",
    "metric_values",
    "model_id",
    "model_key",
    "observed_frame_values",
    "pairwise_distances",
    "per_case_results",
    "primary_results",
    "raw_payloads",
    "replication_results",
    "selected_local_radius",
    "selected_scale",
    "selected_threshold",
    "selected_topology_parameter",
}


def _iter_field_names(value: object) -> Iterable[str]:
    if isinstance(value, dict):
        for key, child in value.items():
            yield str(key)
            yield from _iter_field_names(child)
    elif isinstance(value, list | tuple):
        for child in value:
            yield from _iter_field_names(child)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _seed_range(first: int, count: int = 16) -> dict[str, int]:
    return {"first": first, "last": first + count - 1, "count": count}


def _seed_values(contract: dict[str, Any]) -> set[int]:
    first = contract.get("first")
    last = contract.get("last")
    count = contract.get("count")
    if (
        isinstance(first, bool)
        or not isinstance(first, int)
        or isinstance(last, bool)
        or not isinstance(last, int)
        or isinstance(count, bool)
        or not isinstance(count, int)
        or first < 50000
        or last < first
        or count != last - first + 1
    ):
        raise ValueError("invalid Stage 2G v2 reserved seed range")
    return set(range(first, last + 1))


def _v1_seed_values(preregistration: dict[str, Any]) -> set[int]:
    values: set[int] = set()
    split_contracts = preregistration.get("split_contracts")
    if not isinstance(split_contracts, dict):
        raise ValueError("v1 Stage 2G split contracts are invalid")
    for split in split_contracts.values():
        if not isinstance(split, dict) or not isinstance(
            split.get("seed_namespaces"), dict
        ):
            raise ValueError("v1 Stage 2G seed namespaces are invalid")
        for contract in split["seed_namespaces"].values():
            if not isinstance(contract, dict):
                raise ValueError("v1 Stage 2G seed range is invalid")
            first = contract.get("first")
            last = contract.get("last")
            count = contract.get("count")
            if (
                isinstance(first, bool)
                or not isinstance(first, int)
                or isinstance(last, bool)
                or not isinstance(last, int)
                or isinstance(count, bool)
                or not isinstance(count, int)
                or count != last - first + 1
            ):
                raise ValueError("v1 Stage 2G seed range is invalid")
            values.update(range(first, last + 1))
    return values


def _role_contract(role: str, role_index: int) -> dict[str, Any]:
    base = 51001 + role_index * 10000
    return {
        "role": role,
        "cluster_count_per_family": 16,
        "cluster_index_range": {"first": 0, "last": 15, "count": 16},
        "seed_namespaces": {
            namespace: _seed_range(base + namespace_index * 100)
            for namespace_index, namespace in enumerate(SEED_NAMESPACES)
        },
        "matched_conditions_remain_with_latent_cluster": True,
        "reservation_only": True,
        "support_generation_authorized": False,
        "support_persistence": "forbidden_raw_and_per_case",
    }


def _validate_upstream(
    *,
    preregistration: dict[str, Any],
    generator_spec: dict[str, Any],
    analysis_spec: dict[str, Any],
    formal_metric_protocol: dict[str, Any],
    failure_review_sha256: str,
) -> None:
    if preregistration.get("preregistration_spec_id") != STAGE2G_SPEC_ID:
        raise ValueError("redesign requires the frozen Stage 2G v1 preregistration ID")
    if canonical_json_sha256(preregistration) != STAGE2G_SPEC_CANONICAL_SHA256:
        raise ValueError("redesign requires the frozen Stage 2G v1 preregistration")
    if generator_spec.get("generator_spec_id") != GENERATOR_SPEC_ID:
        raise ValueError("redesign requires the frozen Stage 2G v1 generator ID")
    if canonical_json_sha256(generator_spec) != GENERATOR_SPEC_CANONICAL_SHA256:
        raise ValueError("redesign requires the frozen Stage 2G v1 generator")
    if analysis_spec.get("analysis_spec_id") != ANALYSIS_SPEC_ID:
        raise ValueError("redesign requires the frozen Stage 2G v1 analysis ID")
    if canonical_json_sha256(analysis_spec) != ANALYSIS_SPEC_CANONICAL_SHA256:
        raise ValueError("redesign requires the frozen Stage 2G v1 analysis spec")
    if canonical_json_sha256(formal_metric_protocol) != (
        FORMAL_METRIC_PROTOCOL_CANONICAL_SHA256
    ):
        raise ValueError("redesign requires the frozen formal metric protocol")
    if failure_review_sha256 != FAILURE_REVIEW_SHA256:
        raise ValueError("redesign requires the exact committed failure review")


def build_stage2g_v2_redesign_spec(
    *,
    preregistration: dict[str, Any],
    generator_spec: dict[str, Any],
    analysis_spec: dict[str, Any],
    formal_metric_protocol: dict[str, Any],
    failure_review_sha256: str,
) -> dict[str, Any]:
    _validate_upstream(
        preregistration=preregistration,
        generator_spec=generator_spec,
        analysis_spec=analysis_spec,
        formal_metric_protocol=formal_metric_protocol,
        failure_review_sha256=failure_review_sha256,
    )
    return {
        "schema_version": STAGE2G_V2_REDESIGN_SCHEMA_VERSION,
        "redesign_spec_id": STAGE2G_V2_REDESIGN_SPEC_ID,
        "evidence_class": STAGE2G_V2_REDESIGN_EVIDENCE_CLASS,
        "claim_classification": STAGE2G_V2_REDESIGN_CLAIM_CLASSIFICATION,
        "scientific_claim_ready": False,
        "support_generation_authorized": False,
        "development_execution_authorized": False,
        "held_out_access_authorized": False,
        "model_inference_authorized": False,
        "v1_source_bindings": {
            "preregistration": {
                "preregistration_spec_id": STAGE2G_SPEC_ID,
                "canonical_sha256": STAGE2G_SPEC_CANONICAL_SHA256,
            },
            "generator": {
                "generator_spec_id": GENERATOR_SPEC_ID,
                "canonical_sha256": GENERATOR_SPEC_CANONICAL_SHA256,
            },
            "analysis": {
                "analysis_spec_id": ANALYSIS_SPEC_ID,
                "canonical_sha256": ANALYSIS_SPEC_CANONICAL_SHA256,
            },
            "formal_metric_protocol": {
                "canonical_sha256": FORMAL_METRIC_PROTOCOL_CANONICAL_SHA256,
            },
            "metric_training_lock": {
                "lock_id": METRIC_TRAINING_LOCK_ID,
                "canonical_sha256": METRIC_TRAINING_LOCK_CANONICAL_SHA256,
                "disposition": "immutable_postmortem_metadata_only",
            },
            "calibration_lock": {
                "lock_id": CALIBRATION_LOCK_ID,
                "canonical_sha256": CALIBRATION_LOCK_CANONICAL_SHA256,
                "outcome_status": "FAIL_CALIBRATION_GATE",
                "disposition": "immutable_negative_evidence_not_selection_support",
            },
            "failure_review": {
                "path": FAILURE_REVIEW_PATH.as_posix(),
                "file_sha256": FAILURE_REVIEW_SHA256,
                "commit_sha": FAILURE_REVIEW_COMMIT_SHA,
                "decision": "REDESIGN_REQUIRED_NO_EXECUTION_AUTHORIZED",
            },
        },
        "stage_scope": {
            "stage_id": "stage2g_v2_redesign_contract",
            "contract_only": True,
            "v1_support_read": False,
            "fresh_support_generated": False,
            "numeric_parameter_fitted": False,
            "development_executed": False,
            "calibration_executed": False,
            "primary_executed": False,
            "replication_executed": False,
            "model_loaded": False,
        },
        "failure_adjudication": {
            "global_PS_v1_support_overlap": "confirmed_negative_calibration_margin",
            "global_PS_v1_classifier_disposition": "required_negative_baseline_only",
            "absolute_threshold_graph_disposition": "required_negative_baseline_only",
            "topology_target_identifiability": "failed_under_v1_euclidean_tree_fixture",
            "missing_point_topology_semantics": "undefined_under_v1_and_retired",
            "family_router_abstention": "routing_conformance_not_OOD_evidence",
            "v1_retry_or_refit": "forbidden",
            "gate_lowering_to_rescue_v1": "forbidden",
        },
        "evidence_quarantine": {
            "v1_metric_values_as_selection_input": "forbidden",
            "v1_fitted_parameters_as_selection_input": "forbidden",
            "v1_primary_or_replication_access": "forbidden",
            "v1_aggregate_evidence_use": "failure_lineage_and_negative_baselines_only",
            "fresh_roles_required_for_any_future_fit_or_gate": True,
            "cross_role_pooling": "forbidden",
            "failed_split_retry": "forbidden",
        },
        "measured_objects": {
            "distance_preservation": {
                "metric_ids": ["PS_v1", "PSE_v1", "LGD_v1"],
                "eligible_decision_rule_id": "matched_within_cluster_ordering_margin_v1",
                "matching_keys": [
                    "latent_cluster_id",
                    "family_id",
                    "observation_noise_amplitude",
                    "missing_point_count",
                ],
                "comparison_axis": "preserving_transform_id_by_matched_control_transform_id",
                "comparison": "each_preserving_frame_minus_each_matched_destructive_or_no_geometry_control",
                "confirmatory_gate": "minimum_matched_ordering_margin_strictly_greater_than_zero_in_every_declared_stratum",
                "absolute_PS_v1_threshold_classifier": "negative_baseline_only",
                "family_or_truth_available_to_observer": False,
                "purpose": "distance_ordering_not_topology_class_or_edge_recovery",
            },
            "local_geometry": {
                "metric_ids": ["PSE_v1", "LGD_v1"],
                "decision_boundary": "separate_from_global_distance_and_topology_endpoints",
                "future_numeric_radius_source": "fresh_metric_training_only",
                "radius_fitted_in_this_contract": False,
            },
            "topology_class_recovery": {
                "target_representation": "present_vertex_graph_geodesic_distance_frame",
                "identifiability_requirement": "generator_must_make_expected_adjacency_a_function_of_observer_visible_distances",
                "identifiability_witness": "unit_positive_graph_edges_with_every_declared_edge_geodesic_and_each_nonedge_decomposable_through_an_intermediate_vertex",
                "eligible_adapter_id": "scale_invariant_metric_decomposition_v1",
                "adapter_rule": "edge_iff_no_distinct_present_vertex_decomposes_pair_distance_within_frozen_fresh_support_tolerance",
                "allowed_observer_inputs": [
                    "present_point_pairwise_graph_geodesic_distances",
                    "present_point_mask",
                ],
                "forbidden_observer_inputs": [
                    "family_id",
                    "latent_coordinates",
                    "latent_graph_edges",
                    "observer_graph_edges",
                    "expected_topology_class",
                ],
                "required_classes": ["path_graph", "cycle_graph", "nonpath_tree"],
                "v1_absolute_threshold_graph": "negative_baseline_only",
                "confirmatory_missing_point_counts": [0],
                "tolerance_fitted_in_this_contract": False,
                "identifiability_proof_required_before_support_generation": True,
            },
            "edge_rewiring_fidelity": {
                "endpoint_id": "observer_reconstructed_edge_fidelity_v1",
                "purpose": "detect_edge_rewiring_even_when_unlabeled_topology_class_is_preserved",
                "degree_preserving_rewiring_class_rejection_required": False,
                "degree_preserving_rewiring_edge_rejection_required": True,
                "truth_use": "audit_scoring_only_never_adapter_input",
                "reported_separately_from_topology_class_accuracy": True,
            },
            "abstention": {
                "eligible_candidate_id": "observer_feature_split_conformal_v1",
                "observer_features": [
                    "scale_normalized_distance_quantiles",
                    "scale_normalized_triangle_slack_quantiles",
                    "reconstructed_graph_signature",
                ],
                "fit_role": "METRIC_TRAINING",
                "calibration_role": "CALIBRATION",
                "known_family_id_available_to_decision": False,
                "family_id_router": "negative_routing_baseline_not_OOD_evidence",
                "claim_scope": "declared_grid_out_of_library_only",
                "candidate_fitted_in_this_contract": False,
            },
        },
        "missingness_semantics": {
            "topology_at_missing_point_count_zero": "score_topology_class_and_edge_fidelity",
            "topology_at_positive_missing_point_count": "ABSTAIN_TOPOLOGY_PARTIAL_OBSERVATION",
            "positive_missingness_counts": [2, 4],
            "partial_topology_abstention_reported_separately": True,
            "partial_topology_abstention_counts_as_success": False,
            "partial_topology_abstention_counts_as_failure": False,
            "silent_complete_case_deletion": "forbidden",
            "future_partial_reconstruction": "requires_separate_contract",
            "distance_and_local_geometry_still_scored_under_missingness": True,
        },
        "fresh_split_reservations": {
            role: _role_contract(role, role_index)
            for role_index, role in enumerate(V2_SPLIT_ROLES)
        },
        "future_candidate_selection_contract": {
            "selection_support": "V2_REDESIGN_DEVELOPMENT_only",
            "procedures_must_be_frozen_before_support_read": True,
            "topology_target_must_pass_static_identifiability_proof": True,
            "candidate_objective_order": [
                "maximize_minimum_matched_distance_ordering_margin",
                "maximize_minimum_zero_missing_topology_class_accuracy",
                "maximize_minimum_zero_missing_edge_fidelity",
                "maximize_declared_grid_OOD_coverage_at_frozen_error_control",
                "choose_lexicographically_first_candidate_id",
            ],
            "held_out_feedback": "forbidden",
            "v1_parameter_feedback": "forbidden",
            "gate_weakening": "forbidden",
            "numeric_parameter_selection_in_this_contract": False,
        },
        "aggregate_diagnostics_contract": {
            "required_strata": [
                "family_id",
                "observer_transform_id",
                "observation_noise_amplitude",
                "missing_point_count",
            ],
            "required_endpoints": [
                "minimum_matched_distance_ordering_margin",
                "topology_class_accuracy_zero_missing",
                "edge_fidelity_zero_missing",
                "partial_topology_abstention_rate",
                "observer_derived_OOD_coverage",
                "observer_derived_OOD_error_rate",
            ],
            "family_by_frame_by_cell_required": True,
            "raw_case_persistence": False,
            "per_case_persistence": False,
            "aggregate_counts_and_extrema_only": True,
            "failed_outputs_preserved": True,
        },
        "decision_gate": {
            "next_authorized_artifact": "payload_free_stage2g_v2_generator_and_premeasurement_analysis_implementation",
            "execution_authorized_by_valid_contract": False,
            "advance_only_if": [
                "all_upstream_bindings_match_exactly",
                "all_v2_seed_namespaces_are_fresh_and_disjoint",
                "topology_target_is_identifiable_from_allowed_observer_inputs",
                "missingness_and_abstention_semantics_are_explicit",
                "eligible_rules_require_no_family_truth_or_audit_edges_at_decision_time",
                "no_v1_metric_or_parameter_is_used_for_selection",
            ],
            "stop_conditions": [
                "topology_target_not_identifiable_from_observer_visible_input",
                "family_label_truth_or_audit_edges_required_by_eligible_adapter",
                "missingness_allows_silent_deletion_or_undefined_class_change",
                "v1_support_or_parameter_used_for_v2_selection",
                "OOD_abstention_depends_on_generating_family_id",
                "gate_weakened_to_convert_v1_failure_into_pass",
                "any_v1_or_v2_seed_namespace_overlap",
            ],
            "failed_gate_action": "stop_before_support_generation_and_preserve_contract_failure",
        },
        "artifact_policy": {
            "committed_contract_contains_results": False,
            "future_generated_support_location": "outside_git",
            "raw_or_per_case_support_committed": False,
            "failure_preservation": "required",
            "one_shot_roles": [
                "METRIC_TRAINING",
                "CALIBRATION",
                "PRIMARY_EVALUATION",
                "REPLICATION",
            ],
        },
        "limitations": [
            "this is a contract-only post-failure redesign and generates no support",
            "the proposed graph-geodesic target and observer-derived abstention candidate are not yet implemented or measured",
            "validity does not authorize development calibration held-out replication or model execution",
            "validity does not establish metric topology OOD model mechanism steering safety or scientific claims",
        ],
    }


def validate_stage2g_v2_redesign_spec(
    payload: dict[str, Any],
    *,
    preregistration: dict[str, Any],
    generator_spec: dict[str, Any],
    analysis_spec: dict[str, Any],
    formal_metric_protocol: dict[str, Any],
    failure_review_sha256: str,
) -> dict[str, Any]:
    errors: list[str] = []
    try:
        expected = build_stage2g_v2_redesign_spec(
            preregistration=preregistration,
            generator_spec=generator_spec,
            analysis_spec=analysis_spec,
            formal_metric_protocol=formal_metric_protocol,
            failure_review_sha256=failure_review_sha256,
        )
    except (KeyError, TypeError, ValueError) as error:
        expected = None
        errors.append(f"upstream_binding_error:{type(error).__name__}")

    if payload.get("schema_version") != STAGE2G_V2_REDESIGN_SCHEMA_VERSION:
        errors.append("invalid_stage2g_v2_redesign_schema_version")
    if payload.get("redesign_spec_id") != STAGE2G_V2_REDESIGN_SPEC_ID:
        errors.append("invalid_stage2g_v2_redesign_spec_id")
    if payload.get("evidence_class") != STAGE2G_V2_REDESIGN_EVIDENCE_CLASS:
        errors.append("invalid_stage2g_v2_redesign_evidence_class")
    if payload.get("claim_classification") != (
        STAGE2G_V2_REDESIGN_CLAIM_CLASSIFICATION
    ):
        errors.append("invalid_stage2g_v2_redesign_claim_classification")
    for field in (
        "scientific_claim_ready",
        "support_generation_authorized",
        "development_execution_authorized",
        "held_out_access_authorized",
        "model_inference_authorized",
    ):
        if payload.get(field) is not False:
            errors.append(f"{field}_must_be_false")

    stage_scope = payload.get("stage_scope")
    if not isinstance(stage_scope, dict) or stage_scope.get("contract_only") is not True:
        errors.append("stage2g_v2_must_remain_contract_only")
    elif any(
        stage_scope.get(field) is not False
        for field in (
            "v1_support_read",
            "fresh_support_generated",
            "numeric_parameter_fitted",
            "development_executed",
            "calibration_executed",
            "primary_executed",
            "replication_executed",
            "model_loaded",
        )
    ):
        errors.append("stage2g_v2_contract_contains_execution_or_fit_authority")

    try:
        measured = payload["measured_objects"]
        distance = measured["distance_preservation"]
        topology = measured["topology_class_recovery"]
        edge = measured["edge_rewiring_fidelity"]
        abstention = measured["abstention"]
        if distance.get("eligible_decision_rule_id") != (
            "matched_within_cluster_ordering_margin_v1"
        ) or distance.get("absolute_PS_v1_threshold_classifier") != (
            "negative_baseline_only"
        ):
            errors.append("distance_redesign_rule_mismatch")
        if topology.get("target_representation") != (
            "present_vertex_graph_geodesic_distance_frame"
        ) or topology.get("eligible_adapter_id") != (
            "scale_invariant_metric_decomposition_v1"
        ):
            errors.append("topology_identifiable_target_contract_mismatch")
        allowed = set(topology.get("allowed_observer_inputs", []))
        forbidden = set(topology.get("forbidden_observer_inputs", []))
        if allowed != {
            "present_point_pairwise_graph_geodesic_distances",
            "present_point_mask",
        } or not {
            "family_id",
            "latent_graph_edges",
            "observer_graph_edges",
        } <= forbidden:
            errors.append("topology_observer_firewall_mismatch")
        if topology.get("confirmatory_missing_point_counts") != [0]:
            errors.append("topology_missingness_scope_mismatch")
        if edge.get("degree_preserving_rewiring_class_rejection_required") is not False:
            errors.append("topology_class_must_not_carry_edge_rewiring_claim")
        if edge.get("degree_preserving_rewiring_edge_rejection_required") is not True:
            errors.append("edge_fidelity_must_carry_rewiring_claim")
        if abstention.get("known_family_id_available_to_decision") is not False or (
            abstention.get("family_id_router")
            != "negative_routing_baseline_not_OOD_evidence"
        ):
            errors.append("abstention_must_be_observer_derived")
    except (KeyError, TypeError):
        errors.append("invalid_measured_object_contract")

    missingness = payload.get("missingness_semantics")
    if (
        not isinstance(missingness, dict)
        or missingness.get("topology_at_positive_missing_point_count")
        != "ABSTAIN_TOPOLOGY_PARTIAL_OBSERVATION"
        or missingness.get("silent_complete_case_deletion") != "forbidden"
        or missingness.get("partial_topology_abstention_counts_as_success") is not False
        or missingness.get("partial_topology_abstention_counts_as_failure") is not False
    ):
        errors.append("missingness_semantics_mismatch")

    quarantine = payload.get("evidence_quarantine")
    selection = payload.get("future_candidate_selection_contract")
    if (
        not isinstance(quarantine, dict)
        or quarantine.get("v1_metric_values_as_selection_input") != "forbidden"
        or quarantine.get("v1_fitted_parameters_as_selection_input") != "forbidden"
        or quarantine.get("failed_split_retry") != "forbidden"
    ):
        errors.append("v1_evidence_quarantine_mismatch")
    if (
        not isinstance(selection, dict)
        or selection.get("selection_support") != "V2_REDESIGN_DEVELOPMENT_only"
        or selection.get("held_out_feedback") != "forbidden"
        or selection.get("v1_parameter_feedback") != "forbidden"
        or selection.get("gate_weakening") != "forbidden"
        or selection.get("numeric_parameter_selection_in_this_contract") is not False
    ):
        errors.append("future_candidate_selection_boundary_mismatch")

    try:
        v1_seeds = _v1_seed_values(preregistration)
        reservations = payload["fresh_split_reservations"]
        if set(reservations) != set(V2_SPLIT_ROLES):
            errors.append("invalid_stage2g_v2_split_roles")
        v2_seeds: set[int] = set()
        for role in V2_SPLIT_ROLES:
            contract = reservations[role]
            if (
                contract.get("role") != role
                or contract.get("reservation_only") is not True
                or contract.get("support_generation_authorized") is not False
                or set(contract.get("seed_namespaces", {})) != set(SEED_NAMESPACES)
            ):
                errors.append("invalid_stage2g_v2_split_contract")
                continue
            for namespace in SEED_NAMESPACES:
                values = _seed_values(contract["seed_namespaces"][namespace])
                if v2_seeds.intersection(values):
                    errors.append("stage2g_v2_seed_namespaces_overlap")
                v2_seeds.update(values)
        if v1_seeds.intersection(v2_seeds):
            errors.append("stage2g_v1_and_v2_seed_namespaces_overlap")
    except (KeyError, TypeError, ValueError):
        errors.append("invalid_stage2g_v2_seed_reservations")

    prohibited = sorted(
        PROHIBITED_RESULT_OR_PAYLOAD_FIELDS.intersection(_iter_field_names(payload))
    )
    if prohibited:
        errors.append("stage2g_v2_redesign_contains_result_or_payload_fields")

    actual_sha256 = canonical_json_sha256(payload)
    builder_sha256 = canonical_json_sha256(expected) if expected is not None else None
    if expected is not None and actual_sha256 != builder_sha256:
        errors.append("stage2g_v2_redesign_does_not_match_frozen_builder")
    if builder_sha256 != STAGE2G_V2_REDESIGN_SPEC_CANONICAL_SHA256:
        errors.append("frozen_stage2g_v2_redesign_builder_sha256_mismatch")
    if actual_sha256 != STAGE2G_V2_REDESIGN_SPEC_CANONICAL_SHA256:
        errors.append("stage2g_v2_redesign_canonical_sha256_mismatch")

    return {
        "schema_version": STAGE2G_V2_REDESIGN_VALIDATION_SCHEMA_VERSION,
        "evidence_class": "POST_FAILURE_STAGE2G_V2_REDESIGN_CONTRACT_VALIDATION",
        "claim_classification": "stage2g_v2_redesign_validation_not_execution_or_scientific_evidence",
        "valid": not errors,
        "errors": sorted(set(errors)),
        "redesign_spec_id": payload.get("redesign_spec_id"),
        "expected_redesign_spec_sha256": STAGE2G_V2_REDESIGN_SPEC_CANONICAL_SHA256,
        "builder_redesign_spec_sha256": builder_sha256,
        "actual_redesign_spec_sha256": actual_sha256,
        "v1_support_read": False,
        "fresh_support_generated": False,
        "development_execution_authorized": False,
        "held_out_access_authorized": False,
        "model_inference_authorized": False,
        "scientific_claim_ready": False,
        "next_authorized_artifact": (
            payload.get("decision_gate", {}).get("next_authorized_artifact")
            if isinstance(payload.get("decision_gate"), dict)
            else None
        ),
        "limitations": [
            "validates a payload-free post-failure redesign contract only",
            "does not generate support fit parameters access held-out roles or load a model",
        ],
    }


def _resolve(repo_root: Path, path: Path) -> Path:
    return path.resolve() if path.is_absolute() else (repo_root / path).resolve()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Validate the payload-free Stage 2G v2 redesign contract."
    )
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--redesign-spec", type=Path, default=STAGE2G_V2_REDESIGN_SPEC_PATH
    )
    parser.add_argument("--preregistration", type=Path, default=STAGE2G_SPEC_PATH)
    parser.add_argument("--generator-spec", type=Path, default=GENERATOR_SPEC_PATH)
    parser.add_argument("--analysis-spec", type=Path, default=ANALYSIS_SPEC_PATH)
    parser.add_argument(
        "--formal-metric-protocol",
        type=Path,
        default=Path(FORMAL_METRIC_PROTOCOL_PATH),
    )
    parser.add_argument("--failure-review", type=Path, default=FAILURE_REVIEW_PATH)
    args = parser.parse_args(argv)
    repo_root = args.repo_root.resolve()
    try:
        payload = load_json_object(_resolve(repo_root, args.redesign_spec))
        preregistration = load_json_object(_resolve(repo_root, args.preregistration))
        generator_spec = load_json_object(_resolve(repo_root, args.generator_spec))
        analysis_spec = load_json_object(_resolve(repo_root, args.analysis_spec))
        formal_metric_protocol = load_json_object(
            _resolve(repo_root, args.formal_metric_protocol)
        )
        failure_review_sha256 = _sha256_file(_resolve(repo_root, args.failure_review))
        validation = validate_stage2g_v2_redesign_spec(
            payload,
            preregistration=preregistration,
            generator_spec=generator_spec,
            analysis_spec=analysis_spec,
            formal_metric_protocol=formal_metric_protocol,
            failure_review_sha256=failure_review_sha256,
        )
    except (OSError, RuntimeError, TypeError, ValueError, json.JSONDecodeError) as error:
        validation = {
            "schema_version": STAGE2G_V2_REDESIGN_VALIDATION_SCHEMA_VERSION,
            "evidence_class": "POST_FAILURE_STAGE2G_V2_REDESIGN_CONTRACT_VALIDATION",
            "claim_classification": "stage2g_v2_redesign_validation_not_execution_or_scientific_evidence",
            "valid": False,
            "errors": [f"stage2g_v2_redesign_input_error:{type(error).__name__}:{error}"],
            "v1_support_read": False,
            "fresh_support_generated": False,
            "development_execution_authorized": False,
            "held_out_access_authorized": False,
            "model_inference_authorized": False,
            "scientific_claim_ready": False,
        }
    emit_validation_result(validation)


if __name__ == "__main__":
    main()
