from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable

from neural_geometry.artifact_io import canonical_json_sha256, load_json_object
from neural_geometry.cli_validation import emit_validation_result
from neural_geometry.formal_metrics import validate_formal_metric_protocol
from neural_geometry.known_geometry_protocol import (
    FORMAL_METRIC_PROTOCOL_CANONICAL_SHA256,
)
from neural_geometry.known_geometry_v2_preregistration import (
    FORMAL_METRIC_PROTOCOL_PATH,
    V2_PREREGISTRATION_SPEC_CANONICAL_SHA256,
    V2_PREREGISTRATION_SPEC_PATH,
    validate_known_geometry_v2_preregistration_spec,
)
from neural_geometry.known_geometry_v2_redesign import (
    V1_PROTOCOL_PATH,
    V2_REDESIGN_SPEC_PATH,
)
from neural_geometry.known_geometry_analysis_spec import ANALYSIS_SPEC_PATH


STAGE2G_SCHEMA_VERSION = "sno.known_geometry_stage2g_model_entry_preregistration.v1"
STAGE2G_VALIDATION_SCHEMA_VERSION = (
    "sno.known_geometry_stage2g_model_entry_preregistration_validation.v1"
)
STAGE2G_SPEC_ID = "known_geometry_stage2g_model_entry_preregistration_v1"
STAGE2G_EVIDENCE_CLASS = "PREEXECUTION_MODEL_ENTRY_MEASUREMENT_PREREGISTRATION"
STAGE2G_CLAIM_CLASSIFICATION = (
    "stage2g_preregistration_not_synthetic_model_or_scientific_evidence"
)
STAGE2G_SPEC_PATH = Path(
    "protocols/measurement_contracts/known_geometry_stage2g_model_entry_preregistration_v1.json"
)
STAGE2G_SPEC_CANONICAL_SHA256 = (
    "5cbde3a1e731f7d66c01eae22a5b9610c554c66c19758a0fbb5d79f9b37f3826"
)

STAGE2F6_REPLICATION_EVALUATION_ID = (
    "known_geometry_v2_replication_evaluation_v1_9ca4a74090adabd8014b"
)
STAGE2F6_REPLICATION_CANONICAL_SHA256 = (
    "5b5e66df4a8d90dedb35dc4aaecb93c26a4992f748a6aeaabbf3d2e20628eef1"
)
STAGE2F6_REPLICATION_SUPPORT_DIGEST = (
    "a1f952a3c21618b36982a4abaef2793b6a66a1da83cd05c419d5d3f9ec680ba4"
)
STAGE2F6_PRIMARY_CANONICAL_SHA256 = (
    "3df29a4b303b17dd0d66f1d8a68b5f62b07eb00bf41aaeec71d48676a93e0a77"
)
STAGE2F6_CALIBRATION_CANONICAL_SHA256 = (
    "b855cee24abeb1ab9606a67f370c874dccae26549f4161658a32609756951812"
)

SPLIT_ROLES = (
    "METRIC_TRAINING",
    "CALIBRATION",
    "PRIMARY_EVALUATION",
    "REPLICATION",
)
SEED_NAMESPACES = (
    "latent_generation",
    "observation_noise",
    "missingness",
    "observer_frame_transform",
    "topology_control",
)
REQUIRED_FAMILIES = (
    "stochastic_line",
    "stochastic_cycle",
    "stochastic_tree",
)
PRESERVING_TRANSFORMS = ("identity", "coordinate_permutation")
DESTRUCTIVE_TRANSFORMS = (
    "edge_rewiring",
    "degree_preserving_rewiring",
    "collapse_to_point",
)
PRIMARY_METRIC_IDS = ("PS_v1", "PSE_v1", "LGD_v1")
DEFERRED_METRIC_FAMILIES = (
    "neighborhood_precision_recall",
    "spectral",
    "justified_persistence",
    "LGDisc_v1",
)
PROHIBITED_RESULT_OR_PAYLOAD_FIELDS = {
    "PS_v1_value",
    "PSE_v1_value",
    "LGD_v1_value",
    "actual_decision",
    "activations",
    "calibration_results",
    "coordinates",
    "gate_result",
    "hidden_states",
    "logits",
    "metric_values",
    "model_id",
    "model_key",
    "observed_frame_values",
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


def _seed_range(first: int, count: int = 16) -> dict[str, int]:
    return {"first": first, "last": first + count - 1, "count": count}


def _seed_values(contract: dict[str, Any]) -> list[int]:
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
        or first < 10000
        or last < first
        or count != last - first + 1
    ):
        raise ValueError("invalid Stage 2G reserved seed range")
    return list(range(first, last + 1))


def _split_contract(role: str, role_index: int) -> dict[str, Any]:
    base = 11001 + role_index * 10000
    return {
        "role": role,
        "cluster_count_per_family": 16,
        "cluster_index_range": {"first": 0, "last": 15, "count": 16},
        "family_ids": list(REQUIRED_FAMILIES),
        "seed_namespaces": {
            namespace: _seed_range(base + namespace_index * 100)
            for namespace_index, namespace in enumerate(SEED_NAMESPACES)
        },
        "matched_conditions_remain_with_latent_cluster": True,
        "support_persistence": "forbidden_raw_and_per_case",
    }


def _validate_upstream(
    *,
    v2_preregistration: dict[str, Any],
    formal_metric_protocol: dict[str, Any],
    v2_redesign_spec: dict[str, Any],
    v1_protocol: dict[str, Any],
    v1_analysis_spec: dict[str, Any],
) -> None:
    if canonical_json_sha256(v2_preregistration) != V2_PREREGISTRATION_SPEC_CANONICAL_SHA256:
        raise ValueError("Stage 2G requires the frozen Stage 2F3 preregistration")
    if canonical_json_sha256(formal_metric_protocol) != FORMAL_METRIC_PROTOCOL_CANONICAL_SHA256:
        raise ValueError("Stage 2G requires the frozen formal metric protocol")
    if not validate_formal_metric_protocol(formal_metric_protocol)["valid"]:
        raise ValueError("formal metric protocol validation failed")
    if not validate_known_geometry_v2_preregistration_spec(
        v2_preregistration,
        redesign_spec=v2_redesign_spec,
        v1_protocol=v1_protocol,
        v1_analysis_spec=v1_analysis_spec,
        formal_metric_protocol=formal_metric_protocol,
    )["valid"]:
        raise ValueError("Stage 2F3 preregistration validation failed")


def build_stage2g_preregistration_spec(
    *,
    v2_preregistration: dict[str, Any],
    formal_metric_protocol: dict[str, Any],
    v2_redesign_spec: dict[str, Any],
    v1_protocol: dict[str, Any],
    v1_analysis_spec: dict[str, Any],
) -> dict[str, Any]:
    _validate_upstream(
        v2_preregistration=v2_preregistration,
        formal_metric_protocol=formal_metric_protocol,
        v2_redesign_spec=v2_redesign_spec,
        v1_protocol=v1_protocol,
        v1_analysis_spec=v1_analysis_spec,
    )
    split_contracts = {
        role: _split_contract(role, role_index)
        for role_index, role in enumerate(SPLIT_ROLES)
    }
    return {
        "schema_version": STAGE2G_SCHEMA_VERSION,
        "preregistration_spec_id": STAGE2G_SPEC_ID,
        "evidence_class": STAGE2G_EVIDENCE_CLASS,
        "claim_classification": STAGE2G_CLAIM_CLASSIFICATION,
        "scientific_claim_ready": False,
        "research_question": (
            "do preregistered distance, local-geodesic, and topology measurements retain "
            "the declared preserving-versus-destructive ordering across fresh line, cycle, "
            "and tree observer-frame perturbations before any model-facing benchmark"
        ),
        "hypotheses": {
            "primary": (
                "identity and coordinate-permutation frames retain declared structure while "
                "rewiring, degree-preserving rewiring, and collapse controls degrade the "
                "appropriate distance or topology endpoint on held-out support"
            ),
            "projection_stability": (
                "a frozen seeded Gaussian random projection preserves the preregistered "
                "metric ordering without evaluation-set tuning"
            ),
            "abstention": "the unseen stochastic-grid family abstains before metric thresholds",
        },
        "upstream_bindings": {
            "stage2f3_preregistration": {
                "preregistration_spec_id": v2_preregistration["preregistration_spec_id"],
                "canonical_sha256": V2_PREREGISTRATION_SPEC_CANONICAL_SHA256,
            },
            "formal_metric_protocol": {
                "protocol_id": formal_metric_protocol["protocol_id"],
                "canonical_sha256": FORMAL_METRIC_PROTOCOL_CANONICAL_SHA256,
            },
            "stage2f4_calibration_receipt": {
                "canonical_sha256": STAGE2F6_CALIBRATION_CANONICAL_SHA256,
                "external_package_revalidated_during_default_validation": False,
            },
            "stage2f5_primary_receipt": {
                "canonical_sha256": STAGE2F6_PRIMARY_CANONICAL_SHA256,
                "external_package_revalidated_during_default_validation": False,
            },
            "stage2f6_replication_receipt": {
                "replication_evaluation_id": STAGE2F6_REPLICATION_EVALUATION_ID,
                "canonical_sha256": STAGE2F6_REPLICATION_CANONICAL_SHA256,
                "support_digest": STAGE2F6_REPLICATION_SUPPORT_DIGEST,
                "required_outcome_status": "PASS_REPLICATION_GATE",
                "external_package_revalidated_during_default_validation": False,
            },
        },
        "family_contract": {
            "recognition_family_ids": list(REQUIRED_FAMILIES),
            "point_count_per_latent_instance": 16,
            "out_of_library_family_id": "stochastic_grid_out_of_recognition_library",
            "out_of_library_decision": "ABSTAIN_BEFORE_METRIC_APPLICATION",
            "no_geometry_control_id": "seeded_distance_permutation",
            "new_family_requires_matched_controls": True,
        },
        "observer_frame_contract": {
            "source_embedding": {
                "dimension": 8,
                "construction": "seeded_isometric_embedding_of_intrinsic_fixture",
                "truth_access_after_construction": "forbidden_to_observer_adapter",
            },
            "exact_preserving_transform_ids": list(PRESERVING_TRANSFORMS),
            "projection_perturbation": {
                "transform_id": "seeded_gaussian_random_projection",
                "source_dimension": 8,
                "target_dimension": 4,
                "entry_distribution": "standard_normal",
                "normalization": "divide_by_sqrt_target_dimension",
                "matrix_source": "observer_frame_transform_seed_namespace",
                "parameter_refit": "forbidden",
            },
            "destructive_transform_ids": list(DESTRUCTIVE_TRANSFORMS),
            "topology_transform_semantics": {
                "edge_rewiring": "seeded_unconstrained_rewiring_then_shortest_path_distances",
                "degree_preserving_rewiring": (
                    "seeded_double_edge_swaps_preserving_degree_sequence_then_shortest_path_distances"
                ),
                "disconnected_graph_policy": "fail_closed",
            },
        },
        "nuisance_contract": {
            "observation_noise_amplitudes": [0.0, 0.0075, 0.015, 0.03],
            "missing_point_counts": [0, 2, 4],
            "complete_case_deletion": "forbidden",
            "imputation": "forbidden",
            "missing_or_nonfinite_policy": "fail_closed",
        },
        "measurement_contract": {
            "primary_metric_ids": list(PRIMARY_METRIC_IDS),
            "topology_adapter": {
                "adapter_id": "threshold_graph_signature_stage2g_v1",
                "input": "immutable_observer_distance_or_graph_output",
                "required_topology_classes": ["path_graph", "cycle_graph", "tree_graph"],
                "parameter_selection_roles": ["METRIC_TRAINING", "CALIBRATION"],
                "primary_or_replication_parameter_selection": "forbidden",
                "result_id_and_canonical_digest_required": True,
            },
            "SO_v1_status": "audit_only_after_all_bound_components_validate",
            "deferred_metric_families": list(DEFERRED_METRIC_FAMILIES),
            "deferred_metrics_implied_by_stage2g": False,
        },
        "split_contracts": split_contracts,
        "analysis_spec_requirements": {
            "required_before_any_metric_value_read": True,
            "must_freeze": [
                "scale_estimators_and_support",
                "PS_v1_decision_rule",
                "LGD_v1_local_radius_and_support",
                "topology_adapter_parameter_rule",
                "projection_stability_ranking_rule",
                "family_and_endpoint_gate_logic",
                "tie_breaks",
                "multiplicity_policy",
                "uncertainty_method",
                "failure_and_abstention_rules",
            ],
            "numeric_scale_threshold_radius_or_adapter_parameter_selected_here": False,
            "primary_or_replication_feedback": "forbidden",
        },
        "held_out_gate_contract": {
            "primary_and_replication_reported_separately": True,
            "pooling": "forbidden",
            "all_declared_family_frame_endpoint_cells_required": True,
            "identity_coordinate_permutation_equivalence": (
                "exact_after_declared_rounding_for_distance_based_endpoints"
            ),
            "preserving_destructive_ordering": "must_match_frozen_analysis_spec",
            "no_geometry_decision": "REJECT",
            "out_of_library_decision": "ABSTAIN",
            "uncertainty": {
                "method": "family_stratified_percentile_cluster_bootstrap",
                "cluster_unit": "latent_fixture_instance_seed",
                "matched_conditions_remain_with_cluster": True,
                "resample_count": 10000,
                "confidence_level": 0.95,
                "primary_bootstrap_seed": 53031,
                "replication_bootstrap_seed": 53033,
                "quantile_definition": "Hyndman_Fan_type_7_linear_interpolation",
            },
        },
        "leakage_firewall": {
            "target_or_truth_reaches_observer_adapter": "fail_closed",
            "cross_role_seed_or_case_overlap": "fail_closed",
            "metric_training_feedback_into_reserved_support": "forbidden",
            "calibration_feedback_after_lock": "forbidden",
            "primary_feedback_into_any_upstream_artifact": "forbidden",
            "replication_feedback_into_any_upstream_artifact": "forbidden",
            "stage2f_support_reuse": "forbidden",
            "primary_replication_pooling": "forbidden",
        },
        "execution_authorization": {
            "current_contract_authorizes_fixture_generation": False,
            "current_contract_authorizes_metric_execution": False,
            "current_contract_authorizes_calibration": False,
            "current_contract_authorizes_primary": False,
            "current_contract_authorizes_replication": False,
            "current_contract_authorizes_model_inference": False,
            "current_contract_authorizes_stage3": False,
            "next_authorized_artifact": (
                "deterministic_stage2g_generator_and_premeasurement_analysis_spec_implementation"
            ),
        },
        "artifact_policy": {
            "generated_artifact_location": "outside_git",
            "committed_contract_contains_metric_values": False,
            "raw_or_per_case_payload_persistence": "forbidden",
            "aggregate_and_digest_packages_only": True,
            "failure_preservation": "required",
            "retry_after_held_out_failure": "forbidden_without_new_version_and_fresh_support",
        },
        "ui_read_model_contract": {
            "design_may_begin": True,
            "implementation_requires_frozen_stage2g_output_schema": True,
            "allowed_fields": [
                "artifact_ids_and_digests",
                "claim_and_evidence_classes",
                "observer_frame_ids",
                "aggregate_endpoint_points_and_intervals",
                "gate_statuses_and_blockers",
                "run_state_and_machine_headroom_metadata",
            ],
            "research_recomputation": "forbidden",
            "raw_prompt_activation_logit_or_hidden_state_rendering": "forbidden",
            "missing_or_failed_gate_visibility": "required",
        },
        "stage_scope": {
            "stage_id": "stage2g_model_entry_preregistration",
            "contract_only": True,
            "fixture_support_generated": False,
            "metric_values_read": False,
            "calibration_payloads_read": False,
            "primary_payloads_read": False,
            "replication_payloads_read": False,
            "model_inference_used": False,
            "stage3_execution_authorized": False,
        },
        "stop_conditions": [
            "any_upstream_binding_mismatch",
            "any_cross_role_seed_or_case_overlap",
            "any_truth_or_target_access_by_observer_adapter",
            "any_metric_value_read_before_analysis_spec_freeze",
            "any_primary_or_replication_parameter_tuning",
            "any_primary_replication_pooling",
            "any_raw_or_per_case_payload_persistence",
            "any_held_out_retry_under_same_version",
            "any_model_load_or_inference_before_separate_stage3_authorization",
        ],
        "limitations": [
            "contract-only artifact; no Stage 2G support, metric, calibration, or held-out result exists",
            "the Stage 2F6 receipts bind prior aggregate evidence but are not reopened during default validation",
            "passing this validator authorizes only the next payload-free implementation slice",
            "this is not model-facing metric validation, model evidence, or scientific evidence",
        ],
    }


def validate_stage2g_preregistration_spec(
    payload: dict[str, Any],
    *,
    v2_preregistration: dict[str, Any],
    formal_metric_protocol: dict[str, Any],
    v2_redesign_spec: dict[str, Any],
    v1_protocol: dict[str, Any],
    v1_analysis_spec: dict[str, Any],
) -> dict[str, Any]:
    errors: list[str] = []
    try:
        expected = build_stage2g_preregistration_spec(
            v2_preregistration=v2_preregistration,
            formal_metric_protocol=formal_metric_protocol,
            v2_redesign_spec=v2_redesign_spec,
            v1_protocol=v1_protocol,
            v1_analysis_spec=v1_analysis_spec,
        )
    except (KeyError, TypeError, ValueError) as error:
        expected = None
        errors.append(f"upstream_binding_error:{type(error).__name__}")
    if payload.get("schema_version") != STAGE2G_SCHEMA_VERSION:
        errors.append("invalid_stage2g_schema_version")
    if payload.get("preregistration_spec_id") != STAGE2G_SPEC_ID:
        errors.append("invalid_stage2g_spec_id")
    if payload.get("evidence_class") != STAGE2G_EVIDENCE_CLASS:
        errors.append("invalid_stage2g_evidence_class")
    if payload.get("claim_classification") != STAGE2G_CLAIM_CLASSIFICATION:
        errors.append("invalid_stage2g_claim_classification")
    if payload.get("scientific_claim_ready") is not False:
        errors.append("scientific_claim_ready_must_be_false")
    prohibited = sorted(
        PROHIBITED_RESULT_OR_PAYLOAD_FIELDS.intersection(_iter_field_names(payload))
    )
    if prohibited:
        errors.append("stage2g_preregistration_contains_result_model_or_payload_fields")
    try:
        if payload["family_contract"]["recognition_family_ids"] != list(REQUIRED_FAMILIES):
            errors.append("stage2g_family_contract_mismatch")
        if payload["observer_frame_contract"]["exact_preserving_transform_ids"] != list(
            PRESERVING_TRANSFORMS
        ):
            errors.append("stage2g_preserving_transform_contract_mismatch")
        if payload["observer_frame_contract"]["destructive_transform_ids"] != list(
            DESTRUCTIVE_TRANSFORMS
        ):
            errors.append("stage2g_destructive_transform_contract_mismatch")
        if payload["measurement_contract"]["primary_metric_ids"] != list(PRIMARY_METRIC_IDS):
            errors.append("stage2g_measurement_bundle_mismatch")
        if payload["measurement_contract"]["deferred_metric_families"] != list(
            DEFERRED_METRIC_FAMILIES
        ):
            errors.append("stage2g_deferred_metric_boundary_mismatch")
    except (KeyError, TypeError):
        errors.append("invalid_stage2g_family_frame_or_metric_contract")
    try:
        seed_sets: list[set[int]] = []
        for role in SPLIT_ROLES:
            split = payload["split_contracts"][role]
            if split["role"] != role or split["cluster_count_per_family"] != 16:
                errors.append("stage2g_split_role_contract_mismatch")
            for namespace in SEED_NAMESPACES:
                seed_sets.append(set(_seed_values(split["seed_namespaces"][namespace])))
        for index, seed_set in enumerate(seed_sets):
            if any(seed_set.intersection(other) for other in seed_sets[index + 1 :]):
                errors.append("stage2g_reserved_seed_namespace_overlap")
                break
    except (KeyError, TypeError, ValueError):
        errors.append("invalid_stage2g_reserved_seed_contract")
    try:
        scope = payload["stage_scope"]
        if scope.get("contract_only") is not True or any(
            scope.get(field) is not False
            for field in (
                "fixture_support_generated",
                "metric_values_read",
                "calibration_payloads_read",
                "primary_payloads_read",
                "replication_payloads_read",
                "model_inference_used",
                "stage3_execution_authorized",
            )
        ):
            errors.append("stage2g_must_remain_contract_only_and_execution_blocked")
        authority = payload["execution_authorization"]
        if any(
            authority.get(field) is not False
            for field in (
                "current_contract_authorizes_fixture_generation",
                "current_contract_authorizes_metric_execution",
                "current_contract_authorizes_calibration",
                "current_contract_authorizes_primary",
                "current_contract_authorizes_replication",
                "current_contract_authorizes_model_inference",
                "current_contract_authorizes_stage3",
            )
        ):
            errors.append("stage2g_execution_authority_must_be_false")
    except (KeyError, TypeError):
        errors.append("invalid_stage2g_scope_or_authorization_contract")
    try:
        projection = payload["observer_frame_contract"]["projection_perturbation"]
        if (
            projection["source_dimension"] != 8
            or projection["target_dimension"] != 4
            or projection["parameter_refit"] != "forbidden"
        ):
            errors.append("stage2g_random_projection_contract_mismatch")
        if payload["analysis_spec_requirements"]["required_before_any_metric_value_read"] is not True:
            errors.append("stage2g_analysis_spec_must_precede_metric_values")
        if (
            payload["analysis_spec_requirements"][
                "numeric_scale_threshold_radius_or_adapter_parameter_selected_here"
            ]
            is not False
        ):
            errors.append("stage2g_preregistration_must_not_select_numeric_parameters")
    except (KeyError, TypeError):
        errors.append("invalid_stage2g_projection_or_analysis_contract")
    actual_sha256 = canonical_json_sha256(payload)
    expected_sha256 = canonical_json_sha256(expected) if expected is not None else None
    if expected is not None and actual_sha256 != expected_sha256:
        errors.append("stage2g_preregistration_does_not_match_frozen_builder")
    if actual_sha256 != STAGE2G_SPEC_CANONICAL_SHA256:
        errors.append("stage2g_preregistration_canonical_sha256_mismatch")
    return {
        "schema_version": STAGE2G_VALIDATION_SCHEMA_VERSION,
        "evidence_class": "PREEXECUTION_MODEL_ENTRY_PREREGISTRATION_VALIDATION",
        "claim_classification": STAGE2G_CLAIM_CLASSIFICATION,
        "valid": not errors,
        "errors": sorted(set(errors)),
        "preregistration_spec_id": payload.get("preregistration_spec_id"),
        "expected_preregistration_spec_sha256": expected_sha256,
        "actual_preregistration_spec_sha256": actual_sha256,
        "stage2g_preregistration_ready": not errors,
        "stage2f6_external_packages_revalidated": False,
        "fixture_support_generated": False,
        "metric_values_read": False,
        "calibration_payloads_read": False,
        "primary_payloads_read": False,
        "replication_payloads_read": False,
        "model_inference_used": False,
        "stage3_execution_authorized": False,
        "scientific_claim_ready": False,
        "next_step": "implement_guarded_stage2g_metric_training_and_calibration_runners",
        "limitations": [
            "validates the frozen Stage 2G contract without generating or reading support",
            "does not authorize metric execution, calibration, held-out evaluation, or model inference",
        ],
    }


def _resolve(repo_root: Path, path: Path) -> Path:
    return path.resolve() if path.is_absolute() else (repo_root / path).resolve()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Validate the payload-free Stage 2G model-entry preregistration contract."
    )
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--spec", type=Path, default=STAGE2G_SPEC_PATH)
    parser.add_argument(
        "--v2-preregistration", type=Path, default=V2_PREREGISTRATION_SPEC_PATH
    )
    parser.add_argument("--v2-redesign-spec", type=Path, default=V2_REDESIGN_SPEC_PATH)
    parser.add_argument("--v1-protocol", type=Path, default=V1_PROTOCOL_PATH)
    parser.add_argument("--v1-analysis-spec", type=Path, default=ANALYSIS_SPEC_PATH)
    parser.add_argument(
        "--formal-metric-protocol", type=Path, default=FORMAL_METRIC_PROTOCOL_PATH
    )
    args = parser.parse_args(argv)
    repo_root = args.repo_root.resolve()
    try:
        spec = load_json_object(_resolve(repo_root, args.spec))
        v2_preregistration = load_json_object(_resolve(repo_root, args.v2_preregistration))
        v2_redesign_spec = load_json_object(_resolve(repo_root, args.v2_redesign_spec))
        v1_protocol = load_json_object(_resolve(repo_root, args.v1_protocol))
        v1_analysis_spec = load_json_object(_resolve(repo_root, args.v1_analysis_spec))
        formal_metric_protocol = load_json_object(
            _resolve(repo_root, args.formal_metric_protocol)
        )
        validation = validate_stage2g_preregistration_spec(
            spec,
            v2_preregistration=v2_preregistration,
            formal_metric_protocol=formal_metric_protocol,
            v2_redesign_spec=v2_redesign_spec,
            v1_protocol=v1_protocol,
            v1_analysis_spec=v1_analysis_spec,
        )
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as error:
        validation = {
            "schema_version": STAGE2G_VALIDATION_SCHEMA_VERSION,
            "evidence_class": "PREEXECUTION_MODEL_ENTRY_PREREGISTRATION_VALIDATION",
            "claim_classification": STAGE2G_CLAIM_CLASSIFICATION,
            "valid": False,
            "errors": [f"stage2g_preregistration_input_error:{type(error).__name__}:{error}"],
            "fixture_support_generated": False,
            "metric_values_read": False,
            "calibration_payloads_read": False,
            "primary_payloads_read": False,
            "replication_payloads_read": False,
            "model_inference_used": False,
            "stage3_execution_authorized": False,
            "scientific_claim_ready": False,
        }
    emit_validation_result(validation)


if __name__ == "__main__":
    main()
