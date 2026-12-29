from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Iterable

from neural_geometry.artifact_io import canonical_json_sha256, load_json_object
from neural_geometry.cli_validation import emit_validation_result
from neural_geometry.formal_metrics import (
    FORMAL_METRIC_IDS,
    FORMAL_METRIC_PROTOCOL_ID,
    validate_formal_metric_protocol,
)


KNOWN_GEOMETRY_PROTOCOL_SCHEMA_VERSION = "sno.known_geometry_measurement_protocol.v1"
KNOWN_GEOMETRY_PROTOCOL_VALIDATION_SCHEMA_VERSION = (
    "sno.known_geometry_measurement_protocol_validation.v1"
)
KNOWN_GEOMETRY_PROTOCOL_ID = "known_geometry_measurement_protocol_v1"
KNOWN_GEOMETRY_EVIDENCE_CLASS = "PREREGISTRATION_MEASUREMENT_CONTRACT"
KNOWN_GEOMETRY_CLAIM_CLASSIFICATION = "contract_only_not_measurement_evidence"
KNOWN_GEOMETRY_PROTOCOL_CANONICAL_SHA256 = (
    "e1bcfbca779a8a6461f2b436e93691a8f9b050526e894b7da33047b3f73e1d70"
)
FORMAL_METRIC_PROTOCOL_PATH = "protocols/metric_contracts/sno_formal_metrics_v1.json"
FORMAL_METRIC_PROTOCOL_CANONICAL_SHA256 = (
    "de241a2a32e0799ea6e9555e82d4a607a6e19d2035f7bc82bf88596c4cb5fbe1"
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
    "control_transform",
)
PILOT_FAMILIES = ("stochastic_line", "stochastic_cycle")
STAGE2_FAMILY_UNIVERSE = (
    "stochastic_line",
    "stochastic_cycle",
    "stochastic_tree",
    "stochastic_grid",
    "stochastic_torus_like",
    "stochastic_branched",
    "stochastic_stratified",
    "noisy_observer",
    "density_shifted",
    "missing_patch",
    "no_geometry",
    "out_of_library",
)
STAGE2_CONTROL_UNIVERSE = (
    "identity",
    "random_projection",
    "coordinate_permutation",
    "edge_rewiring",
    "degree_preserving_rewiring",
    "no_geometry",
    "destructive_control",
)
STAGE2_MEASUREMENT_FAMILIES = (
    "formal_distance_preservation",
    "stress_and_rank",
    "neighborhood_precision_recall",
    "graph_recovery",
    "spectral",
    "geodesic",
    "justified_persistence",
    "competing_guidance_lgdisc",
)
REQUIRED_BASELINE_IDS = (
    "observed_pairwise_distance",
    "rank_only_distance",
    "seeded_distance_permutation",
)
PROHIBITED_FIELD_NAMES = (
    "activation",
    "confidence_interval",
    "gate_result",
    "logits",
    "model_key",
    "model_revision",
    "observed_value",
    "output",
    "p_value",
    "prompt",
    "raw_payload",
    "raw_payload_uri",
    "result",
    "results",
    "score",
    "scores",
)


def _split_role(
    role: str,
    *,
    base_seed: int,
    allowed_use: str,
    threshold_selection_authorized: bool,
    scale_selection_authorized: bool,
    post_calibration_lock_evaluation_eligible: bool,
) -> dict[str, Any]:
    return {
        "role": role,
        "latent_instance_id_prefix": role.lower(),
        "allowed_use": allowed_use,
        "threshold_selection_authorized": threshold_selection_authorized,
        "scale_selection_authorized": scale_selection_authorized,
        "post_calibration_lock_evaluation_eligible": post_calibration_lock_evaluation_eligible,
        "seeds": {
            namespace: [base_seed + namespace_index * 100 + 1, base_seed + namespace_index * 100 + 2]
            for namespace_index, namespace in enumerate(SEED_NAMESPACES)
        },
    }


def build_known_geometry_protocol() -> dict[str, Any]:
    return {
        "schema_version": KNOWN_GEOMETRY_PROTOCOL_SCHEMA_VERSION,
        "protocol_id": KNOWN_GEOMETRY_PROTOCOL_ID,
        "evidence_class": KNOWN_GEOMETRY_EVIDENCE_CLASS,
        "claim_classification": KNOWN_GEOMETRY_CLAIM_CLASSIFICATION,
        "scientific_claim_ready": False,
        "raw_payloads_required": False,
        "model_inference_required": False,
        "stage_scope": {
            "stage_id": "stage2a_known_geometry_preregistration",
            "slice_id": "protocol_freeze_and_leakage_firewall",
            "contract_only": True,
            "measurement_execution_authorized": False,
            "calibration_lock_authorized": False,
            "primary_evaluation_authorized": False,
            "replication_authorized": False,
            "ordered_next_artifacts": [
                "sno.known_geometry_generator_validation.v1",
                "sno.known_geometry_analysis_spec.v1",
                "sno.known_geometry_calibration_lock.v1",
            ],
        },
        "formal_metric_binding": {
            "path": FORMAL_METRIC_PROTOCOL_PATH,
            "protocol_id": FORMAL_METRIC_PROTOCOL_ID,
            "digest_kind": "canonical_json_sha256",
            "canonical_sha256": FORMAL_METRIC_PROTOCOL_CANONICAL_SHA256,
            "evaluation_support_scale_fitting": "forbidden",
        },
        "family_scope": {
            "pilot_families": list(PILOT_FAMILIES),
            "declared_stage2_family_universe": list(STAGE2_FAMILY_UNIVERSE),
            "full_family_library_complete": False,
            "expansion_policy": "each_deferred_family_requires_matched_controls_before_execution",
        },
        "control_scope": {
            "declared_stage2_control_universe": list(STAGE2_CONTROL_UNIVERSE),
            "pilot_controls": [
                "identity",
                "collapse_to_point",
                "x_axis_projection",
                "seeded_distance_permutation",
                "unseen_family_holdout",
            ],
            "full_control_library_complete": False,
            "expansion_policy": "every_new_family_requires_preserving_destructive_and_abstention_coverage",
        },
        "measurement_scope": {
            "formal_metric_ids": list(FORMAL_METRIC_IDS),
            "declared_stage2_measurement_families": list(STAGE2_MEASUREMENT_FAMILIES),
            "full_measurement_adapter_set_complete": False,
            "persistence_policy": "requires_justified_method_and_scale_sensitivity_before_execution",
            "lgdisc_policy": "requires_multiple_competing_guidance_fields_before_execution",
        },
        "recognition_library": {
            "library_id": "known_geometry_pilot_recognition_library_v1",
            "member_families": list(PILOT_FAMILIES),
            "out_of_library_decision": "ABSTAIN",
            "control_roles_bypass_membership": [
                "PRESERVING_CONTROL",
                "DESTRUCTIVE_CONTROL",
                "NO_GEOMETRY_CONTROL",
            ],
            "control_role_recognition_behavior": (
                "bypass_membership_check_but_require_frozen_metric_decision"
            ),
            "expected_decision_usage": "posthoc_gate_comparison_only",
            "decision_flow": [
                "CONTROL_ROLE_BYPASSES_RECOGNITION_ONLY",
                "NONCONTROL_OUT_OF_LIBRARY_RETURNS_ABSTAIN",
                "OTHERWISE_APPLY_FROZEN_METRIC_DECISION_RULE",
                "COMPARE_OBSERVED_TO_EXPECTED_POSTHOC",
            ],
        },
        "matched_control_policy": {
            "pairing_unit": "matched_control_group_id",
            "shared_fields": [
                "split_role",
                "generator_configuration_canonical_sha256",
                "latent_instance_id",
                "latent_generation_seed",
                "latent_truth_canonical_sha256",
                "observation_noise_seed",
                "missingness_seed",
                "nuisance_configuration_canonical_sha256",
            ],
            "varied_fields": ["transform_id", "control_transform_seed"],
            "groups": [
                {
                    "matched_control_group_id": "line_shared_latent",
                    "family_id": "stochastic_line",
                    "preserving_condition_id": "line_identity",
                    "destructive_condition_id": "line_point_collapse",
                },
                {
                    "matched_control_group_id": "cycle_shared_latent",
                    "family_id": "stochastic_cycle",
                    "preserving_condition_id": "cycle_identity",
                    "destructive_condition_id": "cycle_axis_collapse",
                },
            ],
        },
        "conditions": [
            {
                "condition_id": "line_identity",
                "family_id": "stochastic_line",
                "matched_control_group_id": "line_shared_latent",
                "role": "PRESERVING_CONTROL",
                "transform_id": "identity",
                "expected_decision": "PRESERVE",
            },
            {
                "condition_id": "line_point_collapse",
                "family_id": "stochastic_line",
                "matched_control_group_id": "line_shared_latent",
                "role": "DESTRUCTIVE_CONTROL",
                "transform_id": "collapse_to_point",
                "expected_decision": "REJECT",
            },
            {
                "condition_id": "cycle_identity",
                "family_id": "stochastic_cycle",
                "matched_control_group_id": "cycle_shared_latent",
                "role": "PRESERVING_CONTROL",
                "transform_id": "identity",
                "expected_decision": "PRESERVE",
            },
            {
                "condition_id": "cycle_axis_collapse",
                "family_id": "stochastic_cycle",
                "matched_control_group_id": "cycle_shared_latent",
                "role": "DESTRUCTIVE_CONTROL",
                "transform_id": "x_axis_projection",
                "expected_decision": "REJECT",
            },
            {
                "condition_id": "no_geometry_control",
                "family_id": "no_geometry",
                "role": "NO_GEOMETRY_CONTROL",
                "transform_id": "seeded_distance_permutation",
                "expected_decision": "REJECT",
            },
            {
                "condition_id": "stratified_out_of_recognition_library",
                "family_id": "stochastic_stratified",
                "role": "OUT_OF_LIBRARY",
                "transform_id": "unseen_family_holdout",
                "expected_decision": "ABSTAIN",
            },
        ],
        "baselines": [
            {
                "baseline_id": "observed_pairwise_distance",
                "input_boundary": "observed_frame_only",
            },
            {
                "baseline_id": "rank_only_distance",
                "input_boundary": "observed_frame_only",
            },
            {
                "baseline_id": "seeded_distance_permutation",
                "input_boundary": "observed_frame_only",
            },
        ],
        "split_policy": {
            "assignment_unit": "latent_fixture_instance",
            "cross_role_overlap_policy": "zero_for_every_seed_namespace_and_latent_instance_id",
            "condition_coverage": (
                "every_pilot_family_has_matched_preserving_and_destructive_conditions_in_every_split"
            ),
            "roles": [
                _split_role(
                    "METRIC_TRAINING",
                    base_seed=1000,
                    allowed_use="fit_preregistered_non_threshold_metric_and_baseline_parameters_only",
                    threshold_selection_authorized=False,
                    scale_selection_authorized=False,
                    post_calibration_lock_evaluation_eligible=False,
                ),
                _split_role(
                    "CALIBRATION",
                    base_seed=2000,
                    allowed_use="select_and_lock_preregistered_thresholds_and_disjoint_scale_only",
                    threshold_selection_authorized=True,
                    scale_selection_authorized=True,
                    post_calibration_lock_evaluation_eligible=False,
                ),
                _split_role(
                    "PRIMARY_EVALUATION",
                    base_seed=3000,
                    allowed_use="evaluate_once_against_frozen_calibration_lock_only",
                    threshold_selection_authorized=False,
                    scale_selection_authorized=False,
                    post_calibration_lock_evaluation_eligible=True,
                ),
                _split_role(
                    "REPLICATION",
                    base_seed=4000,
                    allowed_use="independent_replication_against_same_frozen_calibration_lock_only",
                    threshold_selection_authorized=False,
                    scale_selection_authorized=False,
                    post_calibration_lock_evaluation_eligible=True,
                ),
            ],
        },
        "seed_namespace_policy": {
            "namespaces": list(SEED_NAMESPACES),
            "semantic_reproducibility_required": True,
            "same_configuration_and_seed": "byte_identical_semantic_payload",
            "different_latent_generation_seed": "semantic_payload_sha256_must_change",
            "identifier_only_seed_effect": "forbidden",
            "validation_status": "required_before_measurement_execution_not_executed_in_stage2a",
        },
        "provenance_firewall": {
            "artifact_roles": [
                "latent_truth",
                "observation_transform",
                "observed_frame",
                "immutable_observer_output",
                "scoring_target",
            ],
            "observer_adapter_allowed_inputs": ["observed_frame"],
            "observer_adapter_forbidden_inputs": [
                "latent_truth",
                "scoring_target",
                "expected_distances",
                "target_topology",
            ],
            "scoring_evaluator_allowed_inputs": [
                "immutable_observer_output",
                "scoring_target",
                "formal_metric_protocol",
                "frozen_calibration_lock",
            ],
            "scoring_feedback_to_observer_adapter": "forbidden",
            "target_or_truth_consumption_by_measurement_adapter": "forbidden",
        },
        "scale_policy": {
            "selection_support": "CALIBRATION_only",
            "evaluation_support_scale_fitting": "forbidden",
            "primary_or_replication_refitting": "forbidden",
            "required_binding": "frozen_calibration_lock_id_and_sha256",
        },
        "threshold_policy": {
            "numeric_thresholds_selected_in_stage2a": False,
            "candidate_definition_support": "METRIC_TRAINING_only",
            "selection_and_lock_support": "CALIBRATION_only",
            "threshold_scope": (
                "one_global_threshold_per_metric_id_across_all_pilot_families_conditions_and_split_roles"
            ),
            "condition_specific_thresholds": "forbidden",
            "decision_rule_binding": "required_analysis_spec_id_and_canonical_sha256",
            "decision_function_allowed_inputs": [
                "metric_id",
                "metric_value",
                "metric_direction",
                "recognition_library_membership",
                "frozen_threshold",
            ],
            "decision_function_forbidden_inputs": [
                "condition_id",
                "expected_decision",
                "split_role",
                "family_id",
                "seed",
                "ground_truth",
            ],
            "evaluation_support_threshold_fitting": "forbidden",
            "primary_or_replication_tuning": "forbidden",
            "required_before_primary_or_replication": "valid_frozen_calibration_lock",
        },
        "uncertainty_policy": {
            "independent_statistical_unit": "latent_fixture_instance",
            "resampling_unit": "latent_fixture_instance_seed",
            "point_pair_or_prompt_resampling": "forbidden",
            "primary_and_replication_reported_separately": True,
            "interval_method": "must_be_frozen_in_precalibration_analysis_spec",
        },
        "precalibration_analysis_spec": {
            "required_before_calibration_payload_read": True,
            "required_binding": "protocol_and_generator_validation_ids_and_canonical_sha256",
            "required_fields": [
                "decision_rule",
                "selection_objective",
                "estimator",
                "tie_break",
                "failure_rule",
                "interval_method",
                "resampling_count",
                "latent_instance_resampling_unit",
            ],
            "calibration_results_allowed": False,
        },
        "artifact_policy": {
            "generated_payload_location": "outside_git",
            "report_destination_state": "absent_or_empty",
            "report_package_file_set": "exact_and_validator_enforced",
            "source_bindings": "canonical_sha256_required",
            "recomputation": "required_from_bound_source_artifacts",
            "protocol_contains_measurement_results": False,
        },
        "artifact_lineage_policy": {
            "required_binding_chain": [
                {
                    "artifact_schema": "sno.known_geometry_generator_validation.v1",
                    "must_bind": ["protocol_id", "protocol_canonical_sha256"],
                },
                {
                    "artifact_schema": "sno.known_geometry_analysis_spec.v1",
                    "must_bind": [
                        "protocol_id",
                        "protocol_canonical_sha256",
                        "generator_validation_id",
                        "generator_validation_canonical_sha256",
                    ],
                },
                {
                    "artifact_schema": "sno.known_geometry_calibration_lock.v1",
                    "must_bind": [
                        "protocol_id",
                        "protocol_canonical_sha256",
                        "generator_validation_id",
                        "generator_validation_canonical_sha256",
                        "analysis_spec_id",
                        "analysis_spec_canonical_sha256",
                    ],
                },
                {
                    "artifact_schema": "sno.known_geometry_held_out_execution.v1",
                    "must_bind": [
                        "protocol_id",
                        "protocol_canonical_sha256",
                        "generator_validation_id",
                        "generator_validation_canonical_sha256",
                        "analysis_spec_id",
                        "analysis_spec_canonical_sha256",
                        "calibration_lock_id",
                        "calibration_lock_canonical_sha256",
                    ],
                },
            ],
            "missing_or_mismatched_binding": "fail_closed",
        },
        "failure_policy": {
            "missing_or_nonfinite_values": "fail_closed",
            "imputation": "forbidden",
            "complete_case_deletion": "forbidden",
            "failed_controls": "preserve_and_block_claims",
            "abstention_reclassification": "forbidden",
        },
        "prohibited_fields": list(PROHIBITED_FIELD_NAMES),
        "limitations": [
            "This artifact freezes a preregistration contract and contains no measurement evidence.",
            "The current deterministic v0 synthetic suite is not a Stage 2 replication source.",
            "No generator, calibration lock, primary evaluation, replication, or uncertainty interval is executed here.",
            "Passing this validator does not establish metric validity, topology recovery, model behavior, or safety.",
        ],
    }


def _iter_field_names(value: object) -> Iterable[str]:
    if isinstance(value, dict):
        for key, nested in value.items():
            if isinstance(key, str):
                yield key
            yield from _iter_field_names(nested)
    elif isinstance(value, list):
        for nested in value:
            yield from _iter_field_names(nested)


def _validate_split_policy(payload: dict[str, Any], errors: list[str]) -> None:
    split_policy = payload.get("split_policy")
    if not isinstance(split_policy, dict):
        errors.append("missing_split_policy")
        return
    roles = split_policy.get("roles")
    if not isinstance(roles, list):
        errors.append("missing_split_roles")
        return
    by_role = {
        role.get("role"): role
        for role in roles
        if isinstance(role, dict) and isinstance(role.get("role"), str)
    }
    if set(by_role) != set(SPLIT_ROLES) or len(roles) != len(SPLIT_ROLES):
        errors.append("split_roles_must_be_exact_and_complete")
    prefixes = [role.get("latent_instance_id_prefix") for role in roles if isinstance(role, dict)]
    valid_prefixes = [prefix for prefix in prefixes if isinstance(prefix, str) and prefix]
    if len(valid_prefixes) != len(roles) or len(valid_prefixes) != len(set(valid_prefixes)):
        errors.append("latent_instance_namespaces_must_be_disjoint")
    for namespace in SEED_NAMESPACES:
        seen: set[int] = set()
        for role in roles:
            if not isinstance(role, dict):
                continue
            seeds = role.get("seeds")
            values = seeds.get(namespace) if isinstance(seeds, dict) else None
            if (
                not isinstance(values, list)
                or not values
                or any(isinstance(value, bool) or not isinstance(value, int) for value in values)
                or len(values) != len(set(values))
            ):
                errors.append(f"{namespace}_seeds_must_be_nonempty_unique_integers")
                continue
            overlap = seen.intersection(values)
            if overlap:
                errors.append(f"{namespace}_seed_overlap_across_split_roles")
            seen.update(values)
    for role_name in ("PRIMARY_EVALUATION", "REPLICATION"):
        role = by_role.get(role_name, {})
        if role.get("threshold_selection_authorized") is not False:
            errors.append(f"{role_name.lower()}_threshold_tuning_forbidden")
        if role.get("scale_selection_authorized") is not False:
            errors.append(f"{role_name.lower()}_scale_fitting_forbidden")
        if role.get("post_calibration_lock_evaluation_eligible") is not True:
            errors.append(f"{role_name.lower()}_post_lock_eligibility_required")
    calibration = by_role.get("CALIBRATION", {})
    if calibration.get("threshold_selection_authorized") is not True:
        errors.append("calibration_threshold_selection_required")
    if calibration.get("scale_selection_authorized") is not True:
        errors.append("calibration_scale_selection_required")
    for role_name in ("METRIC_TRAINING", "CALIBRATION"):
        if by_role.get(role_name, {}).get("post_calibration_lock_evaluation_eligible") is not False:
            errors.append(f"{role_name.lower()}_evaluation_ineligible")


def _validate_conditions(payload: dict[str, Any], errors: list[str]) -> None:
    conditions = payload.get("conditions")
    if not isinstance(conditions, list):
        errors.append("missing_conditions")
        return
    condition_ids = [item.get("condition_id") for item in conditions if isinstance(item, dict)]
    valid_condition_ids = [item for item in condition_ids if isinstance(item, str) and item]
    if len(valid_condition_ids) != len(conditions) or len(valid_condition_ids) != len(set(valid_condition_ids)):
        errors.append("condition_ids_must_be_unique")
    for family in PILOT_FAMILIES:
        family_conditions = [item for item in conditions if isinstance(item, dict) and item.get("family_id") == family]
        roles = {
            item["role"]: item.get("expected_decision")
            for item in family_conditions
            if isinstance(item.get("role"), str)
        }
        if roles.get("PRESERVING_CONTROL") != "PRESERVE":
            errors.append(f"{family}_preserving_control_required")
        if roles.get("DESTRUCTIVE_CONTROL") != "REJECT":
            errors.append(f"{family}_destructive_control_required")
        preserving = next(
            (item for item in family_conditions if item.get("role") == "PRESERVING_CONTROL"), None
        )
        destructive = next(
            (item for item in family_conditions if item.get("role") == "DESTRUCTIVE_CONTROL"), None
        )
        if (
            not isinstance(preserving, dict)
            or not isinstance(destructive, dict)
            or not isinstance(preserving.get("matched_control_group_id"), str)
            or preserving.get("matched_control_group_id") != destructive.get("matched_control_group_id")
        ):
            errors.append(f"{family}_matched_control_latent_binding_required")
    out_of_library = [
        item for item in conditions if isinstance(item, dict) and item.get("role") == "OUT_OF_LIBRARY"
    ]
    if len(out_of_library) != 1 or out_of_library[0].get("expected_decision") != "ABSTAIN":
        errors.append("out_of_library_condition_must_abstain")
    no_geometry = [
        item for item in conditions if isinstance(item, dict) and item.get("role") == "NO_GEOMETRY_CONTROL"
    ]
    if len(no_geometry) != 1 or no_geometry[0].get("expected_decision") != "REJECT":
        errors.append("no_geometry_control_must_reject")
    recognition_library = payload.get("recognition_library")
    if (
        not isinstance(recognition_library, dict)
        or recognition_library.get("library_id") != "known_geometry_pilot_recognition_library_v1"
        or recognition_library.get("member_families") != list(PILOT_FAMILIES)
        or recognition_library.get("out_of_library_decision") != "ABSTAIN"
        or recognition_library.get("control_roles_bypass_membership")
        != ["PRESERVING_CONTROL", "DESTRUCTIVE_CONTROL", "NO_GEOMETRY_CONTROL"]
        or recognition_library.get("control_role_recognition_behavior")
        != "bypass_membership_check_but_require_frozen_metric_decision"
        or recognition_library.get("expected_decision_usage") != "posthoc_gate_comparison_only"
        or recognition_library.get("decision_flow")
        != [
            "CONTROL_ROLE_BYPASSES_RECOGNITION_ONLY",
            "NONCONTROL_OUT_OF_LIBRARY_RETURNS_ABSTAIN",
            "OTHERWISE_APPLY_FROZEN_METRIC_DECISION_RULE",
            "COMPARE_OBSERVED_TO_EXPECTED_POSTHOC",
        ]
    ):
        errors.append("pilot_recognition_library_must_be_exact")
    elif out_of_library and out_of_library[0].get("family_id") in recognition_library["member_families"]:
        errors.append("out_of_library_condition_must_not_be_recognition_library_member")
    matched_policy = payload.get("matched_control_policy")
    expected_group_ids = {"line_shared_latent", "cycle_shared_latent"}
    if not isinstance(matched_policy, dict):
        errors.append("matched_control_policy_required")
    else:
        groups = matched_policy.get("groups")
        group_ids = [
            item.get("matched_control_group_id")
            for item in groups
            if isinstance(groups, list) and isinstance(item, dict)
        ] if isinstance(groups, list) else []
        if (
            matched_policy.get("pairing_unit") != "matched_control_group_id"
            or matched_policy.get("shared_fields")
            != [
                "split_role",
                "generator_configuration_canonical_sha256",
                "latent_instance_id",
                "latent_generation_seed",
                "latent_truth_canonical_sha256",
                "observation_noise_seed",
                "missingness_seed",
                "nuisance_configuration_canonical_sha256",
            ]
            or matched_policy.get("varied_fields") != ["transform_id", "control_transform_seed"]
            or set(item for item in group_ids if isinstance(item, str)) != expected_group_ids
            or len(group_ids) != 2
        ):
            errors.append("matched_control_policy_must_bind_shared_latent_instances")


def _validate_declared_scope(payload: dict[str, Any], errors: list[str]) -> None:
    family_scope = payload.get("family_scope")
    if (
        not isinstance(family_scope, dict)
        or family_scope.get("declared_stage2_family_universe") != list(STAGE2_FAMILY_UNIVERSE)
        or family_scope.get("pilot_families") != list(PILOT_FAMILIES)
        or family_scope.get("full_family_library_complete") is not False
    ):
        errors.append("known_geometry_family_scope_must_be_exact")
    control_scope = payload.get("control_scope")
    if (
        not isinstance(control_scope, dict)
        or control_scope.get("declared_stage2_control_universe") != list(STAGE2_CONTROL_UNIVERSE)
        or control_scope.get("full_control_library_complete") is not False
    ):
        errors.append("known_geometry_control_scope_must_be_exact")
    measurement_scope = payload.get("measurement_scope")
    if (
        not isinstance(measurement_scope, dict)
        or measurement_scope.get("formal_metric_ids") != list(FORMAL_METRIC_IDS)
        or measurement_scope.get("declared_stage2_measurement_families")
        != list(STAGE2_MEASUREMENT_FAMILIES)
        or measurement_scope.get("full_measurement_adapter_set_complete") is not False
    ):
        errors.append("known_geometry_measurement_scope_must_be_exact")
    baselines = payload.get("baselines")
    if not isinstance(baselines, list):
        errors.append("required_baselines_missing")
    else:
        baseline_ids = [item.get("baseline_id") for item in baselines if isinstance(item, dict)]
        boundaries = [item.get("input_boundary") for item in baselines if isinstance(item, dict)]
        if baseline_ids != list(REQUIRED_BASELINE_IDS) or any(
            boundary != "observed_frame_only" for boundary in boundaries
        ):
            errors.append("required_observed_frame_baselines_must_be_exact")


def _validate_firewall_policy(payload: dict[str, Any], errors: list[str]) -> None:
    seed_policy = payload.get("seed_namespace_policy")
    if (
        not isinstance(seed_policy, dict)
        or seed_policy.get("namespaces") != list(SEED_NAMESPACES)
        or seed_policy.get("semantic_reproducibility_required") is not True
        or seed_policy.get("same_configuration_and_seed") != "byte_identical_semantic_payload"
        or seed_policy.get("different_latent_generation_seed")
        != "semantic_payload_sha256_must_change"
        or seed_policy.get("identifier_only_seed_effect") != "forbidden"
        or seed_policy.get("validation_status")
        != "required_before_measurement_execution_not_executed_in_stage2a"
    ):
        errors.append("semantic_seed_validation_contract_must_be_exact")
    provenance = payload.get("provenance_firewall")
    if not isinstance(provenance, dict):
        errors.append("provenance_firewall_required")
    else:
        if provenance.get("observer_adapter_allowed_inputs") != ["observed_frame"]:
            errors.append("observer_adapter_input_boundary_must_be_observed_frame_only")
        if provenance.get("observer_adapter_forbidden_inputs") != [
            "latent_truth",
            "scoring_target",
            "expected_distances",
            "target_topology",
        ]:
            errors.append("observer_adapter_truth_and_target_inputs_must_be_forbidden")
        if provenance.get("target_or_truth_consumption_by_measurement_adapter") != "forbidden":
            errors.append("measurement_adapter_target_leakage_must_be_forbidden")
        if provenance.get("scoring_feedback_to_observer_adapter") != "forbidden":
            errors.append("scoring_feedback_to_observer_must_be_forbidden")
    artifact_policy = payload.get("artifact_policy")
    if not isinstance(artifact_policy, dict):
        errors.append("artifact_policy_required")
    else:
        if artifact_policy.get("generated_payload_location") != "outside_git":
            errors.append("generated_payloads_must_remain_outside_git")
        if artifact_policy.get("report_destination_state") != "absent_or_empty":
            errors.append("report_destination_must_be_absent_or_empty")
        if artifact_policy.get("protocol_contains_measurement_results") is not False:
            errors.append("protocol_must_not_contain_measurement_results")
    failure_policy = payload.get("failure_policy")
    if (
        not isinstance(failure_policy, dict)
        or failure_policy.get("missing_or_nonfinite_values") != "fail_closed"
        or failure_policy.get("imputation") != "forbidden"
        or failure_policy.get("complete_case_deletion") != "forbidden"
        or failure_policy.get("failed_controls") != "preserve_and_block_claims"
        or failure_policy.get("abstention_reclassification") != "forbidden"
    ):
        errors.append("failure_preservation_policy_must_be_exact")
    analysis_spec = payload.get("precalibration_analysis_spec")
    if (
        not isinstance(analysis_spec, dict)
        or analysis_spec.get("required_before_calibration_payload_read") is not True
        or analysis_spec.get("required_binding")
        != "protocol_and_generator_validation_ids_and_canonical_sha256"
        or analysis_spec.get("required_fields")
        != [
            "decision_rule",
            "selection_objective",
            "estimator",
            "tie_break",
            "failure_rule",
            "interval_method",
            "resampling_count",
            "latent_instance_resampling_unit",
        ]
        or analysis_spec.get("calibration_results_allowed") is not False
    ):
        errors.append("precalibration_analysis_spec_must_precede_calibration_read")
    lineage_policy = payload.get("artifact_lineage_policy")
    expected_chain = [
        (
            "sno.known_geometry_generator_validation.v1",
            ["protocol_id", "protocol_canonical_sha256"],
        ),
        (
            "sno.known_geometry_analysis_spec.v1",
            [
                "protocol_id",
                "protocol_canonical_sha256",
                "generator_validation_id",
                "generator_validation_canonical_sha256",
            ],
        ),
        (
            "sno.known_geometry_calibration_lock.v1",
            [
                "protocol_id",
                "protocol_canonical_sha256",
                "generator_validation_id",
                "generator_validation_canonical_sha256",
                "analysis_spec_id",
                "analysis_spec_canonical_sha256",
            ],
        ),
        (
            "sno.known_geometry_held_out_execution.v1",
            [
                "protocol_id",
                "protocol_canonical_sha256",
                "generator_validation_id",
                "generator_validation_canonical_sha256",
                "analysis_spec_id",
                "analysis_spec_canonical_sha256",
                "calibration_lock_id",
                "calibration_lock_canonical_sha256",
            ],
        ),
    ]
    observed_chain = []
    if isinstance(lineage_policy, dict) and isinstance(lineage_policy.get("required_binding_chain"), list):
        for item in lineage_policy["required_binding_chain"]:
            if isinstance(item, dict):
                observed_chain.append((item.get("artifact_schema"), item.get("must_bind")))
    if (
        observed_chain != expected_chain
        or not isinstance(lineage_policy, dict)
        or lineage_policy.get("missing_or_mismatched_binding") != "fail_closed"
    ):
        errors.append("artifact_digest_binding_chain_must_be_exact")


def validate_known_geometry_protocol(
    payload: dict[str, Any], *, formal_metric_protocol: dict[str, Any]
) -> dict[str, Any]:
    expected = build_known_geometry_protocol()
    builder_sha256 = canonical_json_sha256(expected)
    actual_sha256 = canonical_json_sha256(payload)
    errors: list[str] = []

    if payload.get("schema_version") != KNOWN_GEOMETRY_PROTOCOL_SCHEMA_VERSION:
        errors.append("invalid_schema_version")
    if payload.get("protocol_id") != KNOWN_GEOMETRY_PROTOCOL_ID:
        errors.append("invalid_protocol_id")
    if payload.get("evidence_class") != KNOWN_GEOMETRY_EVIDENCE_CLASS:
        errors.append("invalid_evidence_class")
    if payload.get("claim_classification") != KNOWN_GEOMETRY_CLAIM_CLASSIFICATION:
        errors.append("invalid_claim_classification")
    if payload.get("scientific_claim_ready") is not False:
        errors.append("scientific_claim_ready_must_be_false")
    if payload.get("raw_payloads_required") is not False:
        errors.append("raw_payloads_must_not_be_required")
    if payload.get("model_inference_required") is not False:
        errors.append("model_inference_must_not_be_required")

    formal_validation = validate_formal_metric_protocol(formal_metric_protocol)
    formal_sha256 = canonical_json_sha256(formal_metric_protocol)
    if not formal_validation["valid"]:
        errors.append("formal_metric_protocol_invalid")
    binding = payload.get("formal_metric_binding")
    if not isinstance(binding, dict):
        errors.append("missing_formal_metric_binding")
    else:
        if binding.get("path") != FORMAL_METRIC_PROTOCOL_PATH:
            errors.append("formal_metric_protocol_path_mismatch")
        if binding.get("protocol_id") != FORMAL_METRIC_PROTOCOL_ID:
            errors.append("formal_metric_protocol_id_mismatch")
        if binding.get("digest_kind") != "canonical_json_sha256":
            errors.append("formal_metric_protocol_digest_kind_mismatch")
        if (
            binding.get("canonical_sha256") != FORMAL_METRIC_PROTOCOL_CANONICAL_SHA256
            or binding.get("canonical_sha256") != formal_sha256
        ):
            errors.append("formal_metric_protocol_sha256_mismatch")
        if binding.get("evaluation_support_scale_fitting") != "forbidden":
            errors.append("evaluation_support_scale_fitting_must_be_forbidden")

    _validate_split_policy(payload, errors)
    _validate_conditions(payload, errors)
    _validate_declared_scope(payload, errors)
    _validate_firewall_policy(payload, errors)

    stage_scope = payload.get("stage_scope")
    if not isinstance(stage_scope, dict) or any(
        stage_scope.get(field) is not False
        for field in (
            "measurement_execution_authorized",
            "calibration_lock_authorized",
            "primary_evaluation_authorized",
            "replication_authorized",
        )
    ):
        errors.append("stage2a_execution_must_remain_blocked")
    elif stage_scope.get("ordered_next_artifacts") != [
        "sno.known_geometry_generator_validation.v1",
        "sno.known_geometry_analysis_spec.v1",
        "sno.known_geometry_calibration_lock.v1",
    ]:
        errors.append("stage2b_generator_must_precede_stage2c_calibration_lock")
    scale_policy = payload.get("scale_policy")
    if not isinstance(scale_policy, dict) or scale_policy.get("evaluation_support_scale_fitting") != "forbidden":
        errors.append("evaluation_support_scale_fitting_must_be_forbidden")
    threshold_policy = payload.get("threshold_policy")
    if not isinstance(threshold_policy, dict):
        errors.append("missing_threshold_policy")
    else:
        if threshold_policy.get("numeric_thresholds_selected_in_stage2a") is not False:
            errors.append("numeric_thresholds_must_not_be_selected_in_stage2a")
        if (
            threshold_policy.get("threshold_scope")
            != "one_global_threshold_per_metric_id_across_all_pilot_families_conditions_and_split_roles"
            or threshold_policy.get("condition_specific_thresholds") != "forbidden"
            or threshold_policy.get("decision_rule_binding")
            != "required_analysis_spec_id_and_canonical_sha256"
            or threshold_policy.get("decision_function_allowed_inputs")
            != [
                "metric_id",
                "metric_value",
                "metric_direction",
                "recognition_library_membership",
                "frozen_threshold",
            ]
            or threshold_policy.get("decision_function_forbidden_inputs")
            != [
                "condition_id",
                "expected_decision",
                "split_role",
                "family_id",
                "seed",
                "ground_truth",
            ]
        ):
            errors.append("threshold_scope_and_decision_inputs_must_be_preregistered")
        if threshold_policy.get("evaluation_support_threshold_fitting") != "forbidden":
            errors.append("evaluation_support_threshold_fitting_must_be_forbidden")
        if threshold_policy.get("primary_or_replication_tuning") != "forbidden":
            errors.append("primary_or_replication_tuning_must_be_forbidden")
    uncertainty = payload.get("uncertainty_policy")
    if (
        not isinstance(uncertainty, dict)
        or uncertainty.get("resampling_unit") != "latent_fixture_instance_seed"
        or uncertainty.get("interval_method") != "must_be_frozen_in_precalibration_analysis_spec"
    ):
        errors.append("uncertainty_must_resample_latent_fixture_instances")
    observed_field_names = set(_iter_field_names(payload))
    prohibited_observed = sorted(observed_field_names.intersection(PROHIBITED_FIELD_NAMES))
    if prohibited_observed:
        errors.append("protocol_contains_prohibited_result_or_payload_fields")
    if builder_sha256 != KNOWN_GEOMETRY_PROTOCOL_CANONICAL_SHA256:
        errors.append("frozen_v1_builder_sha256_mismatch")
    if actual_sha256 != KNOWN_GEOMETRY_PROTOCOL_CANONICAL_SHA256:
        errors.append("protocol_canonical_sha256_mismatch")
    if actual_sha256 != builder_sha256:
        errors.append("protocol_does_not_match_frozen_v1_contract")

    return {
        "schema_version": KNOWN_GEOMETRY_PROTOCOL_VALIDATION_SCHEMA_VERSION,
        "evidence_class": "PREREGISTRATION_MEASUREMENT_CONTRACT_VALIDATION",
        "claim_classification": "contract_validation_not_measurement_evidence",
        "valid": not errors,
        "errors": sorted(set(errors)),
        "protocol_id": payload.get("protocol_id"),
        "expected_protocol_sha256": KNOWN_GEOMETRY_PROTOCOL_CANONICAL_SHA256,
        "builder_protocol_sha256": builder_sha256,
        "actual_protocol_sha256": actual_sha256,
        "formal_metric_protocol_sha256": formal_sha256,
        "scientific_claim_ready": False,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Validate the frozen Stage 2A known-geometry preregistration contract."
    )
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--formal-metric-protocol", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        protocol = load_json_object(args.protocol)
        formal_metric_protocol = load_json_object(args.formal_metric_protocol)
    except (OSError, ValueError) as error:
        report = {
            "schema_version": KNOWN_GEOMETRY_PROTOCOL_VALIDATION_SCHEMA_VERSION,
            "evidence_class": "PREREGISTRATION_MEASUREMENT_CONTRACT_VALIDATION",
            "claim_classification": "contract_validation_not_measurement_evidence",
            "valid": False,
            "errors": [f"input_load_error:{type(error).__name__}"],
            "protocol_id": None,
            "expected_protocol_sha256": KNOWN_GEOMETRY_PROTOCOL_CANONICAL_SHA256,
            "actual_protocol_sha256": None,
            "formal_metric_protocol_sha256": None,
            "scientific_claim_ready": False,
        }
    else:
        report = validate_known_geometry_protocol(
            protocol,
            formal_metric_protocol=formal_metric_protocol,
        )
    emit_validation_result(report)


if __name__ == "__main__":
    main()
