from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Iterable, Sequence

from neural_geometry.artifact_io import canonical_json_sha256, load_json_object
from neural_geometry.cli_validation import emit_validation_result
from neural_geometry.known_geometry_stage2g_v2_analysis_spec import (
    OOD_ALPHA,
    TOPOLOGY_TOLERANCE_MULTIPLIER_CANDIDATES,
    V2_ANALYSIS_SPEC_CANONICAL_SHA256,
    V2_ANALYSIS_SPEC_ID,
    V2_ANALYSIS_SPEC_PATH,
    edge_fidelity,
    matched_metric_margin,
    observer_feature_vector as v2_observer_feature_vector,
    split_conformal_quantile,
    topology_adapter_decision,
)
from neural_geometry.known_geometry_stage2g_v2_generator import (
    FRAME_TRANSFORMS,
    MISSING_POINT_COUNTS,
    OBSERVATION_NOISE_AMPLITUDES,
    OUT_OF_LIBRARY_FAMILY,
    RECOGNITION_FAMILIES,
    V2_GENERATOR_SPEC_PATH,
    observer_adapter_input,
)
from neural_geometry.known_geometry_stage2g_v2_redesign import (
    STAGE2G_V2_REDESIGN_SPEC_CANONICAL_SHA256,
    STAGE2G_V2_REDESIGN_SPEC_ID,
    STAGE2G_V2_REDESIGN_SPEC_PATH,
)
from neural_geometry.known_geometry_stage2g_v3_generator import (
    V3_GENERATOR_SPEC_CANONICAL_SHA256,
    V3_GENERATOR_SPEC_ID,
    V3_GENERATOR_SPEC_PATH,
    generate_v3_sentinel_bundle,
    validate_stage2g_v3_generator_spec,
)
from neural_geometry.known_geometry_stage2g_v3_successor_contract import (
    ALL_OBSERVER_FEATURE_IDS,
    CONTRACT_CANONICAL_SHA256,
    CONTRACT_ID,
    CONTRACT_PATH,
    ELIGIBLE_OOD_FEATURE_IDS,
    EXCLUDED_OOD_FEATURE_IDS,
    SUCCESSOR_SPLIT_ROLES,
)


V3_ANALYSIS_SCHEMA_VERSION = (
    "sno.known_geometry_stage2g_v3_premeasurement_analysis_spec.v1"
)
V3_ANALYSIS_VALIDATION_SCHEMA_VERSION = (
    "sno.known_geometry_stage2g_v3_premeasurement_analysis_spec_validation.v1"
)
V3_ANALYSIS_SPEC_ID = "known_geometry_stage2g_v3_premeasurement_analysis_spec_v1"
V3_ANALYSIS_EVIDENCE_CLASS = "PREMEASUREMENT_STAGE2G_V3_ANALYSIS_SPECIFICATION"
V3_ANALYSIS_CLAIM_CLASSIFICATION = (
    "stage2g_v3_analysis_software_not_development_calibration_heldout_model_OOD_or_scientific_evidence"
)
V3_ANALYSIS_SPEC_PATH = Path(
    "protocols/measurement_contracts/known_geometry_stage2g_v3_premeasurement_analysis_spec_v1.json"
)
V3_ANALYSIS_SPEC_CANONICAL_SHA256 = (
    "785171ebc1ae6a8895201b1b1c8e7ed3b79c035820ae5b8c91c9af32ac4c96ad"
)
ROUND_DIGITS = 12

PROHIBITED_RESULT_OR_PAYLOAD_FIELDS = {
    "activation",
    "calibration_result",
    "case_rows",
    "coordinates",
    "development_result",
    "hidden_state",
    "logit",
    "metric_value",
    "model_id",
    "model_key",
    "per_case_result",
    "primary_result",
    "raw_payload",
    "replication_result",
    "selected_LGD_v1_radius",
    "selected_OOD_cutoff",
    "selected_PS_v1_scale",
    "selected_topology_tolerance",
}


def _iter_field_names(value: object) -> Iterable[str]:
    if isinstance(value, dict):
        for key, child in value.items():
            yield str(key)
            yield from _iter_field_names(child)
    elif isinstance(value, list | tuple):
        for child in value:
            yield from _iter_field_names(child)


def _type7_quantile(values: Sequence[float], probability: float) -> float:
    if not values:
        raise ValueError("quantile requires nonempty support")
    if not 0.0 <= probability <= 1.0:
        raise ValueError("quantile probability must be in [0, 1]")
    ordered = sorted(float(value) for value in values)
    if any(not math.isfinite(value) for value in ordered):
        raise ValueError("quantile support must be finite")
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * probability
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def observer_feature_vector(
    observer_input: dict[str, Any], *, topology_tolerance_multiplier: float
) -> dict[str, float]:
    all_features = v2_observer_feature_vector(
        observer_input,
        topology_tolerance_multiplier=topology_tolerance_multiplier,
    )
    if tuple(sorted(all_features)) != ALL_OBSERVER_FEATURE_IDS:
        raise ValueError("inherited observer feature contract drift")
    return {
        feature_id: float(all_features[feature_id])
        for feature_id in ELIGIBLE_OOD_FEATURE_IDS
    }


def fit_ood_reference(
    rows: Sequence[dict[str, float]],
) -> dict[str, Any]:
    if not rows:
        raise ValueError("OOD reference fit requires nonempty support")
    required = set(ELIGIBLE_OOD_FEATURE_IDS)
    if any(set(row) != required for row in rows):
        raise ValueError("OOD reference rows must use the frozen common feature space")
    centers: dict[str, float] = {}
    scales: dict[str, float] = {}
    for feature_id in ELIGIBLE_OOD_FEATURE_IDS:
        values = [float(row[feature_id]) for row in rows]
        if any(not math.isfinite(value) for value in values):
            raise ValueError("OOD reference features must be finite")
        center = _type7_quantile(values, 0.5)
        scale = _type7_quantile(
            [abs(value - center) for value in values], 0.5
        )
        if scale <= 0.0:
            raise ValueError(
                f"OOD reference feature has nonpositive MAD: {feature_id}"
            )
        centers[feature_id] = center
        scales[feature_id] = scale
    normalized_support = [
        [
            (float(row[feature_id]) - centers[feature_id])
            / scales[feature_id]
            for feature_id in ELIGIBLE_OOD_FEATURE_IDS
        ]
        for row in rows
    ]
    return {
        "feature_ids": list(ELIGIBLE_OOD_FEATURE_IDS),
        "centers": centers,
        "scales": scales,
        "normalized_support": normalized_support,
    }


def score_ood_nonconformity(
    row: dict[str, float], *, reference_fit: dict[str, Any]
) -> float:
    if set(row) != set(ELIGIBLE_OOD_FEATURE_IDS):
        raise ValueError("OOD score row must use the frozen common feature space")
    if reference_fit.get("feature_ids") != list(ELIGIBLE_OOD_FEATURE_IDS):
        raise ValueError("OOD reference fit feature contract drift")
    centers = reference_fit["centers"]
    scales = reference_fit["scales"]
    support = reference_fit["normalized_support"]
    if not support:
        raise ValueError("OOD score requires fitted reference support")
    if set(centers) != set(ELIGIBLE_OOD_FEATURE_IDS) or set(scales) != set(
        ELIGIBLE_OOD_FEATURE_IDS
    ):
        raise ValueError("OOD reference fit parameter contract drift")
    if any(
        not math.isfinite(float(scales[feature_id]))
        or float(scales[feature_id]) <= 0.0
        or not math.isfinite(float(centers[feature_id]))
        for feature_id in ELIGIBLE_OOD_FEATURE_IDS
    ):
        raise ValueError("OOD reference fit parameters must be finite with positive scales")
    if any(
        not isinstance(item, list | tuple)
        or len(item) != len(ELIGIBLE_OOD_FEATURE_IDS)
        or any(not math.isfinite(float(value)) for value in item)
        for item in support
    ):
        raise ValueError("OOD normalized reference support contract drift")
    vector = [
        (float(row[feature_id]) - float(centers[feature_id]))
        / float(scales[feature_id])
        for feature_id in ELIGIBLE_OOD_FEATURE_IDS
    ]
    score = min(
        math.sqrt(sum((left - right) ** 2 for left, right in zip(vector, item)))
        for item in support
    )
    if not math.isfinite(score):
        raise ValueError("OOD nonconformity score must be finite")
    return score


def _nonreserved_feature_rows(
    successor_contract: dict[str, Any],
    redesign_spec: dict[str, Any],
    *,
    topology_tolerance_multiplier: float,
) -> tuple[list[dict[str, float]], list[dict[str, float]]]:
    reference_rows: list[dict[str, float]] = []
    out_of_library_rows: list[dict[str, float]] = []
    for noise_amplitude in OBSERVATION_NOISE_AMPLITUDES:
        for missing_point_count in MISSING_POINT_COUNTS:
            for family_id in RECOGNITION_FAMILIES:
                for frame_transform_id in FRAME_TRANSFORMS:
                    bundle = generate_v3_sentinel_bundle(
                        successor_contract,
                        redesign_spec,
                        family_id=family_id,
                        frame_transform_id=frame_transform_id,
                        noise_amplitude=noise_amplitude,
                        missing_point_count=missing_point_count,
                    )
                    reference_rows.append(
                        observer_feature_vector(
                            observer_adapter_input(bundle),
                            topology_tolerance_multiplier=(
                                topology_tolerance_multiplier
                            ),
                        )
                    )
                control = generate_v3_sentinel_bundle(
                    successor_contract,
                    redesign_spec,
                    family_id=family_id,
                    frame_transform_id="identity",
                    noise_amplitude=noise_amplitude,
                    missing_point_count=missing_point_count,
                    no_geometry_control=True,
                )
                reference_rows.append(
                    observer_feature_vector(
                        observer_adapter_input(control),
                        topology_tolerance_multiplier=topology_tolerance_multiplier,
                    )
                )
            out_of_library = generate_v3_sentinel_bundle(
                successor_contract,
                redesign_spec,
                family_id=OUT_OF_LIBRARY_FAMILY,
                frame_transform_id="identity",
                noise_amplitude=noise_amplitude,
                missing_point_count=missing_point_count,
            )
            out_of_library_rows.append(
                observer_feature_vector(
                    observer_adapter_input(out_of_library),
                    topology_tolerance_multiplier=topology_tolerance_multiplier,
                )
            )
    return reference_rows, out_of_library_rows


def _validate_upstream(
    *,
    successor_contract: dict[str, Any],
    redesign_spec: dict[str, Any],
    v2_analysis_spec: dict[str, Any],
    v3_generator_spec: dict[str, Any],
    v2_generator_spec: dict[str, Any],
) -> None:
    if successor_contract.get("successor_contract_id") != CONTRACT_ID or (
        canonical_json_sha256(successor_contract) != CONTRACT_CANONICAL_SHA256
    ):
        raise ValueError("Stage 2G v3 analysis requires the frozen successor contract")
    if redesign_spec.get("redesign_spec_id") != STAGE2G_V2_REDESIGN_SPEC_ID or (
        canonical_json_sha256(redesign_spec)
        != STAGE2G_V2_REDESIGN_SPEC_CANONICAL_SHA256
    ):
        raise ValueError("Stage 2G v3 analysis requires the frozen v2 redesign")
    if v2_analysis_spec.get("analysis_spec_id") != V2_ANALYSIS_SPEC_ID or (
        canonical_json_sha256(v2_analysis_spec) != V2_ANALYSIS_SPEC_CANONICAL_SHA256
    ):
        raise ValueError("Stage 2G v3 analysis requires the frozen v2 analysis")
    validation = validate_stage2g_v3_generator_spec(
        v3_generator_spec,
        successor_contract=successor_contract,
        redesign_spec=redesign_spec,
        v2_generator_spec=v2_generator_spec,
    )
    if validation["valid"] is not True or (
        v3_generator_spec.get("generator_spec_id") != V3_GENERATOR_SPEC_ID
    ) or canonical_json_sha256(v3_generator_spec) != V3_GENERATOR_SPEC_CANONICAL_SHA256:
        raise ValueError("Stage 2G v3 analysis requires the frozen v3 generator")


def _sentinel_analysis_validation(
    *, successor_contract: dict[str, Any], redesign_spec: dict[str, Any]
) -> dict[str, Any]:
    clean_topology_failures = 0
    partial_abstention_failures = 0
    for family_id in RECOGNITION_FAMILIES:
        clean = generate_v3_sentinel_bundle(
            successor_contract,
            redesign_spec,
            family_id=family_id,
            frame_transform_id="identity",
            noise_amplitude=0.0,
            missing_point_count=0,
        )
        clean_decision = topology_adapter_decision(
            observer_adapter_input(clean), tolerance_multiplier=0.0
        )
        if clean_decision["topology_class"] != clean["audit_target"][
            "expected_topology_class"
        ]:
            clean_topology_failures += 1
        partial = generate_v3_sentinel_bundle(
            successor_contract,
            redesign_spec,
            family_id=family_id,
            frame_transform_id="identity",
            noise_amplitude=0.0,
            missing_point_count=2,
        )
        if topology_adapter_decision(
            observer_adapter_input(partial), tolerance_multiplier=0.0
        )["decision"] != "ABSTAIN_TOPOLOGY_PARTIAL_OBSERVATION":
            partial_abstention_failures += 1

    receipts: list[dict[str, Any]] = []
    for candidate in TOPOLOGY_TOLERANCE_MULTIPLIER_CANDIDATES:
        reference_rows, out_of_library_rows = _nonreserved_feature_rows(
            successor_contract,
            redesign_spec,
            topology_tolerance_multiplier=candidate,
        )
        reference_fit = fit_ood_reference(reference_rows)
        scores = [
            score_ood_nonconformity(row, reference_fit=reference_fit)
            for row in out_of_library_rows
        ]
        receipts.append(
            {
                "topology_tolerance_multiplier": candidate,
                "eligible_feature_count": len(ELIGIBLE_OOD_FEATURE_IDS),
                "minimum_eligible_feature_MAD": round(
                    min(reference_fit["scales"].values()), ROUND_DIGITS
                ),
                "minimum_out_of_library_nonconformity": round(
                    min(scores), ROUND_DIGITS
                ),
                "maximum_out_of_library_nonconformity": round(
                    max(scores), ROUND_DIGITS
                ),
                "reference_fit_completed": True,
                "out_of_library_scoring_completed": True,
            }
        )
    return {
        "clean_topology_class_check_count": len(RECOGNITION_FAMILIES),
        "clean_topology_class_failure_count": clean_topology_failures,
        "partial_topology_abstention_check_count": len(RECOGNITION_FAMILIES),
        "partial_topology_abstention_failure_count": partial_abstention_failures,
        "candidate_count": len(TOPOLOGY_TOLERANCE_MULTIPLIER_CANDIDATES),
        "reference_support_count_per_candidate": 252,
        "out_of_library_count_per_candidate": 12,
        "eligible_feature_ids": list(ELIGIBLE_OOD_FEATURE_IDS),
        "candidate_receipts": receipts,
        "all_candidates_fit_and_score": True,
        "reserved_support_generated": False,
        "reserved_support_read": False,
        "calibration_cutoff_selected": False,
        "raw_or_per_case_payloads_persisted": False,
        "model_inference_used": False,
    }


def build_stage2g_v3_analysis_spec(
    *,
    successor_contract: dict[str, Any],
    redesign_spec: dict[str, Any],
    v2_analysis_spec: dict[str, Any],
    v3_generator_spec: dict[str, Any],
    v2_generator_spec: dict[str, Any],
) -> dict[str, Any]:
    _validate_upstream(
        successor_contract=successor_contract,
        redesign_spec=redesign_spec,
        v2_analysis_spec=v2_analysis_spec,
        v3_generator_spec=v3_generator_spec,
        v2_generator_spec=v2_generator_spec,
    )
    sentinel = _sentinel_analysis_validation(
        successor_contract=successor_contract, redesign_spec=redesign_spec
    )
    return {
        "schema_version": V3_ANALYSIS_SCHEMA_VERSION,
        "analysis_spec_id": V3_ANALYSIS_SPEC_ID,
        "evidence_class": V3_ANALYSIS_EVIDENCE_CLASS,
        "claim_classification": V3_ANALYSIS_CLAIM_CLASSIFICATION,
        "scientific_claim_ready": False,
        "upstream_bindings": {
            "successor_contract": {
                "id": CONTRACT_ID,
                "canonical_sha256": CONTRACT_CANONICAL_SHA256,
            },
            "v3_generator": {
                "id": V3_GENERATOR_SPEC_ID,
                "canonical_sha256": V3_GENERATOR_SPEC_CANONICAL_SHA256,
            },
            "inherited_v2_analysis": {
                "id": V2_ANALYSIS_SPEC_ID,
                "canonical_sha256": V2_ANALYSIS_SPEC_CANONICAL_SHA256,
            },
        },
        "analysis_population": {
            "role_order": list(SUCCESSOR_SPLIT_ROLES),
            "candidate_selection_role": "V3_SUCCESSOR_DEVELOPMENT",
            "numeric_fit_role": "V3_METRIC_TRAINING",
            "conformal_calibration_role": "V3_CALIBRATION",
            "held_out_roles": ["V3_PRIMARY_EVALUATION", "V3_REPLICATION"],
            "role_reuse": "forbidden",
            "cross_role_pooling": "forbidden",
            "family_id_is_stratification_metadata_not_observer_input": True,
        },
        "development_candidate_contract": {
            "support_role": "V3_SUCCESSOR_DEVELOPMENT",
            "topology_adapter_id": "scale_invariant_metric_decomposition_v1",
            "topology_tolerance_multiplier_candidates": list(
                TOPOLOGY_TOLERANCE_MULTIPLIER_CANDIDATES
            ),
            "objective_order": [
                "maximize_minimum_matched_distance_ordering_margin",
                "maximize_minimum_zero_missing_topology_class_accuracy",
                "maximize_minimum_zero_missing_edge_fidelity",
                "maximize_declared_grid_OOD_coverage_at_frozen_error_control",
                "choose_lowest_topology_tolerance_multiplier",
            ],
            "all_gate_conditions_required": True,
            "no_passing_candidate": "stop_and_preserve_failure",
            "v1_or_v2_metric_parameter_feedback": "forbidden",
            "held_out_feedback": "forbidden",
            "numeric_candidate_selected_in_this_spec": False,
        },
        "metric_training_contract": {
            "support_role": "V3_METRIC_TRAINING",
            "PS_v1_scale_estimator": (
                "formal_calibration_scale_v1_least_squares_through_origin"
            ),
            "LGD_v1_radius_estimator": (
                "type_7_quantile_of_positive_identity_reference_distances"
            ),
            "LGD_v1_radius_quantile_probability": 0.25,
            "OOD_feature_normalization": "featurewise_median_and_positive_MAD",
            "OOD_zero_MAD_action": "fail_closed",
            "OOD_numeric_epsilon_or_floor": "forbidden",
            "OOD_post_support_feature_exclusion": "forbidden",
            "global_PS_v1_threshold_fit": "forbidden",
            "post_fit_refit": "forbidden",
            "numeric_values_present_in_this_spec": False,
        },
        "calibration_contract": {
            "support_role": "V3_CALIBRATION",
            "OOD_method": (
                "observer_feature_split_conformal_v2_frozen_common_features"
            ),
            "OOD_nonconformity": (
                "minimum_robust_normalized_distance_to_recognition_support_"
                "over_frozen_eligible_features"
            ),
            "OOD_alpha": OOD_ALPHA,
            "OOD_quantile_rule": (
                "ceil_n_plus_1_times_one_minus_alpha_capped_at_n"
            ),
            "family_id_router": "negative_baseline_without_OOD_gate_authority",
            "all_gate_conditions_required": True,
            "retry_or_refit": "forbidden",
            "numeric_cutoff_selected_in_this_spec": False,
        },
        "OOD_contract": {
            "method_id": (
                "observer_feature_split_conformal_v2_frozen_common_features"
            ),
            "all_observer_feature_ids": list(ALL_OBSERVER_FEATURE_IDS),
            "eligible_feature_ids": list(ELIGIBLE_OOD_FEATURE_IDS),
            "excluded_feature_ids": list(EXCLUDED_OOD_FEATURE_IDS),
            "common_feature_space_required_across_candidates": True,
            "features_are_observer_computable": True,
            "family_id_available_to_decision": False,
            "audit_edges_available_to_decision": False,
            "fit_role": "V3_METRIC_TRAINING",
            "calibration_role": "V3_CALIBRATION",
            "claim_scope": "declared_grid_out_of_library_only",
            "broader_open_set_claim": "forbidden",
            "topology_and_edge_endpoints_unchanged": True,
        },
        "inherited_endpoint_contract": {
            "distance_metric_ids": ["PS_v1", "PSE_v1", "LGD_v1"],
            "distance_decision_rule_id": (
                "matched_within_cluster_ordering_margin_v1"
            ),
            "topology_adapter_rule": "scale_normalized_metric_decomposition",
            "topology_classes": ["path_graph", "cycle_graph", "nonpath_tree"],
            "positive_missing_topology_decision": (
                "ABSTAIN_TOPOLOGY_PARTIAL_OBSERVATION"
            ),
            "audit_edges_used_after_reconstruction_for_scoring_only": True,
            "v2_endpoint_semantics_changed": False,
        },
        "aggregate_output_contract": {
            "required_strata": [
                "family_id",
                "frame_transform_id",
                "observation_noise_amplitude",
                "missing_point_count",
            ],
            "raw_or_per_case_records": "forbidden",
            "aggregate_counts_extrema_and_rates_only": True,
            "failure_package_uses_same_schema": True,
            "primary_and_replication_documents": "separate",
            "research_recomputation_in_UI": "forbidden",
        },
        "failure_policy": {
            "no_pooling_across_roles": True,
            "failed_role_retry": "forbidden",
            "failed_outputs_preserved": True,
            "outside_git_artifact_packages": True,
            "gate_weakening_after_failure": "forbidden",
            "primary_requires_passing_metric_training_and_calibration_locks": True,
            "replication_requires_independent_passing_primary": True,
        },
        "sentinel_software_validation": sentinel,
        "runtime_boundary": {
            "contract_only": True,
            "reserved_support_generated": False,
            "reserved_support_read": False,
            "metric_values_read": False,
            "numeric_parameters_selected": False,
            "development_executed": False,
            "calibration_executed": False,
            "primary_executed": False,
            "replication_executed": False,
            "model_inference_used": False,
            "execution_authorized": False,
        },
        "next_gate": {
            "next_authorized_artifact": (
                "payload_free_stage2g_v3_development_plan_and_guarded_runner"
            ),
            "development_execution_requires_separate_explicit_authorization": True,
            "held_out_access_remains_blocked": True,
            "model_inference_remains_blocked": True,
        },
        "limitations": [
            "premeasurement software contract only; no reserved support or metric value was read",
            "nonreserved full-grid checks establish deterministic software semantics but not OOD validity",
            "passing validation authorizes no development held-out replication or model execution",
        ],
    }


def validate_stage2g_v3_analysis_spec(
    payload: dict[str, Any],
    *,
    successor_contract: dict[str, Any],
    redesign_spec: dict[str, Any],
    v2_analysis_spec: dict[str, Any],
    v3_generator_spec: dict[str, Any],
    v2_generator_spec: dict[str, Any],
) -> dict[str, Any]:
    errors: list[str] = []
    try:
        expected = build_stage2g_v3_analysis_spec(
            successor_contract=successor_contract,
            redesign_spec=redesign_spec,
            v2_analysis_spec=v2_analysis_spec,
            v3_generator_spec=v3_generator_spec,
            v2_generator_spec=v2_generator_spec,
        )
    except (KeyError, TypeError, ValueError) as error:
        expected = None
        errors.append(f"upstream_or_sentinel_validation_error:{type(error).__name__}")
    if payload.get("schema_version") != V3_ANALYSIS_SCHEMA_VERSION:
        errors.append("invalid_stage2g_v3_analysis_schema_version")
    if payload.get("analysis_spec_id") != V3_ANALYSIS_SPEC_ID:
        errors.append("invalid_stage2g_v3_analysis_spec_id")
    if payload.get("evidence_class") != V3_ANALYSIS_EVIDENCE_CLASS:
        errors.append("invalid_stage2g_v3_analysis_evidence_class")
    if payload.get("claim_classification") != V3_ANALYSIS_CLAIM_CLASSIFICATION:
        errors.append("invalid_stage2g_v3_analysis_claim_classification")
    if payload.get("scientific_claim_ready") is not False:
        errors.append("scientific_claim_ready_must_be_false")
    if PROHIBITED_RESULT_OR_PAYLOAD_FIELDS.intersection(_iter_field_names(payload)):
        errors.append("stage2g_v3_analysis_contains_result_payload_parameter_or_model_fields")
    try:
        development = payload["development_candidate_contract"]
        if (
            development["support_role"] != "V3_SUCCESSOR_DEVELOPMENT"
            or development["held_out_feedback"] != "forbidden"
            or development["numeric_candidate_selected_in_this_spec"] is not False
            or development["objective_order"]
            != [
                "maximize_minimum_matched_distance_ordering_margin",
                "maximize_minimum_zero_missing_topology_class_accuracy",
                "maximize_minimum_zero_missing_edge_fidelity",
                "maximize_declared_grid_OOD_coverage_at_frozen_error_control",
                "choose_lowest_topology_tolerance_multiplier",
            ]
        ):
            errors.append("stage2g_v3_analysis_development_boundary_mismatch")
        training = payload["metric_training_contract"]
        if (
            training["OOD_zero_MAD_action"] != "fail_closed"
            or training["OOD_numeric_epsilon_or_floor"] != "forbidden"
            or training["OOD_post_support_feature_exclusion"] != "forbidden"
        ):
            errors.append("stage2g_v3_analysis_OOD_fit_rule_mismatch")
        ood = payload["OOD_contract"]
        if (
            ood["eligible_feature_ids"] != list(ELIGIBLE_OOD_FEATURE_IDS)
            or ood["excluded_feature_ids"] != list(EXCLUDED_OOD_FEATURE_IDS)
            or ood["common_feature_space_required_across_candidates"] is not True
            or ood["family_id_available_to_decision"] is not False
            or ood["audit_edges_available_to_decision"] is not False
            or ood["topology_and_edge_endpoints_unchanged"] is not True
            or ood["broader_open_set_claim"] != "forbidden"
        ):
            errors.append("stage2g_v3_analysis_OOD_contract_mismatch")
        sentinel = payload["sentinel_software_validation"]
        if (
            sentinel["all_candidates_fit_and_score"] is not True
            or sentinel["reference_support_count_per_candidate"] != 252
            or sentinel["out_of_library_count_per_candidate"] != 12
            or sentinel["eligible_feature_ids"]
            != list(ELIGIBLE_OOD_FEATURE_IDS)
            or any(
                receipt["minimum_eligible_feature_MAD"] <= 0.0
                for receipt in sentinel["candidate_receipts"]
            )
            or sentinel["clean_topology_class_failure_count"] != 0
            or sentinel["partial_topology_abstention_failure_count"] != 0
        ):
            errors.append("stage2g_v3_analysis_sentinel_validation_failed")
        if any(
            sentinel[field] is not False
            for field in (
                "reserved_support_generated",
                "reserved_support_read",
                "calibration_cutoff_selected",
                "raw_or_per_case_payloads_persisted",
                "model_inference_used",
            )
        ):
            errors.append("stage2g_v3_analysis_sentinel_boundary_mismatch")
        boundary = payload["runtime_boundary"]
        if boundary["contract_only"] is not True or any(
            boundary.get(field) is not False
            for field in (
                "reserved_support_generated",
                "reserved_support_read",
                "metric_values_read",
                "numeric_parameters_selected",
                "development_executed",
                "calibration_executed",
                "primary_executed",
                "replication_executed",
                "model_inference_used",
                "execution_authorized",
            )
        ):
            errors.append("stage2g_v3_analysis_runtime_boundary_mismatch")
    except (KeyError, TypeError):
        errors.append("invalid_stage2g_v3_analysis_contract_shape")

    actual_sha256 = canonical_json_sha256(payload)
    builder_sha256 = canonical_json_sha256(expected) if expected is not None else None
    if expected is not None and payload != expected:
        errors.append("stage2g_v3_analysis_does_not_match_frozen_builder")
    if builder_sha256 != V3_ANALYSIS_SPEC_CANONICAL_SHA256:
        errors.append("frozen_stage2g_v3_analysis_builder_sha256_mismatch")
    if actual_sha256 != V3_ANALYSIS_SPEC_CANONICAL_SHA256:
        errors.append("stage2g_v3_analysis_canonical_sha256_mismatch")
    return {
        "schema_version": V3_ANALYSIS_VALIDATION_SCHEMA_VERSION,
        "evidence_class": V3_ANALYSIS_EVIDENCE_CLASS,
        "claim_classification": V3_ANALYSIS_CLAIM_CLASSIFICATION,
        "valid": not errors,
        "errors": sorted(set(errors)),
        "analysis_spec_id": payload.get("analysis_spec_id"),
        "expected_analysis_spec_sha256": V3_ANALYSIS_SPEC_CANONICAL_SHA256,
        "builder_analysis_spec_sha256": builder_sha256,
        "actual_analysis_spec_sha256": actual_sha256,
        "reserved_support_generated": False,
        "reserved_support_read": False,
        "metric_values_read": False,
        "numeric_parameters_selected": False,
        "development_execution_authorized": False,
        "held_out_access_authorized": False,
        "model_inference_used": False,
        "scientific_claim_ready": False,
        "next_authorized_artifact": (
            "payload_free_stage2g_v3_development_plan_and_guarded_runner"
        ),
    }


def _resolve(repo_root: Path, path: Path) -> Path:
    return path.resolve() if path.is_absolute() else (repo_root / path).resolve()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Validate the payload-free Stage 2G v3 analysis spec."
    )
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--analysis-spec", type=Path, default=V3_ANALYSIS_SPEC_PATH)
    parser.add_argument("--successor-contract", type=Path, default=CONTRACT_PATH)
    parser.add_argument("--redesign-spec", type=Path, default=STAGE2G_V2_REDESIGN_SPEC_PATH)
    parser.add_argument("--v2-analysis-spec", type=Path, default=V2_ANALYSIS_SPEC_PATH)
    parser.add_argument("--v3-generator-spec", type=Path, default=V3_GENERATOR_SPEC_PATH)
    parser.add_argument(
        "--v2-generator-spec",
        type=Path,
        default=V2_GENERATOR_SPEC_PATH,
    )
    args = parser.parse_args(argv)
    repo_root = args.repo_root.resolve()
    try:
        payload = load_json_object(_resolve(repo_root, args.analysis_spec))
        successor_contract = load_json_object(
            _resolve(repo_root, args.successor_contract)
        )
        redesign_spec = load_json_object(_resolve(repo_root, args.redesign_spec))
        v2_analysis_spec = load_json_object(
            _resolve(repo_root, args.v2_analysis_spec)
        )
        v3_generator_spec = load_json_object(
            _resolve(repo_root, args.v3_generator_spec)
        )
        v2_generator_spec = load_json_object(
            _resolve(repo_root, args.v2_generator_spec)
        )
        validation = validate_stage2g_v3_analysis_spec(
            payload,
            successor_contract=successor_contract,
            redesign_spec=redesign_spec,
            v2_analysis_spec=v2_analysis_spec,
            v3_generator_spec=v3_generator_spec,
            v2_generator_spec=v2_generator_spec,
        )
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as error:
        validation = {
            "schema_version": V3_ANALYSIS_VALIDATION_SCHEMA_VERSION,
            "evidence_class": V3_ANALYSIS_EVIDENCE_CLASS,
            "claim_classification": V3_ANALYSIS_CLAIM_CLASSIFICATION,
            "valid": False,
            "errors": [f"stage2g_v3_analysis_input_error:{type(error).__name__}:{error}"],
            "reserved_support_generated": False,
            "reserved_support_read": False,
            "metric_values_read": False,
            "numeric_parameters_selected": False,
            "development_execution_authorized": False,
            "held_out_access_authorized": False,
            "model_inference_used": False,
            "scientific_claim_ready": False,
        }
    emit_validation_result(validation)


if __name__ == "__main__":
    main()


__all__ = [
    "edge_fidelity",
    "fit_ood_reference",
    "matched_metric_margin",
    "observer_feature_vector",
    "score_ood_nonconformity",
    "split_conformal_quantile",
    "topology_adapter_decision",
]
