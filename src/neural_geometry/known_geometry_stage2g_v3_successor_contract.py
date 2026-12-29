from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable, Sequence

from neural_geometry.artifact_io import canonical_json_sha256, load_json_object
from neural_geometry.cli_validation import emit_validation_result
from neural_geometry.known_geometry_stage2g_preregistration import (
    SEED_NAMESPACES,
    STAGE2G_SPEC_CANONICAL_SHA256,
    STAGE2G_SPEC_ID,
    STAGE2G_SPEC_PATH,
)
from neural_geometry.known_geometry_stage2g_v2_analysis_spec import (
    TOPOLOGY_TOLERANCE_MULTIPLIER_CANDIDATES,
    V2_ANALYSIS_SPEC_CANONICAL_SHA256,
    V2_ANALYSIS_SPEC_ID,
    V2_ANALYSIS_SPEC_PATH,
    observer_feature_vector,
)
from neural_geometry.known_geometry_stage2g_v2_generator import (
    FRAME_TRANSFORMS,
    MISSING_POINT_COUNTS,
    OBSERVATION_NOISE_AMPLITUDES,
    OUT_OF_LIBRARY_FAMILY,
    RECOGNITION_FAMILIES,
    SENTINEL_SEEDS,
    V2_GENERATOR_SPEC_CANONICAL_SHA256,
    V2_GENERATOR_SPEC_ID,
    V2_GENERATOR_SPEC_PATH,
    generate_v2_sentinel_bundle,
    observer_adapter_input,
)
from neural_geometry.known_geometry_stage2g_v2_operational_failure_review import (
    FAILURE_REVIEW_PATH,
    OBSERVED_FAILURE,
    build_operational_failure_review,
)
from neural_geometry.known_geometry_stage2g_v2_redesign import (
    STAGE2G_V2_REDESIGN_SPEC_CANONICAL_SHA256,
    STAGE2G_V2_REDESIGN_SPEC_ID,
    STAGE2G_V2_REDESIGN_SPEC_PATH,
)


SCHEMA_VERSION = "sno.known_geometry_stage2g_v3_successor_contract.v1"
VALIDATION_SCHEMA_VERSION = (
    "sno.known_geometry_stage2g_v3_successor_contract_validation.v1"
)
CONTRACT_ID = "known_geometry_stage2g_v3_successor_contract_v1"
EVIDENCE_CLASS = "PAYLOAD_FREE_STAGE2G_V3_SUCCESSOR_CONTRACT"
CLAIM_CLASSIFICATION = (
    "stage2g_v3_successor_contract_not_development_heldout_model_or_scientific_evidence"
)
CONTRACT_PATH = Path(
    "protocols/measurement_contracts/known_geometry_stage2g_v3_successor_contract_v1.json"
)
FAILURE_REVIEW_DOCUMENT_SHA256 = (
    "ef7c494cc89e46f054626d1157eead7489ecd6fdbe40159d2844d2cb29c0b36d"
)
FAILURE_REVIEW_PAYLOAD_CANONICAL_SHA256 = (
    "1b4118a7636777fe36ab6fe5f241cc12d9bdc2e29311e014f70c25960f05c1ee"
)
CONTRACT_CANONICAL_SHA256 = (
    "0397b49a2956c74d1e8dc6d4a218772556f5ec6108bff17f5217219dd52482ee"
)
ROUND_DIGITS = 12

ALL_OBSERVER_FEATURE_IDS = (
    "distance_q10",
    "distance_q25",
    "distance_q50",
    "distance_q75",
    "distance_q90",
    "graph_edge_density",
    "graph_max_degree_fraction",
    "present_fraction",
    "triangle_slack_q10",
    "triangle_slack_q25",
    "triangle_slack_q50",
    "triangle_slack_q75",
    "triangle_slack_q90",
)
EXCLUDED_OOD_FEATURE_IDS = (
    "distance_q50",
    "graph_edge_density",
    "graph_max_degree_fraction",
    "triangle_slack_q10",
)
ELIGIBLE_OOD_FEATURE_IDS = (
    "distance_q10",
    "distance_q25",
    "distance_q75",
    "distance_q90",
    "present_fraction",
    "triangle_slack_q25",
    "triangle_slack_q50",
    "triangle_slack_q75",
    "triangle_slack_q90",
)

SUCCESSOR_SPLIT_ROLES = (
    "V3_SUCCESSOR_DEVELOPMENT",
    "V3_METRIC_TRAINING",
    "V3_CALIBRATION",
    "V3_PRIMARY_EVALUATION",
    "V3_REPLICATION",
)
ROLE_SEED_BASES = {
    "V3_SUCCESSOR_DEVELOPMENT": 151001,
    "V3_METRIC_TRAINING": 161001,
    "V3_CALIBRATION": 171001,
    "V3_PRIMARY_EVALUATION": 181001,
    "V3_REPLICATION": 191001,
}

PROHIBITED_RESULT_OR_PAYLOAD_FIELDS = {
    "activation",
    "calibration_result",
    "case_rows",
    "coordinates",
    "development_result",
    "hidden_state",
    "logit",
    "metric_values",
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


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _type7_quantile(values: Sequence[float], probability: float) -> float:
    if not values:
        raise ValueError("quantile requires support")
    ordered = sorted(float(value) for value in values)
    if any(not math.isfinite(value) for value in ordered):
        raise ValueError("quantile support must be finite")
    position = (len(ordered) - 1) * probability
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _median(values: Sequence[float]) -> float:
    return _type7_quantile(values, 0.5)


def _seed_range(first: int, count: int = 16) -> dict[str, int]:
    return {"first": first, "last": first + count - 1, "count": count}


def _role_contract(role: str) -> dict[str, Any]:
    base = ROLE_SEED_BASES[role]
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


def _seed_values(seed_range: dict[str, Any]) -> set[int]:
    first = seed_range.get("first")
    last = seed_range.get("last")
    count = seed_range.get("count")
    if (
        isinstance(first, bool)
        or not isinstance(first, int)
        or isinstance(last, bool)
        or not isinstance(last, int)
        or isinstance(count, bool)
        or not isinstance(count, int)
        or first < 10000
        or count != last - first + 1
    ):
        raise ValueError("invalid successor seed range")
    return set(range(first, last + 1))


def _reservation_seed_values(
    reservations: dict[str, Any],
) -> set[int]:
    values: set[int] = set()
    for contract in reservations.values():
        if not isinstance(contract, dict) or not isinstance(
            contract.get("seed_namespaces"), dict
        ):
            raise ValueError("invalid split reservation")
        for seed_range in contract["seed_namespaces"].values():
            if not isinstance(seed_range, dict):
                raise ValueError("invalid seed namespace")
            current = _seed_values(seed_range)
            if values.intersection(current):
                raise ValueError("seed namespaces overlap")
            values.update(current)
    return values


def _nonreserved_feature_rows(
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
                    bundle = generate_v2_sentinel_bundle(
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
                control = generate_v2_sentinel_bundle(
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
            out_of_library = generate_v2_sentinel_bundle(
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


def build_nonreserved_successor_gate(
    redesign_spec: dict[str, Any],
) -> dict[str, Any]:
    candidate_receipts: list[dict[str, Any]] = []
    observed_feature_ids: tuple[str, ...] | None = None
    for candidate in TOPOLOGY_TOLERANCE_MULTIPLIER_CANDIDATES:
        reference_rows, out_of_library_rows = _nonreserved_feature_rows(
            redesign_spec,
            topology_tolerance_multiplier=candidate,
        )
        current_feature_ids = tuple(sorted(reference_rows[0]))
        if observed_feature_ids is None:
            observed_feature_ids = current_feature_ids
        elif observed_feature_ids != current_feature_ids:
            raise ValueError("observer feature IDs drift across candidates")
        if current_feature_ids != ALL_OBSERVER_FEATURE_IDS:
            raise ValueError("observer feature contract drift")

        centers: dict[str, float] = {}
        scales: dict[str, float] = {}
        for feature_id in ELIGIBLE_OOD_FEATURE_IDS:
            values = [float(row[feature_id]) for row in reference_rows]
            center = _median(values)
            scale = _median([abs(value - center) for value in values])
            if scale <= 0.0:
                raise ValueError(
                    f"successor OOD feature has nonpositive MAD: {feature_id}"
                )
            centers[feature_id] = center
            scales[feature_id] = scale

        normalized_reference = [
            [
                (float(row[feature_id]) - centers[feature_id])
                / scales[feature_id]
                for feature_id in ELIGIBLE_OOD_FEATURE_IDS
            ]
            for row in reference_rows
        ]
        nonconformity_scores: list[float] = []
        for row in out_of_library_rows:
            vector = [
                (float(row[feature_id]) - centers[feature_id])
                / scales[feature_id]
                for feature_id in ELIGIBLE_OOD_FEATURE_IDS
            ]
            score = min(
                math.sqrt(
                    sum(
                        (left - right) ** 2
                        for left, right in zip(vector, support)
                    )
                )
                for support in normalized_reference
            )
            if not math.isfinite(score):
                raise ValueError("nonreserved successor nonconformity is not finite")
            nonconformity_scores.append(score)

        candidate_receipts.append(
            {
                "topology_tolerance_multiplier": candidate,
                "eligible_feature_count": len(ELIGIBLE_OOD_FEATURE_IDS),
                "minimum_eligible_feature_MAD": round(
                    min(scales.values()), ROUND_DIGITS
                ),
                "minimum_out_of_library_nonconformity": round(
                    min(nonconformity_scores), ROUND_DIGITS
                ),
                "maximum_out_of_library_nonconformity": round(
                    max(nonconformity_scores), ROUND_DIGITS
                ),
                "reference_fit_completed": True,
                "out_of_library_scoring_completed": True,
            }
        )

    return {
        "schema_version": "sno.stage2g_v3_nonreserved_successor_gate.v1",
        "evidence_class": "NONRESERVED_SENTINEL_SOFTWARE_GATE",
        "sentinel_seed_policy": "fixed_explicit_nonreserved_seeds_at_or_above_995001",
        "reference_support_count_per_candidate": 252,
        "out_of_library_count_per_candidate": 12,
        "candidate_count": len(TOPOLOGY_TOLERANCE_MULTIPLIER_CANDIDATES),
        "eligible_feature_ids": list(ELIGIBLE_OOD_FEATURE_IDS),
        "candidate_receipts": candidate_receipts,
        "all_candidates_fit_and_score": all(
            receipt["reference_fit_completed"] is True
            and receipt["out_of_library_scoring_completed"] is True
            for receipt in candidate_receipts
        ),
        "reserved_support_generated": False,
        "reserved_support_read": False,
        "raw_or_per_case_payloads_persisted": False,
        "model_inference_used": False,
    }


def _validate_upstream(
    *,
    preregistration: dict[str, Any],
    redesign_spec: dict[str, Any],
    generator_spec: dict[str, Any],
    analysis_spec: dict[str, Any],
    failure_review_text: str,
    failure_review_sha256: str,
) -> dict[str, Any]:
    if preregistration.get("preregistration_spec_id") != STAGE2G_SPEC_ID or (
        canonical_json_sha256(preregistration) != STAGE2G_SPEC_CANONICAL_SHA256
    ):
        raise ValueError("successor requires the frozen Stage 2G preregistration")
    if redesign_spec.get("redesign_spec_id") != STAGE2G_V2_REDESIGN_SPEC_ID or (
        canonical_json_sha256(redesign_spec)
        != STAGE2G_V2_REDESIGN_SPEC_CANONICAL_SHA256
    ):
        raise ValueError("successor requires the frozen Stage 2G v2 redesign")
    if generator_spec.get("generator_spec_id") != V2_GENERATOR_SPEC_ID or (
        canonical_json_sha256(generator_spec) != V2_GENERATOR_SPEC_CANONICAL_SHA256
    ):
        raise ValueError("successor requires the frozen Stage 2G v2 generator")
    if analysis_spec.get("analysis_spec_id") != V2_ANALYSIS_SPEC_ID or (
        canonical_json_sha256(analysis_spec) != V2_ANALYSIS_SPEC_CANONICAL_SHA256
    ):
        raise ValueError("successor requires the frozen Stage 2G v2 analysis")
    if failure_review_sha256 != FAILURE_REVIEW_DOCUMENT_SHA256:
        raise ValueError("successor requires the exact operational failure review")
    failure_review = build_operational_failure_review(
        redesign_spec=redesign_spec,
        failure_review_text=failure_review_text,
    )
    if canonical_json_sha256(failure_review) != (
        FAILURE_REVIEW_PAYLOAD_CANONICAL_SHA256
    ):
        raise ValueError("successor failure-review payload binding mismatch")
    return failure_review


def build_stage2g_v3_successor_contract(
    *,
    preregistration: dict[str, Any],
    redesign_spec: dict[str, Any],
    generator_spec: dict[str, Any],
    analysis_spec: dict[str, Any],
    failure_review_text: str,
    failure_review_sha256: str,
) -> dict[str, Any]:
    failure_review = _validate_upstream(
        preregistration=preregistration,
        redesign_spec=redesign_spec,
        generator_spec=generator_spec,
        analysis_spec=analysis_spec,
        failure_review_text=failure_review_text,
        failure_review_sha256=failure_review_sha256,
    )
    nonreserved_gate = build_nonreserved_successor_gate(redesign_spec)
    return {
        "schema_version": SCHEMA_VERSION,
        "successor_contract_id": CONTRACT_ID,
        "evidence_class": EVIDENCE_CLASS,
        "claim_classification": CLAIM_CLASSIFICATION,
        "scientific_claim_ready": False,
        "upstream_bindings": {
            "stage2g_preregistration": {
                "id": STAGE2G_SPEC_ID,
                "canonical_sha256": STAGE2G_SPEC_CANONICAL_SHA256,
            },
            "stage2g_v2_redesign": {
                "id": STAGE2G_V2_REDESIGN_SPEC_ID,
                "canonical_sha256": STAGE2G_V2_REDESIGN_SPEC_CANONICAL_SHA256,
            },
            "stage2g_v2_generator": {
                "id": V2_GENERATOR_SPEC_ID,
                "canonical_sha256": V2_GENERATOR_SPEC_CANONICAL_SHA256,
            },
            "stage2g_v2_analysis": {
                "id": V2_ANALYSIS_SPEC_ID,
                "canonical_sha256": V2_ANALYSIS_SPEC_CANONICAL_SHA256,
            },
            "operational_failure_review": {
                "path": str(FAILURE_REVIEW_PATH),
                "document_sha256": FAILURE_REVIEW_DOCUMENT_SHA256,
                "payload_canonical_sha256": (
                    FAILURE_REVIEW_PAYLOAD_CANONICAL_SHA256
                ),
            },
        },
        "failure_lineage": {
            "observed_failure": dict(OBSERVED_FAILURE),
            "historical_failure_stage_recoverable": False,
            "v2_retry_authorized": False,
            "consumed_role": "V2_REDESIGN_DEVELOPMENT",
            "disposition": "QUARANTINED_NO_RETRY",
            "root_cause_status": failure_review["root_cause_adjudication"][
                "status"
            ],
        },
        "successor_OOD_contract": {
            "method_id": "observer_feature_split_conformal_v2_frozen_common_features",
            "all_observer_feature_ids": list(ALL_OBSERVER_FEATURE_IDS),
            "eligible_feature_ids": list(ELIGIBLE_OOD_FEATURE_IDS),
            "excluded_feature_ids": list(EXCLUDED_OOD_FEATURE_IDS),
            "feature_eligibility_rule": (
                "intersection_of_strictly_positive_MAD_features_across_every_"
                "candidate_on_the_full_nonreserved_grid"
            ),
            "common_feature_space_required_across_candidates": True,
            "normalization": "featurewise_median_and_positive_MAD",
            "zero_MAD_action": "fail_closed_before_reserved_support_generation",
            "numeric_epsilon_or_floor": "forbidden",
            "post_support_feature_exclusion": "forbidden",
            "nonconformity": (
                "minimum_robust_normalized_distance_to_recognition_support_"
                "over_frozen_eligible_features"
            ),
            "excluded_feature_dispositions": {
                "distance_q50": (
                    "excluded_from_OOD_only_due_to_structural_self_normalization"
                ),
                "graph_edge_density": (
                    "excluded_from_OOD_only_due_to_zero_MAD_at_candidate_0_0_"
                    "retained_as_separate_topology_endpoint_information"
                ),
                "graph_max_degree_fraction": (
                    "excluded_from_OOD_only_due_to_zero_MAD_at_candidate_0_0_"
                    "retained_as_separate_topology_endpoint_information"
                ),
                "triangle_slack_q10": (
                    "excluded_from_OOD_only_due_to_zero_MAD_across_all_candidates"
                ),
            },
            "topology_and_edge_endpoints_unchanged": True,
            "family_truth_available_to_decision": False,
            "audit_edges_available_to_decision": False,
        },
        "nonreserved_end_to_end_gate": nonreserved_gate,
        "fresh_split_reservations": {
            role: _role_contract(role) for role in SUCCESSOR_SPLIT_ROLES
        },
        "execution_boundary": {
            "contract_only": True,
            "support_generation_authorized": False,
            "development_execution_authorized": False,
            "metric_training_authorized": False,
            "calibration_authorized": False,
            "primary_authorized": False,
            "replication_authorized": False,
            "held_out_access_authorized": False,
            "model_inference_authorized": False,
            "numeric_parameter_selection_performed": False,
            "raw_or_per_case_payloads_persisted": False,
        },
        "decision_gate": {
            "status": "PAYLOAD_FREE_SUCCESSOR_CONTRACT_ONLY",
            "all_nonreserved_candidates_fit_and_score_required": True,
            "all_successor_seed_namespaces_fresh_and_disjoint_required": True,
            "failed_gate_action": "stop_before_support_generation",
            "next_authorized_artifact": (
                "payload_free_stage2g_v3_generator_and_analysis_implementation"
            ),
            "execution_authorized_by_valid_contract": False,
        },
        "limitations": [
            "nonreserved sentinel success is software design evidence only",
            "the eligible feature set has not been fit on fresh reserved support",
            "no OOD error control calibration held-out model or scientific result exists",
            "validity authorizes only payload-free successor implementation",
        ],
    }


def validate_stage2g_v3_successor_contract(
    payload: dict[str, Any],
    *,
    preregistration: dict[str, Any],
    redesign_spec: dict[str, Any],
    generator_spec: dict[str, Any],
    analysis_spec: dict[str, Any],
    failure_review_text: str,
    failure_review_sha256: str,
) -> dict[str, Any]:
    errors: list[str] = []
    try:
        expected = build_stage2g_v3_successor_contract(
            preregistration=preregistration,
            redesign_spec=redesign_spec,
            generator_spec=generator_spec,
            analysis_spec=analysis_spec,
            failure_review_text=failure_review_text,
            failure_review_sha256=failure_review_sha256,
        )
    except (KeyError, TypeError, ValueError) as error:
        expected = None
        errors.append(f"successor_upstream_or_builder_error:{type(error).__name__}")

    if payload.get("schema_version") != SCHEMA_VERSION:
        errors.append("invalid_successor_contract_schema")
    if payload.get("successor_contract_id") != CONTRACT_ID:
        errors.append("invalid_successor_contract_id")
    if payload.get("evidence_class") != EVIDENCE_CLASS:
        errors.append("invalid_successor_evidence_class")
    if payload.get("claim_classification") != CLAIM_CLASSIFICATION:
        errors.append("invalid_successor_claim_classification")

    try:
        ood = payload["successor_OOD_contract"]
        if (
            ood["eligible_feature_ids"] != list(ELIGIBLE_OOD_FEATURE_IDS)
            or ood["excluded_feature_ids"] != list(EXCLUDED_OOD_FEATURE_IDS)
            or ood["common_feature_space_required_across_candidates"] is not True
            or ood["numeric_epsilon_or_floor"] != "forbidden"
            or ood["post_support_feature_exclusion"] != "forbidden"
        ):
            errors.append("successor_OOD_feature_contract_mismatch")
        gate = payload["nonreserved_end_to_end_gate"]
        if (
            gate["all_candidates_fit_and_score"] is not True
            or gate["reference_support_count_per_candidate"] != 252
            or gate["out_of_library_count_per_candidate"] != 12
            or gate["eligible_feature_ids"] != list(ELIGIBLE_OOD_FEATURE_IDS)
            or any(
                receipt["minimum_eligible_feature_MAD"] <= 0.0
                for receipt in gate["candidate_receipts"]
            )
        ):
            errors.append("successor_nonreserved_gate_mismatch")
        boundary = payload["execution_boundary"]
        for field in (
            "support_generation_authorized",
            "development_execution_authorized",
            "metric_training_authorized",
            "calibration_authorized",
            "primary_authorized",
            "replication_authorized",
            "held_out_access_authorized",
            "model_inference_authorized",
            "numeric_parameter_selection_performed",
            "raw_or_per_case_payloads_persisted",
        ):
            if boundary[field] is not False:
                errors.append(f"successor_execution_boundary_mismatch:{field}")
        if payload["failure_lineage"]["v2_retry_authorized"] is not False:
            errors.append("consumed_v2_retry_must_remain_forbidden")
    except (KeyError, TypeError):
        errors.append("invalid_successor_contract_shape")

    try:
        v1_seeds = _reservation_seed_values(preregistration["split_contracts"])
        v2_seeds = _reservation_seed_values(
            redesign_spec["fresh_split_reservations"]
        )
        reservations = payload["fresh_split_reservations"]
        if set(reservations) != set(SUCCESSOR_SPLIT_ROLES):
            errors.append("invalid_successor_split_roles")
        v3_seeds = _reservation_seed_values(reservations)
        if v1_seeds.intersection(v3_seeds) or v2_seeds.intersection(v3_seeds):
            errors.append("successor_seed_namespace_not_fresh")
        if set(SENTINEL_SEEDS.values()).intersection(v3_seeds):
            errors.append("successor_seed_namespace_overlaps_nonreserved_sentinels")
        for role in SUCCESSOR_SPLIT_ROLES:
            contract = reservations[role]
            if (
                contract["role"] != role
                or contract["reservation_only"] is not True
                or contract["support_generation_authorized"] is not False
                or set(contract["seed_namespaces"]) != set(SEED_NAMESPACES)
            ):
                errors.append("invalid_successor_split_contract")
    except (KeyError, TypeError, ValueError):
        errors.append("invalid_successor_seed_reservations")

    prohibited = PROHIBITED_RESULT_OR_PAYLOAD_FIELDS.intersection(
        _iter_field_names(payload)
    )
    if prohibited:
        errors.append("successor_contract_contains_result_or_payload_fields")

    actual_sha256 = canonical_json_sha256(payload)
    builder_sha256 = canonical_json_sha256(expected) if expected is not None else None
    if expected is not None and payload != expected:
        errors.append("successor_contract_does_not_match_frozen_builder")
    if builder_sha256 != CONTRACT_CANONICAL_SHA256:
        errors.append("frozen_successor_builder_sha256_mismatch")
    if actual_sha256 != CONTRACT_CANONICAL_SHA256:
        errors.append("successor_contract_canonical_sha256_mismatch")

    return {
        "schema_version": VALIDATION_SCHEMA_VERSION,
        "evidence_class": "PAYLOAD_FREE_STAGE2G_V3_SUCCESSOR_CONTRACT_VALIDATION",
        "claim_classification": CLAIM_CLASSIFICATION,
        "valid": not errors,
        "errors": sorted(set(errors)),
        "successor_contract_id": payload.get("successor_contract_id"),
        "expected_contract_sha256": CONTRACT_CANONICAL_SHA256,
        "builder_contract_sha256": builder_sha256,
        "actual_contract_sha256": actual_sha256,
        "eligible_OOD_feature_count": len(ELIGIBLE_OOD_FEATURE_IDS),
        "excluded_OOD_feature_count": len(EXCLUDED_OOD_FEATURE_IDS),
        "fresh_support_generated": False,
        "reserved_support_read": False,
        "development_execution_authorized": False,
        "held_out_access_authorized": False,
        "model_inference_authorized": False,
        "scientific_claim_ready": False,
        "next_authorized_artifact": (
            payload.get("decision_gate", {}).get("next_authorized_artifact")
            if isinstance(payload.get("decision_gate"), dict)
            else None
        ),
    }


def _resolve(repo_root: Path, path: Path) -> Path:
    return path.resolve() if path.is_absolute() else (repo_root / path).resolve()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Validate the payload-free Stage 2G v3 successor contract."
    )
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--contract", type=Path, default=CONTRACT_PATH)
    parser.add_argument("--preregistration", type=Path, default=STAGE2G_SPEC_PATH)
    parser.add_argument(
        "--redesign-spec", type=Path, default=STAGE2G_V2_REDESIGN_SPEC_PATH
    )
    parser.add_argument("--generator-spec", type=Path, default=V2_GENERATOR_SPEC_PATH)
    parser.add_argument("--analysis-spec", type=Path, default=V2_ANALYSIS_SPEC_PATH)
    parser.add_argument("--failure-review", type=Path, default=FAILURE_REVIEW_PATH)
    args = parser.parse_args(argv)
    repo_root = args.repo_root.resolve()
    try:
        payload = load_json_object(_resolve(repo_root, args.contract))
        preregistration = load_json_object(_resolve(repo_root, args.preregistration))
        redesign_spec = load_json_object(_resolve(repo_root, args.redesign_spec))
        generator_spec = load_json_object(_resolve(repo_root, args.generator_spec))
        analysis_spec = load_json_object(_resolve(repo_root, args.analysis_spec))
        review_path = _resolve(repo_root, args.failure_review)
        failure_review_text = review_path.read_text(encoding="utf-8")
        validation = validate_stage2g_v3_successor_contract(
            payload,
            preregistration=preregistration,
            redesign_spec=redesign_spec,
            generator_spec=generator_spec,
            analysis_spec=analysis_spec,
            failure_review_text=failure_review_text,
            failure_review_sha256=_sha256_file(review_path),
        )
    except (OSError, RuntimeError, TypeError, ValueError, json.JSONDecodeError) as error:
        validation = {
            "schema_version": VALIDATION_SCHEMA_VERSION,
            "evidence_class": "PAYLOAD_FREE_STAGE2G_V3_SUCCESSOR_CONTRACT_VALIDATION",
            "claim_classification": CLAIM_CLASSIFICATION,
            "valid": False,
            "errors": [f"successor_contract_input_error:{type(error).__name__}:{error}"],
            "fresh_support_generated": False,
            "reserved_support_read": False,
            "development_execution_authorized": False,
            "held_out_access_authorized": False,
            "model_inference_authorized": False,
            "scientific_claim_ready": False,
        }
    emit_validation_result(validation)


if __name__ == "__main__":
    main()
