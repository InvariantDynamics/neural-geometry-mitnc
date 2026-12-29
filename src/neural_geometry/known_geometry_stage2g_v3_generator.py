from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path
from typing import Any, Iterable

from neural_geometry.artifact_io import canonical_json_sha256, load_json_object
from neural_geometry.cli_validation import emit_validation_result
from neural_geometry.known_geometry_stage2g_preregistration import SEED_NAMESPACES
from neural_geometry.known_geometry_stage2g_v2_generator import (
    FRAME_TRANSFORMS,
    MISSING_POINT_COUNTS,
    OBSERVATION_NOISE_AMPLITUDES,
    OUT_OF_LIBRARY_FAMILY,
    POINT_COUNT,
    PROHIBITED_COMMITTED_FIELDS,
    PROHIBITED_OBSERVER_FIELDS,
    RECOGNITION_FAMILIES,
    SENTINEL_SEEDS,
    V2_GENERATOR_IMPLEMENTATION_ID,
    V2_GENERATOR_SPEC_CANONICAL_SHA256,
    V2_GENERATOR_SPEC_ID,
    V2_GENERATOR_SPEC_PATH,
    _build_bundle as _build_v2_bundle,
    generate_v2_sentinel_bundle,
    observer_adapter_input,
    validate_stage2g_v2_generator_spec,
)
from neural_geometry.known_geometry_stage2g_v2_redesign import (
    STAGE2G_V2_REDESIGN_SPEC_CANONICAL_SHA256,
    STAGE2G_V2_REDESIGN_SPEC_ID,
    STAGE2G_V2_REDESIGN_SPEC_PATH,
)
from neural_geometry.known_geometry_stage2g_v3_successor_contract import (
    CONTRACT_CANONICAL_SHA256,
    CONTRACT_ID,
    CONTRACT_PATH,
    SUCCESSOR_SPLIT_ROLES,
)


V3_GENERATOR_SCHEMA_VERSION = "sno.known_geometry_stage2g_v3_generator_spec.v1"
V3_GENERATOR_VALIDATION_SCHEMA_VERSION = (
    "sno.known_geometry_stage2g_v3_generator_spec_validation.v1"
)
V3_GENERATOR_SPEC_ID = "known_geometry_stage2g_v3_deterministic_generator_spec_v1"
V3_GENERATOR_IMPLEMENTATION_ID = "known_geometry_stage2g_v3_deterministic_generator_v1"
V3_GENERATOR_EVIDENCE_CLASS = "PAYLOAD_FREE_STAGE2G_V3_GENERATOR_SOFTWARE_VALIDATION"
V3_GENERATOR_CLAIM_CLASSIFICATION = (
    "stage2g_v3_generator_software_not_measurement_model_topology_OOD_or_scientific_evidence"
)
V3_GENERATOR_SPEC_PATH = Path(
    "protocols/measurement_contracts/known_geometry_stage2g_v3_generator_spec_v1.json"
)
V3_GENERATOR_SPEC_CANONICAL_SHA256 = (
    "7f1c939f2cd9308f35c0086740027cd0dc10d743a8614ac147bd454e7e15492e"
)

V3_SENTINEL_BUNDLE_SCHEMA_VERSION = (
    "sno.known_geometry_stage2g_v3_sentinel_bundle.v1"
)
V3_RESERVED_BUNDLE_SCHEMA_VERSION = (
    "sno.known_geometry_stage2g_v3_reserved_bundle.v1"
)
V3_OBSERVER_FRAME_SCHEMA_VERSION = (
    "sno.known_geometry_stage2g_v3_observer_frame.v1"
)


def _iter_field_names(value: object) -> Iterable[str]:
    if isinstance(value, dict):
        for key, child in value.items():
            yield str(key)
            yield from _iter_field_names(child)
    elif isinstance(value, list | tuple):
        for child in value:
            yield from _iter_field_names(child)


def _validate_upstream(
    *,
    successor_contract: dict[str, Any],
    redesign_spec: dict[str, Any],
    v2_generator_spec: dict[str, Any],
) -> None:
    if successor_contract.get("successor_contract_id") != CONTRACT_ID or (
        canonical_json_sha256(successor_contract) != CONTRACT_CANONICAL_SHA256
    ):
        raise ValueError("Stage 2G v3 generator requires the frozen successor contract")
    if redesign_spec.get("redesign_spec_id") != STAGE2G_V2_REDESIGN_SPEC_ID or (
        canonical_json_sha256(redesign_spec)
        != STAGE2G_V2_REDESIGN_SPEC_CANONICAL_SHA256
    ):
        raise ValueError("Stage 2G v3 generator requires the frozen v2 redesign")
    validation = validate_stage2g_v2_generator_spec(
        v2_generator_spec, redesign_spec=redesign_spec
    )
    if validation["valid"] is not True or (
        v2_generator_spec.get("generator_spec_id") != V2_GENERATOR_SPEC_ID
    ) or canonical_json_sha256(v2_generator_spec) != V2_GENERATOR_SPEC_CANONICAL_SHA256:
        raise ValueError("Stage 2G v3 generator requires the frozen v2 generator")


def _successor_reserved_seed_values(successor_contract: dict[str, Any]) -> set[int]:
    values: set[int] = set()
    reservations = successor_contract["fresh_split_reservations"]
    if set(reservations) != set(SUCCESSOR_SPLIT_ROLES):
        raise ValueError("Stage 2G v3 split-role contract drift")
    for role in SUCCESSOR_SPLIT_ROLES:
        namespaces = reservations[role]["seed_namespaces"]
        if set(namespaces) != set(SEED_NAMESPACES):
            raise ValueError("Stage 2G v3 seed-namespace contract drift")
        for namespace in SEED_NAMESPACES:
            bounds = namespaces[namespace]
            first = bounds["first"]
            last = bounds["last"]
            count = bounds["count"]
            if (
                type(first) is not int
                or type(last) is not int
                or type(count) is not int
                or count != last - first + 1
            ):
                raise ValueError("invalid Stage 2G v3 reserved seed range")
            current = set(range(first, last + 1))
            if values.intersection(current):
                raise ValueError("Stage 2G v3 reserved seed ranges overlap")
            values.update(current)
    return values


def _assert_v3_sentinel_seeds(
    seeds: dict[str, int], *, successor_contract: dict[str, Any]
) -> None:
    if set(seeds) != set(SEED_NAMESPACES):
        raise ValueError("sentinel seed namespaces do not match the v3 contract")
    values = list(seeds.values())
    if set(values).intersection(_successor_reserved_seed_values(successor_contract)):
        raise ValueError("sentinel generation cannot consume a reserved Stage 2G v3 seed")
    if any(type(value) is not int or value < 900000 for value in values):
        raise ValueError("sentinel generation requires nonreserved seeds >= 900000")
    if len(values) != len(set(values)):
        raise ValueError("sentinel seed namespaces must be disjoint")


def _upgrade_bundle_schema(bundle: dict[str, Any], *, sentinel_only: bool) -> dict[str, Any]:
    upgraded = deepcopy(bundle)
    upgraded["schema_version"] = (
        V3_SENTINEL_BUNDLE_SCHEMA_VERSION
        if sentinel_only
        else V3_RESERVED_BUNDLE_SCHEMA_VERSION
    )
    upgraded["observer_frame"]["schema_version"] = V3_OBSERVER_FRAME_SCHEMA_VERSION
    return upgraded


def generate_v3_sentinel_bundle(
    successor_contract: dict[str, Any],
    redesign_spec: dict[str, Any],
    *,
    family_id: str,
    frame_transform_id: str,
    noise_amplitude: float,
    missing_point_count: int,
    seeds: dict[str, int] | None = None,
    no_geometry_control: bool = False,
) -> dict[str, Any]:
    actual_seeds = dict(SENTINEL_SEEDS if seeds is None else seeds)
    _assert_v3_sentinel_seeds(
        actual_seeds, successor_contract=successor_contract
    )
    bundle = generate_v2_sentinel_bundle(
        redesign_spec,
        family_id=family_id,
        frame_transform_id=frame_transform_id,
        noise_amplitude=noise_amplitude,
        missing_point_count=missing_point_count,
        seeds=actual_seeds,
        no_geometry_control=no_geometry_control,
    )
    return _upgrade_bundle_schema(bundle, sentinel_only=True)


def reserved_case_seed_map(
    successor_contract: dict[str, Any], *, split_role: str, cluster_index: int
) -> dict[str, int]:
    if split_role not in SUCCESSOR_SPLIT_ROLES:
        raise ValueError(f"unknown Stage 2G v3 role: {split_role!r}")
    role = successor_contract["fresh_split_reservations"][split_role]
    bounds = role["cluster_index_range"]
    if (
        type(cluster_index) is not int
        or cluster_index < int(bounds["first"])
        or cluster_index > int(bounds["last"])
    ):
        raise ValueError("cluster index is outside the Stage 2G v3 role range")
    offset = cluster_index - int(bounds["first"])
    return {
        namespace: int(role["seed_namespaces"][namespace]["first"]) + offset
        for namespace in SEED_NAMESPACES
    }


def _build_reserved_bundle(
    successor_contract: dict[str, Any],
    redesign_spec: dict[str, Any],
    *,
    split_role: str,
    cluster_index: int,
    family_id: str,
    frame_transform_id: str,
    noise_amplitude: float,
    missing_point_count: int,
    no_geometry_control: bool = False,
) -> dict[str, Any]:
    seeds = reserved_case_seed_map(
        successor_contract, split_role=split_role, cluster_index=cluster_index
    )
    bundle = _build_v2_bundle(
        redesign_spec,
        family_id=family_id,
        frame_transform_id=frame_transform_id,
        noise_amplitude=noise_amplitude,
        missing_point_count=missing_point_count,
        seeds=seeds,
        no_geometry_control=no_geometry_control,
        sentinel_only=False,
        split_role=split_role,
        cluster_index=cluster_index,
    )
    return _upgrade_bundle_schema(bundle, sentinel_only=False)


def _sentinel_software_validation(
    *, successor_contract: dict[str, Any], redesign_spec: dict[str, Any]
) -> dict[str, Any]:
    total_cases = 0
    deterministic_failures = 0
    observer_firewall_failures = 0
    missingness_semantic_failures = 0
    for family_id in RECOGNITION_FAMILIES:
        for frame_transform_id in FRAME_TRANSFORMS:
            for noise_amplitude in OBSERVATION_NOISE_AMPLITUDES:
                for missing_point_count in MISSING_POINT_COUNTS:
                    bundle = generate_v3_sentinel_bundle(
                        successor_contract,
                        redesign_spec,
                        family_id=family_id,
                        frame_transform_id=frame_transform_id,
                        noise_amplitude=noise_amplitude,
                        missing_point_count=missing_point_count,
                    )
                    repeated = generate_v3_sentinel_bundle(
                        successor_contract,
                        redesign_spec,
                        family_id=family_id,
                        frame_transform_id=frame_transform_id,
                        noise_amplitude=noise_amplitude,
                        missing_point_count=missing_point_count,
                    )
                    total_cases += 1
                    if canonical_json_sha256(bundle) != canonical_json_sha256(repeated):
                        deterministic_failures += 1
                    adapter = observer_adapter_input(bundle)
                    if PROHIBITED_OBSERVER_FIELDS.intersection(
                        _iter_field_names(adapter)
                    ):
                        observer_firewall_failures += 1
                    expected = (
                        "SCORE"
                        if missing_point_count == 0
                        else "ABSTAIN_TOPOLOGY_PARTIAL_OBSERVATION"
                    )
                    if bundle["pre_metric_decisions"]["topology"] != expected:
                        missingness_semantic_failures += 1

    for family_id in (*RECOGNITION_FAMILIES, OUT_OF_LIBRARY_FAMILY):
        for noise_amplitude in OBSERVATION_NOISE_AMPLITUDES:
            for missing_point_count in MISSING_POINT_COUNTS:
                generate_v3_sentinel_bundle(
                    successor_contract,
                    redesign_spec,
                    family_id=family_id,
                    frame_transform_id="identity",
                    noise_amplitude=noise_amplitude,
                    missing_point_count=missing_point_count,
                    no_geometry_control=True,
                )
                total_cases += 1

    v3_reserved = _successor_reserved_seed_values(successor_contract)
    return {
        "sentinel_case_count": total_cases,
        "sentinel_seed_values": dict(SENTINEL_SEEDS),
        "v3_reserved_seed_intersection_count": len(
            set(SENTINEL_SEEDS.values()).intersection(v3_reserved)
        ),
        "deterministic_failure_count": deterministic_failures,
        "observer_firewall_failure_count": observer_firewall_failures,
        "missingness_semantic_failure_count": missingness_semantic_failures,
        "reserved_bundle_builder_invoked": False,
        "reserved_seed_values_consumed": False,
        "raw_sentinel_payloads_persisted": False,
    }


def build_stage2g_v3_generator_spec(
    *,
    successor_contract: dict[str, Any],
    redesign_spec: dict[str, Any],
    v2_generator_spec: dict[str, Any],
) -> dict[str, Any]:
    _validate_upstream(
        successor_contract=successor_contract,
        redesign_spec=redesign_spec,
        v2_generator_spec=v2_generator_spec,
    )
    sentinel = _sentinel_software_validation(
        successor_contract=successor_contract, redesign_spec=redesign_spec
    )
    nuisance_cell_count = len(OBSERVATION_NOISE_AMPLITUDES) * len(
        MISSING_POINT_COUNTS
    )
    observer_cases_per_role = (
        len(RECOGNITION_FAMILIES)
        * 16
        * len(FRAME_TRANSFORMS)
        * nuisance_cell_count
    )
    no_geometry_cases_per_role = (
        len(RECOGNITION_FAMILIES) * 16 * nuisance_cell_count
    )
    out_of_library_cases_per_role = 16 * nuisance_cell_count
    total_per_role = (
        observer_cases_per_role
        + no_geometry_cases_per_role
        + out_of_library_cases_per_role
    )
    return {
        "schema_version": V3_GENERATOR_SCHEMA_VERSION,
        "generator_spec_id": V3_GENERATOR_SPEC_ID,
        "generator_implementation_id": V3_GENERATOR_IMPLEMENTATION_ID,
        "evidence_class": V3_GENERATOR_EVIDENCE_CLASS,
        "claim_classification": V3_GENERATOR_CLAIM_CLASSIFICATION,
        "scientific_claim_ready": False,
        "upstream_bindings": {
            "successor_contract": {
                "id": CONTRACT_ID,
                "canonical_sha256": CONTRACT_CANONICAL_SHA256,
            },
            "v2_redesign": {
                "id": STAGE2G_V2_REDESIGN_SPEC_ID,
                "canonical_sha256": STAGE2G_V2_REDESIGN_SPEC_CANONICAL_SHA256,
            },
            "inherited_v2_generator": {
                "spec_id": V2_GENERATOR_SPEC_ID,
                "spec_canonical_sha256": V2_GENERATOR_SPEC_CANONICAL_SHA256,
                "implementation_id": V2_GENERATOR_IMPLEMENTATION_ID,
            },
        },
        "inheritance_contract": {
            "inherited_mechanics": [
                "family_fixture_geometry",
                "source_embedding_and_noise",
                "frame_transforms_and_controls",
                "distance_and_graph_geodesic_channels",
                "missingness_masking",
                "observer_firewall",
            ],
            "v3_changes": [
                "successor_role_and_seed_reservations",
                "v3_bundle_and_observer_schema_versions",
            ],
            "geometry_semantics_changed": False,
            "observer_semantics_changed": False,
        },
        "fixture_contract": {
            "point_count": POINT_COUNT,
            "recognition_family_ids": list(RECOGNITION_FAMILIES),
            "out_of_library_family_id": OUT_OF_LIBRARY_FAMILY,
            "frame_transform_ids": list(FRAME_TRANSFORMS),
            "observation_noise_amplitudes": list(OBSERVATION_NOISE_AMPLITUDES),
            "missing_point_counts": list(MISSING_POINT_COUNTS),
            "matched_conditions_remain_with_latent_cluster": True,
        },
        "observer_representation_contract": {
            "observer_frame_schema_version": V3_OBSERVER_FRAME_SCHEMA_VERSION,
            "allowed_observer_fields": [
                "schema_version",
                "point_count",
                "present_mask",
                "distance_channel",
                "topology_channel",
            ],
            "forbidden_observer_fields": sorted(PROHIBITED_OBSERVER_FIELDS),
            "family_truth_or_audit_edges_available_to_observer": False,
        },
        "reserved_workload_contract": {
            "role_ids": list(SUCCESSOR_SPLIT_ROLES),
            "cluster_count_per_family": 16,
            "nuisance_cell_count": nuisance_cell_count,
            "observer_frame_case_count_per_role": observer_cases_per_role,
            "no_geometry_case_count_per_role": no_geometry_cases_per_role,
            "out_of_library_case_count_per_role": out_of_library_cases_per_role,
            "total_case_count_per_role": total_per_role,
            "total_reserved_case_count": total_per_role
            * len(SUCCESSOR_SPLIT_ROLES),
            "seed_metadata_source": "bound_v3_successor_reservations_only",
        },
        "sentinel_software_validation": sentinel,
        "runtime_boundary": {
            "contract_only": True,
            "reserved_generation_entrypoint_exposed": False,
            "reserved_bundle_builder_invoked": False,
            "reserved_support_generated": False,
            "reserved_seed_values_consumed": False,
            "metric_values_read": False,
            "numeric_parameters_selected": False,
            "held_out_support_read": False,
            "model_inference_used": False,
            "raw_or_per_case_payloads_persisted": False,
            "future_reserved_generation_requires_separate_guarded_runner": True,
        },
        "next_gate": {
            "next_authorized_artifact": (
                "payload_free_stage2g_v3_premeasurement_analysis_specification"
            ),
            "execution_requires_separate_contract_and_explicit_authorization": True,
            "development_execution_authorized": False,
            "held_out_access_authorized": False,
            "model_inference_authorized": False,
        },
        "limitations": [
            "sentinel-only deterministic software validation; no reserved support was generated",
            "v2 fixture inheritance avoids geometry drift but does not establish topology or OOD validity",
            "no development calibration held-out replication model or scientific result exists",
        ],
    }


def validate_stage2g_v3_generator_spec(
    payload: dict[str, Any],
    *,
    successor_contract: dict[str, Any],
    redesign_spec: dict[str, Any],
    v2_generator_spec: dict[str, Any],
) -> dict[str, Any]:
    errors: list[str] = []
    try:
        expected = build_stage2g_v3_generator_spec(
            successor_contract=successor_contract,
            redesign_spec=redesign_spec,
            v2_generator_spec=v2_generator_spec,
        )
    except (KeyError, TypeError, ValueError) as error:
        expected = None
        errors.append(f"upstream_or_sentinel_validation_error:{type(error).__name__}")
    if payload.get("schema_version") != V3_GENERATOR_SCHEMA_VERSION:
        errors.append("invalid_stage2g_v3_generator_schema_version")
    if payload.get("generator_spec_id") != V3_GENERATOR_SPEC_ID:
        errors.append("invalid_stage2g_v3_generator_spec_id")
    if payload.get("generator_implementation_id") != V3_GENERATOR_IMPLEMENTATION_ID:
        errors.append("invalid_stage2g_v3_generator_implementation_id")
    if payload.get("evidence_class") != V3_GENERATOR_EVIDENCE_CLASS:
        errors.append("invalid_stage2g_v3_generator_evidence_class")
    if payload.get("claim_classification") != V3_GENERATOR_CLAIM_CLASSIFICATION:
        errors.append("invalid_stage2g_v3_generator_claim_classification")
    if payload.get("scientific_claim_ready") is not False:
        errors.append("scientific_claim_ready_must_be_false")
    if PROHIBITED_COMMITTED_FIELDS.intersection(_iter_field_names(payload)):
        errors.append("stage2g_v3_generator_contains_payload_result_or_model_fields")
    try:
        inheritance = payload["inheritance_contract"]
        if (
            inheritance["geometry_semantics_changed"] is not False
            or inheritance["observer_semantics_changed"] is not False
        ):
            errors.append("stage2g_v3_generator_inheritance_contract_mismatch")
        observer = payload["observer_representation_contract"]
        if observer["family_truth_or_audit_edges_available_to_observer"] is not False:
            errors.append("stage2g_v3_generator_observer_firewall_mismatch")
        sentinel = payload["sentinel_software_validation"]
        if any(
            sentinel.get(field) != 0
            for field in (
                "v3_reserved_seed_intersection_count",
                "deterministic_failure_count",
                "observer_firewall_failure_count",
                "missingness_semantic_failure_count",
            )
        ) or any(
            sentinel.get(field) is not False
            for field in (
                "reserved_bundle_builder_invoked",
                "reserved_seed_values_consumed",
                "raw_sentinel_payloads_persisted",
            )
        ):
            errors.append("stage2g_v3_generator_sentinel_validation_failed")
        boundary = payload["runtime_boundary"]
        if boundary["contract_only"] is not True or any(
            boundary.get(field) is not False
            for field in (
                "reserved_generation_entrypoint_exposed",
                "reserved_bundle_builder_invoked",
                "reserved_support_generated",
                "reserved_seed_values_consumed",
                "metric_values_read",
                "numeric_parameters_selected",
                "held_out_support_read",
                "model_inference_used",
                "raw_or_per_case_payloads_persisted",
            )
        ):
            errors.append("stage2g_v3_generator_runtime_boundary_mismatch")
        if boundary["future_reserved_generation_requires_separate_guarded_runner"] is not True:
            errors.append("stage2g_v3_generator_future_runner_guard_missing")
    except (KeyError, TypeError):
        errors.append("invalid_stage2g_v3_generator_contract_shape")

    actual_sha256 = canonical_json_sha256(payload)
    builder_sha256 = canonical_json_sha256(expected) if expected is not None else None
    if expected is not None and payload != expected:
        errors.append("stage2g_v3_generator_does_not_match_frozen_builder")
    if builder_sha256 != V3_GENERATOR_SPEC_CANONICAL_SHA256:
        errors.append("frozen_stage2g_v3_generator_builder_sha256_mismatch")
    if actual_sha256 != V3_GENERATOR_SPEC_CANONICAL_SHA256:
        errors.append("stage2g_v3_generator_canonical_sha256_mismatch")
    return {
        "schema_version": V3_GENERATOR_VALIDATION_SCHEMA_VERSION,
        "evidence_class": V3_GENERATOR_EVIDENCE_CLASS,
        "claim_classification": V3_GENERATOR_CLAIM_CLASSIFICATION,
        "valid": not errors,
        "errors": sorted(set(errors)),
        "generator_spec_id": payload.get("generator_spec_id"),
        "expected_generator_spec_sha256": V3_GENERATOR_SPEC_CANONICAL_SHA256,
        "builder_generator_spec_sha256": builder_sha256,
        "actual_generator_spec_sha256": actual_sha256,
        "reserved_support_generated": False,
        "reserved_seed_values_consumed": False,
        "metric_values_read": False,
        "numeric_parameters_selected": False,
        "held_out_support_read": False,
        "model_inference_used": False,
        "scientific_claim_ready": False,
        "next_authorized_artifact": (
            "payload_free_stage2g_v3_premeasurement_analysis_specification"
        ),
    }


def _resolve(repo_root: Path, path: Path) -> Path:
    return path.resolve() if path.is_absolute() else (repo_root / path).resolve()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Validate the payload-free Stage 2G v3 deterministic generator."
    )
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--generator-spec", type=Path, default=V3_GENERATOR_SPEC_PATH)
    parser.add_argument("--successor-contract", type=Path, default=CONTRACT_PATH)
    parser.add_argument("--redesign-spec", type=Path, default=STAGE2G_V2_REDESIGN_SPEC_PATH)
    parser.add_argument("--v2-generator-spec", type=Path, default=V2_GENERATOR_SPEC_PATH)
    args = parser.parse_args(argv)
    repo_root = args.repo_root.resolve()
    try:
        payload = load_json_object(_resolve(repo_root, args.generator_spec))
        successor_contract = load_json_object(
            _resolve(repo_root, args.successor_contract)
        )
        redesign_spec = load_json_object(_resolve(repo_root, args.redesign_spec))
        v2_generator_spec = load_json_object(
            _resolve(repo_root, args.v2_generator_spec)
        )
        validation = validate_stage2g_v3_generator_spec(
            payload,
            successor_contract=successor_contract,
            redesign_spec=redesign_spec,
            v2_generator_spec=v2_generator_spec,
        )
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as error:
        validation = {
            "schema_version": V3_GENERATOR_VALIDATION_SCHEMA_VERSION,
            "evidence_class": V3_GENERATOR_EVIDENCE_CLASS,
            "claim_classification": V3_GENERATOR_CLAIM_CLASSIFICATION,
            "valid": False,
            "errors": [f"stage2g_v3_generator_input_error:{type(error).__name__}:{error}"],
            "reserved_support_generated": False,
            "reserved_seed_values_consumed": False,
            "metric_values_read": False,
            "numeric_parameters_selected": False,
            "held_out_support_read": False,
            "model_inference_used": False,
            "scientific_claim_ready": False,
        }
    emit_validation_result(validation)


if __name__ == "__main__":
    main()
