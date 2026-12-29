from __future__ import annotations

import argparse
import hashlib
import json
import math
from copy import deepcopy
from pathlib import Path
from typing import Any, Iterable

from neural_geometry.artifact_io import (
    assert_path_outside_repo,
    canonical_json_sha256,
    load_json_object,
    write_json_object,
)
from neural_geometry.cli_validation import emit_validation_result
from neural_geometry.known_geometry_protocol import (
    KNOWN_GEOMETRY_PROTOCOL_CANONICAL_SHA256,
    KNOWN_GEOMETRY_PROTOCOL_ID,
    validate_known_geometry_protocol,
)


GENERATOR_VALIDATION_SCHEMA_VERSION = "sno.known_geometry_generator_validation.v1"
GENERATOR_VALIDATION_EVIDENCE_CLASS = "KNOWN_GEOMETRY_GENERATOR_VALIDATION"
GENERATOR_VALIDATION_CLAIM_CLASSIFICATION = "generator_validation_not_measurement_evidence"
GENERATOR_PACKAGE_MANIFEST_SCHEMA_VERSION = "sno.known_geometry_generator_validation_package_manifest.v1"
GENERATOR_PACKAGE_VALIDATION_SCHEMA_VERSION = "sno.known_geometry_generator_validation_package_validation.v1"
GENERATOR_IMPLEMENTATION_ID = "known_geometry_deterministic_generator_v1"
REPORT_FILENAME = "generator_validation.json"
MANIFEST_FILENAME = "report_package_manifest.json"
EXPECTED_PACKAGE_FILES = {REPORT_FILENAME, MANIFEST_FILENAME}

GENERATOR_CONFIGURATION: dict[str, Any] = {
    "generator_implementation_id": GENERATOR_IMPLEMENTATION_ID,
    "point_count": 16,
    "coordinate_dimension": 2,
    "coordinate_round_digits": 10,
    "line_transverse_jitter_amplitude": 0.02,
    "cycle_radial_jitter_amplitude": 0.02,
    "cycle_angular_jitter_amplitude": 0.02,
    "observation_noise_amplitude": 0.015,
    "missing_point_count": 2,
    "semantic_randomness": "sha256_counter_uniform_v1",
}

PROHIBITED_OBSERVED_FRAME_FIELDS = {
    "condition_id",
    "control_role",
    "expected_decision",
    "expected_distances",
    "expected_pairwise_distances",
    "family_id",
    "latent_instance_id",
    "latent_truth",
    "scoring_target",
    "split_role",
    "target_topology",
}

PROHIBITED_REPORT_PAYLOAD_FIELDS = {
    "coordinates_2d",
    "distance_matrix",
    "expected_pairwise_distances",
    "latent_truth",
    "observed_frame",
    "pairwise_distances",
    "points",
    "scoring_target",
}


def _rounded(value: float) -> float:
    return round(float(value), int(GENERATOR_CONFIGURATION["coordinate_round_digits"]))


def _unit_interval(seed: int, *parts: object) -> float:
    label = "|".join([str(seed), *(str(part) for part in parts)])
    integer = int.from_bytes(hashlib.sha256(label.encode("utf-8")).digest()[:8], "big")
    return integer / float((1 << 64) - 1)


def _signed_unit(seed: int, *parts: object) -> float:
    return (2.0 * _unit_interval(seed, *parts)) - 1.0


def _pairwise_euclidean(points: list[list[float]]) -> list[list[float]]:
    return [
        [
            _rounded(math.sqrt(sum((left_value - right_value) ** 2 for left_value, right_value in zip(left, right))))
            for right in points
        ]
        for left in points
    ]


def _line_points(seed: int, count: int) -> list[list[float]]:
    transverse = float(GENERATOR_CONFIGURATION["line_transverse_jitter_amplitude"])
    return [
        [
            _rounded(index / (count - 1) + 0.004 * _signed_unit(seed, "line", index, "x")),
            _rounded(transverse * _signed_unit(seed, "line", index, "y")),
        ]
        for index in range(count)
    ]


def _cycle_points(seed: int, count: int) -> list[list[float]]:
    phase = 2.0 * math.pi * _unit_interval(seed, "cycle", "phase")
    radial_jitter = float(GENERATOR_CONFIGURATION["cycle_radial_jitter_amplitude"])
    angular_jitter = float(GENERATOR_CONFIGURATION["cycle_angular_jitter_amplitude"])
    points: list[list[float]] = []
    for index in range(count):
        radius = 1.0 + radial_jitter * _signed_unit(seed, "cycle", index, "radius")
        angle = phase + (2.0 * math.pi * index / count) + angular_jitter * _signed_unit(
            seed, "cycle", index, "angle"
        )
        points.append([_rounded(radius * math.cos(angle)), _rounded(radius * math.sin(angle))])
    return points


def _stratified_points(seed: int, count: int) -> list[list[float]]:
    first_count = count // 2
    second_count = count - first_count
    line = [
        [
            _rounded(index / max(1, first_count - 1)),
            _rounded(-0.65 + 0.015 * _signed_unit(seed, "stratified", "line", index)),
        ]
        for index in range(first_count)
    ]
    cycle: list[list[float]] = []
    for index in range(second_count):
        angle = 2.0 * math.pi * index / second_count
        radius = 0.28 + 0.01 * _signed_unit(seed, "stratified", "cycle", index)
        cycle.append([_rounded(0.5 + radius * math.cos(angle)), _rounded(0.55 + radius * math.sin(angle))])
    return line + cycle


def _no_geometry_points(seed: int, count: int) -> list[list[float]]:
    return [
        [
            _rounded(_signed_unit(seed, "no_geometry", index, "x")),
            _rounded(_signed_unit(seed, "no_geometry", index, "y")),
        ]
        for index in range(count)
    ]


def _family_points(family_id: str, seed: int, count: int) -> tuple[list[list[float]], str]:
    if family_id == "stochastic_line":
        return _line_points(seed, count), "line"
    if family_id == "stochastic_cycle":
        return _cycle_points(seed, count), "cycle"
    if family_id == "stochastic_stratified":
        return _stratified_points(seed, count), "stratified_holdout"
    if family_id == "no_geometry":
        return _no_geometry_points(seed, count), "none"
    raise ValueError(f"unsupported Stage 2B family: {family_id!r}")


def _missing_indices(seed: int, count: int) -> set[int]:
    missing_count = int(GENERATOR_CONFIGURATION["missing_point_count"])
    ranked = sorted(range(count), key=lambda index: (_unit_interval(seed, "missing", index), index))
    return set(ranked[:missing_count])


def _noisy_points(points: list[list[float]], seed: int) -> list[list[float]]:
    amplitude = float(GENERATOR_CONFIGURATION["observation_noise_amplitude"])
    return [
        [
            _rounded(value + amplitude * _signed_unit(seed, "noise", point_index, axis_index))
            for axis_index, value in enumerate(point)
        ]
        for point_index, point in enumerate(points)
    ]


def _permuted_distance_matrix(point_count: int, seed: int) -> list[list[float]]:
    matrix = [[0.0 for _ in range(point_count)] for _ in range(point_count)]
    for left in range(point_count):
        for right in range(left + 1, point_count):
            value = _rounded(0.1 + 1.9 * _unit_interval(seed, "distance_permutation", left, right))
            matrix[left][right] = value
            matrix[right][left] = value
    return matrix


def _iter_field_names(value: object) -> Iterable[str]:
    if isinstance(value, dict):
        for key, child in value.items():
            yield str(key)
            yield from _iter_field_names(child)
    elif isinstance(value, list):
        for child in value:
            yield from _iter_field_names(child)


def _all_numbers_finite(value: object) -> bool:
    if isinstance(value, bool):
        return True
    if isinstance(value, int | float):
        return math.isfinite(float(value))
    if isinstance(value, dict):
        return all(_all_numbers_finite(child) for child in value.values())
    if isinstance(value, list):
        return all(_all_numbers_finite(child) for child in value)
    return True


def _condition_map(protocol: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        str(condition["condition_id"]): condition
        for condition in protocol.get("conditions", [])
        if isinstance(condition, dict) and condition.get("condition_id")
    }


def _role_map(protocol: dict[str, Any]) -> dict[str, dict[str, Any]]:
    split_policy = protocol.get("split_policy", {})
    roles = split_policy.get("roles", []) if isinstance(split_policy, dict) else []
    return {
        str(role["role"]): role
        for role in roles
        if isinstance(role, dict) and role.get("role")
    }


def _control_transform_seed(condition: dict[str, Any], role: dict[str, Any], latent_index: int) -> int:
    seeds = role["seeds"]["control_transform"]
    control_role = condition["role"]
    if control_role == "PRESERVING_CONTROL":
        return int(seeds[0])
    if control_role == "DESTRUCTIVE_CONTROL":
        return int(seeds[1])
    return int(seeds[latent_index])


def generate_condition_bundle(
    protocol: dict[str, Any],
    *,
    split_role: str,
    condition_id: str,
    latent_index: int,
) -> dict[str, Any]:
    conditions = _condition_map(protocol)
    roles = _role_map(protocol)
    if condition_id not in conditions:
        raise ValueError(f"unknown condition_id: {condition_id!r}")
    if split_role not in roles:
        raise ValueError(f"unknown split_role: {split_role!r}")
    if latent_index not in (0, 1):
        raise ValueError("Stage 2B latent_index must be 0 or 1")

    condition = conditions[condition_id]
    role = roles[split_role]
    seeds = role["seeds"]
    latent_seed = int(seeds["latent_generation"][latent_index])
    observation_noise_seed = int(seeds["observation_noise"][latent_index])
    missingness_seed = int(seeds["missingness"][latent_index])
    control_transform_seed = _control_transform_seed(condition, role, latent_index)
    count = int(GENERATOR_CONFIGURATION["point_count"])
    family_id = str(condition["family_id"])
    points, target_topology = _family_points(family_id, latent_seed, count)
    point_ids = [f"p{index:03d}" for index in range(count)]
    latent_instance_id = f"{str(role['latent_instance_id_prefix'])}_{family_id}_{latent_seed}"
    generator_configuration_sha256 = canonical_json_sha256(GENERATOR_CONFIGURATION)

    latent_truth = {
        "schema_version": "sno.known_geometry_latent_truth.v1",
        "latent_instance_id": latent_instance_id,
        "family_id": family_id,
        "target_topology": target_topology,
        "point_ids": point_ids,
        "coordinates_2d": points,
        "expected_pairwise_distances": _pairwise_euclidean(points),
    }
    nuisance_configuration = {
        "schema_version": "sno.known_geometry_nuisance_configuration.v1",
        "observation_noise_seed": observation_noise_seed,
        "missingness_seed": missingness_seed,
        "observation_noise_amplitude": GENERATOR_CONFIGURATION["observation_noise_amplitude"],
        "missing_point_count": GENERATOR_CONFIGURATION["missing_point_count"],
    }
    missing_indices = _missing_indices(missingness_seed, count)
    noisy_points = _noisy_points(points, observation_noise_seed)
    retained_ids = [point_id for index, point_id in enumerate(point_ids) if index not in missing_indices]
    retained_points = [point for index, point in enumerate(noisy_points) if index not in missing_indices]
    transform_id = str(condition["transform_id"])
    observation_transform = {
        "schema_version": "sno.known_geometry_observation_transform.v1",
        "transform_id": transform_id,
        "control_transform_seed": control_transform_seed,
    }

    if transform_id in {"identity", "unseen_family_holdout"}:
        frame_core: dict[str, Any] = {
            "schema_version": "sno.known_geometry_observed_frame.v1",
            "representation": "coordinates_2d",
            "point_ids": retained_ids,
            "coordinates_2d": retained_points,
        }
    elif transform_id == "collapse_to_point":
        frame_core = {
            "schema_version": "sno.known_geometry_observed_frame.v1",
            "representation": "coordinates_2d",
            "point_ids": retained_ids,
            "coordinates_2d": [[0.0, 0.0] for _ in retained_ids],
        }
    elif transform_id == "x_axis_projection":
        frame_core = {
            "schema_version": "sno.known_geometry_observed_frame.v1",
            "representation": "coordinates_2d",
            "point_ids": retained_ids,
            "coordinates_2d": [[point[0], 0.0] for point in retained_points],
        }
    elif transform_id == "seeded_distance_permutation":
        frame_core = {
            "schema_version": "sno.known_geometry_observed_frame.v1",
            "representation": "pairwise_distance_matrix",
            "point_ids": retained_ids,
            "pairwise_distances": _permuted_distance_matrix(len(retained_ids), control_transform_seed),
        }
    else:
        raise ValueError(f"unsupported Stage 2B transform: {transform_id!r}")

    observed_frame = {
        "frame_id": f"frame_{canonical_json_sha256(frame_core)[:20]}",
        **frame_core,
    }
    scoring_target = {
        "schema_version": "sno.known_geometry_scoring_target.v1",
        "condition_id": condition_id,
        "control_role": condition["role"],
        "expected_decision": condition["expected_decision"],
        "family_id": family_id,
        "latent_instance_id": latent_instance_id,
        "target_topology": target_topology,
        "expected_pairwise_distances": latent_truth["expected_pairwise_distances"],
    }
    return {
        "schema_version": "sno.known_geometry_generated_bundle.v1",
        "generator_configuration_canonical_sha256": generator_configuration_sha256,
        "split_role": split_role,
        "latent_instance_id": latent_instance_id,
        "seeds": {
            "latent_generation": latent_seed,
            "observation_noise": observation_noise_seed,
            "missingness": missingness_seed,
            "control_transform": control_transform_seed,
        },
        "latent_truth": latent_truth,
        "nuisance_configuration": nuisance_configuration,
        "observation_transform": observation_transform,
        "observed_frame": observed_frame,
        "scoring_target": scoring_target,
    }


def observer_adapter_input(bundle: dict[str, Any]) -> dict[str, Any]:
    observed_frame = bundle.get("observed_frame")
    if not isinstance(observed_frame, dict):
        raise ValueError("generated bundle is missing observed_frame")
    prohibited = sorted(PROHIBITED_OBSERVED_FRAME_FIELDS.intersection(_iter_field_names(observed_frame)))
    if prohibited:
        raise ValueError(f"observed_frame contains target or provenance fields: {prohibited}")
    return {"observed_frame": deepcopy(observed_frame)}


def validate_generated_bundle(bundle: dict[str, Any], *, protocol: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    expected_keys = {
        "schema_version",
        "generator_configuration_canonical_sha256",
        "split_role",
        "latent_instance_id",
        "seeds",
        "latent_truth",
        "nuisance_configuration",
        "observation_transform",
        "observed_frame",
        "scoring_target",
    }
    if set(bundle) != expected_keys:
        errors.append("generated_bundle_file_roles_must_be_exact")
    if bundle.get("schema_version") != "sno.known_geometry_generated_bundle.v1":
        errors.append("invalid_generated_bundle_schema_version")
    if bundle.get("generator_configuration_canonical_sha256") != canonical_json_sha256(GENERATOR_CONFIGURATION):
        errors.append("generator_configuration_sha256_mismatch")
    if bundle.get("split_role") not in _role_map(protocol):
        errors.append("unknown_generated_split_role")
    latent_truth = bundle.get("latent_truth")
    scoring_target = bundle.get("scoring_target")
    observed_frame = bundle.get("observed_frame")
    if not isinstance(latent_truth, dict):
        errors.append("missing_latent_truth")
    if not isinstance(scoring_target, dict):
        errors.append("missing_scoring_target")
    if not isinstance(observed_frame, dict):
        errors.append("missing_observed_frame")
    else:
        prohibited = sorted(PROHIBITED_OBSERVED_FRAME_FIELDS.intersection(_iter_field_names(observed_frame)))
        if prohibited:
            errors.append("observed_frame_contains_target_or_provenance_fields")
        if len(observed_frame.get("point_ids", [])) < 4:
            errors.append("observed_frame_has_too_few_points")
        if observed_frame.get("representation") == "coordinates_2d":
            if len(observed_frame.get("coordinates_2d", [])) != len(observed_frame.get("point_ids", [])):
                errors.append("observed_coordinate_count_mismatch")
        elif observed_frame.get("representation") == "pairwise_distance_matrix":
            matrix = observed_frame.get("pairwise_distances", [])
            count = len(observed_frame.get("point_ids", []))
            if not isinstance(matrix, list) or len(matrix) != count or any(
                not isinstance(row, list) or len(row) != count for row in matrix
            ):
                errors.append("observed_distance_matrix_shape_mismatch")
        else:
            errors.append("unsupported_observed_frame_representation")
    if not _all_numbers_finite(bundle):
        errors.append("generated_bundle_contains_nonfinite_value")
    try:
        adapter_input = observer_adapter_input(bundle)
    except ValueError:
        errors.append("observer_adapter_input_firewall_failed")
    else:
        if set(adapter_input) != {"observed_frame"}:
            errors.append("observer_adapter_input_fields_must_be_exact")
    return sorted(set(errors))


def _record_from_bundle(bundle: dict[str, Any], condition: dict[str, Any]) -> dict[str, Any]:
    latent_truth = bundle["latent_truth"]
    latent_semantics = {
        "family_id": latent_truth["family_id"],
        "target_topology": latent_truth["target_topology"],
        "coordinates_2d": latent_truth["coordinates_2d"],
        "expected_pairwise_distances": latent_truth["expected_pairwise_distances"],
    }
    return {
        "split_role": bundle["split_role"],
        "condition_id": condition["condition_id"],
        "family_id": condition["family_id"],
        "control_role": condition["role"],
        "expected_decision": condition["expected_decision"],
        "matched_control_group_id": condition.get("matched_control_group_id"),
        "transform_id": condition["transform_id"],
        "generator_configuration_canonical_sha256": bundle["generator_configuration_canonical_sha256"],
        "latent_instance_id": bundle["latent_instance_id"],
        "latent_generation_seed": bundle["seeds"]["latent_generation"],
        "observation_noise_seed": bundle["seeds"]["observation_noise"],
        "missingness_seed": bundle["seeds"]["missingness"],
        "control_transform_seed": bundle["seeds"]["control_transform"],
        "latent_truth_sha256": canonical_json_sha256(bundle["latent_truth"]),
        "latent_semantics_sha256": canonical_json_sha256(latent_semantics),
        "nuisance_configuration_canonical_sha256": canonical_json_sha256(bundle["nuisance_configuration"]),
        "observation_transform_sha256": canonical_json_sha256(bundle["observation_transform"]),
        "observed_frame_sha256": canonical_json_sha256(bundle["observed_frame"]),
        "scoring_target_sha256": canonical_json_sha256(bundle["scoring_target"]),
        "semantic_payload_sha256": canonical_json_sha256(
            {
                "latent_semantics": latent_semantics,
                "observed_frame": bundle["observed_frame"],
            }
        ),
    }


def _matched_control_checks(protocol: dict[str, Any], records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    policy = protocol["matched_control_policy"]
    checks: list[dict[str, Any]] = []
    for group in policy["groups"]:
        for split_role in _role_map(protocol):
            seeds = sorted(
                {
                    int(record["latent_generation_seed"])
                    for record in records
                    if record["split_role"] == split_role and record["family_id"] == group["family_id"]
                }
            )
            for latent_seed in seeds:
                pair = {
                    str(record["condition_id"]): record
                    for record in records
                    if record["split_role"] == split_role
                    and record["family_id"] == group["family_id"]
                    and record["latent_generation_seed"] == latent_seed
                }
                preserving = pair.get(str(group["preserving_condition_id"]))
                destructive = pair.get(str(group["destructive_condition_id"]))
                shared_fields = [
                    "generator_configuration_canonical_sha256",
                    "latent_instance_id",
                    "latent_generation_seed",
                    "latent_truth_sha256",
                    "observation_noise_seed",
                    "missingness_seed",
                    "nuisance_configuration_canonical_sha256",
                ]
                passed = bool(
                    preserving
                    and destructive
                    and all(preserving[field] == destructive[field] for field in shared_fields)
                    and preserving["transform_id"] != destructive["transform_id"]
                    and preserving["control_transform_seed"] != destructive["control_transform_seed"]
                    and preserving["observed_frame_sha256"] != destructive["observed_frame_sha256"]
                )
                checks.append(
                    {
                        "matched_control_group_id": group["matched_control_group_id"],
                        "split_role": split_role,
                        "latent_generation_seed": latent_seed,
                        "passed": passed,
                    }
                )
    return checks


def build_generator_validation_report(protocol: dict[str, Any]) -> dict[str, Any]:
    protocol_sha256 = canonical_json_sha256(protocol)
    if protocol.get("protocol_id") != KNOWN_GEOMETRY_PROTOCOL_ID:
        raise ValueError("generator validation requires the frozen known-geometry protocol id")
    if protocol_sha256 != KNOWN_GEOMETRY_PROTOCOL_CANONICAL_SHA256:
        raise ValueError("generator validation requires the frozen known-geometry protocol digest")

    records: list[dict[str, Any]] = []
    bundle_errors: list[str] = []
    reproducibility_passed = True
    conditions = [condition for condition in protocol["conditions"] if isinstance(condition, dict)]
    for split_role in _role_map(protocol):
        for condition in conditions:
            for latent_index in (0, 1):
                bundle = generate_condition_bundle(
                    protocol,
                    split_role=split_role,
                    condition_id=str(condition["condition_id"]),
                    latent_index=latent_index,
                )
                repeated = generate_condition_bundle(
                    protocol,
                    split_role=split_role,
                    condition_id=str(condition["condition_id"]),
                    latent_index=latent_index,
                )
                if canonical_json_sha256(bundle) != canonical_json_sha256(repeated):
                    reproducibility_passed = False
                for error in validate_generated_bundle(bundle, protocol=protocol):
                    bundle_errors.append(
                        f"{split_role}:{condition['condition_id']}:{latent_index}:{error}"
                    )
                records.append(_record_from_bundle(bundle, condition))

    condition_counts = {
        condition_id: sum(1 for record in records if record["condition_id"] == condition_id)
        for condition_id in sorted(_condition_map(protocol))
    }
    split_counts = {
        split_role: sum(1 for record in records if record["split_role"] == split_role)
        for split_role in sorted(_role_map(protocol))
    }
    semantic_seed_checks: list[dict[str, Any]] = []
    for split_role in _role_map(protocol):
        for family_id in sorted({str(condition["family_id"]) for condition in conditions}):
            family_records = [
                record
                for record in records
                if record["split_role"] == split_role and record["family_id"] == family_id
            ]
            by_seed: dict[int, str] = {}
            for record in family_records:
                by_seed.setdefault(int(record["latent_generation_seed"]), str(record["latent_semantics_sha256"]))
            semantic_seed_checks.append(
                {
                    "split_role": split_role,
                    "family_id": family_id,
                    "latent_seed_count": len(by_seed),
                    "semantic_payload_count": len(set(by_seed.values())),
                    "passed": len(by_seed) == 2 and len(set(by_seed.values())) == 2,
                }
            )
    matched_checks = _matched_control_checks(protocol, records)
    all_seed_values_by_role = {
        split_role: {
            int(seed)
            for namespace_values in role["seeds"].values()
            for seed in namespace_values
        }
        for split_role, role in _role_map(protocol).items()
    }
    cross_role_overlap_count = sum(
        len(all_seed_values_by_role[left].intersection(all_seed_values_by_role[right]))
        for left_index, left in enumerate(all_seed_values_by_role)
        for right_index, right in enumerate(all_seed_values_by_role)
        if right_index > left_index
    )
    expected_per_condition = len(_role_map(protocol)) * 2
    expected_per_split = len(conditions) * 2
    coverage_passed = (
        len(records) == len(conditions) * len(_role_map(protocol)) * 2
        and all(count == expected_per_condition for count in condition_counts.values())
        and all(count == expected_per_split for count in split_counts.values())
    )
    generator_configuration_sha256 = canonical_json_sha256(GENERATOR_CONFIGURATION)
    generator_validation_id = "known_geometry_generator_validation_v1_" + canonical_json_sha256(
        {
            "protocol_id": protocol["protocol_id"],
            "protocol_canonical_sha256": protocol_sha256,
            "generator_configuration_canonical_sha256": generator_configuration_sha256,
        }
    )[:20]
    passed = bool(
        not bundle_errors
        and reproducibility_passed
        and coverage_passed
        and cross_role_overlap_count == 0
        and all(check["passed"] for check in semantic_seed_checks)
        and all(check["passed"] for check in matched_checks)
    )
    return {
        "schema_version": GENERATOR_VALIDATION_SCHEMA_VERSION,
        "generator_validation_id": generator_validation_id,
        "evidence_class": GENERATOR_VALIDATION_EVIDENCE_CLASS,
        "claim_classification": GENERATOR_VALIDATION_CLAIM_CLASSIFICATION,
        "protocol_id": protocol["protocol_id"],
        "protocol_canonical_sha256": protocol_sha256,
        "generator_implementation_id": GENERATOR_IMPLEMENTATION_ID,
        "generator_configuration_canonical_sha256": generator_configuration_sha256,
        "model_inference_used": False,
        "scientific_claim_ready": False,
        "raw_payloads_persisted": False,
        "raw_payload_content_rendered": False,
        "observer_adapter_allowed_inputs": ["observed_frame"],
        "generated_instance_count": len(records),
        "condition_counts": condition_counts,
        "split_counts": split_counts,
        "reproducibility": {
            "same_configuration_and_seed_byte_identical": reproducibility_passed,
            "semantic_randomness": GENERATOR_CONFIGURATION["semantic_randomness"],
        },
        "semantic_seed_variation_checks": semantic_seed_checks,
        "matched_control_checks": matched_checks,
        "provenance_firewall": {
            "observer_adapter_input_fields": ["observed_frame"],
            "forbidden_observer_fields_absent": not bundle_errors,
            "target_or_truth_consumed_by_observer_adapter": False,
            "bundle_validation_errors": sorted(bundle_errors),
        },
        "split_isolation": {
            "cross_role_seed_overlap_count": cross_role_overlap_count,
            "passed": cross_role_overlap_count == 0,
        },
        "coverage_passed": coverage_passed,
        "instance_records": records,
        "passed": passed,
        "limitations": [
            "generator-validation artifact only; not known-geometry measurement evidence",
            "generates pilot payloads in memory and persists digests and coverage metadata only",
            "does not select a metric, scale, threshold, estimator, interval method, or calibration lock",
            "does not run model inference, primary evaluation, replication, or scientific hypothesis tests",
        ],
    }


def validate_generator_validation_report(
    report: dict[str, Any], *, protocol: dict[str, Any]
) -> dict[str, Any]:
    errors: list[str] = []
    try:
        expected = build_generator_validation_report(protocol)
    except (KeyError, TypeError, ValueError) as error:
        expected = None
        errors.append(f"protocol_or_generation_error:{type(error).__name__}")
    if report.get("schema_version") != GENERATOR_VALIDATION_SCHEMA_VERSION:
        errors.append("invalid_generator_validation_schema_version")
    if report.get("evidence_class") != GENERATOR_VALIDATION_EVIDENCE_CLASS:
        errors.append("invalid_generator_validation_evidence_class")
    if report.get("claim_classification") != GENERATOR_VALIDATION_CLAIM_CLASSIFICATION:
        errors.append("invalid_generator_validation_claim_classification")
    if report.get("scientific_claim_ready") is not False:
        errors.append("scientific_claim_ready_must_be_false")
    if report.get("model_inference_used") is not False:
        errors.append("model_inference_used_must_be_false")
    if report.get("raw_payloads_persisted") is not False or report.get("raw_payload_content_rendered") is not False:
        errors.append("raw_payload_persistence_or_rendering_must_be_false")
    prohibited = sorted(PROHIBITED_REPORT_PAYLOAD_FIELDS.intersection(_iter_field_names(report)))
    if prohibited:
        errors.append("generator_validation_report_contains_raw_payload_fields")
    if report.get("passed") is not True:
        errors.append("generator_validation_did_not_pass")
    if expected is not None and canonical_json_sha256(report) != canonical_json_sha256(expected):
        errors.append("generator_validation_report_does_not_match_deterministic_regeneration")
    return {
        "schema_version": "sno.known_geometry_generator_validation_validation.v1",
        "evidence_class": "KNOWN_GEOMETRY_GENERATOR_VALIDATION_SOFTWARE_CHECK",
        "claim_classification": "generator_validation_check_not_measurement_evidence",
        "valid": not errors,
        "errors": sorted(set(errors)),
        "generator_validation_id": report.get("generator_validation_id"),
        "generator_validation_canonical_sha256": canonical_json_sha256(report),
        "protocol_id": report.get("protocol_id"),
        "protocol_canonical_sha256": report.get("protocol_canonical_sha256"),
        "scientific_claim_ready": False,
        "limitations": [
            "validates deterministic generator behavior, coverage, lineage, and leakage isolation only",
            "does not validate metric accuracy, calibration, held-out performance, replication, or model geometry",
        ],
    }


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_package_manifest(report_path: Path, report: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": GENERATOR_PACKAGE_MANIFEST_SCHEMA_VERSION,
        "evidence_class": GENERATOR_VALIDATION_EVIDENCE_CLASS,
        "claim_classification": GENERATOR_VALIDATION_CLAIM_CLASSIFICATION,
        "generator_validation_id": report["generator_validation_id"],
        "generator_validation_canonical_sha256": canonical_json_sha256(report),
        "protocol_id": report["protocol_id"],
        "protocol_canonical_sha256": report["protocol_canonical_sha256"],
        "exact_file_set": sorted(EXPECTED_PACKAGE_FILES),
        "files": [
            {
                "path": REPORT_FILENAME,
                "sha256": _sha256_file(report_path),
            }
        ],
        "raw_payloads_persisted": False,
        "scientific_claim_ready": False,
    }


def write_generator_validation_package(
    *,
    protocol: dict[str, Any],
    output_dir: Path,
    repo_root: Path,
) -> dict[str, Any]:
    declared_output = output_dir.expanduser()
    if declared_output.is_symlink():
        raise ValueError("generator validation output directory must not be a symlink")
    resolved_output = declared_output.resolve()
    assert_path_outside_repo(resolved_output, repo_root.resolve())
    if resolved_output.exists():
        if not resolved_output.is_dir():
            raise ValueError("generator validation output path must be a directory")
        if any(resolved_output.iterdir()):
            raise ValueError("generator validation output directory must be absent or empty")
    else:
        resolved_output.mkdir(parents=True)

    report = build_generator_validation_report(protocol)
    report_path = resolved_output / REPORT_FILENAME
    write_json_object(report_path, report)
    manifest = build_package_manifest(report_path, report)
    write_json_object(resolved_output / MANIFEST_FILENAME, manifest)
    return {
        "report_dir": str(resolved_output),
        "report": str(report_path),
        "manifest": str(resolved_output / MANIFEST_FILENAME),
    }


def validate_generator_validation_package(
    report_dir: Path, *, protocol: dict[str, Any]
) -> dict[str, Any]:
    errors: list[str] = []
    declared_dir = report_dir.expanduser()
    resolved_dir = declared_dir.resolve()
    if declared_dir.is_symlink() or not resolved_dir.is_dir():
        errors.append("report_dir_missing_or_symlinked")
    elif any(path.is_symlink() for path in resolved_dir.rglob("*")):
        errors.append("package_contains_symlink")
    actual_files = {path.name for path in resolved_dir.iterdir() if path.is_file()} if resolved_dir.is_dir() else set()
    actual_dirs = [path for path in resolved_dir.iterdir() if path.is_dir()] if resolved_dir.is_dir() else []
    if actual_files != EXPECTED_PACKAGE_FILES or actual_dirs:
        errors.append("package_file_set_mismatch")

    report: dict[str, Any] = {}
    manifest: dict[str, Any] = {}
    if not errors:
        try:
            report = load_json_object(resolved_dir / REPORT_FILENAME)
            manifest = load_json_object(resolved_dir / MANIFEST_FILENAME)
        except (OSError, ValueError, json.JSONDecodeError) as error:
            errors.append(f"package_json_load_error:{type(error).__name__}")
    report_validation = validate_generator_validation_report(report, protocol=protocol) if report else {
        "valid": False,
        "errors": ["missing_generator_validation_report"],
    }
    if not report_validation["valid"]:
        errors.extend(f"report:{error}" for error in report_validation["errors"])
    if manifest:
        if manifest.get("schema_version") != GENERATOR_PACKAGE_MANIFEST_SCHEMA_VERSION:
            errors.append("invalid_package_manifest_schema_version")
        if manifest.get("exact_file_set") != sorted(EXPECTED_PACKAGE_FILES):
            errors.append("manifest_exact_file_set_mismatch")
        expected_manifest = build_package_manifest(resolved_dir / REPORT_FILENAME, report)
        if canonical_json_sha256(manifest) != canonical_json_sha256(expected_manifest):
            errors.append("package_manifest_does_not_match_report")
    return {
        "schema_version": GENERATOR_PACKAGE_VALIDATION_SCHEMA_VERSION,
        "evidence_class": "KNOWN_GEOMETRY_GENERATOR_VALIDATION_PACKAGE_CHECK",
        "claim_classification": "generator_package_validation_not_measurement_evidence",
        "report_dir": str(resolved_dir),
        "valid": not errors,
        "errors": sorted(set(errors)),
        "generator_validation_id": report.get("generator_validation_id"),
        "generator_validation_canonical_sha256": canonical_json_sha256(report) if report else None,
        "protocol_id": report.get("protocol_id"),
        "protocol_canonical_sha256": report.get("protocol_canonical_sha256"),
        "scientific_claim_ready": False,
        "limitations": [
            "package validation checks deterministic regeneration, exact files, hashes, controls, and leakage metadata",
            "does not validate metric accuracy, calibration, held-out performance, replication, or model geometry",
        ],
    }


def _resolve_repo_path(repo_root: Path, path: Path) -> Path:
    return path.resolve() if path.is_absolute() else (repo_root / path).resolve()


def load_validated_protocol(
    *,
    repo_root: Path,
    protocol_path: Path,
    formal_metric_protocol_path: Path,
) -> dict[str, Any]:
    resolved_protocol = _resolve_repo_path(repo_root, protocol_path)
    resolved_formal = _resolve_repo_path(repo_root, formal_metric_protocol_path)
    protocol = load_json_object(resolved_protocol)
    formal = load_json_object(resolved_formal)
    validation = validate_known_geometry_protocol(protocol, formal_metric_protocol=formal)
    if not validation["valid"]:
        raise ValueError("known-geometry protocol validation failed: " + ", ".join(validation["errors"]))
    return protocol


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build the Stage 2B deterministic known-geometry generator-validation package."
    )
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path("protocols/measurement_contracts/known_geometry_measurement_protocol_v1.json"),
    )
    parser.add_argument(
        "--formal-metric-protocol",
        type=Path,
        default=Path("protocols/metric_contracts/sno_formal_metrics_v1.json"),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    repo_root = args.repo_root.resolve()
    try:
        protocol = load_validated_protocol(
            repo_root=repo_root,
            protocol_path=args.protocol,
            formal_metric_protocol_path=args.formal_metric_protocol,
        )
        paths = write_generator_validation_package(
            protocol=protocol,
            output_dir=args.output_dir,
            repo_root=repo_root,
        )
        validation = validate_generator_validation_package(Path(paths["report_dir"]), protocol=protocol)
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        emit_validation_result(
            {
                "schema_version": "sno.known_geometry_generator_validation_write.v1",
                "valid": False,
                "errors": [f"generator_validation_write_error:{type(error).__name__}:{error}"],
                "scientific_claim_ready": False,
            }
        )
        return
    emit_validation_result(
        {
            "schema_version": "sno.known_geometry_generator_validation_write.v1",
            "valid": validation["valid"],
            "errors": validation["errors"],
            "paths": paths,
            "validation": validation,
            "scientific_claim_ready": False,
        }
    )


def validate_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Validate a Stage 2B known-geometry generator package or deterministic in-memory regeneration."
    )
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path("protocols/measurement_contracts/known_geometry_measurement_protocol_v1.json"),
    )
    parser.add_argument(
        "--formal-metric-protocol",
        type=Path,
        default=Path("protocols/metric_contracts/sno_formal_metrics_v1.json"),
    )
    parser.add_argument("--report-dir", type=Path)
    args = parser.parse_args(argv)
    repo_root = args.repo_root.resolve()
    try:
        protocol = load_validated_protocol(
            repo_root=repo_root,
            protocol_path=args.protocol,
            formal_metric_protocol_path=args.formal_metric_protocol,
        )
        if args.report_dir is None:
            report = build_generator_validation_report(protocol)
            validation = validate_generator_validation_report(report, protocol=protocol)
        else:
            validation = validate_generator_validation_package(args.report_dir, protocol=protocol)
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        validation = {
            "schema_version": GENERATOR_PACKAGE_VALIDATION_SCHEMA_VERSION,
            "evidence_class": "KNOWN_GEOMETRY_GENERATOR_VALIDATION_PACKAGE_CHECK",
            "claim_classification": "generator_package_validation_not_measurement_evidence",
            "valid": False,
            "errors": [f"generator_validation_input_error:{type(error).__name__}:{error}"],
            "scientific_claim_ready": False,
        }
    emit_validation_result(validation)


if __name__ == "__main__":
    main()
