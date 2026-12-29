from __future__ import annotations

import argparse
import hashlib
import json
import math
from copy import deepcopy
from pathlib import Path
from typing import Any, Iterable

from neural_geometry.artifact_io import canonical_json_sha256, load_json_object
from neural_geometry.cli_validation import emit_validation_result
from neural_geometry.known_geometry_stage2g_preregistration import (
    DESTRUCTIVE_TRANSFORMS,
    PRESERVING_TRANSFORMS,
    REQUIRED_FAMILIES,
    SEED_NAMESPACES,
    SPLIT_ROLES,
    STAGE2G_SPEC_CANONICAL_SHA256,
    STAGE2G_SPEC_ID,
)


GENERATOR_SCHEMA_VERSION = "sno.known_geometry_stage2g_generator_spec.v1"
GENERATOR_VALIDATION_SCHEMA_VERSION = (
    "sno.known_geometry_stage2g_generator_spec_validation.v1"
)
GENERATOR_SPEC_ID = "known_geometry_stage2g_deterministic_generator_spec_v1"
GENERATOR_IMPLEMENTATION_ID = "known_geometry_stage2g_deterministic_generator_v1"
GENERATOR_EVIDENCE_CLASS = "PAYLOAD_FREE_GENERATOR_SOFTWARE_VALIDATION"
GENERATOR_CLAIM_CLASSIFICATION = (
    "stage2g_generator_software_not_measurement_model_or_scientific_evidence"
)
GENERATOR_SPEC_PATH = Path(
    "protocols/measurement_contracts/known_geometry_stage2g_generator_spec_v1.json"
)
PREREGISTRATION_PATH = Path(
    "protocols/measurement_contracts/known_geometry_stage2g_model_entry_preregistration_v1.json"
)
GENERATOR_SPEC_CANONICAL_SHA256 = (
    "0ac2f6aca4e838f70f3a598f6bed43d8ebe3b5b121f91af306db58924bfc5ea6"
)

POINT_COUNT = 16
SOURCE_DIMENSION = 8
PROJECTION_DIMENSION = 4
ROUND_DIGITS = 10
SENTINEL_SEEDS = {
    "latent_generation": 990001,
    "observation_noise": 990101,
    "missingness": 990201,
    "observer_frame_transform": 990301,
    "topology_control": 990401,
}
OUT_OF_LIBRARY_FAMILY = "stochastic_grid_out_of_recognition_library"
PROJECTION_TRANSFORM = "seeded_gaussian_random_projection"
ALL_FRAME_TRANSFORMS = (
    *PRESERVING_TRANSFORMS,
    PROJECTION_TRANSFORM,
    *DESTRUCTIVE_TRANSFORMS,
)

PROHIBITED_COMMITTED_FIELDS = {
    "activation",
    "calibration_result",
    "coordinates",
    "distance_matrix",
    "hidden_state",
    "logit",
    "metric_value",
    "model_key",
    "primary_result",
    "replication_result",
}
PROHIBITED_OBSERVER_FIELDS = {
    "control_id",
    "expected_decision",
    "expected_topology",
    "family_id",
    "latent_seed",
    "latent_truth",
    "split_role",
    "target",
    "truth",
}


def _iter_field_names(value: object) -> Iterable[str]:
    if isinstance(value, dict):
        for key, child in value.items():
            yield str(key)
            yield from _iter_field_names(child)
    elif isinstance(value, list):
        for child in value:
            yield from _iter_field_names(child)


def _rounded(value: float) -> float:
    return round(float(value), ROUND_DIGITS)


def _unit_interval(seed: int, *parts: object) -> float:
    label = "|".join([str(seed), *(str(part) for part in parts)])
    integer = int.from_bytes(hashlib.sha256(label.encode("utf-8")).digest()[:8], "big")
    return integer / float((1 << 64) - 1)


def _signed_unit(seed: int, *parts: object) -> float:
    return (2.0 * _unit_interval(seed, *parts)) - 1.0


def _normal(seed: int, *parts: object) -> float:
    u1 = max(_unit_interval(seed, *parts, "u1"), 1e-15)
    u2 = _unit_interval(seed, *parts, "u2")
    return math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)


def _ranked_indices(seed: int, count: int, *parts: object) -> list[int]:
    return sorted(range(count), key=lambda index: (_unit_interval(seed, *parts, index), index))


def _distance_matrix(points: list[list[float]]) -> list[list[float]]:
    return [
        [
            _rounded(
                math.sqrt(
                    sum(
                        (left_value - right_value) ** 2
                        for left_value, right_value in zip(left, right)
                    )
                )
            )
            for right in points
        ]
        for left in points
    ]


def _family_fixture(
    family_id: str, seed: int
) -> tuple[list[list[float]], list[tuple[int, int]], str]:
    if family_id == "stochastic_line":
        points = [
            [
                _rounded(-1.0 + (2.0 * index / (POINT_COUNT - 1)) + 0.01 * _signed_unit(seed, "line", index)),
                0.0,
            ]
            for index in range(POINT_COUNT)
        ]
        edges = [(index, index + 1) for index in range(POINT_COUNT - 1)]
        return points, edges, "path_graph"
    if family_id == "stochastic_cycle":
        phase = 2.0 * math.pi * _unit_interval(seed, "cycle", "phase")
        points = []
        for index in range(POINT_COUNT):
            angle = phase + 2.0 * math.pi * index / POINT_COUNT
            angle += 0.015 * _signed_unit(seed, "cycle", index, "angle")
            radius = 1.0 + 0.015 * _signed_unit(seed, "cycle", index, "radius")
            points.append([_rounded(radius * math.cos(angle)), _rounded(radius * math.sin(angle))])
        edges = [(index, (index + 1) % POINT_COUNT) for index in range(POINT_COUNT)]
        return points, edges, "cycle_graph"
    if family_id == "stochastic_tree":
        points = []
        for index in range(POINT_COUNT):
            depth = int(math.floor(math.log2(index + 1)))
            first_at_depth = (1 << depth) - 1
            offset = index - first_at_depth
            width = 1 << depth
            x = ((offset + 0.5) / width) * 2.0 - 1.0
            y = -float(depth)
            points.append(
                [
                    _rounded(x + 0.015 * _signed_unit(seed, "tree", index, "x")),
                    _rounded(y + 0.015 * _signed_unit(seed, "tree", index, "y")),
                ]
            )
        edges = [((index - 1) // 2, index) for index in range(1, POINT_COUNT)]
        return points, edges, "tree_graph"
    if family_id == OUT_OF_LIBRARY_FAMILY:
        points = []
        for row in range(4):
            for column in range(4):
                index = row * 4 + column
                points.append(
                    [
                        _rounded(column / 3.0 + 0.01 * _signed_unit(seed, "grid", index, "x")),
                        _rounded(row / 3.0 + 0.01 * _signed_unit(seed, "grid", index, "y")),
                    ]
                )
        edges = []
        for row in range(4):
            for column in range(4):
                index = row * 4 + column
                if column < 3:
                    edges.append((index, index + 1))
                if row < 3:
                    edges.append((index, index + 4))
        return points, edges, "out_of_recognition_library"
    raise ValueError(f"unsupported Stage 2G family: {family_id!r}")


def _embed_in_source_frame(points: list[list[float]], seed: int) -> list[list[float]]:
    axes = _ranked_indices(seed, SOURCE_DIMENSION, "source_embedding_axes")
    embedded: list[list[float]] = []
    for point in points:
        row = [0.0] * SOURCE_DIMENSION
        for input_axis, value in enumerate(point):
            output_axis = axes[input_axis]
            sign = -1.0 if _unit_interval(seed, "source_embedding_sign", input_axis) < 0.5 else 1.0
            row[output_axis] = _rounded(sign * value)
        embedded.append(row)
    return embedded


def _coordinate_permutation(points: list[list[float]], seed: int) -> list[list[float]]:
    axes = _ranked_indices(seed, SOURCE_DIMENSION, "coordinate_permutation")
    return [[point[axis] for axis in axes] for point in points]


def _random_projection(points: list[list[float]], seed: int) -> list[list[float]]:
    normalization = math.sqrt(PROJECTION_DIMENSION)
    matrix = [
        [
            _normal(seed, "projection", source_axis, target_axis) / normalization
            for target_axis in range(PROJECTION_DIMENSION)
        ]
        for source_axis in range(SOURCE_DIMENSION)
    ]
    return [
        [
            _rounded(
                sum(point[source_axis] * matrix[source_axis][target_axis] for source_axis in range(SOURCE_DIMENSION))
            )
            for target_axis in range(PROJECTION_DIMENSION)
        ]
        for point in points
    ]


def _canonical_edges(edges: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    return sorted({tuple(sorted((int(left), int(right)))) for left, right in edges if left != right})


def _connected(edges: list[tuple[int, int]]) -> bool:
    adjacency = {index: set() for index in range(POINT_COUNT)}
    for left, right in edges:
        adjacency[left].add(right)
        adjacency[right].add(left)
    seen = {0}
    pending = [0]
    while pending:
        node = pending.pop()
        for neighbor in adjacency[node] - seen:
            seen.add(neighbor)
            pending.append(neighbor)
    return len(seen) == POINT_COUNT


def _unconstrained_rewire(edges: list[tuple[int, int]], seed: int) -> list[tuple[int, int]]:
    edge_count = len(_canonical_edges(edges))
    order = _ranked_indices(seed, POINT_COUNT, "unconstrained_rewire_order")
    candidate = _canonical_edges((order[index], order[index + 1]) for index in range(POINT_COUNT - 1))
    pairs = sorted(
        (
            (_unit_interval(seed, "unconstrained_rewire_pair", left, right), left, right)
            for left in range(POINT_COUNT)
            for right in range(left + 1, POINT_COUNT)
            if (left, right) not in candidate
        )
    )
    for _, left, right in pairs:
        if len(candidate) >= edge_count:
            break
        candidate.append((left, right))
    return _canonical_edges(candidate)


def _degree_preserving_rewire(edges: list[tuple[int, int]], seed: int) -> list[tuple[int, int]]:
    current = _canonical_edges(edges)
    original = list(current)
    for attempt in range(256):
        if len(current) < 2:
            break
        ranked = sorted(
            range(len(current)),
            key=lambda index: (_unit_interval(seed, "degree_swap", attempt, index), index),
        )
        first, second = current[ranked[0]], current[ranked[1]]
        a, b = first
        c, d = second
        for replacement in (((a, d), (c, b)), ((a, c), (b, d))):
            replacements = _canonical_edges(replacement)
            if len(replacements) != 2 or any(edge in current for edge in replacements):
                continue
            proposed = [edge for edge in current if edge not in {first, second}] + replacements
            proposed = _canonical_edges(proposed)
            if len(proposed) == len(current) and _connected(proposed):
                current = proposed
                break
    if current == original:
        raise ValueError("sentinel degree-preserving rewire produced no connected edge swap")
    return current


def _shortest_path_distances(edges: list[tuple[int, int]]) -> list[list[float]]:
    if not _connected(edges):
        raise ValueError("Stage 2G topology transform produced a disconnected graph")
    adjacency = {index: set() for index in range(POINT_COUNT)}
    for left, right in edges:
        adjacency[left].add(right)
        adjacency[right].add(left)
    result: list[list[float]] = []
    for source in range(POINT_COUNT):
        distances = [math.inf] * POINT_COUNT
        distances[source] = 0.0
        pending = [source]
        for node in pending:
            for neighbor in sorted(adjacency[node]):
                if math.isinf(distances[neighbor]):
                    distances[neighbor] = distances[node] + 1.0
                    pending.append(neighbor)
        result.append([_rounded(value) for value in distances])
    return result


def _add_noise(points: list[list[float]], seed: int, amplitude: float) -> list[list[float]]:
    return [
        [
            _rounded(value + amplitude * _signed_unit(seed, "noise", point_index, axis_index))
            for axis_index, value in enumerate(point)
        ]
        for point_index, point in enumerate(points)
    ]


def _add_distance_noise(
    distances: list[list[float]], seed: int, amplitude: float
) -> list[list[float]]:
    output = [[0.0] * POINT_COUNT for _ in range(POINT_COUNT)]
    for left in range(POINT_COUNT):
        for right in range(left + 1, POINT_COUNT):
            value = max(
                0.0,
                distances[left][right]
                + amplitude * _signed_unit(seed, "distance_noise", left, right),
            )
            output[left][right] = _rounded(value)
            output[right][left] = _rounded(value)
    return output


def _apply_missingness(
    distances: list[list[float]], seed: int, missing_count: int
) -> tuple[list[list[float | None]], list[bool]]:
    missing = set(_ranked_indices(seed, POINT_COUNT, "missing")[:missing_count])
    mask = [index not in missing for index in range(POINT_COUNT)]
    output: list[list[float | None]] = []
    for left, row in enumerate(distances):
        output.append(
            [value if left not in missing and right not in missing else None for right, value in enumerate(row)]
        )
    return output, mask


def _permuted_distances(distances: list[list[float]], seed: int) -> list[list[float]]:
    pair_values = [
        distances[left][right]
        for left in range(POINT_COUNT)
        for right in range(left + 1, POINT_COUNT)
    ]
    order = _ranked_indices(seed, len(pair_values), "distance_permutation")
    permuted = [[0.0] * POINT_COUNT for _ in range(POINT_COUNT)]
    target_pairs = [
        (left, right)
        for left in range(POINT_COUNT)
        for right in range(left + 1, POINT_COUNT)
    ]
    for target, source_index in zip(target_pairs, order):
        left, right = target
        permuted[left][right] = pair_values[source_index]
        permuted[right][left] = pair_values[source_index]
    return permuted


def _reserved_seed_values(preregistration: dict[str, Any]) -> set[int]:
    values: set[int] = set()
    for role in SPLIT_ROLES:
        for namespace in SEED_NAMESPACES:
            contract = preregistration["split_contracts"][role]["seed_namespaces"][namespace]
            values.update(range(int(contract["first"]), int(contract["last"]) + 1))
    return values


def _assert_sentinel_seeds(
    seeds: dict[str, int], preregistration: dict[str, Any]
) -> None:
    if set(seeds) != set(SEED_NAMESPACES):
        raise ValueError("sentinel seed namespaces do not match the frozen contract")
    values = list(seeds.values())
    if any(type(value) is not int or value < 900000 for value in values):
        raise ValueError("sentinel generation requires explicit nonreserved seeds >= 900000")
    if len(set(values)) != len(values):
        raise ValueError("sentinel seed namespaces must be disjoint")
    if set(values).intersection(_reserved_seed_values(preregistration)):
        raise ValueError("sentinel generation cannot consume a reserved Stage 2G seed")


def _generate_bundle(
    preregistration: dict[str, Any],
    *,
    family_id: str,
    frame_transform_id: str,
    noise_amplitude: float,
    missing_point_count: int,
    seeds: dict[str, int],
    no_geometry_control: bool = False,
    sentinel_only: bool,
    split_role: str | None = None,
    cluster_index: int | None = None,
    include_truth_payload: bool = False,
) -> dict[str, Any]:
    actual_seeds = dict(seeds)
    allowed_families = {*REQUIRED_FAMILIES, OUT_OF_LIBRARY_FAMILY}
    if family_id not in allowed_families:
        raise ValueError(f"unsupported sentinel family: {family_id!r}")
    if frame_transform_id not in ALL_FRAME_TRANSFORMS:
        raise ValueError(f"unsupported sentinel frame transform: {frame_transform_id!r}")
    if noise_amplitude not in preregistration["nuisance_contract"]["observation_noise_amplitudes"]:
        raise ValueError("noise amplitude is outside the frozen Stage 2G grid")
    if missing_point_count not in preregistration["nuisance_contract"]["missing_point_counts"]:
        raise ValueError("missing point count is outside the frozen Stage 2G grid")

    intrinsic, edges, topology = _family_fixture(family_id, actual_seeds["latent_generation"])
    source = _embed_in_source_frame(intrinsic, actual_seeds["latent_generation"])
    truth_distances = _distance_matrix(source)
    noisy_source = _add_noise(
        source, actual_seeds["observation_noise"], noise_amplitude
    )
    transformed_edges = edges
    if frame_transform_id == "identity":
        transformed = deepcopy(noisy_source)
        observed_distances = _distance_matrix(transformed)
    elif frame_transform_id == "coordinate_permutation":
        transformed = _coordinate_permutation(
            noisy_source, actual_seeds["observer_frame_transform"]
        )
        observed_distances = _distance_matrix(transformed)
    elif frame_transform_id == PROJECTION_TRANSFORM:
        transformed = _random_projection(
            noisy_source, actual_seeds["observer_frame_transform"]
        )
        observed_distances = _distance_matrix(transformed)
    elif frame_transform_id == "collapse_to_point":
        transformed = [[0.0] * SOURCE_DIMENSION for _ in range(POINT_COUNT)]
        observed_distances = _distance_matrix(
            _add_noise(
                transformed,
                actual_seeds["observation_noise"],
                noise_amplitude,
            )
        )
        transformed_edges = []
    elif frame_transform_id == "edge_rewiring":
        transformed = []
        transformed_edges = _unconstrained_rewire(edges, actual_seeds["topology_control"])
        observed_distances = _add_distance_noise(
            _shortest_path_distances(transformed_edges),
            actual_seeds["observation_noise"],
            noise_amplitude,
        )
    else:
        transformed = []
        transformed_edges = _degree_preserving_rewire(edges, actual_seeds["topology_control"])
        observed_distances = _add_distance_noise(
            _shortest_path_distances(transformed_edges),
            actual_seeds["observation_noise"],
            noise_amplitude,
        )

    if no_geometry_control:
        observed_distances = _permuted_distances(
            _distance_matrix(noisy_source), actual_seeds["topology_control"]
        )
        transformed_edges = []

    masked_distances, present_mask = _apply_missingness(
        observed_distances, actual_seeds["missingness"], missing_point_count
    )
    observed_frame = {
        "schema_version": "sno.known_geometry_stage2g_observer_frame.v1",
        "observer_frame_id": frame_transform_id,
        "point_count": POINT_COUNT,
        "present_mask": present_mask,
        "observer_distances": masked_distances,
        "observer_graph_edges": [list(edge) for edge in transformed_edges],
    }
    leaked_fields = PROHIBITED_OBSERVER_FIELDS.intersection(_iter_field_names(observed_frame))
    if leaked_fields:
        raise ValueError("observer frame contains target or provenance fields")
    latent_truth: dict[str, Any] = {
        "expected_topology": topology,
        "intrinsic_distance_digest": canonical_json_sha256(truth_distances),
    }
    if include_truth_payload:
        latent_truth["expected_distances"] = truth_distances
    return {
        "schema_version": (
            "sno.known_geometry_stage2g_sentinel_bundle.v1"
            if sentinel_only
            else "sno.known_geometry_stage2g_reserved_bundle.v1"
        ),
        "sentinel_only": sentinel_only,
        "split_role": split_role,
        "cluster_index": cluster_index,
        "family_id": family_id,
        "control_id": "seeded_distance_permutation" if no_geometry_control else None,
        "frame_transform_id": frame_transform_id,
        "nuisance": {
            "observation_noise_amplitude": noise_amplitude,
            "missing_point_count": missing_point_count,
        },
        "seeds": actual_seeds,
        "latent_truth": latent_truth,
        "pre_metric_decision": (
            "ABSTAIN" if family_id == OUT_OF_LIBRARY_FAMILY else "REJECT" if no_geometry_control else "APPLY_METRICS"
        ),
        "observed_frame": observed_frame,
    }


def generate_sentinel_bundle(
    preregistration: dict[str, Any],
    *,
    family_id: str,
    frame_transform_id: str,
    noise_amplitude: float,
    missing_point_count: int,
    seeds: dict[str, int] | None = None,
    no_geometry_control: bool = False,
) -> dict[str, Any]:
    """Generate only nonreserved software-validation fixtures in memory."""

    actual_seeds = dict(seeds or SENTINEL_SEEDS)
    _assert_sentinel_seeds(actual_seeds, preregistration)
    return _generate_bundle(
        preregistration,
        family_id=family_id,
        frame_transform_id=frame_transform_id,
        noise_amplitude=noise_amplitude,
        missing_point_count=missing_point_count,
        seeds=actual_seeds,
        no_geometry_control=no_geometry_control,
        sentinel_only=True,
    )


def reserved_case_seed_map(
    preregistration: dict[str, Any], *, split_role: str, cluster_index: int
) -> dict[str, int]:
    if split_role not in SPLIT_ROLES:
        raise ValueError(f"unsupported Stage 2G split role: {split_role!r}")
    split = preregistration["split_contracts"][split_role]
    index_range = split["cluster_index_range"]
    if type(cluster_index) is not int or not (
        int(index_range["first"]) <= cluster_index <= int(index_range["last"])
    ):
        raise ValueError("cluster index is outside the frozen Stage 2G split")
    seeds = {
        namespace: int(split["seed_namespaces"][namespace]["first"])
        + cluster_index
        - int(index_range["first"])
        for namespace in SEED_NAMESPACES
    }
    if set(seeds.values()) - _reserved_seed_values(preregistration):
        raise ValueError("derived Stage 2G reserved seed is outside the frozen contract")
    return seeds


def generate_reserved_bundle(
    preregistration: dict[str, Any],
    *,
    split_role: str,
    cluster_index: int,
    family_id: str,
    frame_transform_id: str,
    noise_amplitude: float,
    missing_point_count: int,
    no_geometry_control: bool = False,
    authorize_reserved_generation: bool,
) -> dict[str, Any]:
    """Generate one exact reserved case in memory after an explicit runner guard."""

    if authorize_reserved_generation is not True:
        raise ValueError("reserved Stage 2G generation requires explicit execution authorization")
    if split_role not in {"METRIC_TRAINING", "CALIBRATION"}:
        raise ValueError("this runner slice cannot access primary or replication support")
    seeds = reserved_case_seed_map(
        preregistration, split_role=split_role, cluster_index=cluster_index
    )
    return _generate_bundle(
        preregistration,
        family_id=family_id,
        frame_transform_id=frame_transform_id,
        noise_amplitude=noise_amplitude,
        missing_point_count=missing_point_count,
        seeds=seeds,
        no_geometry_control=no_geometry_control,
        sentinel_only=False,
        split_role=split_role,
        cluster_index=cluster_index,
        include_truth_payload=True,
    )


def observer_adapter_input(bundle: dict[str, Any]) -> dict[str, Any]:
    if bundle.get("sentinel_only") is not True:
        raise ValueError("Stage 2G observer adapter accepts only sentinel validation bundles here")
    observed_frame = deepcopy(bundle.get("observed_frame"))
    if not isinstance(observed_frame, dict):
        raise ValueError("sentinel bundle lacks an observer frame")
    if PROHIBITED_OBSERVER_FIELDS.intersection(_iter_field_names(observed_frame)):
        raise ValueError("observer frame contains target or provenance fields")
    return {"observed_frame": observed_frame}


def reserved_observer_adapter_input(
    bundle: dict[str, Any], *, authorize_reserved_generation: bool
) -> dict[str, Any]:
    if authorize_reserved_generation is not True:
        raise ValueError("reserved Stage 2G adapter access requires explicit execution authorization")
    if bundle.get("sentinel_only") is not False:
        raise ValueError("reserved Stage 2G adapter requires a reserved bundle")
    if bundle.get("split_role") not in {"METRIC_TRAINING", "CALIBRATION"}:
        raise ValueError("reserved adapter cannot access primary or replication support")
    observed_frame = deepcopy(bundle.get("observed_frame"))
    if not isinstance(observed_frame, dict):
        raise ValueError("reserved bundle lacks an observer frame")
    if PROHIBITED_OBSERVER_FIELDS.intersection(_iter_field_names(observed_frame)):
        raise ValueError("observer frame contains target or provenance fields")
    return {"observed_frame": observed_frame}


def _sentinel_evidence(preregistration: dict[str, Any]) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    families = [*REQUIRED_FAMILIES, OUT_OF_LIBRARY_FAMILY]
    noise_values = preregistration["nuisance_contract"]["observation_noise_amplitudes"]
    missing_values = preregistration["nuisance_contract"]["missing_point_counts"]
    for family_id in families:
        for transform_id in ALL_FRAME_TRANSFORMS:
            for noise_amplitude in noise_values:
                for missing_count in missing_values:
                    bundle = generate_sentinel_bundle(
                        preregistration,
                        family_id=family_id,
                        frame_transform_id=transform_id,
                        noise_amplitude=noise_amplitude,
                        missing_point_count=missing_count,
                    )
                    adapter = observer_adapter_input(bundle)
                    records.append(
                        {
                            "family_id": family_id,
                            "frame_transform_id": transform_id,
                            "noise_amplitude": noise_amplitude,
                            "missing_point_count": missing_count,
                            "pre_metric_decision": bundle["pre_metric_decision"],
                            "observer_frame_sha256": canonical_json_sha256(adapter),
                        }
                    )
    for family_id in REQUIRED_FAMILIES:
        for noise_amplitude in noise_values:
            for missing_count in missing_values:
                bundle = generate_sentinel_bundle(
                    preregistration,
                    family_id=family_id,
                    frame_transform_id="identity",
                    noise_amplitude=noise_amplitude,
                    missing_point_count=missing_count,
                    no_geometry_control=True,
                )
                records.append(
                    {
                        "family_id": family_id,
                        "control_id": "seeded_distance_permutation",
                        "noise_amplitude": noise_amplitude,
                        "missing_point_count": missing_count,
                        "pre_metric_decision": bundle["pre_metric_decision"],
                        "observer_frame_sha256": canonical_json_sha256(observer_adapter_input(bundle)),
                    }
                )
    return {
        "sentinel_seed_namespaces": SENTINEL_SEEDS,
        "reserved_seed_intersection_count": 0,
        "sentinel_case_count": len(records),
        "sentinel_case_records_sha256": canonical_json_sha256(records),
        "raw_sentinel_payloads_persisted": False,
    }


def build_stage2g_generator_spec(preregistration: dict[str, Any]) -> dict[str, Any]:
    if preregistration.get("preregistration_spec_id") != STAGE2G_SPEC_ID:
        raise ValueError("unexpected Stage 2G preregistration ID")
    if canonical_json_sha256(preregistration) != STAGE2G_SPEC_CANONICAL_SHA256:
        raise ValueError("Stage 2G preregistration digest does not match the frozen contract")
    sentinel_evidence = _sentinel_evidence(preregistration)
    family_count = len(REQUIRED_FAMILIES) + 1
    cluster_count = 16
    nuisance_cell_count = 12
    frame_count = len(ALL_FRAME_TRANSFORMS)
    role_count = len(SPLIT_ROLES)
    observer_frame_cases = role_count * family_count * cluster_count * nuisance_cell_count * frame_count
    no_geometry_cases = role_count * len(REQUIRED_FAMILIES) * cluster_count * nuisance_cell_count
    return {
        "schema_version": GENERATOR_SCHEMA_VERSION,
        "generator_spec_id": GENERATOR_SPEC_ID,
        "generator_implementation_id": GENERATOR_IMPLEMENTATION_ID,
        "evidence_class": GENERATOR_EVIDENCE_CLASS,
        "claim_classification": GENERATOR_CLAIM_CLASSIFICATION,
        "scientific_claim_ready": False,
        "preregistration_binding": {
            "preregistration_spec_id": STAGE2G_SPEC_ID,
            "canonical_sha256": STAGE2G_SPEC_CANONICAL_SHA256,
        },
        "determinism_contract": {
            "semantic_randomness": "sha256_counter_uniform_and_box_muller_normal_v1",
            "numeric_round_digits": ROUND_DIGITS,
            "point_count": POINT_COUNT,
            "source_dimension": SOURCE_DIMENSION,
            "projection_dimension": PROJECTION_DIMENSION,
            "same_seed_same_case_digest": "required",
            "different_seed_semantic_variation": "required",
        },
        "family_algorithms": {
            "stochastic_line": "ordered_seed_jittered_path_coordinates_with_path_graph",
            "stochastic_cycle": "seed_phase_and_jittered_ring_coordinates_with_cycle_graph",
            "stochastic_tree": "seed_jittered_binary_tree_layout_with_tree_graph",
            OUT_OF_LIBRARY_FAMILY: "seed_jittered_four_by_four_grid_with_grid_graph",
            "seeded_distance_permutation": "symmetric_off_diagonal_distance_value_permutation_with_zero_diagonal",
        },
        "observer_frame_algorithms": {
            "source_embedding": "seeded_signed_axis_injection_into_eight_dimensions",
            "identity": "source_frame_copy",
            "coordinate_permutation": "seeded_axis_permutation_preserving_euclidean_distances",
            PROJECTION_TRANSFORM: "seeded_standard_normal_matrix_divided_by_sqrt_four_without_refit",
            "edge_rewiring": "seeded_connected_unconstrained_edge_rewiring_then_shortest_paths",
            "degree_preserving_rewiring": "seeded_connected_double_edge_swaps_then_shortest_paths",
            "collapse_to_point": "all_source_points_mapped_to_origin",
            "disconnected_graph_policy": "fail_closed",
        },
        "nuisance_algorithms": {
            "noise": "seeded_coordinate_or_symmetric_distance_noise_before_missingness",
            "missingness": "seed_ranked_point_mask_with_null_incident_distances",
            "complete_case_deletion": "forbidden",
            "imputation": "forbidden",
        },
        "observer_adapter_firewall": {
            "input_envelope": "observed_frame_only",
            "target_truth_family_role_and_seed_fields": "forbidden",
            "out_of_library_decision_stage": "before_metric_application",
        },
        "reserved_generation_interface": {
            "allowed_split_roles": ["METRIC_TRAINING", "CALIBRATION"],
            "primary_and_replication_access": "forbidden",
            "seed_source": "exact_bound_preregistration_role_and_cluster_index",
            "authorization_guard_position": "before_reserved_seed_derivation_and_generation",
            "raw_truth_and_observer_vectors": "memory_only_for_guarded_runner",
            "raw_or_per_case_persistence": "forbidden",
            "validation_entrypoint_invocation": "forbidden",
        },
        "reserved_workload": {
            "split_roles": list(SPLIT_ROLES),
            "recognition_family_ids": list(REQUIRED_FAMILIES),
            "out_of_library_family_id": OUT_OF_LIBRARY_FAMILY,
            "frame_transform_ids": list(ALL_FRAME_TRANSFORMS),
            "nuisance_cell_count": nuisance_cell_count,
            "clusters_per_family_per_role": cluster_count,
            "observer_frame_case_count": observer_frame_cases,
            "no_geometry_control_case_count": no_geometry_cases,
            "total_case_count": observer_frame_cases + no_geometry_cases,
            "seed_metadata_source": "bound_preregistration_only",
        },
        "sentinel_software_validation": sentinel_evidence,
        "runtime_boundary": {
            "reserved_support_generated": False,
            "reserved_seed_values_consumed": False,
            "metric_values_read": False,
            "calibration_primary_or_replication_payloads_read": False,
            "model_inference_used": False,
            "raw_or_per_case_payloads_persisted": False,
            "validation_entrypoint_exposes_reserved_generation": False,
            "future_reserved_execution_requires_separate_guarded_runner_and_explicit_authorization": True,
        },
        "limitations": [
            "sentinel-only deterministic software evidence; no preregistered support was generated",
            "no metric parameter, calibration value, held-out result, or model result exists",
            "passing this contract authorizes no execution and no scientific claim",
        ],
    }


def validate_stage2g_generator_spec(
    payload: dict[str, Any], *, preregistration: dict[str, Any]
) -> dict[str, Any]:
    errors: list[str] = []
    try:
        expected = build_stage2g_generator_spec(preregistration)
    except (KeyError, TypeError, ValueError) as error:
        expected = None
        errors.append(f"upstream_or_sentinel_validation_error:{type(error).__name__}")
    if payload.get("schema_version") != GENERATOR_SCHEMA_VERSION:
        errors.append("invalid_stage2g_generator_schema_version")
    if payload.get("generator_spec_id") != GENERATOR_SPEC_ID:
        errors.append("invalid_stage2g_generator_spec_id")
    if payload.get("generator_implementation_id") != GENERATOR_IMPLEMENTATION_ID:
        errors.append("invalid_stage2g_generator_implementation_id")
    if payload.get("evidence_class") != GENERATOR_EVIDENCE_CLASS:
        errors.append("invalid_stage2g_generator_evidence_class")
    if payload.get("claim_classification") != GENERATOR_CLAIM_CLASSIFICATION:
        errors.append("invalid_stage2g_generator_claim_classification")
    if payload.get("scientific_claim_ready") is not False:
        errors.append("scientific_claim_ready_must_be_false")
    if PROHIBITED_COMMITTED_FIELDS.intersection(_iter_field_names(payload)):
        errors.append("stage2g_generator_spec_contains_payload_result_or_model_fields")
    try:
        boundary = payload["runtime_boundary"]
        if any(
            boundary.get(field) is not False
            for field in (
                "reserved_support_generated",
                "reserved_seed_values_consumed",
                "metric_values_read",
                "calibration_primary_or_replication_payloads_read",
                "model_inference_used",
                "raw_or_per_case_payloads_persisted",
                "validation_entrypoint_exposes_reserved_generation",
            )
        ):
            errors.append("stage2g_generator_runtime_boundary_must_remain_payload_free")
        if boundary.get(
            "future_reserved_execution_requires_separate_guarded_runner_and_explicit_authorization"
        ) is not True:
            errors.append("stage2g_generator_future_execution_guard_missing")
        sentinel = payload["sentinel_software_validation"]
        if sentinel.get("reserved_seed_intersection_count") != 0:
            errors.append("stage2g_generator_sentinel_reserved_seed_overlap")
        if sentinel.get("raw_sentinel_payloads_persisted") is not False:
            errors.append("stage2g_generator_must_not_persist_sentinel_payloads")
    except (KeyError, TypeError):
        errors.append("invalid_stage2g_generator_runtime_or_sentinel_contract")
    actual_sha256 = canonical_json_sha256(payload)
    expected_sha256 = canonical_json_sha256(expected) if expected is not None else None
    if expected is not None and payload != expected:
        errors.append("stage2g_generator_spec_does_not_match_frozen_builder")
    if actual_sha256 != GENERATOR_SPEC_CANONICAL_SHA256:
        errors.append("stage2g_generator_spec_canonical_sha256_mismatch")
    return {
        "schema_version": GENERATOR_VALIDATION_SCHEMA_VERSION,
        "evidence_class": GENERATOR_EVIDENCE_CLASS,
        "claim_classification": GENERATOR_CLAIM_CLASSIFICATION,
        "valid": not errors,
        "errors": sorted(set(errors)),
        "generator_spec_id": payload.get("generator_spec_id"),
        "expected_generator_spec_sha256": expected_sha256,
        "actual_generator_spec_sha256": actual_sha256,
        "reserved_support_generated": False,
        "reserved_seed_values_consumed": False,
        "metric_values_read": False,
        "model_inference_used": False,
        "scientific_claim_ready": False,
        "next_step": "implement_guarded_stage2g_metric_training_and_calibration_runners",
    }


def _resolve(repo_root: Path, path: Path) -> Path:
    return path.resolve() if path.is_absolute() else (repo_root / path).resolve()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Validate the payload-free Stage 2G deterministic generator contract."
    )
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--generator-spec", type=Path, default=GENERATOR_SPEC_PATH)
    parser.add_argument("--preregistration", type=Path, default=PREREGISTRATION_PATH)
    args = parser.parse_args(argv)
    repo_root = args.repo_root.resolve()
    try:
        payload = load_json_object(_resolve(repo_root, args.generator_spec))
        preregistration = load_json_object(_resolve(repo_root, args.preregistration))
        validation = validate_stage2g_generator_spec(
            payload, preregistration=preregistration
        )
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as error:
        validation = {
            "schema_version": GENERATOR_VALIDATION_SCHEMA_VERSION,
            "evidence_class": GENERATOR_EVIDENCE_CLASS,
            "claim_classification": GENERATOR_CLAIM_CLASSIFICATION,
            "valid": False,
            "errors": [f"stage2g_generator_input_error:{type(error).__name__}:{error}"],
            "reserved_support_generated": False,
            "reserved_seed_values_consumed": False,
            "metric_values_read": False,
            "model_inference_used": False,
            "scientific_claim_ready": False,
        }
    emit_validation_result(validation)


if __name__ == "__main__":
    main()
