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
from neural_geometry.known_geometry_stage2g_preregistration import SEED_NAMESPACES
from neural_geometry.known_geometry_stage2g_v2_redesign import (
    STAGE2G_V2_REDESIGN_SPEC_CANONICAL_SHA256,
    STAGE2G_V2_REDESIGN_SPEC_ID,
    STAGE2G_V2_REDESIGN_SPEC_PATH,
    V2_SPLIT_ROLES,
)


V2_GENERATOR_SCHEMA_VERSION = "sno.known_geometry_stage2g_v2_generator_spec.v1"
V2_GENERATOR_VALIDATION_SCHEMA_VERSION = (
    "sno.known_geometry_stage2g_v2_generator_spec_validation.v1"
)
V2_GENERATOR_SPEC_ID = "known_geometry_stage2g_v2_deterministic_generator_spec_v1"
V2_GENERATOR_IMPLEMENTATION_ID = "known_geometry_stage2g_v2_deterministic_generator_v1"
V2_GENERATOR_EVIDENCE_CLASS = "PAYLOAD_FREE_STAGE2G_V2_GENERATOR_SOFTWARE_VALIDATION"
V2_GENERATOR_CLAIM_CLASSIFICATION = (
    "stage2g_v2_generator_software_not_measurement_model_topology_or_scientific_evidence"
)
V2_GENERATOR_SPEC_PATH = Path(
    "protocols/measurement_contracts/known_geometry_stage2g_v2_generator_spec_v1.json"
)
V2_GENERATOR_SPEC_CANONICAL_SHA256 = (
    "59a45439c80074f49c95f09d988b76a46b12e90040a9044ebf22b0e4cc855dbb"
)

POINT_COUNT = 16
SOURCE_DIMENSION = 8
PROJECTION_DIMENSION = 4
ROUND_DIGITS = 10
RECOGNITION_FAMILIES = (
    "stochastic_line",
    "stochastic_cycle",
    "stochastic_tree",
)
OUT_OF_LIBRARY_FAMILY = "stochastic_grid_out_of_recognition_library"
FRAME_TRANSFORMS = (
    "identity",
    "coordinate_permutation",
    "seeded_gaussian_random_projection",
    "edge_rewiring",
    "degree_preserving_rewiring",
    "collapse_to_point",
)
OBSERVATION_NOISE_AMPLITUDES = (0.0, 0.0075, 0.015, 0.03)
MISSING_POINT_COUNTS = (0, 2, 4)
SENTINEL_SEEDS = {
    "latent_generation": 995001,
    "observation_noise": 995101,
    "missingness": 995201,
    "observer_frame_transform": 995301,
    "topology_control": 995401,
}

PROHIBITED_COMMITTED_FIELDS = {
    "activation",
    "audit_target_payload",
    "calibration_result",
    "case_rows",
    "coordinates",
    "hidden_state",
    "logit",
    "metric_value",
    "model_id",
    "model_key",
    "observed_frame_payload",
    "per_case_result",
    "primary_result",
    "raw_payload",
    "replication_result",
}
PROHIBITED_OBSERVER_FIELDS = {
    "audit_target",
    "control_id",
    "expected_decision",
    "expected_topology_class",
    "family_id",
    "latent_coordinates",
    "latent_graph_edges",
    "observer_graph_edges",
    "reference_graph_edges",
    "seeds",
    "split_role",
    "truth",
}


def _iter_field_names(value: object) -> Iterable[str]:
    if isinstance(value, dict):
        for key, child in value.items():
            yield str(key)
            yield from _iter_field_names(child)
    elif isinstance(value, list | tuple):
        for child in value:
            yield from _iter_field_names(child)


def _rounded(value: float) -> float:
    return round(float(value), ROUND_DIGITS)


def _unit_interval(seed: int, *parts: object) -> float:
    label = "|".join([str(seed), *(str(part) for part in parts)])
    integer = int.from_bytes(hashlib.sha256(label.encode("utf-8")).digest()[:8], "big")
    return integer / float((1 << 64) - 1)


def _signed_unit(seed: int, *parts: object) -> float:
    return 2.0 * _unit_interval(seed, *parts) - 1.0


def _normal(seed: int, *parts: object) -> float:
    first = max(_unit_interval(seed, *parts, "u1"), 1e-15)
    second = _unit_interval(seed, *parts, "u2")
    return math.sqrt(-2.0 * math.log(first)) * math.cos(2.0 * math.pi * second)


def _ranked_indices(seed: int, count: int, *parts: object) -> list[int]:
    return sorted(
        range(count), key=lambda index: (_unit_interval(seed, *parts, index), index)
    )


def _canonical_edges(edges: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    return sorted(
        {
            tuple(sorted((int(left), int(right))))
            for left, right in edges
            if left != right
        }
    )


def _family_fixture(
    family_id: str, seed: int
) -> tuple[list[list[float]], list[tuple[int, int]], str]:
    if family_id == "stochastic_line":
        points = [
            [
                _rounded(
                    -1.0
                    + 2.0 * index / (POINT_COUNT - 1)
                    + 0.01 * _signed_unit(seed, "line", index)
                ),
                0.0,
            ]
            for index in range(POINT_COUNT)
        ]
        return points, [(index, index + 1) for index in range(POINT_COUNT - 1)], "path_graph"
    if family_id == "stochastic_cycle":
        phase = 2.0 * math.pi * _unit_interval(seed, "cycle", "phase")
        points: list[list[float]] = []
        for index in range(POINT_COUNT):
            angle = phase + 2.0 * math.pi * index / POINT_COUNT
            angle += 0.015 * _signed_unit(seed, "cycle", index, "angle")
            radius = 1.0 + 0.015 * _signed_unit(seed, "cycle", index, "radius")
            points.append(
                [_rounded(radius * math.cos(angle)), _rounded(radius * math.sin(angle))]
            )
        edges = [(index, (index + 1) % POINT_COUNT) for index in range(POINT_COUNT)]
        return points, edges, "cycle_graph"
    if family_id == "stochastic_tree":
        points = []
        for index in range(POINT_COUNT):
            depth = int(math.floor(math.log2(index + 1)))
            offset = index - ((1 << depth) - 1)
            width = 1 << depth
            points.append(
                [
                    _rounded(
                        ((offset + 0.5) / width) * 2.0
                        - 1.0
                        + 0.015 * _signed_unit(seed, "tree", index, "x")
                    ),
                    _rounded(
                        -float(depth)
                        + 0.015 * _signed_unit(seed, "tree", index, "y")
                    ),
                ]
            )
        return (
            points,
            [((index - 1) // 2, index) for index in range(1, POINT_COUNT)],
            "nonpath_tree",
        )
    if family_id == OUT_OF_LIBRARY_FAMILY:
        points = []
        edges = []
        for row in range(4):
            for column in range(4):
                index = row * 4 + column
                points.append(
                    [
                        _rounded(
                            column / 3.0
                            + 0.01 * _signed_unit(seed, "grid", index, "x")
                        ),
                        _rounded(
                            row / 3.0
                            + 0.01 * _signed_unit(seed, "grid", index, "y")
                        ),
                    ]
                )
                if column < 3:
                    edges.append((index, index + 1))
                if row < 3:
                    edges.append((index, index + 4))
        return points, edges, "out_of_recognition_library"
    raise ValueError(f"unsupported Stage 2G v2 family: {family_id!r}")


def _embed_source(points: list[list[float]], seed: int) -> list[list[float]]:
    axes = _ranked_indices(seed, SOURCE_DIMENSION, "source_axes")
    result: list[list[float]] = []
    for point in points:
        row = [0.0] * SOURCE_DIMENSION
        for input_axis, value in enumerate(point):
            sign = -1.0 if _unit_interval(seed, "source_sign", input_axis) < 0.5 else 1.0
            row[axes[input_axis]] = _rounded(sign * value)
        result.append(row)
    return result


def _add_coordinate_noise(
    points: list[list[float]], seed: int, amplitude: float
) -> list[list[float]]:
    return [
        [
            _rounded(
                value + amplitude * _signed_unit(seed, "coordinate_noise", row_index, axis)
            )
            for axis, value in enumerate(row)
        ]
        for row_index, row in enumerate(points)
    ]


def _coordinate_permutation(points: list[list[float]], seed: int) -> list[list[float]]:
    axes = _ranked_indices(seed, SOURCE_DIMENSION, "coordinate_permutation")
    return [[row[axis] for axis in axes] for row in points]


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
                sum(
                    row[source_axis] * matrix[source_axis][target_axis]
                    for source_axis in range(SOURCE_DIMENSION)
                )
            )
            for target_axis in range(PROJECTION_DIMENSION)
        ]
        for row in points
    ]


def _euclidean_distances(points: list[list[float]]) -> list[list[float]]:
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


def _connected(edges: list[tuple[int, int]]) -> bool:
    if not edges:
        return False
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


def _unconstrained_rewire(
    edges: list[tuple[int, int]], seed: int
) -> list[tuple[int, int]]:
    edge_count = len(_canonical_edges(edges))
    order = _ranked_indices(seed, POINT_COUNT, "unconstrained_order")
    candidate = _canonical_edges(
        (order[index], order[index + 1]) for index in range(POINT_COUNT - 1)
    )
    pairs = sorted(
        (
            (_unit_interval(seed, "unconstrained_pair", left, right), left, right)
            for left in range(POINT_COUNT)
            for right in range(left + 1, POINT_COUNT)
            if (left, right) not in candidate
        )
    )
    for _, left, right in pairs:
        if len(candidate) >= edge_count:
            break
        candidate.append((left, right))
    result = _canonical_edges(candidate)
    if result == _canonical_edges(edges) or not _connected(result):
        raise ValueError("unconstrained rewiring did not produce a changed connected graph")
    return result


def _degree_preserving_rewire(
    edges: list[tuple[int, int]], seed: int
) -> list[tuple[int, int]]:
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
        for replacements in (((a, d), (c, b)), ((a, c), (b, d))):
            canonical_replacements = _canonical_edges(replacements)
            if len(canonical_replacements) != 2 or any(
                edge in current for edge in canonical_replacements
            ):
                continue
            proposed = _canonical_edges(
                [edge for edge in current if edge not in {first, second}]
                + canonical_replacements
            )
            if len(proposed) == len(current) and _connected(proposed):
                current = proposed
                break
    if current == original:
        raise ValueError("degree-preserving rewiring produced no connected edge swap")
    return current


def _graph_geodesic_distances(edges: list[tuple[int, int]]) -> list[list[float]]:
    canonical = _canonical_edges(edges)
    if not _connected(canonical):
        raise ValueError("graph-geodesic target requires a connected graph")
    adjacency = {index: set() for index in range(POINT_COUNT)}
    for left, right in canonical:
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


def _add_symmetric_distance_noise(
    distances: list[list[float]], seed: int, amplitude: float, label: str
) -> list[list[float]]:
    result = [[0.0] * POINT_COUNT for _ in range(POINT_COUNT)]
    for left in range(POINT_COUNT):
        for right in range(left + 1, POINT_COUNT):
            value = max(
                0.0,
                distances[left][right]
                + amplitude * _signed_unit(seed, label, left, right),
            )
            result[left][right] = _rounded(value)
            result[right][left] = _rounded(value)
    return result


def _permuted_pair_values(
    distances: list[list[float]], seed: int, label: str
) -> list[list[float]]:
    pairs = [
        (left, right)
        for left in range(POINT_COUNT)
        for right in range(left + 1, POINT_COUNT)
    ]
    source_values = [distances[left][right] for left, right in pairs]
    order = _ranked_indices(seed, len(source_values), label)
    result = [[0.0] * POINT_COUNT for _ in range(POINT_COUNT)]
    for (left, right), source_index in zip(pairs, order):
        value = source_values[source_index]
        result[left][right] = value
        result[right][left] = value
    return result


def _mask_distances(
    distances: list[list[float]], missing: set[int]
) -> list[list[float | None]]:
    return [
        [
            value if left not in missing and right not in missing else None
            for right, value in enumerate(row)
        ]
        for left, row in enumerate(distances)
    ]


def _reserved_seed_values(redesign_spec: dict[str, Any]) -> set[int]:
    values: set[int] = set()
    for role in V2_SPLIT_ROLES:
        role_contract = redesign_spec["fresh_split_reservations"][role]
        for namespace in SEED_NAMESPACES:
            bounds = role_contract["seed_namespaces"][namespace]
            values.update(range(int(bounds["first"]), int(bounds["last"]) + 1))
    return values


def _assert_sentinel_seeds(
    seeds: dict[str, int], redesign_spec: dict[str, Any]
) -> None:
    if set(seeds) != set(SEED_NAMESPACES):
        raise ValueError("sentinel seed namespaces do not match the v2 redesign")
    values = list(seeds.values())
    if any(type(value) is not int or value < 900000 for value in values):
        raise ValueError("sentinel generation requires explicit nonreserved seeds >= 900000")
    if len(values) != len(set(values)):
        raise ValueError("sentinel seed namespaces must be disjoint")
    if set(values).intersection(_reserved_seed_values(redesign_spec)):
        raise ValueError("sentinel generation cannot consume a reserved Stage 2G v2 seed")


def _build_bundle(
    redesign_spec: dict[str, Any],
    *,
    family_id: str,
    frame_transform_id: str,
    noise_amplitude: float,
    missing_point_count: int,
    seeds: dict[str, int],
    no_geometry_control: bool,
    sentinel_only: bool,
    split_role: str | None = None,
    cluster_index: int | None = None,
) -> dict[str, Any]:
    if family_id not in {*RECOGNITION_FAMILIES, OUT_OF_LIBRARY_FAMILY}:
        raise ValueError(f"unsupported Stage 2G v2 family: {family_id!r}")
    if frame_transform_id not in FRAME_TRANSFORMS:
        raise ValueError(f"unsupported Stage 2G v2 frame: {frame_transform_id!r}")
    if noise_amplitude not in OBSERVATION_NOISE_AMPLITUDES:
        raise ValueError("noise amplitude is outside the v2 generator grid")
    if missing_point_count not in MISSING_POINT_COUNTS:
        raise ValueError("missing-point count is outside the v2 generator grid")

    intrinsic, reference_edges, reference_topology = _family_fixture(
        family_id, seeds["latent_generation"]
    )
    source = _embed_source(intrinsic, seeds["latent_generation"])
    noisy_source = _add_coordinate_noise(
        source, seeds["observation_noise"], noise_amplitude
    )
    reference_metric_distances = _euclidean_distances(source)
    observed_edges = _canonical_edges(reference_edges)

    if frame_transform_id == "identity":
        observed_coordinates = deepcopy(noisy_source)
        distance_channel = _euclidean_distances(observed_coordinates)
    elif frame_transform_id == "coordinate_permutation":
        observed_coordinates = _coordinate_permutation(
            noisy_source, seeds["observer_frame_transform"]
        )
        distance_channel = _euclidean_distances(observed_coordinates)
    elif frame_transform_id == "seeded_gaussian_random_projection":
        observed_coordinates = _random_projection(
            noisy_source, seeds["observer_frame_transform"]
        )
        distance_channel = _euclidean_distances(observed_coordinates)
    elif frame_transform_id == "edge_rewiring":
        observed_coordinates = []
        observed_edges = _unconstrained_rewire(
            reference_edges, seeds["topology_control"]
        )
        distance_channel = _add_symmetric_distance_noise(
            _graph_geodesic_distances(observed_edges),
            seeds["observation_noise"],
            noise_amplitude,
            "rewired_distance",
        )
    elif frame_transform_id == "degree_preserving_rewiring":
        observed_coordinates = []
        observed_edges = _degree_preserving_rewire(
            reference_edges, seeds["topology_control"]
        )
        distance_channel = _add_symmetric_distance_noise(
            _graph_geodesic_distances(observed_edges),
            seeds["observation_noise"],
            noise_amplitude,
            "degree_rewired_distance",
        )
    else:
        observed_coordinates = [[0.0] * SOURCE_DIMENSION for _ in range(POINT_COUNT)]
        observed_edges = []
        distance_channel = _euclidean_distances(
            _add_coordinate_noise(
                observed_coordinates, seeds["observation_noise"], noise_amplitude
            )
        )

    if observed_edges:
        topology_channel = _add_symmetric_distance_noise(
            _graph_geodesic_distances(observed_edges),
            seeds["observation_noise"],
            noise_amplitude,
            "topology_distance",
        )
    else:
        topology_channel = [[0.0] * POINT_COUNT for _ in range(POINT_COUNT)]

    control_id: str | None = None
    if no_geometry_control:
        control_id = "seeded_distance_permutation"
        distance_channel = _permuted_pair_values(
            _euclidean_distances(noisy_source), seeds["topology_control"], "metric_permutation"
        )
        topology_channel = _permuted_pair_values(
            _graph_geodesic_distances(reference_edges),
            seeds["topology_control"],
            "topology_permutation",
        )
        observed_edges = []

    missing = set(
        _ranked_indices(seeds["missingness"], POINT_COUNT, "missing")[
            :missing_point_count
        ]
    )
    present_mask = [index not in missing for index in range(POINT_COUNT)]
    observer_frame = {
        "schema_version": "sno.known_geometry_stage2g_v2_observer_frame.v1",
        "point_count": POINT_COUNT,
        "present_mask": present_mask,
        "distance_channel": _mask_distances(distance_channel, missing),
        "topology_channel": _mask_distances(topology_channel, missing),
    }
    leaked = PROHIBITED_OBSERVER_FIELDS.intersection(_iter_field_names(observer_frame))
    if leaked:
        raise ValueError("Stage 2G v2 observer frame contains audit or provenance fields")

    preserving = frame_transform_id in {
        "identity",
        "coordinate_permutation",
        "seeded_gaussian_random_projection",
    }
    return {
        "schema_version": (
            "sno.known_geometry_stage2g_v2_sentinel_bundle.v1"
            if sentinel_only
            else "sno.known_geometry_stage2g_v2_reserved_bundle.v1"
        ),
        "sentinel_only": sentinel_only,
        "split_role": split_role,
        "cluster_index": cluster_index,
        "family_id": family_id,
        "control_id": control_id,
        "frame_transform_id": frame_transform_id,
        "nuisance": {
            "observation_noise_amplitude": noise_amplitude,
            "missing_point_count": missing_point_count,
        },
        "seeds": dict(seeds),
        "observer_frame": observer_frame,
        "audit_target": {
            "reference_graph_edges": [list(edge) for edge in _canonical_edges(reference_edges)],
            "observed_graph_edges": [list(edge) for edge in _canonical_edges(observed_edges)],
            "expected_topology_class": reference_topology,
            "reference_metric_distances": reference_metric_distances,
            "distance_ordering_role": (
                "PRESERVING_CANDIDATE" if preserving and not no_geometry_control else "CONTROL"
            ),
            "topology_class_gate_eligible": preserving and not no_geometry_control,
            "edge_fidelity_reference": "reference_graph_edges",
        },
        "pre_metric_decisions": {
            "distance": "SCORE",
            "topology": (
                "SCORE"
                if missing_point_count == 0
                else "ABSTAIN_TOPOLOGY_PARTIAL_OBSERVATION"
            ),
            "out_of_library": "OBSERVER_DERIVED_DECISION_REQUIRED",
        },
        "payload_persistence": "forbidden_raw_and_per_case",
    }


def generate_v2_sentinel_bundle(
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
    _assert_sentinel_seeds(actual_seeds, redesign_spec)
    return _build_bundle(
        redesign_spec,
        family_id=family_id,
        frame_transform_id=frame_transform_id,
        noise_amplitude=noise_amplitude,
        missing_point_count=missing_point_count,
        seeds=actual_seeds,
        no_geometry_control=no_geometry_control,
        sentinel_only=True,
    )


def observer_adapter_input(bundle: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(bundle.get("observer_frame"), dict):
        raise ValueError("bundle does not contain a valid observer frame")
    adapter = {"observer_frame": deepcopy(bundle["observer_frame"])}
    leaked = PROHIBITED_OBSERVER_FIELDS.intersection(_iter_field_names(adapter))
    if leaked:
        raise ValueError("adapter input contains forbidden audit or provenance fields")
    return adapter


def reserved_case_seed_map(
    redesign_spec: dict[str, Any], *, split_role: str, cluster_index: int
) -> dict[str, int]:
    if split_role not in V2_SPLIT_ROLES:
        raise ValueError(f"unknown Stage 2G v2 role: {split_role!r}")
    role = redesign_spec["fresh_split_reservations"][split_role]
    bounds = role["cluster_index_range"]
    if type(cluster_index) is not int or not int(bounds["first"]) <= cluster_index <= int(
        bounds["last"]
    ):
        raise ValueError("cluster index is outside the reserved role range")
    offset = cluster_index - int(bounds["first"])
    return {
        namespace: int(role["seed_namespaces"][namespace]["first"]) + offset
        for namespace in SEED_NAMESPACES
    }


def _exact_metric_edges(distances: list[list[float]]) -> list[tuple[int, int]]:
    edges: list[tuple[int, int]] = []
    for left in range(len(distances)):
        for right in range(left + 1, len(distances)):
            direct = distances[left][right]
            decomposable = any(
                math.isclose(
                    direct,
                    distances[left][middle] + distances[middle][right],
                    rel_tol=0.0,
                    abs_tol=1e-9,
                )
                for middle in range(len(distances))
                if middle not in {left, right}
            )
            if direct > 0.0 and not decomposable:
                edges.append((left, right))
    return _canonical_edges(edges)


def _degree_sequence(edges: list[tuple[int, int]]) -> list[int]:
    values = [0] * POINT_COUNT
    for left, right in edges:
        values[left] += 1
        values[right] += 1
    return sorted(values)


def _sentinel_software_validation(redesign_spec: dict[str, Any]) -> dict[str, Any]:
    total_cases = 0
    observer_firewall_failures = 0
    deterministic_failures = 0
    exact_identifiability_failures = 0
    missingness_semantic_failures = 0
    for family_id in RECOGNITION_FAMILIES:
        clean = generate_v2_sentinel_bundle(
            redesign_spec,
            family_id=family_id,
            frame_transform_id="identity",
            noise_amplitude=0.0,
            missing_point_count=0,
        )
        if _exact_metric_edges(clean["observer_frame"]["topology_channel"]) != [
            tuple(edge) for edge in clean["audit_target"]["observed_graph_edges"]
        ]:
            exact_identifiability_failures += 1
        for frame_transform_id in FRAME_TRANSFORMS:
            for noise_amplitude in OBSERVATION_NOISE_AMPLITUDES:
                for missing_point_count in MISSING_POINT_COUNTS:
                    bundle = generate_v2_sentinel_bundle(
                        redesign_spec,
                        family_id=family_id,
                        frame_transform_id=frame_transform_id,
                        noise_amplitude=noise_amplitude,
                        missing_point_count=missing_point_count,
                    )
                    repeated = generate_v2_sentinel_bundle(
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
                    expected_topology_decision = (
                        "SCORE"
                        if missing_point_count == 0
                        else "ABSTAIN_TOPOLOGY_PARTIAL_OBSERVATION"
                    )
                    if bundle["pre_metric_decisions"]["topology"] != (
                        expected_topology_decision
                    ):
                        missingness_semantic_failures += 1

    for family_id in (*RECOGNITION_FAMILIES, OUT_OF_LIBRARY_FAMILY):
        for noise_amplitude in OBSERVATION_NOISE_AMPLITUDES:
            for missing_point_count in MISSING_POINT_COUNTS:
                generate_v2_sentinel_bundle(
                    redesign_spec,
                    family_id=family_id,
                    frame_transform_id="identity",
                    noise_amplitude=noise_amplitude,
                    missing_point_count=missing_point_count,
                    no_geometry_control=True,
                )
                total_cases += 1

    degree_rewire_checks = 0
    degree_rewire_failures = 0
    for family_id in RECOGNITION_FAMILIES:
        identity = generate_v2_sentinel_bundle(
            redesign_spec,
            family_id=family_id,
            frame_transform_id="identity",
            noise_amplitude=0.0,
            missing_point_count=0,
        )
        rewired = generate_v2_sentinel_bundle(
            redesign_spec,
            family_id=family_id,
            frame_transform_id="degree_preserving_rewiring",
            noise_amplitude=0.0,
            missing_point_count=0,
        )
        reference = [tuple(edge) for edge in identity["audit_target"]["observed_graph_edges"]]
        changed = [tuple(edge) for edge in rewired["audit_target"]["observed_graph_edges"]]
        degree_rewire_checks += 1
        if reference == changed or _degree_sequence(reference) != _degree_sequence(changed):
            degree_rewire_failures += 1

    reserved_values = _reserved_seed_values(redesign_spec)
    return {
        "sentinel_case_count": total_cases,
        "sentinel_seed_values": dict(SENTINEL_SEEDS),
        "reserved_seed_intersection_count": len(
            set(SENTINEL_SEEDS.values()).intersection(reserved_values)
        ),
        "deterministic_failure_count": deterministic_failures,
        "observer_firewall_failure_count": observer_firewall_failures,
        "clean_identifiability_check_count": len(RECOGNITION_FAMILIES),
        "clean_identifiability_failure_count": exact_identifiability_failures,
        "missingness_semantic_failure_count": missingness_semantic_failures,
        "degree_rewire_check_count": degree_rewire_checks,
        "degree_rewire_failure_count": degree_rewire_failures,
        "raw_sentinel_payloads_persisted": False,
    }


def build_stage2g_v2_generator_spec(redesign_spec: dict[str, Any]) -> dict[str, Any]:
    if redesign_spec.get("redesign_spec_id") != STAGE2G_V2_REDESIGN_SPEC_ID:
        raise ValueError("unexpected Stage 2G v2 redesign ID")
    if canonical_json_sha256(redesign_spec) != (
        STAGE2G_V2_REDESIGN_SPEC_CANONICAL_SHA256
    ):
        raise ValueError("Stage 2G v2 generator requires the frozen redesign digest")
    sentinel = _sentinel_software_validation(redesign_spec)
    nuisance_cell_count = len(OBSERVATION_NOISE_AMPLITUDES) * len(MISSING_POINT_COUNTS)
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
        "schema_version": V2_GENERATOR_SCHEMA_VERSION,
        "generator_spec_id": V2_GENERATOR_SPEC_ID,
        "generator_implementation_id": V2_GENERATOR_IMPLEMENTATION_ID,
        "evidence_class": V2_GENERATOR_EVIDENCE_CLASS,
        "claim_classification": V2_GENERATOR_CLAIM_CLASSIFICATION,
        "scientific_claim_ready": False,
        "upstream_binding": {
            "redesign_spec_id": STAGE2G_V2_REDESIGN_SPEC_ID,
            "canonical_sha256": STAGE2G_V2_REDESIGN_SPEC_CANONICAL_SHA256,
        },
        "fixture_contract": {
            "point_count": POINT_COUNT,
            "recognition_family_ids": list(RECOGNITION_FAMILIES),
            "out_of_library_family_id": OUT_OF_LIBRARY_FAMILY,
            "frame_transform_ids": list(FRAME_TRANSFORMS),
            "observation_noise_amplitudes": list(OBSERVATION_NOISE_AMPLITUDES),
            "missing_point_counts": list(MISSING_POINT_COUNTS),
            "nuisance_grid_source": "retained_preregistered_design_constants_not_v1_fitted_values",
            "reference_edge_weights": "unit_positive",
            "matched_conditions_remain_with_latent_cluster": True,
        },
        "observer_representation_contract": {
            "distance_channel": "present_point_pairwise_distances_for_PS_v1_PSE_v1_and_LGD_v1",
            "topology_channel": "present_point_pairwise_unit_graph_geodesic_distances",
            "present_mask_required": True,
            "channels_scored_as_separate_measured_objects": True,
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
        "topology_identifiability_contract": {
            "construction": "unweighted_connected_graph_shortest_path_metric",
            "edge_witness": "positive_pair_is_edge_iff_no_third_vertex_exactly_decomposes_pair_distance_in_clean_frame",
            "every_declared_edge_is_geodesic": True,
            "every_nonedge_has_an_intermediate_shortest_path_vertex": True,
            "clean_exact_recovery_required_for_line_cycle_and_nonpath_tree": True,
            "noisy_recovery_requires_frozen_premeasurement_tolerance_candidate": True,
            "audit_graph_edges_used_for_scoring_only": True,
        },
        "transform_semantics": {
            "identity": "distance_and_topology_reference_frame",
            "coordinate_permutation": "exact_distance_preserving_source_axis_permutation",
            "seeded_gaussian_random_projection": "bounded_projection_distance_candidate_with_unchanged_graph_geodesic_channel",
            "edge_rewiring": "connected_unconstrained_rewire_with_recomputed_graph_geodesic_channel",
            "degree_preserving_rewiring": "connected_double_edge_swaps_with_recomputed_graph_geodesic_channel",
            "collapse_to_point": "zero_geometry_distance_and_topology_channels",
            "seeded_distance_permutation": "no_geometry_control_applied_to_both_observer_channels",
        },
        "missingness_contract": {
            "zero_missing": "topology_class_and_edge_fidelity_eligible",
            "positive_missing": "ABSTAIN_TOPOLOGY_PARTIAL_OBSERVATION",
            "positive_missing_counts": [2, 4],
            "distance_and_local_geometry_remain_scored": True,
            "silent_complete_case_deletion": "forbidden",
        },
        "reserved_workload_contract": {
            "role_ids": list(V2_SPLIT_ROLES),
            "cluster_count_per_family": 16,
            "nuisance_cell_count": nuisance_cell_count,
            "observer_frame_case_count_per_role": observer_cases_per_role,
            "no_geometry_case_count_per_role": no_geometry_cases_per_role,
            "out_of_library_case_count_per_role": out_of_library_cases_per_role,
            "total_case_count_per_role": total_per_role,
            "total_reserved_case_count": total_per_role * len(V2_SPLIT_ROLES),
            "seed_metadata_source": "bound_v2_redesign_reservations_only",
        },
        "sentinel_software_validation": sentinel,
        "runtime_boundary": {
            "contract_only": True,
            "reserved_generation_entrypoint_exposed": False,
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
            "next_authorized_artifact": "payload_free_stage2g_v2_premeasurement_analysis_specification",
            "execution_requires_separate_contract_and_explicit_authorization": True,
            "development_execution_authorized": False,
            "held_out_access_authorized": False,
            "model_inference_authorized": False,
        },
        "limitations": [
            "sentinel-only deterministic software validation; no reserved support was generated",
            "clean identifiability checks validate construction semantics and are not topology-recovery evidence",
            "no development calibration held-out replication model or scientific result exists",
        ],
    }


def validate_stage2g_v2_generator_spec(
    payload: dict[str, Any], *, redesign_spec: dict[str, Any]
) -> dict[str, Any]:
    errors: list[str] = []
    try:
        expected = build_stage2g_v2_generator_spec(redesign_spec)
    except (KeyError, TypeError, ValueError) as error:
        expected = None
        errors.append(f"upstream_or_sentinel_validation_error:{type(error).__name__}")
    if payload.get("schema_version") != V2_GENERATOR_SCHEMA_VERSION:
        errors.append("invalid_stage2g_v2_generator_schema_version")
    if payload.get("generator_spec_id") != V2_GENERATOR_SPEC_ID:
        errors.append("invalid_stage2g_v2_generator_spec_id")
    if payload.get("generator_implementation_id") != V2_GENERATOR_IMPLEMENTATION_ID:
        errors.append("invalid_stage2g_v2_generator_implementation_id")
    if payload.get("evidence_class") != V2_GENERATOR_EVIDENCE_CLASS:
        errors.append("invalid_stage2g_v2_generator_evidence_class")
    if payload.get("claim_classification") != V2_GENERATOR_CLAIM_CLASSIFICATION:
        errors.append("invalid_stage2g_v2_generator_claim_classification")
    if payload.get("scientific_claim_ready") is not False:
        errors.append("scientific_claim_ready_must_be_false")
    if PROHIBITED_COMMITTED_FIELDS.intersection(_iter_field_names(payload)):
        errors.append("stage2g_v2_generator_contains_payload_result_or_model_fields")
    try:
        observer = payload["observer_representation_contract"]
        if observer.get("family_truth_or_audit_edges_available_to_observer") is not False:
            errors.append("stage2g_v2_generator_observer_firewall_mismatch")
        if set(observer.get("allowed_observer_fields", [])) != {
            "schema_version",
            "point_count",
            "present_mask",
            "distance_channel",
            "topology_channel",
        }:
            errors.append("stage2g_v2_generator_observer_schema_mismatch")
        identifiability = payload["topology_identifiability_contract"]
        if (
            identifiability.get("every_declared_edge_is_geodesic") is not True
            or identifiability.get("every_nonedge_has_an_intermediate_shortest_path_vertex")
            is not True
            or identifiability.get("audit_graph_edges_used_for_scoring_only") is not True
        ):
            errors.append("stage2g_v2_generator_identifiability_contract_mismatch")
        sentinel = payload["sentinel_software_validation"]
        if any(
            sentinel.get(field) != 0
            for field in (
                "reserved_seed_intersection_count",
                "deterministic_failure_count",
                "observer_firewall_failure_count",
                "clean_identifiability_failure_count",
                "missingness_semantic_failure_count",
                "degree_rewire_failure_count",
            )
        ) or sentinel.get("raw_sentinel_payloads_persisted") is not False:
            errors.append("stage2g_v2_generator_sentinel_validation_failed")
        boundary = payload["runtime_boundary"]
        if boundary.get("contract_only") is not True or any(
            boundary.get(field) is not False
            for field in (
                "reserved_generation_entrypoint_exposed",
                "reserved_support_generated",
                "reserved_seed_values_consumed",
                "metric_values_read",
                "numeric_parameters_selected",
                "held_out_support_read",
                "model_inference_used",
                "raw_or_per_case_payloads_persisted",
            )
        ):
            errors.append("stage2g_v2_generator_runtime_boundary_mismatch")
        if boundary.get("future_reserved_generation_requires_separate_guarded_runner") is not True:
            errors.append("stage2g_v2_generator_future_runner_guard_missing")
    except (KeyError, TypeError):
        errors.append("invalid_stage2g_v2_generator_contract_shape")

    actual_sha256 = canonical_json_sha256(payload)
    expected_sha256 = canonical_json_sha256(expected) if expected is not None else None
    if expected is not None and payload != expected:
        errors.append("stage2g_v2_generator_does_not_match_frozen_builder")
    if expected_sha256 != V2_GENERATOR_SPEC_CANONICAL_SHA256:
        errors.append("frozen_stage2g_v2_generator_builder_sha256_mismatch")
    if actual_sha256 != V2_GENERATOR_SPEC_CANONICAL_SHA256:
        errors.append("stage2g_v2_generator_canonical_sha256_mismatch")
    return {
        "schema_version": V2_GENERATOR_VALIDATION_SCHEMA_VERSION,
        "evidence_class": V2_GENERATOR_EVIDENCE_CLASS,
        "claim_classification": V2_GENERATOR_CLAIM_CLASSIFICATION,
        "valid": not errors,
        "errors": sorted(set(errors)),
        "generator_spec_id": payload.get("generator_spec_id"),
        "expected_generator_spec_sha256": V2_GENERATOR_SPEC_CANONICAL_SHA256,
        "builder_generator_spec_sha256": expected_sha256,
        "actual_generator_spec_sha256": actual_sha256,
        "reserved_support_generated": False,
        "reserved_seed_values_consumed": False,
        "metric_values_read": False,
        "numeric_parameters_selected": False,
        "held_out_support_read": False,
        "model_inference_used": False,
        "scientific_claim_ready": False,
        "next_authorized_artifact": "payload_free_stage2g_v2_premeasurement_analysis_specification",
    }


def _resolve(repo_root: Path, path: Path) -> Path:
    return path.resolve() if path.is_absolute() else (repo_root / path).resolve()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Validate the payload-free Stage 2G v2 deterministic generator."
    )
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--generator-spec", type=Path, default=V2_GENERATOR_SPEC_PATH)
    parser.add_argument("--redesign-spec", type=Path, default=STAGE2G_V2_REDESIGN_SPEC_PATH)
    args = parser.parse_args(argv)
    repo_root = args.repo_root.resolve()
    try:
        payload = load_json_object(_resolve(repo_root, args.generator_spec))
        redesign_spec = load_json_object(_resolve(repo_root, args.redesign_spec))
        validation = validate_stage2g_v2_generator_spec(
            payload, redesign_spec=redesign_spec
        )
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as error:
        validation = {
            "schema_version": V2_GENERATOR_VALIDATION_SCHEMA_VERSION,
            "evidence_class": V2_GENERATOR_EVIDENCE_CLASS,
            "claim_classification": V2_GENERATOR_CLAIM_CLASSIFICATION,
            "valid": False,
            "errors": [f"stage2g_v2_generator_input_error:{type(error).__name__}:{error}"],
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
