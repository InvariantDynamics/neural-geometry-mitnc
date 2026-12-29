"""Deterministic Vietoris-Rips persistent homology (Z2) for small observer frames.

This module replaces threshold-graph topology proxies for the M2 topology slice.
It computes 0- and 1-dimensional persistence pairs by explicit boundary-matrix
reduction over GF(2) and provides a finite-diagram bottleneck distance for
stability controls. No model or raw activation payload is required.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

PERSISTENT_HOMOLOGY_SCHEMA_VERSION = "sno.persistent_homology.v1"
BOTTLENECK_SCHEMA_VERSION = "sno.bottleneck_distance.v1"


@dataclass(frozen=True)
class _Simplex:
    filtration: float
    dimension: int
    vertices: tuple[int, ...]


def _validate_distance_matrix(distance_matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(distance_matrix, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("distance_matrix must be square")
    if matrix.shape[0] < 2:
        raise ValueError("distance_matrix must contain at least two points")
    if not np.isfinite(matrix).all():
        raise ValueError("distance_matrix must contain only finite values")
    if np.any(matrix < 0.0):
        raise ValueError("distance_matrix must be nonnegative")
    if not np.allclose(matrix, matrix.T, atol=1e-12):
        raise ValueError("distance_matrix must be symmetric")
    if not np.allclose(np.diag(matrix), 0.0, atol=1e-12):
        raise ValueError("distance_matrix diagonal must be zero")
    return matrix


def pairwise_euclidean_distances(points: np.ndarray) -> np.ndarray:
    array = np.asarray(points, dtype=np.float64)
    if array.ndim != 2 or array.shape[0] < 2 or array.shape[1] < 1:
        raise ValueError("points must be an n-by-d array with n >= 2 and d >= 1")
    if not np.isfinite(array).all():
        raise ValueError("points must be finite")
    differences = array[:, None, :] - array[None, :, :]
    return np.sqrt(np.sum(differences * differences, axis=-1))


def _simplices(
    distance_matrix: np.ndarray,
    *,
    max_dim: int,
    max_edge_length: float | None,
) -> list[_Simplex]:
    count = distance_matrix.shape[0]
    simplices: list[_Simplex] = [
        _Simplex(filtration=0.0, dimension=0, vertices=(index,))
        for index in range(count)
    ]
    for left in range(count):
        for right in range(left + 1, count):
            value = float(distance_matrix[left, right])
            if max_edge_length is None or value <= float(max_edge_length) + 1e-15:
                simplices.append(
                    _Simplex(
                        filtration=value,
                        dimension=1,
                        vertices=(left, right),
                    )
                )
    if max_dim >= 1:
        for first in range(count):
            for second in range(first + 1, count):
                first_second = float(distance_matrix[first, second])
                if max_edge_length is not None and first_second > float(max_edge_length) + 1e-15:
                    continue
                for third in range(second + 1, count):
                    value = max(
                        first_second,
                        float(distance_matrix[first, third]),
                        float(distance_matrix[second, third]),
                    )
                    if max_edge_length is None or value <= float(max_edge_length) + 1e-15:
                        simplices.append(
                            _Simplex(
                                filtration=value,
                                dimension=2,
                                vertices=(first, second, third),
                            )
                        )
    simplices.sort(key=lambda item: (item.filtration, item.dimension, item.vertices))
    return simplices


def _boundary_indices(
    simplex: _Simplex,
    index_by_vertices: dict[tuple[int, ...], int],
) -> list[int]:
    if simplex.dimension == 0:
        return []
    vertices = simplex.vertices
    faces: list[tuple[int, ...]] = []
    for omit in range(len(vertices)):
        face = vertices[:omit] + vertices[omit + 1 :]
        faces.append(face)
    return [index_by_vertices[tuple(face)] for face in faces]


def _reduce_persistence(
    simplices: Sequence[_Simplex],
    *,
    max_dim: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    """Return finite pairs, essential classes, and simplex counts."""
    index_by_vertices = {
        simplex.vertices: index for index, simplex in enumerate(simplices)
    }
    reduced_by_pivot: dict[int, int] = {}
    unpaired_births: set[int] = set()
    pairs: list[dict[str, Any]] = []
    simplex_counts: dict[str, int] = {
        str(dimension): 0 for dimension in range(min(max_dim + 2, 3))
    }
    for simplex in simplices:
        simplex_counts[str(simplex.dimension)] = (
            simplex_counts.get(str(simplex.dimension), 0) + 1
        )

    for column_index, simplex in enumerate(simplices):
        if simplex.dimension == 0:
            unpaired_births.add(column_index)
            continue
        boundary = _boundary_indices(simplex, index_by_vertices)
        column = 0
        for row in boundary:
            column |= 1 << row
        while column:
            pivot = column.bit_length() - 1
            existing = reduced_by_pivot.get(pivot)
            if existing is None:
                reduced_by_pivot[pivot] = column
                birth_simplex = simplices[pivot]
                if pivot not in unpaired_births:
                    raise RuntimeError("persistence reduction paired a simplex without a class birth")
                unpaired_births.remove(pivot)
                if birth_simplex.dimension <= max_dim:
                    birth = float(birth_simplex.filtration)
                    death = float(simplex.filtration)
                    if death + 1e-12 < birth:
                        raise RuntimeError("persistence death precedes birth")
                    pairs.append(
                        {
                            "dimension": int(birth_simplex.dimension),
                            "birth": birth,
                            "death": death,
                            "lifetime": float(max(death - birth, 0.0)),
                        }
                    )
                break
            column ^= existing
        else:
            if simplex.dimension <= max_dim:
                unpaired_births.add(column_index)

    essential = [
        {
            "dimension": int(simplices[index].dimension),
            "birth": float(simplices[index].filtration),
        }
        for index in sorted(unpaired_births)
    ]
    # Only dimensions up to max_dim are reported.
    essential = [item for item in essential if item["dimension"] <= max_dim]
    pairs = [item for item in pairs if item["dimension"] <= max_dim]
    pairs.sort(key=lambda item: (item["dimension"], item["birth"], item["death"]))
    essential.sort(key=lambda item: (item["dimension"], item["birth"]))
    return pairs, essential, simplex_counts


def vietoris_rips_persistence(
    points: np.ndarray | None = None,
    *,
    distance_matrix: np.ndarray | None = None,
    max_dim: int = 1,
    max_edge_length: float | None = None,
) -> dict[str, Any]:
    """Compute Vietoris-Rips persistence over GF(2).

    At most one of ``points`` or ``distance_matrix`` is required. If
    ``max_edge_length`` is provided, only simplices with filtration at or below
    that threshold are built, so essential classes report the Betti numbers of
    the complex at that threshold.
    """
    if int(max_dim) not in {0, 1}:
        raise ValueError("max_dim must be 0 or 1 for this implementation")
    if max_edge_length is not None and (
        not math.isfinite(float(max_edge_length)) or float(max_edge_length) < 0.0
    ):
        raise ValueError("max_edge_length must be a nonnegative finite number")
    if points is not None and distance_matrix is not None:
        raise ValueError("provide either points or distance_matrix, not both")
    if distance_matrix is not None:
        matrix = _validate_distance_matrix(distance_matrix)
    elif points is not None:
        matrix = pairwise_euclidean_distances(points)
    else:
        raise ValueError("points or distance_matrix is required")

    simplices = _simplices(
        matrix,
        max_dim=int(max_dim),
        max_edge_length=max_edge_length,
    )
    pairs, essential, simplex_counts = _reduce_persistence(
        simplices, max_dim=int(max_dim)
    )
    betti_numbers = {
        str(dimension): sum(
            1 for item in essential if item["dimension"] == dimension
        )
        for dimension in range(int(max_dim) + 1)
    }
    lifetimes_by_dimension: dict[str, list[float]] = {
        str(dimension): [
            item["lifetime"]
            for item in pairs
            if item["dimension"] == dimension
        ]
        for dimension in range(int(max_dim) + 1)
    }
    return {
        "schema_version": PERSISTENT_HOMOLOGY_SCHEMA_VERSION,
        "method": "vietoris_rips_gf2_boundary_matrix_reduction",
        "point_count": int(matrix.shape[0]),
        "max_dim": int(max_dim),
        "max_edge_length": None
        if max_edge_length is None
        else float(max_edge_length),
        "simplex_counts": simplex_counts,
        "pairs": pairs,
        "essential": essential,
        "betti_numbers": betti_numbers,
        "lifetimes_by_dimension": lifetimes_by_dimension,
    }


def _finite_diagram_pairs(
    diagram: Sequence[Sequence[float]] | Sequence[dict[str, Any]],
) -> list[tuple[float, float]]:
    output: list[tuple[float, float]] = []
    for item in diagram:
        if isinstance(item, dict):
            birth = float(item["birth"])
            death = float(item["death"])
        else:
            birth, death = float(item[0]), float(item[1])
        if not math.isfinite(birth) or not math.isfinite(death):
            raise ValueError("bottleneck_distance accepts finite (birth, death) intervals")
        if death < birth:
            raise ValueError("persistence interval death must be >= birth")
        output.append((birth, death))
    return output


def _bottleneck_feasible(
    left: Sequence[tuple[float, float]],
    right: Sequence[tuple[float, float]],
    delta: float,
) -> bool:
    """Check perfect matching with infinite diagonal copies for finite diagrams."""
    left_count = len(left)
    right_count = len(right)
    # Left nodes: left points + right_count dummy nodes; right nodes: right points + left_count dummy nodes.
    total_right = right_count + left_count
    total_left = left_count + right_count

    def can_diag(point: tuple[float, float]) -> bool:
        return 0.5 * (point[1] - point[0]) <= delta + 1e-15

    adjacency: list[list[int]] = []
    for point in left:
        neighbors: list[int] = []
        for j, other in enumerate(right):
            if (
                abs(point[0] - other[0]) <= delta + 1e-15
                and abs(point[1] - other[1]) <= delta + 1e-15
            ):
                neighbors.append(j)
        if can_diag(point):
            neighbors.extend(range(right_count, total_right))
        adjacency.append(neighbors)
    for _ in range(right_count):
        neighbors = []
        for j, other in enumerate(right):
            if can_diag(other):
                neighbors.append(j)
        neighbors.extend(range(right_count, total_right))
        adjacency.append(neighbors)

    match_right = [-1] * total_right

    def augment(left_node: int, seen: set[int]) -> bool:
        for right_node in adjacency[left_node]:
            if right_node in seen:
                continue
            seen.add(right_node)
            if match_right[right_node] == -1 or augment(match_right[right_node], seen):
                match_right[right_node] = left_node
                return True
        return False

    matched = 0
    for left_node in range(total_left):
        if augment(left_node, set()):
            matched += 1
    return matched == total_left


def bottleneck_distance(
    diagram_a: Sequence[Sequence[float]] | Sequence[dict[str, Any]],
    diagram_b: Sequence[Sequence[float]] | Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Exact bottleneck distance between two finite persistence diagrams."""
    left = _finite_diagram_pairs(diagram_a)
    right = _finite_diagram_pairs(diagram_b)
    if not left and not right:
        return {
            "schema_version": BOTTLENECK_SCHEMA_VERSION,
            "distance": 0.0,
            "left_interval_count": 0,
            "right_interval_count": 0,
        }
    candidates = {0.0}
    for point in left:
        candidates.add(0.5 * (point[1] - point[0]))
    for point in right:
        candidates.add(0.5 * (point[1] - point[0]))
    for a in left:
        for b in right:
            candidates.add(max(abs(a[0] - b[0]), abs(a[1] - b[1])))
    ordered = sorted(candidates)
    low, high = 0, len(ordered) - 1
    while low < high:
        mid = (low + high) // 2
        if _bottleneck_feasible(left, right, ordered[mid]):
            high = mid
        else:
            low = mid + 1
    return {
        "schema_version": BOTTLENECK_SCHEMA_VERSION,
        "distance": float(ordered[low]),
        "left_interval_count": len(left),
        "right_interval_count": len(right),
    }


def _circle_points(count: int) -> np.ndarray:
    angles = np.linspace(0.0, 2.0 * math.pi, count, endpoint=False)
    return np.column_stack([np.cos(angles), np.sin(angles)])


def _line_points(count: int) -> np.ndarray:
    return np.column_stack([np.linspace(0.0, float(count - 1), count), np.zeros(count)])


def _tree_points() -> np.ndarray:
    return np.asarray(
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [-0.5, 0.8660254037844386],
            [-0.5, -0.8660254037844386],
            [0.5, 0.0],
            [-0.25, 0.4330127018922193],
            [-0.25, -0.4330127018922193],
        ],
        dtype=np.float64,
    )


def known_geometry_persistence_suite() -> dict[str, Any]:
    """Run deterministic circle/line/tree/projection topology sentinels."""
    cases: list[dict[str, Any]] = []
    circle = _circle_points(8)
    circle_report = vietoris_rips_persistence(circle, max_dim=1, max_edge_length=1.05)
    cases.append(
        {
            "fixture_kind": "circle",
            "expected_beta_1": 1,
            "actual_beta_1": int(circle_report["betti_numbers"]["1"]),
            "passed": int(circle_report["betti_numbers"]["1"]) == 1,
            "report": circle_report,
        }
    )
    line_report = vietoris_rips_persistence(
        _line_points(6), max_dim=1, max_edge_length=1.05
    )
    cases.append(
        {
            "fixture_kind": "line",
            "expected_beta_1": 0,
            "actual_beta_1": int(line_report["betti_numbers"]["1"]),
            "passed": int(line_report["betti_numbers"]["1"]) == 0,
            "report": line_report,
        }
    )
    tree_report = vietoris_rips_persistence(
        _tree_points(), max_dim=1, max_edge_length=1.0
    )
    cases.append(
        {
            "fixture_kind": "tree",
            "expected_beta_1": 0,
            "actual_beta_1": int(tree_report["betti_numbers"]["1"]),
            "passed": int(tree_report["betti_numbers"]["1"]) == 0,
            "report": tree_report,
        }
    )
    projected_circle = np.column_stack([circle[:, 0], np.zeros(circle.shape[0])])
    projection_report = vietoris_rips_persistence(
        projected_circle, max_dim=1, max_edge_length=0.9
    )
    cases.append(
        {
            "fixture_kind": "destructive_projection",
            "expected_beta_1": 0,
            "actual_beta_1": int(projection_report["betti_numbers"]["1"]),
            "passed": int(projection_report["betti_numbers"]["1"]) == 0,
            "report": projection_report,
        }
    )
    return {
        "schema_version": "sno.known_geometry_persistence_suite.v1",
        "evidence_class": "SYNTHETIC_PERSISTENT_HOMOLOGY_CONFORMANCE",
        "claim_classification": "known_geometry_conformance_not_model_evidence",
        "cases": cases,
        "case_count": len(cases),
        "passed": all(case["passed"] for case in cases),
        "limitations": [
            "Known-geometry conformance only; does not validate topology recovery in trained models.",
            "Vietoris-Rips persistence is computed over GF(2) for dimensions 0 and 1 on small frames.",
        ],
    }
