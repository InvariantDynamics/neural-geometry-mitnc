from __future__ import annotations

import argparse
import json
import math
from collections import deque
from pathlib import Path
from typing import Any, Literal

from neural_geometry.structure_recovery import pair_values_from_matrix, spearman_correlation

FixtureKind = Literal["circle", "line", "tree", "destructive_projection"]


def rounded(value: float) -> float:
    return round(float(value), 8)


def pairwise_euclidean(points: list[list[float]]) -> list[list[float]]:
    matrix: list[list[float]] = []
    for left in points:
        row: list[float] = []
        for right in points:
            row.append(rounded(math.sqrt(sum((a - b) ** 2 for a, b in zip(left, right)))))
        matrix.append(row)
    return matrix


def line_graph_matrix(count: int) -> list[list[float]]:
    return [[float(abs(left - right)) for right in range(count)] for left in range(count)]


def cycle_graph_matrix(count: int) -> list[list[float]]:
    matrix: list[list[float]] = []
    for left in range(count):
        row: list[float] = []
        for right in range(count):
            raw_distance = abs(left - right)
            row.append(float(min(raw_distance, count - raw_distance)))
        matrix.append(row)
    return matrix


def balanced_binary_tree_edges(count: int) -> list[tuple[int, int]]:
    return [(parent, child) for child in range(1, count) for parent in [(child - 1) // 2]]


def tree_graph_matrix(count: int) -> list[list[float]]:
    adjacency: list[list[int]] = [[] for _ in range(count)]
    for left, right in balanced_binary_tree_edges(count):
        adjacency[left].append(right)
        adjacency[right].append(left)

    matrix: list[list[float]] = []
    for source in range(count):
        distances = [-1] * count
        distances[source] = 0
        queue: deque[int] = deque([source])
        while queue:
            current = queue.popleft()
            for neighbor in adjacency[current]:
                if distances[neighbor] == -1:
                    distances[neighbor] = distances[current] + 1
                    queue.append(neighbor)
        matrix.append([float(distance) for distance in distances])
    return matrix


def circle_points(count: int) -> list[list[float]]:
    return [
        [rounded(math.cos(2 * math.pi * index / count)), rounded(math.sin(2 * math.pi * index / count))]
        for index in range(count)
    ]


def line_points(count: int) -> list[list[float]]:
    return [[float(index), 0.0] for index in range(count)]


def tree_points(count: int) -> list[list[float]]:
    points: list[list[float]] = []
    for index in range(count):
        depth = int(math.floor(math.log2(index + 1)))
        first_at_depth = (2**depth) - 1
        offset = index - first_at_depth
        width = max(1, 2**depth)
        x = (offset + 0.5) / width
        points.append([rounded(x), float(-depth)])
    return points


def projected_x_axis(points: list[list[float]]) -> list[list[float]]:
    return [[point[0], 0.0] for point in points]


def score_embedding(distance_matrix: list[list[float]], expected_matrix: list[list[float]]) -> float:
    return spearman_correlation(pair_values_from_matrix(distance_matrix), pair_values_from_matrix(expected_matrix))


def build_fixture(kind: FixtureKind, *, count: int = 8, seed: int = 0) -> dict[str, Any]:
    if count < 4:
        raise ValueError("synthetic fixtures require at least four points")
    if kind == "circle":
        points = circle_points(count)
        expected_matrix = cycle_graph_matrix(count)
        distance_matrix = pairwise_euclidean(points)
        expected_geometry = "cycle"
    elif kind == "line":
        points = line_points(count)
        expected_matrix = line_graph_matrix(count)
        distance_matrix = pairwise_euclidean(points)
        expected_geometry = "line"
    elif kind == "tree":
        points = tree_points(count)
        expected_matrix = tree_graph_matrix(count)
        distance_matrix = tree_graph_matrix(count)
        expected_geometry = "balanced_binary_tree"
    elif kind == "destructive_projection":
        source_points = circle_points(count)
        points = projected_x_axis(source_points)
        expected_matrix = cycle_graph_matrix(count)
        distance_matrix = pairwise_euclidean(points)
        expected_geometry = "cycle_after_x_axis_projection"
    else:
        raise ValueError(f"unsupported synthetic fixture: {kind!r}")

    preservation_score = score_embedding(distance_matrix, expected_matrix)
    metric = "tree_shortest_path_distance" if kind == "tree" else "euclidean_distance"
    return {
        "schema_version": "sno.synthetic_fixture_report.v0",
        "fixture_id": f"synthetic_{kind}_n{count}_seed{seed}",
        "fixture_kind": kind,
        "evidence_class": "SYNTHETIC_METRIC_SANITY",
        "seed": seed,
        "point_count": count,
        "coordinate_system": "unitless_2d_synthetic",
        "expected_geometry": expected_geometry,
        "observer_frame": {
            "system": "deterministic_synthetic_fixture",
            "state": "synthetic_coordinates",
            "projection": "x_axis" if kind == "destructive_projection" else "identity",
            "metric": metric,
            "density_measure": "uniform_index_measure",
            "intervention_family": "none",
        },
        "points": points,
        "distance_matrix": distance_matrix,
        "expected_graph_distance_matrix": expected_matrix,
        "distance_preservation_spearman": preservation_score,
        "expected_result": "distortion_control" if kind == "destructive_projection" else "structure_preserving_fixture",
        "limitations": [
            "synthetic fixture only; not model evidence",
            "unitless coordinates with no biological, safety, or control validity",
            "distance preservation score is a sanity check, not a validated SNO metric",
        ],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate deterministic SNO synthetic fixture reports.")
    parser.add_argument("--fixture", choices=["circle", "line", "tree", "destructive_projection"], required=True)
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", help="Optional output JSON path. Writes to stdout when omitted.")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    report = build_fixture(args.fixture, count=args.count, seed=args.seed)
    payload = json.dumps(report, indent=2, sort_keys=True)
    if args.output:
        Path(args.output).write_text(payload + "\n")
    else:
        print(payload)


if __name__ == "__main__":
    main()
