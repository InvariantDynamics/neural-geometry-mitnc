from __future__ import annotations

import argparse
import json
import math
from collections import Counter, deque
from pathlib import Path
from typing import Any

from neural_geometry.cyclic_benchmark_gates import load_json, write_json
from neural_geometry.cyclic_tomography_atlas import PROHIBITED_RENDERED_SUBSTRINGS
from neural_geometry.signature_fidelity_baseline_observer import NUMERIC_FEATURE_NAMES, TARGET_LABELS, feature_vector, label_for_row
from neural_geometry.signature_fidelity_dataset import (
    PROHIBITED_DATASET_KEYS,
    SIGNATURE_FIDELITY_DATASET_CLAIM_CLASSIFICATION,
    SIGNATURE_FIDELITY_DATASET_SCHEMA_VERSION,
    validate_signature_fidelity_dataset,
)
from neural_geometry.smoke_gpt2 import assert_path_outside_repo, utc_timestamp


POINT_FIELD_SCHEMA_VERSION = "sno.signature_fidelity_point_field_observer.v0"
POINT_FIELD_EVIDENCE_CLASS = "SIGNATURE_FIDELITY_POINT_FIELD_DIAGNOSTIC"
POINT_FIELD_CLAIM_CLASSIFICATION = "metadata_point_field_observer_not_benchmark_claim"
POINT_FIELD_VALIDATION_SCHEMA_VERSION = "sno.signature_fidelity_point_field_observer_validation.v0"
POINT_FIELD_VALIDATION_EVIDENCE_CLASS = "SIGNATURE_FIDELITY_POINT_FIELD_OBSERVER_VALIDATION"
POINT_FIELD_VALIDATION_CLAIM_CLASSIFICATION = "metadata_point_field_observer_validation_not_benchmark_claim"
POINT_FIELD_SURROGATE_FEATURE_NAMES = [
    "point_field_mean_knn_distance",
    "point_field_max_knn_distance",
    "point_field_density_proxy",
    "point_field_component_size",
    "point_field_component_share",
    "point_field_component_mean_density_proxy",
]


def squared_distance(left: list[float], right: list[float]) -> float:
    return sum((a - b) ** 2 for a, b in zip(left, right, strict=True))


def euclidean_distance(left: list[float], right: list[float]) -> float:
    return math.sqrt(squared_distance(left, right))


def manhattan_distance(left: list[float], right: list[float]) -> float:
    return sum(abs(a - b) for a, b in zip(left, right, strict=True))


def pairwise_distances(vectors: list[list[float]], *, metric: str = "euclidean") -> list[list[float]]:
    if metric == "euclidean":
        distance_fn = euclidean_distance
    elif metric == "manhattan":
        distance_fn = manhattan_distance
    else:
        raise ValueError(f"unsupported point-field metric: {metric}")
    return [[distance_fn(left, right) for right in vectors] for left in vectors]


def knn_indices(distance_matrix: list[list[float]], *, k: int) -> list[list[int]]:
    neighbors: list[list[int]] = []
    for index, distances in enumerate(distance_matrix):
        ordered = sorted((distance, other_index) for other_index, distance in enumerate(distances) if other_index != index)
        neighbors.append([other_index for _, other_index in ordered[:k]])
    return neighbors


def local_density_scores(distance_matrix: list[list[float]], neighbors: list[list[int]]) -> list[dict[str, float]]:
    scores = []
    for index, neighbor_indices in enumerate(neighbors):
        distances = [distance_matrix[index][neighbor] for neighbor in neighbor_indices]
        if not distances:
            scores.append({"mean_knn_distance": 0.0, "max_knn_distance": 0.0, "density_proxy": 0.0})
            continue
        mean_distance = sum(distances) / len(distances)
        max_distance = max(distances)
        scores.append(
            {
                "mean_knn_distance": mean_distance,
                "max_knn_distance": max_distance,
                "density_proxy": 1.0 / (mean_distance + 1e-9),
            }
        )
    return scores


def mutual_knn_edges(neighbors: list[list[int]]) -> list[tuple[int, int]]:
    neighbor_sets = [set(row) for row in neighbors]
    edges: list[tuple[int, int]] = []
    for left, row in enumerate(neighbors):
        for right in row:
            if left < right and left in neighbor_sets[right]:
                edges.append((left, right))
    return edges


def deterministic_shift_neighbors(point_count: int, *, k: int) -> list[list[int]]:
    if point_count <= 1:
        return [[] for _ in range(point_count)]
    effective_k = min(max(k, 1), point_count - 1)
    return [[(index + offset) % point_count for offset in range(1, effective_k + 1)] for index in range(point_count)]


def connected_components(point_count: int, edges: list[tuple[int, int]]) -> list[list[int]]:
    adjacency = [[] for _ in range(point_count)]
    for left, right in edges:
        adjacency[left].append(right)
        adjacency[right].append(left)
    seen: set[int] = set()
    components: list[list[int]] = []
    for start in range(point_count):
        if start in seen:
            continue
        queue: deque[int] = deque([start])
        seen.add(start)
        component: list[int] = []
        while queue:
            current = queue.popleft()
            component.append(current)
            for neighbor in adjacency[current]:
                if neighbor not in seen:
                    seen.add(neighbor)
                    queue.append(neighbor)
        components.append(sorted(component))
    return sorted(components, key=lambda item: (-len(item), item))


def label_entropy(labels: list[str]) -> float:
    if not labels:
        return 0.0
    counts = Counter(labels)
    total = len(labels)
    entropy = -sum((count / total) * math.log2(count / total) for count in counts.values())
    return 0.0 if abs(entropy) < 1e-12 else entropy


def component_summaries(components: list[list[int]], labels: list[str], densities: list[dict[str, float]]) -> list[dict[str, Any]]:
    summaries = []
    for component_index, component in enumerate(components):
        component_labels = [labels[index] for index in component]
        density_values = [densities[index]["density_proxy"] for index in component]
        majority_label, majority_count = Counter(component_labels).most_common(1)[0]
        summaries.append(
            {
                "component_id": f"component_{component_index}",
                "point_count": len(component),
                "label_entropy": label_entropy(component_labels),
                "majority_label": majority_label,
                "majority_label_share": majority_count / len(component),
                "mean_density_proxy": sum(density_values) / len(density_values) if density_values else 0.0,
            }
        )
    return summaries


def field_summary_from_neighbors(point_count: int, labels: list[str], distance_matrix: list[list[float]], neighbors: list[list[int]]) -> dict[str, Any]:
    densities = local_density_scores(distance_matrix, neighbors)
    edges = mutual_knn_edges(neighbors)
    components = connected_components(point_count, edges) if point_count else []
    largest_component = max((len(component) for component in components), default=0)
    return {
        "point_count": point_count,
        "edge_count": len(edges),
        "component_count": len(components),
        "largest_component_point_count": largest_component,
        "largest_component_share": largest_component / point_count if point_count else None,
        "density_quantiles": density_quantiles(densities),
        "mean_component_label_entropy": sum(row["label_entropy"] for row in component_summaries(components, labels, densities)) / len(components) if components else None,
    }


def component_lookup(components: list[list[int]], densities: list[dict[str, float]], point_count: int) -> dict[int, dict[str, float]]:
    lookup: dict[int, dict[str, float]] = {}
    for component in components:
        density_values = [densities[index]["density_proxy"] for index in component]
        mean_density = sum(density_values) / len(density_values) if density_values else 0.0
        for index in component:
            lookup[index] = {
                "component_size": float(len(component)),
                "component_share": len(component) / point_count if point_count else 0.0,
                "component_mean_density_proxy": mean_density,
            }
    return lookup


def fit_point_field_reference(train_rows: list[dict[str, Any]], *, k: int = 3) -> dict[str, Any]:
    """Fit train-only kNN graph, component densities, and column maxima to prevent test-batch leakage."""
    point_count = len(train_rows)
    if point_count == 0:
        return {
            "k": 0,
            "train_vectors": [],
            "train_densities": [],
            "train_components_by_point": {},
            "column_maxima": [0.0 for _ in POINT_FIELD_SURROGATE_FEATURE_NAMES],
            "train_feature_rows": [],
        }
    effective_k = min(max(k, 1), max(point_count - 1, 1))
    vectors = [feature_vector(row) for row in train_rows]
    distances = pairwise_distances(vectors)
    neighbors = knn_indices(distances, k=effective_k)
    densities = local_density_scores(distances, neighbors)
    components = connected_components(point_count, mutual_knn_edges(neighbors))
    components_by_point = component_lookup(components, densities, point_count)
    raw_rows: list[list[float]] = []
    for index, density in enumerate(densities):
        component = components_by_point.get(
            index,
            {
                "component_size": 1.0,
                "component_share": 1.0 / point_count,
                "component_mean_density_proxy": density["density_proxy"],
            },
        )
        raw_rows.append(
            [
                density["mean_knn_distance"],
                density["max_knn_distance"],
                density["density_proxy"],
                component["component_size"],
                component["component_share"],
                component["component_mean_density_proxy"],
            ]
        )
    maxima = [max(row[column] for row in raw_rows) for column in range(len(POINT_FIELD_SURROGATE_FEATURE_NAMES))]
    scaled_rows = [
        [0.0 if maxima[column] == 0.0 else value / maxima[column] for column, value in enumerate(row)]
        for row in raw_rows
    ]
    return {
        "k": effective_k,
        "train_vectors": vectors,
        "train_densities": densities,
        "train_components_by_point": components_by_point,
        "column_maxima": maxima,
        "train_feature_rows": scaled_rows,
    }


def transform_point_field_rows(query_rows: list[dict[str, Any]], reference: dict[str, Any]) -> list[list[float]]:
    """Project query/eval rows against the fitted train reference only (invariant to query batch size/order)."""
    if not query_rows:
        return []
    train_vectors: list[list[float]] = reference["train_vectors"]
    if not train_vectors:
        return [[0.0 for _ in POINT_FIELD_SURROGATE_FEATURE_NAMES] for _ in query_rows]
    effective_k = min(max(int(reference["k"]), 1), len(train_vectors))
    components_by_point: dict[int, dict[str, float]] = reference["train_components_by_point"]
    maxima: list[float] = reference["column_maxima"]
    output: list[list[float]] = []
    for row in query_rows:
        q_vec = feature_vector(row)
        ordered = sorted(
            (euclidean_distance(q_vec, t_vec), t_idx)
            for t_idx, t_vec in enumerate(train_vectors)
        )[:effective_k]
        dists = [dist for dist, _ in ordered]
        nearest_idx = ordered[0][1]
        mean_d = sum(dists) / len(dists)
        max_d = max(dists)
        density_proxy = 1.0 / (mean_d + 1e-9)
        component = components_by_point.get(
            nearest_idx,
            {
                "component_size": 1.0,
                "component_share": 1.0 / len(train_vectors),
                "component_mean_density_proxy": density_proxy,
            },
        )
        raw = [
            mean_d,
            max_d,
            density_proxy,
            component["component_size"],
            component["component_share"],
            component["component_mean_density_proxy"],
        ]
        output.append([0.0 if maxima[col] == 0.0 else val / maxima[col] for col, val in enumerate(raw)])
    return output


def point_field_surrogate_feature_vectors(rows: list[dict[str, Any]], *, k: int = 3) -> list[list[float]]:
    return fit_point_field_reference(rows, k=k)["train_feature_rows"]


def density_quantiles(densities: list[dict[str, float]]) -> dict[str, float | None]:
    values = sorted(row["density_proxy"] for row in densities)
    if not values:
        return {"q25": None, "q50": None, "q75": None}
    def at_fraction(fraction: float) -> float:
        return values[min(int(round((len(values) - 1) * fraction)), len(values) - 1)]
    return {"q25": at_fraction(0.25), "q50": at_fraction(0.5), "q75": at_fraction(0.75)}


def walk_for_prohibited_keys(value: Any, path: str = "") -> list[str]:
    findings: list[str] = []
    if isinstance(value, dict):
        for key, child in value.items():
            key_text = str(key)
            child_path = f"{path}.{key_text}" if path else key_text
            if key_text.lower() in PROHIBITED_DATASET_KEYS:
                findings.append(child_path)
            findings.extend(walk_for_prohibited_keys(child, child_path))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            findings.extend(walk_for_prohibited_keys(child, f"{path}[{index}]"))
    return findings


def build_point_field_report(dataset: dict[str, Any], *, k: int = 3) -> dict[str, Any]:
    dataset_validation = validate_signature_fidelity_dataset(dataset)
    rows = [row for row in dataset.get("rows", []) if isinstance(row, dict)]
    point_count = len(rows)
    effective_k = min(max(k, 1), max(point_count - 1, 1)) if point_count else 0
    vectors = [feature_vector(row) for row in rows]
    labels = [label_for_row(row) for row in rows]
    distances = pairwise_distances(vectors)
    neighbors = knn_indices(distances, k=effective_k) if point_count else []
    densities = local_density_scores(distances, neighbors)
    edges = mutual_knn_edges(neighbors)
    components = connected_components(point_count, edges) if point_count else []
    component_rows = component_summaries(components, labels, densities)
    largest_component = max((len(component) for component in components), default=0)
    metric_swap_distances = pairwise_distances(vectors, metric="manhattan") if point_count else []
    metric_swap_neighbors = knn_indices(metric_swap_distances, k=effective_k) if point_count else []
    randomized_neighbors = deterministic_shift_neighbors(point_count, k=effective_k)
    return {
        "schema_version": POINT_FIELD_SCHEMA_VERSION,
        "created_at": utc_timestamp(),
        "evidence_class": POINT_FIELD_EVIDENCE_CLASS,
        "claim_classification": POINT_FIELD_CLAIM_CLASSIFICATION,
        "source_dataset_schema_version": dataset.get("schema_version"),
        "source_dataset_claim_classification": dataset.get("claim_classification"),
        "source_dataset_id": dataset.get("dataset_id"),
        "dataset_validation_valid": bool(dataset_validation.get("valid")),
        "observer_frame": {
            "point_space": "signature_fidelity_metadata_feature_space",
            "metric": "euclidean_distance_over_numeric_metadata_features",
            "feature_names": NUMERIC_FEATURE_NAMES,
            "density_measure": "inverse_mean_knn_distance",
            "neighborhood_graph": "mutual_knn_graph",
            "k": effective_k,
            "raw_coordinates_rendered": False,
        },
        "field_summary": {
            "point_count": point_count,
            "edge_count": len(edges),
            "component_count": len(components),
            "largest_component_point_count": largest_component,
            "largest_component_share": largest_component / point_count if point_count else None,
            "density_quantiles": density_quantiles(densities),
            "label_distribution": {label: labels.count(label) for label in TARGET_LABELS},
            "components": component_rows,
        },
        "negative_controls": [
            {
                "control_id": "metric_swap_manhattan_distance",
                "status": "run",
                "purpose": "test whether point-field components are stable under a simple metric swap over the same metadata features",
                "summary": field_summary_from_neighbors(point_count, labels, metric_swap_distances, metric_swap_neighbors),
            },
            {
                "control_id": "deterministic_shift_neighborhoods",
                "status": "run",
                "purpose": "replace geometry-derived neighborhoods with deterministic index-shift neighborhoods while preserving point count and k",
                "summary": field_summary_from_neighbors(point_count, labels, distances, randomized_neighbors),
            },
        ],
        "limitations": [
            "metadata-only point-field diagnostic over OSTR-derived signature/fidelity rows; not activation point-cloud evidence",
            "density and component structure are candidate observer-frame signals, not mechanisms or true latent geometry",
            "current report does not run bootstrap stability or covariance-matched controls",
            "does not validate SNO, topology recovery, behavior alignment, H1, H2, steering, or production readiness",
        ],
    }


def validate_point_field_report(report: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    if report.get("schema_version") != POINT_FIELD_SCHEMA_VERSION:
        errors.append("invalid_schema_version")
    if report.get("evidence_class") != POINT_FIELD_EVIDENCE_CLASS:
        errors.append("invalid_evidence_class")
    if report.get("claim_classification") != POINT_FIELD_CLAIM_CLASSIFICATION:
        errors.append("invalid_claim_classification")
    if report.get("source_dataset_schema_version") != SIGNATURE_FIDELITY_DATASET_SCHEMA_VERSION:
        errors.append("invalid_source_dataset_schema_version")
    if report.get("source_dataset_claim_classification") != SIGNATURE_FIDELITY_DATASET_CLAIM_CLASSIFICATION:
        errors.append("invalid_source_dataset_claim_classification")
    if report.get("dataset_validation_valid") is not True:
        errors.append("source_dataset_validation_not_valid")
    raw_frame = report.get("observer_frame")
    frame = raw_frame if isinstance(raw_frame, dict) else {}
    if frame.get("raw_coordinates_rendered") is not False:
        errors.append("raw_coordinates_must_not_be_rendered")
    raw_summary = report.get("field_summary")
    summary = raw_summary if isinstance(raw_summary, dict) else {}
    if not isinstance(summary.get("components"), list):
        errors.append("missing_component_summaries")
    controls = report.get("negative_controls")
    control_ids = {control.get("control_id") for control in controls} if isinstance(controls, list) else set()
    if "metric_swap_manhattan_distance" not in control_ids:
        errors.append("missing_metric_swap_control")
    if "deterministic_shift_neighborhoods" not in control_ids:
        errors.append("missing_randomized_neighborhood_control")
    prohibited_keys = walk_for_prohibited_keys(report)
    combined = json.dumps(report, sort_keys=True).lower()
    prohibited_substrings = [text for text in PROHIBITED_RENDERED_SUBSTRINGS if text in combined]
    if prohibited_keys or prohibited_substrings:
        errors.append("prohibited_raw_payload_or_claim_marker_present")
    return {
        "schema_version": POINT_FIELD_VALIDATION_SCHEMA_VERSION,
        "evidence_class": POINT_FIELD_VALIDATION_EVIDENCE_CLASS,
        "claim_classification": POINT_FIELD_VALIDATION_CLAIM_CLASSIFICATION,
        "valid": not errors,
        "errors": sorted(set(errors)),
        "component_count": summary.get("component_count"),
        "point_count": summary.get("point_count"),
        "prohibited_key_paths": prohibited_keys,
        "prohibited_substrings_present": prohibited_substrings,
        "limitations": [
            "validates metadata-only point-field report shape and raw-payload exclusion only",
            "does not validate field stability, mechanism, topology recovery, benchmark evidence, or scientific claims",
        ],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build a metadata-only point-field observer report over signature/fidelity rows.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--k", type=int, default=3)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    repo_root = Path(args.repo_root).resolve()
    output = Path(args.output).resolve()
    assert_path_outside_repo(output, repo_root)
    report = build_point_field_report(load_json(Path(args.dataset).resolve()), k=int(args.k))
    write_json(output, report)
    validation = validate_point_field_report(report)
    print(json.dumps({"report": str(output), "validation": validation}, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


def validate_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate a metadata-only signature/fidelity point-field observer report.")
    parser.add_argument("--report", required=True, type=Path)
    report = load_json(Path(parser.parse_args(argv).report).resolve())
    validation = validate_point_field_report(report)
    print(json.dumps(validation, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
