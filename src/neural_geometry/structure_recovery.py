from __future__ import annotations

import math
import random
from typing import Any, Sequence

from neural_geometry.prompt_sets import PromptSet


def average_ranks(values: Sequence[float]) -> list[float]:
    indexed = sorted(enumerate(values), key=lambda item: item[1])
    ranks = [0.0] * len(values)
    cursor = 0
    while cursor < len(indexed):
        end = cursor + 1
        while end < len(indexed) and indexed[end][1] == indexed[cursor][1]:
            end += 1
        rank = (cursor + 1 + end) / 2.0
        for index in range(cursor, end):
            ranks[indexed[index][0]] = rank
        cursor = end
    return ranks


def pearson_correlation(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right) or len(left) < 2:
        raise ValueError("correlation requires equal-length sequences with at least two values")
    left_mean = sum(left) / len(left)
    right_mean = sum(right) / len(right)
    numerator = sum((a - left_mean) * (b - right_mean) for a, b in zip(left, right))
    left_var = sum((a - left_mean) ** 2 for a in left)
    right_var = sum((b - right_mean) ** 2 for b in right)
    denominator = math.sqrt(left_var * right_var)
    if denominator == 0.0:
        return 0.0
    return numerator / denominator


def spearman_correlation(left: Sequence[float], right: Sequence[float]) -> float:
    return pearson_correlation(average_ranks(left), average_ranks(right))


def pair_values_from_matrix(matrix: Sequence[Sequence[float]]) -> list[float]:
    return [float(matrix[left][right]) for left in range(len(matrix)) for right in range(left + 1, len(matrix))]


def cyclic_graph_distances(cycle_indices: Sequence[int], cycle_size: int) -> list[float]:
    distances: list[float] = []
    for left in range(len(cycle_indices)):
        for right in range(left + 1, len(cycle_indices)):
            raw_distance = abs(cycle_indices[left] - cycle_indices[right])
            distances.append(float(min(raw_distance, cycle_size - raw_distance)))
    return distances


def line_graph_distances(line_indices: Sequence[int]) -> list[float]:
    return [
        float(abs(line_indices[left] - line_indices[right]))
        for left in range(len(line_indices))
        for right in range(left + 1, len(line_indices))
    ]


def structure_graph_distances(structure_indices: Sequence[int], structure: dict[str, Any]) -> list[float]:
    structure_type = structure["type"]
    if structure_type == "cycle":
        return cyclic_graph_distances(structure_indices, int(structure["cycle_size"]))
    if structure_type == "line":
        return line_graph_distances(structure_indices)
    raise ValueError(f"unsupported structure type: {structure_type!r}")


def permutation_null(
    observed_distances: Sequence[float],
    structure_indices: Sequence[int],
    structure: dict[str, Any],
    permutations: int,
    seed: int,
) -> list[float]:
    rng = random.Random(seed)
    shuffled = list(structure_indices)
    null_scores: list[float] = []
    for _ in range(permutations):
        rng.shuffle(shuffled)
        null_scores.append(spearman_correlation(observed_distances, structure_graph_distances(shuffled, structure)))
    return null_scores


def score_distance_matrix(
    matrix: Sequence[Sequence[float]],
    structure_indices: Sequence[int],
    structure: dict[str, Any],
    permutations: int,
    seed: int,
) -> dict[str, Any]:
    observed_distances = pair_values_from_matrix(matrix)
    structure_distances = structure_graph_distances(structure_indices, structure)
    observed = spearman_correlation(observed_distances, structure_distances)
    null = permutation_null(observed_distances, structure_indices, structure, permutations, seed)
    null_mean = sum(null) / len(null) if null else 0.0
    null_std = math.sqrt(sum((value - null_mean) ** 2 for value in null) / len(null)) if null else 0.0
    percentile = sum(1 for value in null if value <= observed) / len(null) if null else 1.0
    p_upper = (sum(1 for value in null if value >= observed) + 1) / (len(null) + 1) if null else 1.0
    return {
        "observed_spearman": observed,
        "permutation_count": permutations,
        "permutation_seed": seed,
        "null_mean": null_mean,
        "null_std": null_std,
        "permutation_percentile": percentile,
        "p_upper": p_upper,
    }


def recovery_structure_indices(prompt_set: PromptSet) -> list[int]:
    if prompt_set.aggregation:
        if prompt_set.structure_unit_indices is None:
            raise ValueError(f"prompt set {prompt_set.prompt_set_id} has aggregation without structure-unit indices")
        return prompt_set.structure_unit_indices
    if prompt_set.structure_indices is None:
        raise ValueError(f"prompt set {prompt_set.prompt_set_id} does not define structure indices")
    return prompt_set.structure_indices


def recovery_unit_ids(prompt_set: PromptSet) -> list[str]:
    if prompt_set.aggregation:
        if prompt_set.structure_unit_ids is None:
            raise ValueError(f"prompt set {prompt_set.prompt_set_id} has aggregation without structure-unit IDs")
        return prompt_set.structure_unit_ids
    return prompt_set.prompt_ids


def recovery_unit_labels(prompt_set: PromptSet) -> list[str]:
    if prompt_set.aggregation:
        if prompt_set.structure_unit_labels is None:
            raise ValueError(f"prompt set {prompt_set.prompt_set_id} has aggregation without structure-unit labels")
        return prompt_set.structure_unit_labels
    return prompt_set.labels


def build_structure_recovery_report(
    *,
    run_id: str,
    created_at: str,
    model_id: str,
    model_revision: str,
    prompt_set: PromptSet,
    distance_layers: list[dict[str, Any]],
    permutations: int,
    seed: int,
    percentile_gate: float = 0.95,
) -> dict[str, Any]:
    if not prompt_set.structure or prompt_set.structure_indices is None:
        raise ValueError(f"prompt set {prompt_set.prompt_set_id} does not define a supported structure")
    structure_indices = recovery_structure_indices(prompt_set)
    unit_ids = recovery_unit_ids(prompt_set)
    unit_labels = recovery_unit_labels(prompt_set)
    layer_reports: list[dict[str, Any]] = []
    passed = False
    for layer in distance_layers:
        metric_reports: dict[str, Any] = {}
        for metric_name in ("cosine_distance", "euclidean_distance"):
            matrix_key = f"{metric_name}_matrix"
            score = score_distance_matrix(
                layer[matrix_key], structure_indices, prompt_set.structure, permutations=permutations, seed=seed
            )
            metric_passed = score["observed_spearman"] > 0.0 and score["permutation_percentile"] >= percentile_gate
            score["passed_exploratory_gate"] = metric_passed
            passed = passed or metric_passed
            metric_reports[metric_name] = score
        layer_reports.append(
            {
                "layer_index": layer["layer_index"],
                "state_shape": layer["state_shape"],
                "metrics": metric_reports,
            }
        )
    return {
        "schema_version": "sno.structure_recovery_report.v0",
        "run_id": run_id,
        "created_at": created_at,
        "evidence_class": "EXPLORATORY_STRUCTURE_RECOVERY_SMOKE",
        "model_id": model_id,
        "model_revision": model_revision,
        "prompt_set_id": prompt_set.prompt_set_id,
        "prompt_set_sha256": prompt_set.checksum,
        "prompt_ids": prompt_set.prompt_ids,
        "distance_unit_ids": unit_ids,
        "prompt_text_persisted": False,
        "concept_family": prompt_set.concept_family,
        "ground_truth_topology": prompt_set.ground_truth_topology,
        "structure": prompt_set.structure,
        "aggregation": prompt_set.aggregation,
        "prompt_structure_indices": prompt_set.structure_indices,
        "structure_indices": structure_indices,
        "cycle_indices": prompt_set.cycle_indices,
        "labels": unit_labels,
        "metric_definition": "Spearman correlation between pairwise hidden-state distances and known structure shortest-path distances",
        "null_model": f"uniform random permutation of {prompt_set.structure['index_field']} assignments",
        "exploratory_gate": {
            "name": "EXPLORATORY_STRUCTURE_RECOVERY_SMOKE",
            "passed": passed,
            "criterion": f"any selected layer/metric has observed_spearman > 0 and permutation_percentile >= {percentile_gate}",
            "percentile_gate": percentile_gate,
        },
        "layers": layer_reports,
        "limitations": [
            "structure recovery smoke report only; not a validated benchmark",
            "small public prompt fixture with high lexical/template overlap",
            "permutation null is label-order based and does not control for all linguistic confounds",
            "does not validate Projection Shadow, topology recovery, steering, H1, or H2 claims",
            *prompt_set.limitations,
        ],
    }
