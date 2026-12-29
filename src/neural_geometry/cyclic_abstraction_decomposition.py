from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from neural_geometry.cyclic_abstraction_competition import (
    candidate_abstractions,
    identity_control_map,
    pair_values,
    pearson_r,
)
from neural_geometry.cyclic_benchmark_gates import load_json, prompt_set_control_category, write_json
from neural_geometry.prompt_sets import PromptSet, load_prompt_set
from neural_geometry.smoke_gpt2 import assert_path_outside_repo, utc_timestamp


ABSTRACTION_DECOMPOSITION_SCHEMA_VERSION = "sno.cyclic_abstraction_decomposition_diagnostics.v0"
ABSTRACTION_DECOMPOSITION_EVIDENCE_CLASS = "STRUCTURAL_ABSTRACTION_TOMOGRAPHY_DIAGNOSTIC"
ABSTRACTION_DECOMPOSITION_CLAIM_CLASSIFICATION = "diagnostic_not_benchmark_claim"
RIDGE_EPSILON = 1.0e-6


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def variance(values: list[float]) -> float:
    if not values:
        return 0.0
    center = mean(values)
    return sum((value - center) ** 2 for value in values) / len(values)


def standard_deviation(values: list[float]) -> float:
    return math.sqrt(variance(values))


def standardize(values: list[float]) -> tuple[list[float], float, float]:
    center = mean(values)
    scale = standard_deviation(values)
    if scale == 0.0:
        return [0.0 for _ in values], center, scale
    return [(value - center) / scale for value in values], center, scale


def r_squared(actual: list[float], predicted: list[float]) -> float:
    if len(actual) != len(predicted) or len(actual) < 2:
        return 0.0
    center = mean(actual)
    total = sum((value - center) ** 2 for value in actual)
    if total == 0.0:
        return 0.0
    residual = sum((left - right) ** 2 for left, right in zip(actual, predicted, strict=True))
    return 1.0 - residual / total


def transpose(matrix: list[list[float]]) -> list[list[float]]:
    if not matrix:
        return []
    return [[row[index] for row in matrix] for index in range(len(matrix[0]))]


def matrix_vector_product(matrix: list[list[float]], vector: list[float]) -> list[float]:
    return [sum(value * coefficient for value, coefficient in zip(row, vector, strict=True)) for row in matrix]


def solve_linear_system(matrix: list[list[float]], vector: list[float]) -> list[float]:
    size = len(vector)
    augmented = [row[:] + [vector[index]] for index, row in enumerate(matrix)]
    for column in range(size):
        pivot = max(range(column, size), key=lambda row_index: abs(augmented[row_index][column]))
        if abs(augmented[pivot][column]) < 1.0e-12:
            continue
        augmented[column], augmented[pivot] = augmented[pivot], augmented[column]
        divisor = augmented[column][column]
        augmented[column] = [value / divisor for value in augmented[column]]
        for row_index in range(size):
            if row_index == column:
                continue
            factor = augmented[row_index][column]
            if factor == 0.0:
                continue
            augmented[row_index] = [
                value - factor * pivot_value
                for value, pivot_value in zip(augmented[row_index], augmented[column], strict=True)
            ]
    return [augmented[row_index][-1] for row_index in range(size)]


def ridge_coefficients(feature_rows: list[list[float]], target: list[float], *, ridge: float = RIDGE_EPSILON) -> list[float]:
    if not feature_rows:
        return []
    feature_count = len(feature_rows[0])
    transposed = transpose(feature_rows)
    gram = [
        [sum(left * right for left, right in zip(transposed[row], transposed[column], strict=True)) for column in range(feature_count)]
        for row in range(feature_count)
    ]
    for index in range(feature_count):
        gram[index][index] += ridge
    rhs = [sum(value * y for value, y in zip(column, target, strict=True)) for column in transposed]
    return solve_linear_system(gram, rhs)


def normalized_design(candidate_vectors: dict[str, list[float]]) -> tuple[list[str], list[list[float]]]:
    frame_ids: list[str] = []
    columns: list[list[float]] = []
    for frame_id, vector in sorted(candidate_vectors.items()):
        normalized, _, scale = standardize(vector)
        if scale == 0.0:
            continue
        frame_ids.append(frame_id)
        columns.append(normalized)
    rows = [[column[row_index] for column in columns] for row_index in range(len(columns[0]))] if columns else []
    return frame_ids, rows


def fit_frame_set(observed_vector: list[float], candidate_vectors: dict[str, list[float]], *, frame_ids: list[str] | None = None) -> dict[str, Any]:
    selected = {frame_id: candidate_vectors[frame_id] for frame_id in (frame_ids or sorted(candidate_vectors)) if frame_id in candidate_vectors}
    selected_frame_ids, feature_rows = normalized_design(selected)
    target, _, target_scale = standardize(observed_vector)
    if not selected_frame_ids or target_scale == 0.0:
        return {"frame_ids": selected_frame_ids, "coefficients": {}, "predicted": [0.0 for _ in observed_vector], "r2": 0.0}
    coefficients = ridge_coefficients(feature_rows, target)
    predicted = matrix_vector_product(feature_rows, coefficients)
    return {
        "frame_ids": selected_frame_ids,
        "coefficients": dict(zip(selected_frame_ids, coefficients, strict=True)),
        "predicted": predicted,
        "r2": r_squared(target, predicted),
    }


def cross_validated_r2(observed_vector: list[float], candidate_vectors: dict[str, list[float]], *, folds: int = 5) -> float:
    frame_ids, feature_rows = normalized_design(candidate_vectors)
    if not frame_ids or len(observed_vector) < 4:
        return 0.0
    fold_count = min(folds, len(observed_vector))
    predictions: list[float | None] = [None for _ in observed_vector]
    for fold in range(fold_count):
        train_indices = [index for index in range(len(observed_vector)) if index % fold_count != fold]
        test_indices = [index for index in range(len(observed_vector)) if index % fold_count == fold]
        train_target_raw = [observed_vector[index] for index in train_indices]
        train_target, target_center, target_scale = standardize(train_target_raw)
        if target_scale == 0.0:
            continue
        train_columns: list[list[float]] = []
        test_columns: list[list[float]] = []
        for column_index in range(len(frame_ids)):
            train_column_raw = [feature_rows[index][column_index] for index in train_indices]
            column_center = mean(train_column_raw)
            column_scale = standard_deviation(train_column_raw)
            if column_scale == 0.0:
                train_column = [0.0 for _ in train_indices]
                test_column = [0.0 for _ in test_indices]
            else:
                train_column = [(value - column_center) / column_scale for value in train_column_raw]
                test_column = [(feature_rows[index][column_index] - column_center) / column_scale for index in test_indices]
            train_columns.append(train_column)
            test_columns.append(test_column)
        train_rows = [[column[row_index] for column in train_columns] for row_index in range(len(train_indices))]
        test_rows = [[column[row_index] for column in test_columns] for row_index in range(len(test_indices))]
        coefficients = ridge_coefficients(train_rows, train_target)
        test_predicted_z = matrix_vector_product(test_rows, coefficients)
        for output_index, prediction_z in zip(test_indices, test_predicted_z, strict=True):
            predictions[output_index] = target_center + prediction_z * target_scale
    filled_predictions = [prediction if prediction is not None else mean(observed_vector) for prediction in predictions]
    return r_squared(observed_vector, filled_predictions)


def candidate_collinearity(candidate_vectors: dict[str, list[float]]) -> dict[str, Any]:
    pairs: list[dict[str, Any]] = []
    frame_ids = sorted(candidate_vectors)
    for left_index, left_id in enumerate(frame_ids):
        for right_id in frame_ids[left_index + 1 :]:
            correlation = pearson_r(candidate_vectors[left_id], candidate_vectors[right_id])
            pairs.append({"left_frame": left_id, "right_frame": right_id, "pearson_r": correlation, "abs_pearson_r": abs(correlation)})
    max_pair = max(pairs, key=lambda pair: float(pair["abs_pearson_r"])) if pairs else None
    return {"max_abs_pair": max_pair, "pairs": sorted(pairs, key=lambda pair: (str(pair["left_frame"]), str(pair["right_frame"]))) }


def single_frame_fits(observed_vector: list[float], candidate_vectors: dict[str, list[float]]) -> list[dict[str, Any]]:
    fits: list[dict[str, Any]] = []
    for frame_id in sorted(candidate_vectors):
        fit = fit_frame_set(observed_vector, candidate_vectors, frame_ids=[frame_id])
        fits.append({"frame_id": frame_id, "r2": fit["r2"], "pearson_r": pearson_r(observed_vector, candidate_vectors[frame_id])})
    return fits


def leave_one_frame_out_deltas(observed_vector: list[float], candidate_vectors: dict[str, list[float]], *, full_r2: float) -> dict[str, float]:
    deltas: dict[str, float] = {}
    for frame_id in sorted(candidate_vectors):
        remaining = [candidate_id for candidate_id in sorted(candidate_vectors) if candidate_id != frame_id]
        reduced = fit_frame_set(observed_vector, candidate_vectors, frame_ids=remaining)
        deltas[frame_id] = max(0.0, full_r2 - float(reduced["r2"]))
    return deltas


def contribution_shares(deltas: dict[str, float], *, full_r2: float) -> dict[str, float]:
    unexplained = max(0.0, 1.0 - full_r2)
    positive = {frame_id: max(0.0, delta) for frame_id, delta in deltas.items()}
    unique_explained = sum(positive.values())
    shared_explained = max(0.0, full_r2 - unique_explained)
    denominator = unique_explained + shared_explained + unexplained
    if denominator == 0.0:
        return {
            **{frame_id: 0.0 for frame_id in sorted(deltas)},
            "shared_collinear_explained": 0.0,
            "unexplained_residual": 0.0,
        }
    shares = {frame_id: positive[frame_id] / denominator for frame_id in sorted(positive)}
    shares["shared_collinear_explained"] = shared_explained / denominator
    shares["unexplained_residual"] = unexplained / denominator
    return shares


def residual_after_best_single_frame(observed_vector: list[float], candidate_vectors: dict[str, list[float]], *, best_frame: str) -> dict[str, Any] | None:
    if best_frame not in candidate_vectors:
        return None
    best_fit = fit_frame_set(observed_vector, candidate_vectors, frame_ids=[best_frame])
    observed_z, _, scale = standardize(observed_vector)
    if scale == 0.0:
        return None
    residual = [actual - predicted for actual, predicted in zip(observed_z, best_fit["predicted"], strict=True)]
    remaining = {frame_id: vector for frame_id, vector in candidate_vectors.items() if frame_id != best_frame}
    if not remaining:
        return None
    fits = single_frame_fits(residual, remaining)
    best_residual = max(fits, key=lambda item: float(item["r2"]))
    return {"removed_frame": best_frame, "best_residual_frame": best_residual["frame_id"], "best_residual_r2": best_residual["r2"], "residual_frame_fits": fits}


def cycle_delta_after_identity_and_line(observed_vector: list[float], candidate_vectors: dict[str, list[float]]) -> float | None:
    if (
        "cycle_distance" not in candidate_vectors
        or "identity_control_geometry" not in candidate_vectors
        or "line_distance" not in candidate_vectors
    ):
        return None
    base_frames = ["identity_control_geometry", "line_distance"]
    base = fit_frame_set(observed_vector, candidate_vectors, frame_ids=base_frames)
    plus_cycle = fit_frame_set(observed_vector, candidate_vectors, frame_ids=base_frames + ["cycle_distance"])
    return max(0.0, float(plus_cycle["r2"]) - float(base["r2"]))


def layer_metric_decomposition(*, layer_summary: dict[str, Any], metric: str, candidate_vectors: dict[str, list[float]]) -> dict[str, Any]:
    observed_matrix = layer_summary[f"{metric}_matrix"]
    if not isinstance(observed_matrix, list):
        raise ValueError(f"{metric}_matrix must be a matrix")
    observed_vector = pair_values(observed_matrix)
    single_fits = single_frame_fits(observed_vector, candidate_vectors)
    best_single = max(single_fits, key=lambda item: float(item["r2"])) if single_fits else {"frame_id": None, "r2": 0.0}
    full_fit = fit_frame_set(observed_vector, candidate_vectors)
    full_r2 = float(full_fit["r2"])
    deltas = leave_one_frame_out_deltas(observed_vector, candidate_vectors, full_r2=full_r2)
    return {
        "layer_index": int(layer_summary["layer_index"]),
        "metric": metric,
        "frame_count": len(full_fit["frame_ids"]),
        "full_r2": full_r2,
        "cross_validated_r2": cross_validated_r2(observed_vector, candidate_vectors),
        "best_single_frame": best_single["frame_id"],
        "best_single_frame_r2": best_single["r2"],
        "standardized_coefficients": dict(sorted(full_fit["coefficients"].items())),
        "leave_one_frame_out_delta_r2": dict(sorted(deltas.items())),
        "contribution_shares": contribution_shares(deltas, full_r2=full_r2),
        "cycle_delta_r2_after_identity_and_line": cycle_delta_after_identity_and_line(observed_vector, candidate_vectors),
        "residual_after_best_single_frame": residual_after_best_single_frame(observed_vector, candidate_vectors, best_frame=str(best_single["frame_id"])),
        "single_frame_fits": single_fits,
        "candidate_collinearity": candidate_collinearity(candidate_vectors),
    }


def candidate_vectors_for_layer_metric(
    *,
    prompt_set: PromptSet,
    layer_index: int,
    metric: str,
    identity_summaries: list[dict[str, Any]] | None,
) -> dict[str, list[float]]:
    vectors = {frame_id: pair_values(matrix) for frame_id, matrix in candidate_abstractions(prompt_set).items()}
    if identity_summaries:
        for summary in identity_summaries:
            if int(summary["layer_index"]) != layer_index:
                continue
            identity_matrix = summary.get(f"{metric}_matrix")
            if isinstance(identity_matrix, list):
                vectors["identity_control_geometry"] = pair_values(identity_matrix)
                break
    return vectors


def family_decomposition_report(
    *,
    prompt_item: dict[str, Any],
    prompt_set: PromptSet,
    metric_bundle: dict[str, Any],
    identity_by_positive: dict[str, str],
) -> dict[str, Any]:
    prompt_set_id = str(prompt_item["prompt_set_id"])
    summaries = metric_bundle["distance_summaries_by_prompt_set"][prompt_set_id]
    identity_id = identity_by_positive.get(prompt_set_id)
    identity_summaries = metric_bundle["distance_summaries_by_prompt_set"].get(identity_id) if identity_id else None
    decompositions: list[dict[str, Any]] = []
    for summary in summaries:
        layer_index = int(summary["layer_index"])
        for metric in ("cosine_distance", "euclidean_distance"):
            vectors = candidate_vectors_for_layer_metric(
                prompt_set=prompt_set,
                layer_index=layer_index,
                metric=metric,
                identity_summaries=identity_summaries,
            )
            decompositions.append(layer_metric_decomposition(layer_summary=summary, metric=metric, candidate_vectors=vectors))
    best = max(decompositions, key=lambda item: float(item["full_r2"]))
    return {
        "prompt_set_id": prompt_set_id,
        "control_category": prompt_set_control_category(prompt_item),
        "concept_family": prompt_item.get("concept_family"),
        "ground_truth_topology": prompt_item.get("ground_truth_topology"),
        "dominant_frame": best["best_single_frame"],
        "best_layer_metric": {"layer_index": best["layer_index"], "metric": best["metric"], "full_r2": best["full_r2"]},
        "best_layer_contribution_shares": best["contribution_shares"],
        "best_layer_cycle_delta_r2_after_identity_and_line": best["cycle_delta_r2_after_identity_and_line"],
        "layer_metric_decompositions": sorted(decompositions, key=lambda item: (int(item["layer_index"]), str(item["metric"]))),
    }


def build_abstraction_decomposition_diagnostics(
    *, execution_plan: dict[str, Any], metric_bundle: dict[str, Any], repo_root: Path
) -> dict[str, Any]:
    identity_by_positive = identity_control_map(execution_plan, repo_root=repo_root)
    prompt_items = [item for item in execution_plan.get("prompt_sets", []) if isinstance(item, dict)]
    positive_items = [item for item in prompt_items if prompt_set_control_category(item) == "positive_control"]
    families = [
        family_decomposition_report(
            prompt_item=item,
            prompt_set=load_prompt_set(repo_root, str(item["prompt_set_id"])),
            metric_bundle=metric_bundle,
            identity_by_positive=identity_by_positive,
        )
        for item in sorted(positive_items, key=lambda value: str(value["prompt_set_id"]))
        if str(item["prompt_set_id"]) in metric_bundle.get("distance_summaries_by_prompt_set", {})
    ]
    dominant_counts: dict[str, int] = {}
    for family in families:
        dominant = str(family["dominant_frame"])
        dominant_counts[dominant] = dominant_counts.get(dominant, 0) + 1
    return {
        "schema_version": ABSTRACTION_DECOMPOSITION_SCHEMA_VERSION,
        "created_at": utc_timestamp(),
        "benchmark_id": metric_bundle["benchmark_id"],
        "evidence_class": ABSTRACTION_DECOMPOSITION_EVIDENCE_CLASS,
        "claim_classification": ABSTRACTION_DECOMPOSITION_CLAIM_CLASSIFICATION,
        "diagnostic_name": "structural_abstraction_tomography",
        "model_ref": metric_bundle.get("model_ref"),
        "frame_policy": metric_bundle.get("frame_policy"),
        "family_count": len(families),
        "dominant_frame_counts": dict(sorted(dominant_counts.items())),
        "families": families,
        "limitations": [
            "diagnostic observer-frame decomposition only; does not alter G3, G4, or G5 gate outcomes",
            "linear decomposition reports compatibility with candidate structural frames, not causal mechanism proof",
            "pairwise distances are dependent observations; cross-validation and deltas are diagnostic, not formal inference",
            "candidate frame collinearity can redistribute coefficients and delta-r2 shares across abstraction labels",
            "report excludes raw distance matrices, prompt text, logits, activations, hidden states, and model outputs",
            "does not validate SNO, H1, H2, topology recovery, behavior alignment, or steering claims",
        ],
    }


def run_diagnostics(args: argparse.Namespace) -> Path:
    repo_root = Path(args.repo_root).resolve()
    output = Path(args.output).resolve()
    assert_path_outside_repo(output, repo_root)
    report = build_abstraction_decomposition_diagnostics(
        execution_plan=load_json(Path(args.execution_plan).resolve()),
        metric_bundle=load_json(Path(args.metric_bundle).resolve()),
        repo_root=repo_root,
    )
    write_json(output, report)
    print(json.dumps({"diagnostics": str(output), "family_count": report["family_count"], "valid": True}, indent=2, sort_keys=True))
    return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build structural-abstraction tomography diagnostic report for cyclic benchmark payloads.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--execution-plan", required=True, type=Path)
    parser.add_argument("--metric-bundle", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser


def main(argv: list[str] | None = None) -> None:
    run_diagnostics(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
