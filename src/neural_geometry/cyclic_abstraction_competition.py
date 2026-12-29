from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from neural_geometry.cyclic_benchmark_gates import load_json, prompt_set_control_category, write_json
from neural_geometry.cyclic_family_diagnostics import sorted_matrix_edges
from neural_geometry.prompt_sets import PromptSet, load_prompt_set
from neural_geometry.smoke_gpt2 import assert_path_outside_repo, distance_unit_metadata, structure_neighbor_pairs, utc_timestamp


ABSTRACTION_DIAGNOSTIC_SCHEMA_VERSION = "sno.cyclic_abstraction_competition_diagnostics.v0"
ABSTRACTION_DIAGNOSTIC_EVIDENCE_CLASS = "CYCLIC_ABSTRACTION_COMPETITION_DIAGNOSTIC"
ABSTRACTION_DIAGNOSTIC_CLAIM_CLASSIFICATION = "diagnostic_not_benchmark_claim"


MONTH_SEASONS = {
    "December": "winter",
    "January": "winter",
    "February": "winter",
    "March": "spring",
    "April": "spring",
    "May": "spring",
    "June": "summer",
    "July": "summer",
    "August": "summer",
    "September": "autumn",
    "October": "autumn",
    "November": "autumn",
}
MONTH_QUARTERS = {
    "January": "q1",
    "February": "q1",
    "March": "q1",
    "April": "q2",
    "May": "q2",
    "June": "q2",
    "July": "q3",
    "August": "q3",
    "September": "q3",
    "October": "q4",
    "November": "q4",
    "December": "q4",
}
WEEKDAY_WORKWEEK = {
    "Monday": "workweek",
    "Tuesday": "workweek",
    "Wednesday": "workweek",
    "Thursday": "workweek",
    "Friday": "workweek",
    "Saturday": "weekend",
    "Sunday": "weekend",
}


def mean(values: list[float]) -> float:
    if not values:
        return 0.0
    return sum(values) / len(values)


def pair_values(matrix: list[list[float]]) -> list[float]:
    return [float(matrix[left][right]) for left in range(len(matrix)) for right in range(left + 1, len(matrix))]


def pearson_r(left_values: list[float], right_values: list[float]) -> float:
    if len(left_values) != len(right_values) or len(left_values) < 2:
        return 0.0
    left_mean = mean(left_values)
    right_mean = mean(right_values)
    left_centered = [value - left_mean for value in left_values]
    right_centered = [value - right_mean for value in right_values]
    numerator = sum(left * right for left, right in zip(left_centered, right_centered, strict=True))
    left_norm = math.sqrt(sum(value * value for value in left_centered))
    right_norm = math.sqrt(sum(value * value for value in right_centered))
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return numerator / (left_norm * right_norm)


def fit_score_from_r(correlation: float) -> float:
    return (correlation + 1.0) / 2.0


def labels_for_units(prompt_set: PromptSet) -> list[str]:
    return prompt_set.structure_unit_labels or prompt_set.labels


def structure_indices_for_units(prompt_set: PromptSet) -> list[int]:
    units = distance_unit_metadata(prompt_set)
    if units.structure_indices is None:
        return list(range(len(units.unit_ids)))
    return [int(value) for value in units.structure_indices]


def distance_matrix_from_indices(indices: list[int], *, mode: str) -> list[list[float]]:
    count = len(indices)
    matrix = [[0.0 for _ in range(count)] for _ in range(count)]
    for left in range(count):
        for right in range(left + 1, count):
            delta = abs(indices[left] - indices[right])
            if mode == "cycle":
                distance = min(delta, count - delta)
            elif mode == "line":
                distance = delta
            else:
                raise ValueError(f"unsupported index distance mode: {mode!r}")
            matrix[left][right] = float(distance)
            matrix[right][left] = float(distance)
    return matrix


def cluster_distance_matrix(labels: list[str], group_by_label: dict[str, str]) -> list[list[float]] | None:
    if any(label not in group_by_label for label in labels):
        return None
    count = len(labels)
    matrix = [[0.0 for _ in range(count)] for _ in range(count)]
    for left in range(count):
        for right in range(left + 1, count):
            distance = 0.0 if group_by_label[labels[left]] == group_by_label[labels[right]] else 1.0
            matrix[left][right] = distance
            matrix[right][left] = distance
    return matrix


def candidate_abstractions(prompt_set: PromptSet) -> dict[str, list[list[float]]]:
    labels = labels_for_units(prompt_set)
    indices = structure_indices_for_units(prompt_set)
    candidates = {
        "cycle_distance": distance_matrix_from_indices(indices, mode="cycle"),
        "line_distance": distance_matrix_from_indices(indices, mode="line"),
    }
    season = cluster_distance_matrix(labels, MONTH_SEASONS)
    if season is not None:
        candidates["season_cluster"] = season
    quarter = cluster_distance_matrix(labels, MONTH_QUARTERS)
    if quarter is not None:
        candidates["quarter_cluster"] = quarter
    workweek = cluster_distance_matrix(labels, WEEKDAY_WORKWEEK)
    if workweek is not None:
        candidates["workweek_weekend_cluster"] = workweek
    return candidates


def fit_result(*, abstraction_id: str, activation_matrix: list[list[float]], abstraction_matrix: list[list[float]], layer_index: int, metric: str) -> dict[str, Any]:
    correlation = pearson_r(pair_values(activation_matrix), pair_values(abstraction_matrix))
    return {
        "abstraction_id": abstraction_id,
        "layer_index": layer_index,
        "metric": metric,
        "pearson_r": correlation,
        "fit_score": fit_score_from_r(correlation),
    }


def best_fit_for_abstraction(layer_summaries: list[dict[str, Any]], abstraction_id: str, abstraction_matrix: list[list[float]]) -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    for layer_summary in layer_summaries:
        layer_index = int(layer_summary["layer_index"])
        for metric in ("cosine_distance", "euclidean_distance"):
            matrix = layer_summary[f"{metric}_matrix"]
            if not isinstance(matrix, list):
                raise ValueError(f"{metric}_matrix must be a matrix")
            results.append(
                fit_result(
                    abstraction_id=abstraction_id,
                    activation_matrix=matrix,
                    abstraction_matrix=abstraction_matrix,
                    layer_index=layer_index,
                    metric=metric,
                )
            )
    return max(results, key=lambda result: float(result["fit_score"]))


def best_identity_geometry_fit(
    *,
    positive_summaries: list[dict[str, Any]],
    identity_summaries: list[dict[str, Any]],
) -> dict[str, Any] | None:
    by_identity = {(int(summary["layer_index"]), metric): summary[f"{metric}_matrix"] for summary in identity_summaries for metric in ("cosine_distance", "euclidean_distance")}
    results: list[dict[str, Any]] = []
    for positive_summary in positive_summaries:
        layer_index = int(positive_summary["layer_index"])
        for metric in ("cosine_distance", "euclidean_distance"):
            identity_matrix = by_identity.get((layer_index, metric))
            if identity_matrix is None:
                continue
            positive_matrix = positive_summary[f"{metric}_matrix"]
            if not isinstance(positive_matrix, list) or not isinstance(identity_matrix, list):
                raise ValueError("identity and positive distance matrices must be lists")
            results.append(
                fit_result(
                    abstraction_id="identity_control_geometry",
                    activation_matrix=positive_matrix,
                    abstraction_matrix=identity_matrix,
                    layer_index=layer_index,
                    metric=metric,
                )
            )
    return max(results, key=lambda result: float(result["fit_score"])) if results else None


def prompt_set_payload(prompt_set: PromptSet) -> dict[str, Any]:
    payload = json.loads(prompt_set.path.read_text())
    if not isinstance(payload, dict):
        raise ValueError(f"expected prompt-set object at {prompt_set.path}")
    return payload


def identity_control_map(execution_plan: dict[str, Any], *, repo_root: Path) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for item in execution_plan.get("prompt_sets", []):
        if not isinstance(item, dict) or prompt_set_control_category(item) != "identity_negative_control":
            continue
        prompt_set = load_prompt_set(repo_root, str(item["prompt_set_id"]))
        control_of = prompt_set_payload(prompt_set).get("control_of")
        if isinstance(control_of, str):
            mapping[control_of] = prompt_set.prompt_set_id
    return mapping


def wraparound_edge_rank(layer_summaries: list[dict[str, Any]], prompt_set: PromptSet) -> dict[str, Any] | None:
    if not prompt_set.structure or prompt_set.structure.get("type") != "cycle":
        return None
    indices = structure_indices_for_units(prompt_set)
    if not indices:
        return None
    positions = {structure_index: position for position, structure_index in enumerate(indices)}
    first = min(indices)
    last = max(indices)
    edge = tuple(sorted((positions[first], positions[last])))
    candidates: list[dict[str, Any]] = []
    for layer_summary in layer_summaries:
        for metric in ("cosine_distance", "euclidean_distance"):
            matrix = layer_summary[f"{metric}_matrix"]
            if not isinstance(matrix, list):
                raise ValueError(f"{metric}_matrix must be a matrix")
            ranked_edges = sorted_matrix_edges(matrix)
            total = len(ranked_edges)
            for rank, (_, left, right) in enumerate(ranked_edges, start=1):
                if tuple(sorted((left, right))) == edge:
                    candidates.append(
                        {
                            "layer_index": int(layer_summary["layer_index"]),
                            "metric": metric,
                            "rank": rank,
                            "percentile_rank": rank / total if total else 0.0,
                        }
                    )
                    break
    return min(candidates, key=lambda item: float(item["percentile_rank"])) if candidates else None


def family_competition_report(
    *,
    prompt_item: dict[str, Any],
    prompt_set: PromptSet,
    metric_bundle: dict[str, Any],
    identity_by_positive: dict[str, str],
) -> dict[str, Any]:
    prompt_set_id = str(prompt_item["prompt_set_id"])
    summaries = metric_bundle["distance_summaries_by_prompt_set"][prompt_set_id]
    abstraction_fits = [
        best_fit_for_abstraction(summaries, abstraction_id, abstraction_matrix)
        for abstraction_id, abstraction_matrix in candidate_abstractions(prompt_set).items()
    ]
    identity_id = identity_by_positive.get(prompt_set_id)
    if identity_id and identity_id in metric_bundle["distance_summaries_by_prompt_set"]:
        identity_fit = best_identity_geometry_fit(
            positive_summaries=summaries,
            identity_summaries=metric_bundle["distance_summaries_by_prompt_set"][identity_id],
        )
        if identity_fit is not None:
            abstraction_fits.append(identity_fit)
    best = max(abstraction_fits, key=lambda result: float(result["fit_score"]))
    return {
        "prompt_set_id": prompt_set_id,
        "control_category": prompt_set_control_category(prompt_item),
        "concept_family": prompt_item.get("concept_family"),
        "ground_truth_topology": prompt_item.get("ground_truth_topology"),
        "best_abstraction": best["abstraction_id"],
        "best_fit_score": best["fit_score"],
        "best_fit_pearson_r": best["pearson_r"],
        "abstraction_fits": sorted(abstraction_fits, key=lambda result: str(result["abstraction_id"])),
        "wraparound_edge_rank": wraparound_edge_rank(summaries, prompt_set),
    }


def build_abstraction_competition_diagnostics(
    *, execution_plan: dict[str, Any], metric_bundle: dict[str, Any], repo_root: Path
) -> dict[str, Any]:
    identity_by_positive = identity_control_map(execution_plan, repo_root=repo_root)
    prompt_items = [item for item in execution_plan.get("prompt_sets", []) if isinstance(item, dict)]
    positive_items = [item for item in prompt_items if prompt_set_control_category(item) == "positive_control"]
    families = [
        family_competition_report(
            prompt_item=item,
            prompt_set=load_prompt_set(repo_root, str(item["prompt_set_id"])),
            metric_bundle=metric_bundle,
            identity_by_positive=identity_by_positive,
        )
        for item in sorted(positive_items, key=lambda value: str(value["prompt_set_id"]))
        if str(item["prompt_set_id"]) in metric_bundle.get("distance_summaries_by_prompt_set", {})
    ]
    counts: dict[str, int] = {}
    for family in families:
        abstraction_id = str(family["best_abstraction"])
        counts[abstraction_id] = counts.get(abstraction_id, 0) + 1
    return {
        "schema_version": ABSTRACTION_DIAGNOSTIC_SCHEMA_VERSION,
        "created_at": utc_timestamp(),
        "benchmark_id": metric_bundle["benchmark_id"],
        "evidence_class": ABSTRACTION_DIAGNOSTIC_EVIDENCE_CLASS,
        "claim_classification": ABSTRACTION_DIAGNOSTIC_CLAIM_CLASSIFICATION,
        "model_ref": metric_bundle.get("model_ref"),
        "frame_policy": metric_bundle.get("frame_policy"),
        "family_count": len(families),
        "best_abstraction_counts": dict(sorted(counts.items())),
        "families": families,
        "limitations": [
            "diagnostic observer report only; does not alter G3, G4, or G5 gate outcomes",
            "candidate abstraction fits are scalar correlations against hand-authored public structural hypotheses",
            "best abstraction is a model-selection diagnostic, not proof of causal mechanism or topology recovery",
            "report excludes raw distance matrices, prompt text, logits, activations, hidden states, and model outputs",
            "does not validate SNO, H1, H2, topology recovery, behavior alignment, or steering claims",
        ],
    }


def run_diagnostics(args: argparse.Namespace) -> Path:
    repo_root = Path(args.repo_root).resolve()
    output = Path(args.output).resolve()
    assert_path_outside_repo(output, repo_root)
    report = build_abstraction_competition_diagnostics(
        execution_plan=load_json(Path(args.execution_plan).resolve()),
        metric_bundle=load_json(Path(args.metric_bundle).resolve()),
        repo_root=repo_root,
    )
    write_json(output, report)
    print(json.dumps({"diagnostics": str(output), "family_count": report["family_count"], "valid": True}, indent=2, sort_keys=True))
    return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build abstraction-competition diagnostic report for cyclic benchmark payloads.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--execution-plan", required=True, type=Path)
    parser.add_argument("--metric-bundle", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser


def main(argv: list[str] | None = None) -> None:
    run_diagnostics(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
