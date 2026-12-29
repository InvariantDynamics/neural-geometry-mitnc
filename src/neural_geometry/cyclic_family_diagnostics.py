from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from neural_geometry.cyclic_benchmark_gates import (
    evaluate_control_expectations,
    evaluate_statistical_validity,
    evaluate_topology_validity,
    load_json,
    write_json,
)
from neural_geometry.prompt_sets import PromptSet, load_prompt_set
from neural_geometry.smoke_gpt2 import assert_path_outside_repo, distance_unit_metadata, structure_neighbor_pairs, utc_timestamp


DIAGNOSTIC_SCHEMA_VERSION = "sno.cyclic_family_diagnostics.v0"
DIAGNOSTIC_EVIDENCE_CLASS = "CYCLIC_FAMILY_DIAGNOSTIC"
DIAGNOSTIC_CLAIM_CLASSIFICATION = "diagnostic_not_benchmark_claim"
COMPASS_FULL_WORDS = {
    "n": "north",
    "ne": "northeast",
    "e": "east",
    "se": "southeast",
    "s": "south",
    "sw": "southwest",
    "w": "west",
    "nw": "northwest",
}


def prompt_set_payload(prompt_set: PromptSet) -> dict[str, Any]:
    payload = json.loads(prompt_set.path.read_text())
    if not isinstance(payload, dict):
        raise ValueError(f"expected prompt-set object at {prompt_set.path}")
    return payload


def mean(values: list[float]) -> float:
    if not values:
        return 0.0
    return sum(values) / len(values)


def median(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2.0


def label_words(label: str) -> list[str]:
    return [part for part in label.replace("_", " ").replace("-", " ").split() if part]


def prompt_word_count(text: str) -> int:
    return len([part for part in text.replace(".", " ").replace(",", " ").split() if part])


def is_abbreviation(label: str) -> bool:
    compact = label.replace("_", "").replace("-", "")
    return compact.isupper() and 1 <= len(compact) <= 3 and any(character.isalpha() for character in compact)


def is_numeric_label(label: str) -> bool:
    return label.isdigit() or (label.startswith("r") and label[1:].isdigit())


def has_abbreviation_fullword_mismatch(labels: list[str], prompts: list[str]) -> bool:
    prompt_surface = "\n".join(prompts).lower()
    for label in labels:
        compact = label.replace("_", "").replace("-", "").lower()
        full_word = COMPASS_FULL_WORDS.get(compact)
        if full_word and full_word in prompt_surface:
            return True
    return False


def surface_profile(prompt_set: PromptSet) -> dict[str, Any]:
    labels = prompt_set.structure_unit_labels or prompt_set.labels
    prompt_counts = [prompt_word_count(text) for text in prompt_set.prompt_texts]
    label_word_counts = [len(label_words(label)) for label in labels]
    lower_labels = [label.lower() for label in labels]
    lower_prompts = [text.lower() for text in prompt_set.prompt_texts]
    return {
        "prompt_count": len(prompt_set.prompt_ids),
        "distance_unit_count": len(labels),
        "template_count_estimate": len(prompt_set.prompt_ids) // len(labels) if labels else len(prompt_set.prompt_ids),
        "prompt_word_count_min": min(prompt_counts) if prompt_counts else 0,
        "prompt_word_count_mean": mean([float(value) for value in prompt_counts]),
        "prompt_word_count_max": max(prompt_counts) if prompt_counts else 0,
        "single_word_label_count": sum(1 for count in label_word_counts if count == 1),
        "multi_token_label_count": sum(1 for count in label_word_counts if count > 1),
        "abbreviation_label_count": sum(1 for label in labels if is_abbreviation(label)),
        "numeric_label_count": sum(1 for label in labels if is_numeric_label(label)),
        "abbreviation_fullword_mismatch": has_abbreviation_fullword_mismatch(labels, prompt_set.prompt_texts),
        "contains_sharp_surface": any("sharp" in label for label in lower_labels)
        or any("sharp" in text for text in lower_prompts),
    }


def cosine_euclidean_disagree(layer_results: list[dict[str, Any]]) -> bool:
    for result in layer_results:
        cosine_positive = float(result["cosine_margin"]) > 0.0
        euclidean_positive = float(result["euclidean_margin"]) > 0.0
        if cosine_positive != euclidean_positive:
            return True
    return False


def diagnostic_flags(
    *,
    family: dict[str, Any],
    profile: dict[str, Any],
    topology_summary: dict[str, Any] | None,
) -> list[str]:
    flags: list[str] = []
    category = family["control_category"]
    if category == "positive_control" and not family["passed_neighbor_separation"]:
        flags.append("positive_cycle_failed")
    if category == "shuffled_negative_control" and family["passed_neighbor_separation"]:
        flags.append("shuffled_control_passed")
    if category == "identity_negative_control" and family["passed_neighbor_separation"]:
        flags.append("identity_control_passed")
    if float(family["cluster_effect"]) <= 0.0:
        flags.append("nonpositive_cluster_effect")
    if cosine_euclidean_disagree(family["layer_results"]):
        flags.append("cosine_euclidean_disagreement")
    if profile["multi_token_label_count"] > 0:
        flags.append("multi_token_label_surface")
    if profile["abbreviation_fullword_mismatch"]:
        flags.append("abbreviation_fullword_mismatch")
    if profile["numeric_label_count"] > 0:
        flags.append("numeric_label_surface")
    if profile["contains_sharp_surface"]:
        flags.append("sharp_suffix_repetition")
    if topology_summary is not None and not topology_summary["passed_any_topology_signature"]:
        flags.append("topology_signature_failed")
    return sorted(set(flags))


def compact_layer_results(layer_results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "layer_index": int(result["layer_index"]),
            "cosine_margin": float(result["cosine_margin"]),
            "euclidean_margin": float(result["euclidean_margin"]),
            "passed": bool(result["passed"]),
        }
        for result in layer_results
    ]


def compact_topology_summary(topology_summary: dict[str, Any] | None) -> dict[str, Any] | None:
    if topology_summary is None:
        return None
    expected_total = int(topology_summary["expected_edge_total"])
    best_overlap = int(topology_summary["best_expected_edge_overlap"])
    return {
        "passed_any_topology_signature": bool(topology_summary["passed_any_topology_signature"]),
        "best_expected_edge_overlap": best_overlap,
        "expected_edge_total": expected_total,
        "declared_edge_recall_at_k": best_overlap / expected_total if expected_total else 0.0,
    }


def expected_degree_sequence(structure_type: str, node_count: int) -> list[int]:
    if structure_type == "cycle":
        return [2] * node_count
    if structure_type == "line":
        if node_count <= 1:
            return [0] * node_count
        return [1, 1, *([2] * (node_count - 2))]
    raise ValueError(f"unsupported topology signature type: {structure_type!r}")


def degree_sequence_l1_error(actual: list[int], expected: list[int]) -> int:
    return sum(abs(left - right) for left, right in zip(sorted(actual), sorted(expected), strict=True))


def best_topology_signature_result(topology_summary: dict[str, Any] | None) -> dict[str, Any] | None:
    if topology_summary is None:
        return None
    layer_results = topology_summary.get("layer_results")
    if not isinstance(layer_results, list) or not layer_results:
        return None

    def sort_key(result: dict[str, Any]) -> tuple[int, int, int, int]:
        degree_sequence = [int(value) for value in result.get("degree_sequence", [])]
        expected = expected_degree_sequence(str(result["structure_type"]), int(result["node_count"]))
        return (
            int(bool(result["passed_topology_signature"])),
            int(result["expected_edge_overlap"]),
            int(bool(result["connected"])),
            -degree_sequence_l1_error(degree_sequence, expected),
        )

    return max(layer_results, key=sort_key)


def g5_decomposition(
    *,
    topology_summary: dict[str, Any] | None,
    topology_rank: dict[str, Any],
) -> dict[str, Any]:
    rank = topology_rank["best_layer_metric_topology_rank"]
    best_signature = best_topology_signature_result(topology_summary)
    if best_signature is None:
        return {
            "edge_rank_recovery": rank,
            "thresholded_adjacency_recovery": None,
            "cycle_consistency": None,
            "exact_graph_signature": None,
            "interpretation": "no topology summary available; G5 decomposition is incomplete",
        }

    expected_total = int(best_signature["expected_edge_total"])
    overlap = int(best_signature["expected_edge_overlap"])
    false_positive_count = max(0, expected_total - overlap)
    structure_type = str(best_signature["structure_type"])
    node_count = int(best_signature["node_count"])
    actual_degrees = [int(value) for value in best_signature["degree_sequence"]]
    expected_degrees = expected_degree_sequence(structure_type, node_count)
    degree_l1 = degree_sequence_l1_error(actual_degrees, expected_degrees)
    degree_matches = sum(
        1 for actual, expected in zip(sorted(actual_degrees), sorted(expected_degrees), strict=True) if actual == expected
    )
    shape_passed = bool(best_signature["connected"]) and degree_l1 == 0
    exact_passed = bool(best_signature["passed_topology_signature"])

    return {
        "edge_rank_recovery": {
            "layer_index": int(rank["layer_index"]),
            "metric": str(rank["metric"]),
            "adjacency_auc": float(rank["adjacency_auc"]),
            "recall_at_edge_count": float(rank["recall_at_edge_count"]),
            "recall_at_2x_edge_count": float(rank["recall_at_2x_edge_count"]),
            "recall_at_3x_edge_count": float(rank["recall_at_3x_edge_count"]),
            "mean_declared_edge_percentile_rank": float(rank["mean_declared_edge_percentile_rank"]),
        },
        "thresholded_adjacency_recovery": {
            "layer_index": int(best_signature["layer_index"]),
            "metric": str(best_signature["metric"]),
            "edge_budget": expected_total,
            "declared_edge_overlap": overlap,
            "declared_edge_total": expected_total,
            "precision_at_edge_budget": overlap / expected_total if expected_total else 0.0,
            "recall_at_edge_budget": overlap / expected_total if expected_total else 0.0,
            "false_positive_edge_count": false_positive_count,
        },
        "cycle_consistency": {
            "structure_type": structure_type,
            "node_count": node_count,
            "connected": bool(best_signature["connected"]),
            "degree_sequence": actual_degrees,
            "expected_degree_sequence": expected_degrees,
            "degree_l1_error": degree_l1,
            "degree_match_fraction": degree_matches / node_count if node_count else 0.0,
            "shape_passed_without_edge_identity": shape_passed,
        },
        "exact_graph_signature": {
            "passed": exact_passed,
            "requires_shape_and_declared_edge_identity": True,
            "declared_edge_overlap": overlap,
            "declared_edge_total": expected_total,
        },
        "interpretation": (
            "exact topology recovered"
            if exact_passed
            else "partial G5 components may be present, but exact graph-signature topology remains failed"
        ),
    }


def sorted_matrix_edges(matrix: list[list[float]]) -> list[tuple[float, int, int]]:
    edges: list[tuple[float, int, int]] = []
    for left in range(len(matrix)):
        for right in range(left + 1, len(matrix)):
            edges.append((float(matrix[left][right]), left, right))
    return sorted(edges)


def structural_graph_distance(prompt_set: PromptSet, left: int, right: int) -> int | None:
    units = distance_unit_metadata(prompt_set)
    if units.structure_indices is None:
        return None
    left_index = int(units.structure_indices[left])
    right_index = int(units.structure_indices[right])
    delta = abs(left_index - right_index)
    if prompt_set.structure and prompt_set.structure["type"] == "cycle":
        unit_count = len(units.structure_indices)
        return min(delta, unit_count - delta)
    if prompt_set.structure and prompt_set.structure["type"] == "line":
        return delta
    return None


def structure_index_pair(prompt_set: PromptSet, left: int, right: int) -> dict[str, int | None]:
    units = distance_unit_metadata(prompt_set)
    if units.structure_indices is None:
        return {"left_structure_index": None, "right_structure_index": None}
    return {
        "left_structure_index": int(units.structure_indices[left]),
        "right_structure_index": int(units.structure_indices[right]),
    }


def adjacency_auc(declared_distances: list[float], nondeclared_distances: list[float]) -> float:
    if not declared_distances or not nondeclared_distances:
        return 0.0
    wins = 0.0
    for declared_distance in declared_distances:
        for nondeclared_distance in nondeclared_distances:
            if declared_distance < nondeclared_distance:
                wins += 1.0
            elif declared_distance == nondeclared_distance:
                wins += 0.5
    return wins / (len(declared_distances) * len(nondeclared_distances))


def recall_at_rank(declared_ranks: list[int], rank_cutoff: int) -> float:
    if not declared_ranks:
        return 0.0
    return sum(1 for rank in declared_ranks if rank <= rank_cutoff) / len(declared_ranks)


def false_positive_edge_profile(
    *,
    ranked_edges: list[tuple[float, int, int]],
    declared_edges: set[tuple[int, int]],
    prompt_set: PromptSet,
    edge_budget: int,
    report_limit: int = 8,
) -> dict[str, Any]:
    nearest_nondeclared = [
        (rank, left, right)
        for rank, (_, left, right) in enumerate(ranked_edges, start=1)
        if tuple(sorted((left, right))) not in declared_edges
    ]
    structural_distance_counts: dict[str, int] = {}
    for _, left, right in nearest_nondeclared[:edge_budget]:
        distance = structural_graph_distance(prompt_set, left, right)
        key = "unknown" if distance is None else str(distance)
        structural_distance_counts[key] = structural_distance_counts.get(key, 0) + 1

    return {
        "edge_budget": edge_budget,
        "reported_edge_count": min(report_limit, len(nearest_nondeclared)),
        "nearest_non_declared_structural_distance_counts": dict(sorted(structural_distance_counts.items())),
        "nearest_non_declared_edges": [
            {
                "rank": rank,
                "left_distance_unit_index": left,
                "right_distance_unit_index": right,
                **structure_index_pair(prompt_set, left, right),
                "structural_graph_distance": structural_graph_distance(prompt_set, left, right),
            }
            for rank, left, right in nearest_nondeclared[:report_limit]
        ],
    }


def topology_rank_result(layer_summary: dict[str, Any], prompt_set: PromptSet, metric_name: str) -> dict[str, Any]:
    matrix_key = f"{metric_name}_matrix"
    matrix = layer_summary[matrix_key]
    if not isinstance(matrix, list):
        raise ValueError(f"{matrix_key} must be a matrix")
    ranked_edges = sorted_matrix_edges(matrix)
    total_edge_count = len(ranked_edges)
    declared_edges: set[tuple[int, int]] = {
        (min(int(left), int(right)), max(int(left), int(right))) for left, right in structure_neighbor_pairs(prompt_set)
    }
    edge_count = len(declared_edges)
    distance_by_edge = {tuple(sorted((left, right))): distance for distance, left, right in ranked_edges}
    rank_by_edge = {tuple(sorted((left, right))): rank for rank, (_, left, right) in enumerate(ranked_edges, start=1)}
    declared_ranks = [rank_by_edge[edge] for edge in sorted(declared_edges)]
    declared_percentiles = [rank / total_edge_count for rank in declared_ranks]
    nondeclared_distances = [distance for edge, distance in distance_by_edge.items() if edge not in declared_edges]
    declared_distances = [distance_by_edge[edge] for edge in sorted(declared_edges)]
    declared_edge_rank_summary = {
        "edge_count": edge_count,
        "total_edge_count": total_edge_count,
        "recall_at_edge_count": recall_at_rank(declared_ranks, edge_count),
        "recall_at_2x_edge_count": recall_at_rank(declared_ranks, min(total_edge_count, edge_count * 2)),
        "recall_at_3x_edge_count": recall_at_rank(declared_ranks, min(total_edge_count, edge_count * 3)),
        "mean_declared_edge_percentile_rank": mean(declared_percentiles),
        "median_declared_edge_percentile_rank": median(declared_percentiles),
        "max_declared_edge_percentile_rank": max(declared_percentiles) if declared_percentiles else 0.0,
    }
    return {
        "layer_index": int(layer_summary["layer_index"]),
        "metric": metric_name,
        "adjacency_auc": adjacency_auc(declared_distances, nondeclared_distances),
        "declared_edge_rank_summary": declared_edge_rank_summary,
        "false_positive_edge_profile": false_positive_edge_profile(
            ranked_edges=ranked_edges,
            declared_edges=declared_edges,
            prompt_set=prompt_set,
            edge_budget=edge_count,
        ),
    }


def topology_rank_sort_key(result: dict[str, Any]) -> tuple[float, float, float, float, float]:
    summary = result["declared_edge_rank_summary"]
    return (
        float(result["adjacency_auc"]),
        float(summary["recall_at_3x_edge_count"]),
        float(summary["recall_at_2x_edge_count"]),
        float(summary["recall_at_edge_count"]),
        -float(summary["mean_declared_edge_percentile_rank"]),
    )


def prompt_set_topology_rank_diagnostic(layer_summaries: list[dict[str, Any]], prompt_set: PromptSet) -> dict[str, Any]:
    layer_metric_results = [
        topology_rank_result(layer_summary, prompt_set, metric_name)
        for layer_summary in layer_summaries
        for metric_name in ("cosine_distance", "euclidean_distance")
    ]
    best = max(layer_metric_results, key=topology_rank_sort_key)
    best_summary = best["declared_edge_rank_summary"]
    return {
        "declared_edge_rank_summary": best_summary,
        "adjacency_auc": float(best["adjacency_auc"]),
        "false_positive_edge_profile": best["false_positive_edge_profile"],
        "best_layer_metric_topology_rank": {
            "layer_index": int(best["layer_index"]),
            "metric": str(best["metric"]),
            "adjacency_auc": float(best["adjacency_auc"]),
            "recall_at_edge_count": float(best_summary["recall_at_edge_count"]),
            "recall_at_2x_edge_count": float(best_summary["recall_at_2x_edge_count"]),
            "recall_at_3x_edge_count": float(best_summary["recall_at_3x_edge_count"]),
            "mean_declared_edge_percentile_rank": float(best_summary["mean_declared_edge_percentile_rank"]),
        },
    }


def family_diagnostic(
    *,
    family: dict[str, Any],
    prompt_item: dict[str, Any],
    prompt_set: PromptSet,
    topology_summary: dict[str, Any] | None,
    layer_summaries: list[dict[str, Any]],
) -> dict[str, Any]:
    payload = prompt_set_payload(prompt_set)
    profile = surface_profile(prompt_set)
    compact_topology = compact_topology_summary(topology_summary)
    topology_rank = prompt_set_topology_rank_diagnostic(layer_summaries, prompt_set)
    topology_decomposition = g5_decomposition(topology_summary=topology_summary, topology_rank=topology_rank)
    return {
        "prompt_set_id": family["prompt_set_id"],
        "role": family["role"],
        "control_category": family["control_category"],
        "control_of": payload.get("control_of"),
        "control_type": payload.get("control_type"),
        "concept_family": prompt_item.get("concept_family"),
        "ground_truth_topology": prompt_item.get("ground_truth_topology"),
        "structure_type": prompt_item.get("structure_type"),
        "aggregation_method": prompt_set.aggregation.get("method") if prompt_set.aggregation else None,
        "passed_g3_neighbor_separation": bool(family["passed_neighbor_separation"]),
        "cluster_effect": float(family["cluster_effect"]),
        "best_cosine_margin": float(family["best_cosine_margin"]),
        "best_euclidean_margin": float(family["best_euclidean_margin"]),
        "layer_results": compact_layer_results(family["layer_results"]),
        "surface_profile": profile,
        "topology_diagnostic": compact_topology,
        "declared_edge_rank_summary": topology_rank["declared_edge_rank_summary"],
        "adjacency_auc": topology_rank["adjacency_auc"],
        "false_positive_edge_profile": topology_rank["false_positive_edge_profile"],
        "best_layer_metric_topology_rank": topology_rank["best_layer_metric_topology_rank"],
        "g5_decomposition": topology_decomposition,
        "diagnostic_flags": diagnostic_flags(family=family, profile=profile, topology_summary=topology_summary),
    }


def pair_diagnostics(families: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_id = {family["prompt_set_id"]: family for family in families}
    pairs: list[dict[str, Any]] = []
    for control in families:
        control_of = control.get("control_of")
        if not control_of or control_of not in by_id:
            continue
        positive = by_id[control_of]
        if positive["control_category"] != "positive_control":
            continue
        delta = float(positive["cluster_effect"]) - float(control["cluster_effect"])
        flags: list[str] = []
        if not positive["passed_g3_neighbor_separation"]:
            flags.append("positive_failed")
        if control["passed_g3_neighbor_separation"]:
            flags.append("control_passed")
        if delta <= 0.0:
            flags.append("effect_delta_nonpositive")
        pairs.append(
            {
                "positive_prompt_set_id": positive["prompt_set_id"],
                "control_prompt_set_id": control["prompt_set_id"],
                "positive_passed_g3": positive["passed_g3_neighbor_separation"],
                "control_failed_g3": not control["passed_g3_neighbor_separation"],
                "cluster_effect_delta": delta,
                "diagnostic_flags": sorted(flags),
            }
        )
    return sorted(pairs, key=lambda item: item["positive_prompt_set_id"])


def build_family_diagnostics(
    *, execution_plan: dict[str, Any], metric_bundle: dict[str, Any], repo_root: Path
) -> dict[str, Any]:
    control_evaluation = evaluate_control_expectations(execution_plan, metric_bundle, repo_root=repo_root)
    statistical_evaluation = evaluate_statistical_validity(control_evaluation)
    topology_evaluation = evaluate_topology_validity(execution_plan, metric_bundle, repo_root=repo_root)
    summaries_by_prompt_set = metric_bundle["distance_summaries_by_prompt_set"]
    prompt_items = {
        str(item["prompt_set_id"]): item for item in execution_plan.get("prompt_sets", []) if isinstance(item, dict)
    }
    topology_by_id = {summary["prompt_set_id"]: summary for summary in topology_evaluation["prompt_results"]}
    families = [
        family_diagnostic(
            family=family,
            prompt_item=prompt_items[str(family["prompt_set_id"])],
            prompt_set=load_prompt_set(repo_root, str(family["prompt_set_id"])),
            topology_summary=topology_by_id.get(str(family["prompt_set_id"])),
            layer_summaries=summaries_by_prompt_set[str(family["prompt_set_id"])],
        )
        for family in control_evaluation["prompt_results"]
    ]
    return {
        "schema_version": DIAGNOSTIC_SCHEMA_VERSION,
        "created_at": utc_timestamp(),
        "benchmark_id": metric_bundle["benchmark_id"],
        "evidence_class": DIAGNOSTIC_EVIDENCE_CLASS,
        "claim_classification": DIAGNOSTIC_CLAIM_CLASSIFICATION,
        "model_ref": metric_bundle.get("model_ref"),
        "frame_policy": metric_bundle.get("frame_policy"),
        "gate_snapshot": {
            "g3_passed": bool(control_evaluation["passed"]),
            "g3_positive_passed": control_evaluation["positive_passed"],
            "g3_positive_total": control_evaluation["positive_total"],
            "g3_shuffled_negative_failed": control_evaluation["shuffled_negative_failed"],
            "g3_shuffled_negative_total": control_evaluation["shuffled_negative_total"],
            "g3_identity_negative_failed": control_evaluation["identity_negative_failed"],
            "g3_identity_negative_total": control_evaluation["identity_negative_total"],
            "g4_passed": bool(statistical_evaluation["passed"]),
            "g4_observed_effect": statistical_evaluation["observed_effect"],
            "g4_p_upper": statistical_evaluation["p_upper"],
            "g5_passed": bool(topology_evaluation["passed"]),
            "g5_positive_cycle_passed": topology_evaluation["positive_cycle_passed"],
            "g5_positive_cycle_total": topology_evaluation["positive_cycle_total"],
            "g5_shuffled_topology_failed": topology_evaluation["shuffled_topology_failed"],
            "g5_shuffled_topology_total": topology_evaluation["shuffled_topology_total"],
            "g5_identity_topology_failed": topology_evaluation["identity_topology_failed"],
            "g5_identity_topology_total": topology_evaluation["identity_topology_total"],
        },
        "family_count": len(families),
        "families": families,
        "pair_diagnostics": pair_diagnostics(families),
        "limitations": [
            "diagnostic observer report only; does not alter G3, G4, or G5 gate outcomes",
            "does not validate SNO, H1, H2, topology recovery, behavior alignment, or steering claims",
            "surface diagnostics use committed prompt metadata and coarse text features, not private prompts or model-token logs",
            "topology-rank diagnostics expose partial adjacency signal only; exact G5 topology remains claim-blocking",
            "G5 decomposition separates edge-rank, thresholded adjacency, shape consistency, and exact graph identity for diagnosis only",
            "model comparison requires comparable observer frames; hidden-state geometry, embeddings, and behavior outputs must not be conflated",
        ],
    }


def run_diagnostics(args: argparse.Namespace) -> Path:
    repo_root = Path(args.repo_root).resolve()
    output = Path(args.output).resolve()
    assert_path_outside_repo(output, repo_root)
    report = build_family_diagnostics(
        execution_plan=load_json(Path(args.execution_plan).resolve()),
        metric_bundle=load_json(Path(args.metric_bundle).resolve()),
        repo_root=repo_root,
    )
    write_json(output, report)
    print(json.dumps({"diagnostics": str(output), "family_count": report["family_count"], "valid": True}, indent=2, sort_keys=True))
    return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build diagnostic observer report for cyclic benchmark prompt families.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--execution-plan", required=True, type=Path)
    parser.add_argument("--metric-bundle", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser


def main(argv: list[str] | None = None) -> None:
    run_diagnostics(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
