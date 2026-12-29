from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file

from neural_geometry.cyclic_benchmark_gates import layer_separation_pass, load_json, prompt_set_control_category, write_json
from neural_geometry.cyclic_benchmark_runner import safe_key
from neural_geometry.cyclic_family_diagnostics import topology_rank_result, topology_rank_sort_key
from neural_geometry.prompt_sets import PromptSet, load_prompt_set
from neural_geometry.smoke_gpt2 import (
    assert_path_outside_repo,
    distance_unit_metadata,
    mean_for_pairs,
    non_neighbor_pairs,
    pairwise_distance_matrix,
    rounded_matrix,
    structure_neighbor_pairs,
    utc_timestamp,
)


RESIDUAL_DIAGNOSTIC_SCHEMA_VERSION = "sno.cyclic_identity_residual_diagnostics.v0"
RESIDUAL_DIAGNOSTIC_EVIDENCE_CLASS = "CYCLIC_IDENTITY_RESIDUAL_DIAGNOSTIC"
RESIDUAL_DIAGNOSTIC_CLAIM_CLASSIFICATION = "diagnostic_not_benchmark_claim"


def prompt_set_payload(prompt_set: PromptSet) -> dict[str, Any]:
    payload = json.loads(prompt_set.path.read_text())
    if not isinstance(payload, dict):
        raise ValueError(f"expected prompt-set object at {prompt_set.path}")
    return payload


def activation_tensor_key(prompt_set_id: str, layer_index: int) -> str:
    return f"{safe_key(prompt_set_id)}__layer_{layer_index}__distance_unit_final_token"


def compatible_distance_units(positive: PromptSet, identity: PromptSet) -> None:
    positive_units = distance_unit_metadata(positive)
    identity_units = distance_unit_metadata(identity)
    if positive_units.labels != identity_units.labels:
        raise ValueError(
            f"identity control {identity.prompt_set_id} labels do not match positive prompt set {positive.prompt_set_id}"
        )
    if positive_units.structure_indices != identity_units.structure_indices:
        raise ValueError(
            f"identity control {identity.prompt_set_id} structure indices do not match positive prompt set {positive.prompt_set_id}"
        )


def identity_control_items(execution_plan: dict[str, Any], *, repo_root: Path) -> list[dict[str, Any]]:
    prompt_items = [item for item in execution_plan.get("prompt_sets", []) if isinstance(item, dict)]
    by_id = {str(item["prompt_set_id"]): item for item in prompt_items}
    pairs: list[dict[str, Any]] = []
    for item in sorted(prompt_items, key=lambda value: str(value["prompt_set_id"])):
        if prompt_set_control_category(item) != "identity_negative_control":
            continue
        identity_prompt_set = load_prompt_set(repo_root, str(item["prompt_set_id"]))
        control_of = prompt_set_payload(identity_prompt_set).get("control_of")
        if not isinstance(control_of, str) or control_of not in by_id:
            raise ValueError(f"identity control {identity_prompt_set.prompt_set_id} must reference an in-plan control_of prompt set")
        positive_item = by_id[control_of]
        if prompt_set_control_category(positive_item) != "positive_control":
            raise ValueError(f"identity control {identity_prompt_set.prompt_set_id} control_of must reference a positive control")
        pairs.append({"positive_item": positive_item, "identity_item": item})
    return pairs


def layer_summary_from_vectors(*, vectors: torch.Tensor, prompt_set: PromptSet, layer_index: int) -> dict[str, Any]:
    vectors = vectors.detach().float().cpu()
    unit_count = int(vectors.shape[0])
    neighbor_pairs = structure_neighbor_pairs(prompt_set)
    other_pairs = non_neighbor_pairs(unit_count, neighbor_pairs)
    cosine = pairwise_distance_matrix(vectors, "cosine_distance")
    euclidean = pairwise_distance_matrix(vectors, "euclidean_distance")
    return {
        "layer_index": layer_index,
        "state_shape": list(vectors.shape),
        "source_state_shape": list(vectors.shape),
        "source_prompt_count": unit_count,
        "distance_unit_count": unit_count,
        "pair_count": unit_count * (unit_count - 1) // 2,
        "structure_neighbor_pair_count": len(neighbor_pairs),
        "non_neighbor_pair_count": len(other_pairs),
        "structure_neighbor_cosine_distance_mean": mean_for_pairs(cosine, neighbor_pairs),
        "non_neighbor_cosine_distance_mean": mean_for_pairs(cosine, other_pairs),
        "structure_neighbor_euclidean_distance_mean": mean_for_pairs(euclidean, neighbor_pairs),
        "non_neighbor_euclidean_distance_mean": mean_for_pairs(euclidean, other_pairs),
        "cosine_distance_matrix": rounded_matrix(cosine),
        "euclidean_distance_matrix": rounded_matrix(euclidean),
    }


def compact_rank_result(result: dict[str, Any]) -> dict[str, Any]:
    summary = result["declared_edge_rank_summary"]
    return {
        "layer_index": int(result["layer_index"]),
        "metric": str(result["metric"]),
        "adjacency_auc": float(result["adjacency_auc"]),
        "recall_at_edge_count": float(summary["recall_at_edge_count"]),
        "recall_at_2x_edge_count": float(summary["recall_at_2x_edge_count"]),
        "recall_at_3x_edge_count": float(summary["recall_at_3x_edge_count"]),
        "mean_declared_edge_percentile_rank": float(summary["mean_declared_edge_percentile_rank"]),
        "median_declared_edge_percentile_rank": float(summary["median_declared_edge_percentile_rank"]),
    }


def best_rank_for_summaries(layer_summaries: list[dict[str, Any]], prompt_set: PromptSet) -> dict[str, Any]:
    results = [
        topology_rank_result(layer_summary, prompt_set, metric_name)
        for layer_summary in layer_summaries
        for metric_name in ("cosine_distance", "euclidean_distance")
    ]
    return compact_rank_result(max(results, key=topology_rank_sort_key))


def layer_residual_diagnostic(
    *,
    positive_vectors: torch.Tensor,
    identity_vectors: torch.Tensor,
    positive_prompt_set: PromptSet,
    layer_index: int,
) -> dict[str, Any]:
    if list(positive_vectors.shape) != list(identity_vectors.shape):
        raise ValueError(
            f"positive and identity tensors must have matching shapes for {positive_prompt_set.prompt_set_id} layer {layer_index}"
        )
    residual_vectors = positive_vectors.detach().float().cpu() - identity_vectors.detach().float().cpu()
    summary = layer_summary_from_vectors(vectors=residual_vectors, prompt_set=positive_prompt_set, layer_index=layer_index)
    separation = layer_separation_pass(summary, positive_prompt_set)
    rank_results = [topology_rank_result(summary, positive_prompt_set, metric_name) for metric_name in ("cosine_distance", "euclidean_distance")]
    best_rank = compact_rank_result(max(rank_results, key=topology_rank_sort_key))
    return {
        "layer_index": layer_index,
        "residual_neighbor_separation_passed": bool(separation["passed"]),
        "residual_cosine_margin": float(separation["cosine_margin"]),
        "residual_euclidean_margin": float(separation["euclidean_margin"]),
        "best_residual_topology_rank": best_rank,
    }


def residual_cluster_effect(layer_results: list[dict[str, Any]]) -> float:
    if not layer_results:
        return 0.0
    values: list[float] = []
    for result in layer_results:
        values.append(float(result["residual_cosine_margin"]))
        values.append(float(result["residual_euclidean_margin"]))
    return sum(values) / len(values)


def identity_residual_pair_diagnostic(
    *,
    positive_item: dict[str, Any],
    identity_item: dict[str, Any],
    activation_tensors: dict[str, torch.Tensor],
    metric_bundle: dict[str, Any],
    repo_root: Path,
) -> dict[str, Any]:
    positive_id = str(positive_item["prompt_set_id"])
    identity_id = str(identity_item["prompt_set_id"])
    positive_prompt_set = load_prompt_set(repo_root, positive_id)
    identity_prompt_set = load_prompt_set(repo_root, identity_id)
    compatible_distance_units(positive_prompt_set, identity_prompt_set)

    layer_indices = [int(layer_index) for layer_index in metric_bundle.get("frame_policy", {}).get("layer_indices", [])]
    if not layer_indices:
        layer_indices = [int(summary["layer_index"]) for summary in metric_bundle["distance_summaries_by_prompt_set"][positive_id]]

    layer_results: list[dict[str, Any]] = []
    residual_summaries: list[dict[str, Any]] = []
    for layer_index in layer_indices:
        positive_key = activation_tensor_key(positive_id, layer_index)
        identity_key = activation_tensor_key(identity_id, layer_index)
        if positive_key not in activation_tensors:
            raise ValueError(f"activation tensor missing key: {positive_key}")
        if identity_key not in activation_tensors:
            raise ValueError(f"activation tensor missing key: {identity_key}")
        residual_vectors = activation_tensors[positive_key].detach().float().cpu() - activation_tensors[identity_key].detach().float().cpu()
        residual_summaries.append(
            layer_summary_from_vectors(vectors=residual_vectors, prompt_set=positive_prompt_set, layer_index=layer_index)
        )
        layer_results.append(
            layer_residual_diagnostic(
                positive_vectors=activation_tensors[positive_key],
                identity_vectors=activation_tensors[identity_key],
                positive_prompt_set=positive_prompt_set,
                layer_index=layer_index,
            )
        )

    positive_rank = best_rank_for_summaries(metric_bundle["distance_summaries_by_prompt_set"][positive_id], positive_prompt_set)
    identity_rank = best_rank_for_summaries(metric_bundle["distance_summaries_by_prompt_set"][identity_id], identity_prompt_set)
    residual_rank = best_rank_for_summaries(residual_summaries, positive_prompt_set)
    return {
        "positive_prompt_set_id": positive_id,
        "identity_control_prompt_set_id": identity_id,
        "unit_count": len(distance_unit_metadata(positive_prompt_set).unit_ids),
        "layer_count": len(layer_results),
        "residual_passed_any_neighbor_separation": any(result["residual_neighbor_separation_passed"] for result in layer_results),
        "residual_cluster_effect": residual_cluster_effect(layer_results),
        "positive_best_topology_rank": positive_rank,
        "identity_best_topology_rank": identity_rank,
        "residual_best_topology_rank": residual_rank,
        "residual_minus_positive_adjacency_auc": residual_rank["adjacency_auc"] - positive_rank["adjacency_auc"],
        "residual_minus_identity_adjacency_auc": residual_rank["adjacency_auc"] - identity_rank["adjacency_auc"],
        "layer_results": layer_results,
        "interpretation": (
            "identity residual improves adjacency ranking over the identity-control frame"
            if residual_rank["adjacency_auc"] > identity_rank["adjacency_auc"]
            else "identity residual does not improve adjacency ranking over the identity-control frame"
        ),
    }


def build_identity_residual_diagnostics(
    *,
    execution_plan: dict[str, Any],
    metric_bundle: dict[str, Any],
    activation_path: Path,
    repo_root: Path,
) -> dict[str, Any]:
    activation_tensors = load_file(str(activation_path))
    pairs = identity_control_items(execution_plan, repo_root=repo_root)
    pair_reports = [
        identity_residual_pair_diagnostic(
            positive_item=pair["positive_item"],
            identity_item=pair["identity_item"],
            activation_tensors=activation_tensors,
            metric_bundle=metric_bundle,
            repo_root=repo_root,
        )
        for pair in pairs
    ]
    improved_over_identity = sum(1 for report in pair_reports if report["residual_minus_identity_adjacency_auc"] > 0.0)
    return {
        "schema_version": RESIDUAL_DIAGNOSTIC_SCHEMA_VERSION,
        "created_at": utc_timestamp(),
        "benchmark_id": metric_bundle["benchmark_id"],
        "evidence_class": RESIDUAL_DIAGNOSTIC_EVIDENCE_CLASS,
        "claim_classification": RESIDUAL_DIAGNOSTIC_CLAIM_CLASSIFICATION,
        "model_ref": metric_bundle.get("model_ref"),
        "frame_policy": metric_bundle.get("frame_policy"),
        "identity_pair_count": len(pair_reports),
        "identity_pairs_improved_over_identity_count": improved_over_identity,
        "identity_pairs": pair_reports,
        "limitations": [
            "diagnostic observer report only; does not alter G3, G4, or G5 gate outcomes",
            "identity residuals subtract matched identity-control distance-unit vectors from positive-control vectors to probe relation-specific geometry",
            "residual improvement is not topology validation unless controls, splits, and claim gates are updated and passed",
            "report excludes raw activation vectors, distance matrices, prompt text, logits, and model outputs",
            "does not validate SNO, H1, H2, topology recovery, behavior alignment, or steering claims",
        ],
    }


def run_diagnostics(args: argparse.Namespace) -> Path:
    repo_root = Path(args.repo_root).resolve()
    output = Path(args.output).resolve()
    assert_path_outside_repo(output, repo_root)
    report = build_identity_residual_diagnostics(
        execution_plan=load_json(Path(args.execution_plan).resolve()),
        metric_bundle=load_json(Path(args.metric_bundle).resolve()),
        activation_path=Path(args.activations).resolve(),
        repo_root=repo_root,
    )
    write_json(output, report)
    print(
        json.dumps(
            {
                "diagnostics": str(output),
                "identity_pair_count": report["identity_pair_count"],
                "identity_pairs_improved_over_identity_count": report["identity_pairs_improved_over_identity_count"],
                "valid": True,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build identity-residual diagnostic report for cyclic benchmark payloads.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--execution-plan", required=True, type=Path)
    parser.add_argument("--metric-bundle", required=True, type=Path)
    parser.add_argument("--activations", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser


def main(argv: list[str] | None = None) -> None:
    run_diagnostics(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
