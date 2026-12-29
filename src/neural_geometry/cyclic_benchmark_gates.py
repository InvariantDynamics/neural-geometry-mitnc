from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
from typing import Any

from neural_geometry.benchmark_contracts import (
    GATE_REPORT_COMPUTED_CLAIM_CLASSIFICATION,
    GATE_REPORT_COMPUTED_EVIDENCE_CLASS,
    GATE_REPORT_SCHEMA_VERSION,
    validate_benchmark_contract_collection,
    validate_benchmark_contract_path,
    validate_gate_report,
)
from neural_geometry.prompt_sets import PromptSet, load_prompt_set
from neural_geometry.smoke_gpt2 import assert_path_outside_repo, non_neighbor_pairs, structure_neighbor_pairs, utc_timestamp


METRIC_FAMILIES = {
    "local_geometry_distortion",
    "observer_metric_error",
    "projection_shadow",
    "structural_observability",
}
G4_EXACT_PERMUTATION_ALPHA = 0.05


def load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object at {path}")
    return payload


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def mean_matrix_pairs(matrix: list[list[float]], pairs: list[tuple[int, int]]) -> float:
    return sum(float(matrix[left][right]) for left, right in pairs) / len(pairs)


def mean(values: list[float]) -> float:
    if not values:
        raise ValueError("mean requires at least one value")
    return sum(values) / len(values)


def separation_margins(layer_summary: dict[str, Any], prompt_set: PromptSet | None) -> tuple[float, float]:
    if prompt_set is None or "cosine_distance_matrix" not in layer_summary or "euclidean_distance_matrix" not in layer_summary:
        return (
            float(layer_summary["non_neighbor_cosine_distance_mean"])
            - float(layer_summary["structure_neighbor_cosine_distance_mean"]),
            float(layer_summary["non_neighbor_euclidean_distance_mean"])
            - float(layer_summary["structure_neighbor_euclidean_distance_mean"]),
        )
    cosine_matrix = layer_summary["cosine_distance_matrix"]
    euclidean_matrix = layer_summary["euclidean_distance_matrix"]
    if not isinstance(cosine_matrix, list) or not isinstance(euclidean_matrix, list):
        raise ValueError("distance matrices must be lists when recomputing structural margins")
    neighbor_pairs = structure_neighbor_pairs(prompt_set)
    other_pairs = non_neighbor_pairs(len(cosine_matrix), neighbor_pairs)
    cosine_margin = mean_matrix_pairs(cosine_matrix, other_pairs) - mean_matrix_pairs(cosine_matrix, neighbor_pairs)
    euclidean_margin = mean_matrix_pairs(euclidean_matrix, other_pairs) - mean_matrix_pairs(euclidean_matrix, neighbor_pairs)
    return cosine_margin, euclidean_margin


def layer_separation_pass(layer_summary: dict[str, Any], prompt_set: PromptSet | None = None) -> dict[str, Any]:
    cosine_margin, euclidean_margin = separation_margins(layer_summary, prompt_set)
    if prompt_set is None or "euclidean_distance_matrix" not in layer_summary:
        non_neighbor_euc = float(layer_summary["non_neighbor_euclidean_distance_mean"])
    else:
        euclidean_matrix = layer_summary["euclidean_distance_matrix"]
        neighbor_pairs = structure_neighbor_pairs(prompt_set)
        other_pairs = non_neighbor_pairs(len(euclidean_matrix), neighbor_pairs)
        non_neighbor_euc = mean_matrix_pairs(euclidean_matrix, other_pairs)
    normalized_euclidean_margin = (
        euclidean_margin / (abs(non_neighbor_euc) + 1e-12) if abs(non_neighbor_euc) > 0.0 else 0.0
    )
    return {
        "layer_index": int(layer_summary["layer_index"]),
        "cosine_margin": cosine_margin,
        "euclidean_margin": euclidean_margin,
        "normalized_euclidean_margin": normalized_euclidean_margin,
        "passed": cosine_margin > 0.0 and euclidean_margin > 0.0,
    }


def prompt_set_cluster_effect(layer_results: list[dict[str, Any]]) -> float:
    """Scale-matched mean of dimensionless cosine and normalized-Euclidean margins (prevents raw Euclidean scale swamping)."""
    margins: list[float] = []
    for result in layer_results:
        margins.append(float(result["cosine_margin"]))
        margins.append(float(result.get("normalized_euclidean_margin", result["euclidean_margin"])))
    return mean(margins)


def prompt_set_control_category(prompt_item: dict[str, Any]) -> str:
    role = str(prompt_item.get("role", ""))
    prompt_set_id = str(prompt_item.get("prompt_set_id", ""))
    concept_family = str(prompt_item.get("concept_family", ""))
    ground_truth_topology = str(prompt_item.get("ground_truth_topology", ""))
    if role == "positive_control":
        return "positive_control"
    if "identity_control" in prompt_set_id or "identity_control" in concept_family or "IDENTITY_CONTROL" in ground_truth_topology:
        return "identity_negative_control"
    if "shuffled" in prompt_set_id or "shuffled" in concept_family or "SHUFFLED" in ground_truth_topology:
        return "shuffled_negative_control"
    return "topology_contrast_control"


def prompt_set_gate_summary(
    prompt_item: dict[str, Any], layer_summaries: list[dict[str, Any]], prompt_set: PromptSet | None
) -> dict[str, Any]:
    layer_results = [layer_separation_pass(layer_summary, prompt_set) for layer_summary in layer_summaries]
    passed = any(bool(result["passed"]) for result in layer_results)
    return {
        "prompt_set_id": str(prompt_item["prompt_set_id"]),
        "role": str(prompt_item["role"]),
        "control_category": prompt_set_control_category(prompt_item),
        "passed_neighbor_separation": passed,
        "best_cosine_margin": max(float(result["cosine_margin"]) for result in layer_results),
        "best_euclidean_margin": max(float(result["euclidean_margin"]) for result in layer_results),
        "cosine_cluster_effect": mean([float(result["cosine_margin"]) for result in layer_results]),
        "normalized_euclidean_cluster_effect": mean(
            [float(result["normalized_euclidean_margin"]) for result in layer_results]
        ),
        "cluster_effect": prompt_set_cluster_effect(layer_results),
        "layer_results": layer_results,
    }


def evaluate_control_expectations(
    execution_plan: dict[str, Any], metric_bundle: dict[str, Any], *, repo_root: Path | None = None
) -> dict[str, Any]:
    summaries_by_prompt_set = metric_bundle.get("distance_summaries_by_prompt_set")
    if not isinstance(summaries_by_prompt_set, dict) or not summaries_by_prompt_set:
        raise ValueError("metric bundle must contain distance_summaries_by_prompt_set")

    prompt_set_items = [prompt_set for prompt_set in execution_plan.get("prompt_sets", []) if isinstance(prompt_set, dict)]
    prompt_set_ids = [str(prompt_set["prompt_set_id"]) for prompt_set in prompt_set_items]
    if not prompt_set_ids:
        raise ValueError("execution plan must contain prompt_sets with roles")

    prompt_results: list[dict[str, Any]] = []
    missing_metric_prompt_sets = sorted(set(prompt_set_ids) - set(summaries_by_prompt_set))
    if missing_metric_prompt_sets:
        raise ValueError(f"metric bundle is missing prompt-set summaries: {missing_metric_prompt_sets}")

    for prompt_item in sorted(prompt_set_items, key=lambda item: str(item["prompt_set_id"])):
        prompt_set_id = str(prompt_item["prompt_set_id"])
        layer_summaries = summaries_by_prompt_set[prompt_set_id]
        if not isinstance(layer_summaries, list) or not layer_summaries:
            raise ValueError(f"prompt set {prompt_set_id} must have non-empty layer summaries")
        prompt_set = load_prompt_set(repo_root, prompt_set_id) if repo_root is not None else None
        prompt_results.append(prompt_set_gate_summary(prompt_item, layer_summaries, prompt_set))

    positive_results = [result for result in prompt_results if result["control_category"] == "positive_control"]
    shuffled_negative_results = [result for result in prompt_results if result["control_category"] == "shuffled_negative_control"]
    identity_negative_results = [result for result in prompt_results if result["control_category"] == "identity_negative_control"]
    topology_contrast_results = [result for result in prompt_results if result["control_category"] == "topology_contrast_control"]
    positive_passed = sum(1 for result in positive_results if result["passed_neighbor_separation"])
    shuffled_negative_failed = sum(1 for result in shuffled_negative_results if not result["passed_neighbor_separation"])
    identity_negative_failed = sum(1 for result in identity_negative_results if not result["passed_neighbor_separation"])
    passed = (
        positive_passed == len(positive_results)
        and shuffled_negative_failed == len(shuffled_negative_results)
        and identity_negative_failed == len(identity_negative_results)
    )
    return {
        "passed": passed,
        "positive_passed": positive_passed,
        "positive_total": len(positive_results),
        "shuffled_negative_failed": shuffled_negative_failed,
        "shuffled_negative_total": len(shuffled_negative_results),
        "identity_negative_failed": identity_negative_failed,
        "identity_negative_total": len(identity_negative_results),
        "topology_contrast_total": len(topology_contrast_results),
        "prompt_results": prompt_results,
    }


def exact_group_difference_p_upper(effects: list[float], labels: list[str], positive_label: str = "positive_control") -> float:
    if len(effects) != len(labels):
        raise ValueError("effects and labels must have equal length")
    positive_indices = [index for index, label in enumerate(labels) if label == positive_label]
    negative_indices = [index for index, label in enumerate(labels) if label != positive_label]
    if not positive_indices or not negative_indices:
        raise ValueError("exact group test requires positive and comparison clusters")
    observed = mean([effects[index] for index in positive_indices]) - mean([effects[index] for index in negative_indices])
    exceedances = 0
    total = 0
    for candidate_positive_indices in itertools.combinations(range(len(effects)), len(positive_indices)):
        candidate_positive = set(candidate_positive_indices)
        candidate_negative = [index for index in range(len(effects)) if index not in candidate_positive]
        candidate_effect = mean([effects[index] for index in candidate_positive]) - mean(
            [effects[index] for index in candidate_negative]
        )
        exceedances += int(candidate_effect >= observed)
        total += 1
    return exceedances / total


def evaluate_statistical_validity(control_evaluation: dict[str, Any]) -> dict[str, Any]:
    inferential_results = [
        result
        for result in control_evaluation["prompt_results"]
        if result["control_category"] in {"positive_control", "shuffled_negative_control", "identity_negative_control"}
    ]
    effects = [float(result["cluster_effect"]) for result in inferential_results]
    labels = [str(result["control_category"]) for result in inferential_results]
    positive_effects = [float(result["cluster_effect"]) for result in inferential_results if result["control_category"] == "positive_control"]
    shuffled_effects = [
        float(result["cluster_effect"]) for result in inferential_results if result["control_category"] == "shuffled_negative_control"
    ]
    identity_effects = [
        float(result["cluster_effect"]) for result in inferential_results if result["control_category"] == "identity_negative_control"
    ]
    comparison_effects = shuffled_effects + identity_effects
    if not positive_effects or not shuffled_effects:
        raise ValueError("G4 requires positive and shuffled-negative cluster effects")
    observed_effect = mean(positive_effects) - mean(comparison_effects)
    p_upper = exact_group_difference_p_upper(effects, labels)
    passed = observed_effect > 0.0 and p_upper <= G4_EXACT_PERMUTATION_ALPHA
    return {
        "passed": passed,
        "observed_effect": observed_effect,
        "positive_mean_effect": mean(positive_effects),
        "shuffled_negative_mean_effect": mean(shuffled_effects),
        "identity_negative_mean_effect": mean(identity_effects) if identity_effects else None,
        "comparison_negative_mean_effect": mean(comparison_effects),
        "p_upper": p_upper,
        "alpha": G4_EXACT_PERMUTATION_ALPHA,
        "positive_cluster_count": len(positive_effects),
        "shuffled_negative_cluster_count": len(shuffled_effects),
        "identity_negative_cluster_count": len(identity_effects),
        "comparison_cluster_count": len(inferential_results),
        "null_model": "exact relabeling of prompt-set cluster effects between positive and local-order negative roles",
        "cluster_effects": inferential_results,
    }


def smallest_edge_graph(matrix: list[list[float]], edge_count: int) -> list[tuple[int, int]]:
    edges: list[tuple[float, int, int]] = []
    for left in range(len(matrix)):
        for right in range(left + 1, len(matrix)):
            edges.append((float(matrix[left][right]), left, right))
    edges.sort()
    return [(left, right) for _, left, right in edges[:edge_count]]


def graph_degrees(node_count: int, edges: list[tuple[int, int]]) -> list[int]:
    degrees = [0] * node_count
    for left, right in edges:
        degrees[left] += 1
        degrees[right] += 1
    return degrees


def graph_connected(node_count: int, edges: list[tuple[int, int]]) -> bool:
    if node_count == 0:
        return False
    adjacency: list[list[int]] = [[] for _ in range(node_count)]
    for left, right in edges:
        adjacency[left].append(right)
        adjacency[right].append(left)
    seen = {0}
    stack = [0]
    while stack:
        node = stack.pop()
        for neighbor in adjacency[node]:
            if neighbor not in seen:
                seen.add(neighbor)
                stack.append(neighbor)
    return len(seen) == node_count


def topology_signature_pass(structure_type: str, node_count: int, edges: list[tuple[int, int]]) -> bool:
    connected = graph_connected(node_count, edges)
    degrees = graph_degrees(node_count, edges)
    if structure_type == "cycle":
        return connected and len(edges) == node_count and all(degree == 2 for degree in degrees)
    if structure_type == "line":
        return connected and len(edges) == node_count - 1 and sorted(degrees) == [1, 1, *([2] * (node_count - 2))]
    raise ValueError(f"unsupported topology signature type: {structure_type!r}")


def layer_topology_result(layer_summary: dict[str, Any], prompt_set: PromptSet, metric_name: str) -> dict[str, Any]:
    if not prompt_set.structure:
        raise ValueError(f"prompt set {prompt_set.prompt_set_id} does not define topology")
    matrix_key = f"{metric_name}_matrix"
    matrix = layer_summary[matrix_key]
    if not isinstance(matrix, list):
        raise ValueError(f"{matrix_key} must be a matrix")
    structure_type = str(prompt_set.structure["type"])
    edge_count = len(structure_neighbor_pairs(prompt_set))
    edges = smallest_edge_graph(matrix, edge_count)
    degrees = graph_degrees(len(matrix), edges)
    connected = graph_connected(len(matrix), edges)
    expected_edges = {tuple(sorted(edge)) for edge in structure_neighbor_pairs(prompt_set)}
    observed_edges = {tuple(sorted(edge)) for edge in edges}
    expected_edge_overlap = len(expected_edges & observed_edges)
    graph_signature_passed = topology_signature_pass(structure_type, len(matrix), edges)
    return {
        "layer_index": int(layer_summary["layer_index"]),
        "metric": metric_name,
        "structure_type": structure_type,
        "node_count": len(matrix),
        "edge_count": edge_count,
        "connected": connected,
        "degree_sequence": sorted(degrees),
        "expected_edge_overlap": expected_edge_overlap,
        "expected_edge_total": len(expected_edges),
        "passed_topology_signature": graph_signature_passed and expected_edge_overlap == len(expected_edges),
    }


def prompt_set_topology_summary(
    prompt_item: dict[str, Any], layer_summaries: list[dict[str, Any]], prompt_set: PromptSet
) -> dict[str, Any]:
    layer_results = [
        layer_topology_result(layer_summary, prompt_set, metric_name)
        for layer_summary in layer_summaries
        for metric_name in ("cosine_distance", "euclidean_distance")
    ]
    return {
        "prompt_set_id": str(prompt_item["prompt_set_id"]),
        "control_category": prompt_set_control_category(prompt_item),
        "ground_truth_topology": str(prompt_item.get("ground_truth_topology", "")),
        "passed_any_topology_signature": any(bool(result["passed_topology_signature"]) for result in layer_results),
        "best_expected_edge_overlap": max(int(result["expected_edge_overlap"]) for result in layer_results),
        "expected_edge_total": max(int(result["expected_edge_total"]) for result in layer_results),
        "layer_results": layer_results,
    }


def evaluate_topology_validity(
    execution_plan: dict[str, Any], metric_bundle: dict[str, Any], *, repo_root: Path | None = None
) -> dict[str, Any]:
    if repo_root is None:
        raise ValueError("G5 topology validity requires repo_root so prompt-set topology contracts can be loaded")
    summaries_by_prompt_set = metric_bundle.get("distance_summaries_by_prompt_set")
    if not isinstance(summaries_by_prompt_set, dict) or not summaries_by_prompt_set:
        raise ValueError("metric bundle must contain distance_summaries_by_prompt_set")
    prompt_set_items = [prompt_set for prompt_set in execution_plan.get("prompt_sets", []) if isinstance(prompt_set, dict)]
    summaries: list[dict[str, Any]] = []
    for prompt_item in sorted(prompt_set_items, key=lambda item: str(item["prompt_set_id"])):
        prompt_set_id = str(prompt_item["prompt_set_id"])
        if prompt_set_id not in summaries_by_prompt_set:
            raise ValueError(f"metric bundle is missing prompt-set summary: {prompt_set_id}")
        prompt_set = load_prompt_set(repo_root, prompt_set_id)
        summaries.append(prompt_set_topology_summary(prompt_item, summaries_by_prompt_set[prompt_set_id], prompt_set))
    positive_summaries = [summary for summary in summaries if summary["control_category"] == "positive_control"]
    line_contrast_summaries = [
        summary
        for summary in summaries
        if summary["control_category"] == "topology_contrast_control" and summary["ground_truth_topology"] == "I"
    ]
    shuffled_summaries = [summary for summary in summaries if summary["control_category"] == "shuffled_negative_control"]
    identity_summaries = [summary for summary in summaries if summary["control_category"] == "identity_negative_control"]
    positive_passed = sum(1 for summary in positive_summaries if summary["passed_any_topology_signature"])
    line_contrast_passed = sum(1 for summary in line_contrast_summaries if summary["passed_any_topology_signature"])
    shuffled_failed = sum(1 for summary in shuffled_summaries if not summary["passed_any_topology_signature"])
    identity_failed = sum(1 for summary in identity_summaries if not summary["passed_any_topology_signature"])
    passed = (
        positive_passed == len(positive_summaries)
        and line_contrast_passed == len(line_contrast_summaries)
        and shuffled_failed == len(shuffled_summaries)
        and identity_failed == len(identity_summaries)
    )
    return {
        "passed": passed,
        "positive_cycle_passed": positive_passed,
        "positive_cycle_total": len(positive_summaries),
        "line_contrast_passed": line_contrast_passed,
        "line_contrast_total": len(line_contrast_summaries),
        "shuffled_topology_failed": shuffled_failed,
        "shuffled_topology_total": len(shuffled_summaries),
        "identity_topology_failed": identity_failed,
        "identity_topology_total": len(identity_summaries),
        "prompt_results": summaries,
    }


def gate_result(
    *,
    gate_id: str,
    gate_name: str,
    threshold: str,
    observed_value: str,
    status: str,
    justification: str,
) -> dict[str, Any]:
    return {
        "gate_id": gate_id,
        "gate_name": gate_name,
        "threshold": threshold,
        "observed_value": observed_value,
        "status": status,
        "justification": justification,
        "blocks_claims": True,
    }


def overall_status(gate_results: list[dict[str, Any]]) -> str:
    statuses = {str(result["status"]) for result in gate_results}
    if "FAIL" in statuses:
        return "FAIL"
    if "NEEDS_HUMAN_REVIEW" in statuses:
        return "NEEDS_HUMAN_REVIEW"
    return "PASS"


def build_computed_gate_report(
    *,
    execution_plan: dict[str, Any],
    metric_bundle: dict[str, Any],
    contract_validation: dict[str, Any],
    split_validation: dict[str, Any],
    report_package_validation: dict[str, Any],
    gate_report_id: str,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    control_evaluation = evaluate_control_expectations(execution_plan, metric_bundle, repo_root=repo_root)
    statistical_evaluation = evaluate_statistical_validity(control_evaluation)
    topology_evaluation = evaluate_topology_validity(execution_plan, metric_bundle, repo_root=repo_root)
    metric_families = set(metric_bundle.get("metric_families", []))
    metric_family_status = metric_families == METRIC_FAMILIES
    gate_results = [
        gate_result(
            gate_id="G1_CONTRACT_INTEGRITY",
            gate_name="Contract integrity",
            threshold="all required manifests and report fields validate",
            observed_value=f"valid={bool(contract_validation.get('valid'))}",
            status="PASS" if contract_validation.get("valid") is True else "FAIL",
            justification="Input split, run, gate, artifact-manifest, metric-bundle, and report-package contracts validated before gate computation.",
        ),
        gate_result(
            gate_id="G2_SPLIT_ISOLATION",
            gate_name="Split isolation",
            threshold="no unit, cluster, template, or seed leakage across split roles",
            observed_value=f"split_roles={','.join(split_validation.get('split_roles', []))}",
            status="PASS" if split_validation.get("valid") is True else "FAIL",
            justification="Declared split manifest passed the existing split-isolation validator; no prompt-level resampling is introduced by this gate evaluator.",
        ),
        gate_result(
            gate_id="G3_CONTROL_EXPECTATIONS",
            gate_name="Control behavior",
            threshold="positive local-order structures pass while shuffled and identity controls fail; topology contrast controls are reported separately",
            observed_value=(
                f"positive_passed={control_evaluation['positive_passed']}/{control_evaluation['positive_total']}; "
                f"shuffled_negative_failed={control_evaluation['shuffled_negative_failed']}/{control_evaluation['shuffled_negative_total']}; "
                f"identity_negative_failed={control_evaluation['identity_negative_failed']}/{control_evaluation['identity_negative_total']}; "
                f"topology_contrast_excluded={control_evaluation['topology_contrast_total']}"
            ),
            status="PASS" if control_evaluation["passed"] else "FAIL",
            justification="Local-order G3 uses declared structure indices. Ordered line controls are excluded from this local-order gate and reserved for topology-specific G5 review.",
        ),
        gate_result(
            gate_id="G4_STATISTICAL_VALIDITY",
            gate_name="Statistical validity",
            threshold=f"exact cluster-label permutation p_upper <= {G4_EXACT_PERMUTATION_ALPHA} with positive cluster effect > local-order negative-control effect",
            observed_value=(
                f"cluster_effect={statistical_evaluation['observed_effect']:.6g}; "
                f"p_upper={statistical_evaluation['p_upper']:.6g}; "
                f"clusters={statistical_evaluation['positive_cluster_count']} positive/"
                f"{statistical_evaluation['shuffled_negative_cluster_count']} shuffled/"
                f"{statistical_evaluation['identity_negative_cluster_count']} identity"
            ),
            status="PASS" if statistical_evaluation["passed"] else "FAIL",
            justification="G4 uses prompt-set cluster effects and an exact relabeling test over positive versus local-order negative-control roles while reporting shuffled and identity controls separately; small cluster counts remain claim-limiting when the exact p-value cannot meet the declared threshold.",
        ),
        gate_result(
            gate_id="G5_TOPOLOGY_VALIDITY",
            gate_name="Topology validity",
            threshold="cycle positives recover an exact 2-regular connected k-edge graph, line contrasts recover exact connected line graph, and shuffled/identity controls fail",
            observed_value=(
                f"positive_cycle_passed={topology_evaluation['positive_cycle_passed']}/"
                f"{topology_evaluation['positive_cycle_total']}; "
                f"line_contrast_passed={topology_evaluation['line_contrast_passed']}/"
                f"{topology_evaluation['line_contrast_total']}; "
                f"shuffled_topology_failed={topology_evaluation['shuffled_topology_failed']}/"
                f"{topology_evaluation['shuffled_topology_total']}; "
                f"identity_topology_failed={topology_evaluation['identity_topology_failed']}/"
                f"{topology_evaluation['identity_topology_total']}"
            ),
            status="PASS" if topology_evaluation["passed"] else "FAIL",
            justification="G5 now applies a topology-specific graph-signature test from pairwise distance matrices instead of treating neighbor separation as topology recovery; failures remain claim-blocking evidence against topology claims.",
        ),
        gate_result(
            gate_id="G6_REPORT_COMPLETENESS",
            gate_name="Report completeness",
            threshold="machine-readable report includes artifacts, limitations, controls, and failure taxonomy",
            observed_value=f"report_valid={bool(report_package_validation.get('valid'))}; metric_families_valid={metric_family_status}",
            status="PASS" if report_package_validation.get("valid") is True and metric_family_status else "FAIL",
            justification="The emitted report package validates and the metric bundle declares the required metric-family surface; raw payloads remain outside Git.",
        ),
        gate_result(
            gate_id="G7_CLAIM_BOUNDARY",
            gate_name="Claim boundary",
            threshold="claim class is explicit and excludes SNO, H1/H2, topology, behavior-alignment, and steering claims unless supported",
            observed_value=GATE_REPORT_COMPUTED_CLAIM_CLASSIFICATION,
            status="PASS",
            justification="The computed gate report explicitly blocks scientific claims when controls fail or statistical/topology gates require review.",
        ),
    ]
    metric_model_ref_value = metric_bundle.get("model_ref")
    plan_model_ref_value = execution_plan.get("model_ref")
    model_ref = metric_model_ref_value if isinstance(metric_model_ref_value, dict) else {}
    plan_model_ref = plan_model_ref_value if isinstance(plan_model_ref_value, dict) else {}
    model_key = model_ref.get("model_key") or plan_model_ref.get("model_key")
    model_label = str(model_key) if model_key else "declared model"
    report = {
        "schema_version": GATE_REPORT_SCHEMA_VERSION,
        "gate_report_id": gate_report_id,
        "benchmark_id": str(metric_bundle["benchmark_id"]),
        "evidence_class": GATE_REPORT_COMPUTED_EVIDENCE_CLASS,
        "claim_classification": GATE_REPORT_COMPUTED_CLAIM_CLASSIFICATION,
        "overall_status": overall_status(gate_results),
        "human_review_required": any(result["status"] != "PASS" for result in gate_results),
        "gate_results": gate_results,
        "limitations": [
            f"computed gate report over local {model_label} cyclic payload; not standalone SNO, H1, H2, topology, behavior-alignment, or steering evidence",
            "G3 uses declared structural indices for local-order controls and excludes line-vs-cycle contrast controls from generic negative-control counting",
            "G4 uses exact prompt-set cluster relabeling over a small number of clusters; it is conservative and can fail because the sample is underpowered",
            "G5 uses a strict graph-signature topology test over pairwise distances; local neighbor signal alone is not enough to pass topology validity",
        ],
    }
    validate_gate_report(report)
    return report


def run_gate_evaluation(args: argparse.Namespace) -> Path:
    repo_root = Path(args.repo_root).resolve()
    output = Path(args.output).resolve()
    assert_path_outside_repo(output, repo_root)
    execution_plan = load_json(Path(args.execution_plan).resolve())
    metric_bundle = load_json(Path(args.metric_bundle).resolve())
    contract_paths = [
        Path(args.split_manifest).resolve(),
        Path(args.gate_report).resolve(),
        Path(args.run_manifest).resolve(),
        Path(args.activation_manifest).resolve(),
        Path(args.behavior_manifest).resolve(),
        Path(args.metric_bundle_manifest).resolve(),
        Path(args.benchmark_report_package).resolve(),
    ]
    contract_validation = validate_benchmark_contract_collection(contract_paths)
    split_validation = validate_benchmark_contract_path(contract_paths[0])
    report_package_validation = validate_benchmark_contract_path(contract_paths[-1])
    source_gate_report = load_json(contract_paths[1])
    report = build_computed_gate_report(
        execution_plan=execution_plan,
        metric_bundle=metric_bundle,
        contract_validation=contract_validation,
        split_validation=split_validation,
        report_package_validation=report_package_validation,
        gate_report_id=str(source_gate_report["gate_report_id"]),
        repo_root=repo_root,
    )
    report["computed_at"] = utc_timestamp()
    write_json(output, report)
    print(json.dumps(validate_gate_report(report), indent=2, sort_keys=True))
    return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate conservative computed G1-G7 gates for the cyclic benchmark payload.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--execution-plan", required=True, type=Path)
    parser.add_argument("--metric-bundle", required=True, type=Path)
    parser.add_argument("--split-manifest", required=True, type=Path)
    parser.add_argument("--gate-report", required=True, type=Path)
    parser.add_argument("--run-manifest", required=True, type=Path)
    parser.add_argument("--activation-manifest", required=True, type=Path)
    parser.add_argument("--behavior-manifest", required=True, type=Path)
    parser.add_argument("--metric-bundle-manifest", required=True, type=Path)
    parser.add_argument("--benchmark-report-package", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser


def main(argv: list[str] | None = None) -> None:
    run_gate_evaluation(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
