from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from neural_geometry.cyclic_benchmark_gates import mean_matrix_pairs
from neural_geometry.cyclic_family_diagnostics import build_family_diagnostics, main
from neural_geometry.prompt_sets import load_prompt_set
from neural_geometry.smoke_gpt2 import non_neighbor_pairs, structure_neighbor_pairs


def diagnostic_execution_plan() -> dict[str, Any]:
    return {
        "benchmark_id": "cyclic_weekday_month_local_benchmark_v0",
        "model_ref": {"model_key": "pythia410m"},
        "frame_policy": {"layer_indices": [12, 24], "token_position": "final_token"},
        "prompt_sets": [
            {
                "prompt_set_id": "compass_octants_v0",
                "role": "positive_control",
                "concept_family": "compass_octant_cyclic_order_multitemplate",
                "ground_truth_topology": "S1",
                "structure_type": "cycle",
            },
            {
                "prompt_set_id": "chromatic_notes_v0",
                "role": "positive_control",
                "concept_family": "chromatic_pitch_class_cyclic_order_multitemplate",
                "ground_truth_topology": "S1",
                "structure_type": "cycle",
            },
            {
                "prompt_set_id": "chromatic_notes_shuffled_labels_v0",
                "role": "negative_control",
                "concept_family": "chromatic_pitch_class_cyclic_order_multitemplate_shuffled_control",
                "ground_truth_topology": "S1_SHUFFLED_CONTROL",
                "structure_type": "cycle",
            },
        ],
    }


def matrix_for_prompt_set(prompt_set_id: str, *, declared_edges_are_small: bool) -> dict[str, Any]:
    prompt_set = load_prompt_set(Path.cwd(), prompt_set_id)
    node_count = len(prompt_set.structure_unit_ids or prompt_set.prompt_ids)
    declared_edges = structure_neighbor_pairs(prompt_set)
    declared_edge_set = {tuple(sorted(edge)) for edge in declared_edges}
    matrix = [[0.0 for _ in range(node_count)] for _ in range(node_count)]
    for left in range(node_count):
        for right in range(left + 1, node_count):
            is_declared_edge = (left, right) in declared_edge_set
            value = 1.0 if is_declared_edge == declared_edges_are_small else 10.0
            matrix[left][right] = value
            matrix[right][left] = value
    other_edges = non_neighbor_pairs(node_count, declared_edges)
    return {
        "layer_index": 12,
        "state_shape": [node_count, 4],
        "distance_unit_count": node_count,
        "cosine_distance_matrix": matrix,
        "euclidean_distance_matrix": matrix,
        "structure_neighbor_cosine_distance_mean": mean_matrix_pairs(matrix, declared_edges),
        "non_neighbor_cosine_distance_mean": mean_matrix_pairs(matrix, other_edges),
        "structure_neighbor_euclidean_distance_mean": mean_matrix_pairs(matrix, declared_edges),
        "non_neighbor_euclidean_distance_mean": mean_matrix_pairs(matrix, other_edges),
    }


def partial_topology_matrix_for_prompt_set(prompt_set_id: str) -> dict[str, Any]:
    prompt_set = load_prompt_set(Path.cwd(), prompt_set_id)
    node_count = len(prompt_set.structure_unit_ids or prompt_set.prompt_ids)
    declared_edges = [tuple(sorted(edge)) for edge in structure_neighbor_pairs(prompt_set)]
    other_edges = non_neighbor_pairs(node_count, declared_edges)
    low_false_edges = {tuple(sorted(edge)) for edge in other_edges[: len(declared_edges) // 2]}
    low_declared_edges = set(declared_edges[: len(declared_edges) // 2])
    mid_declared_edges = set(declared_edges[len(declared_edges) // 2 :])
    matrix = [[0.0 for _ in range(node_count)] for _ in range(node_count)]
    for left in range(node_count):
        for right in range(left + 1, node_count):
            edge = tuple(sorted((left, right)))
            if edge in low_declared_edges or edge in low_false_edges:
                value = 1.0
            elif edge in mid_declared_edges:
                value = 2.0
            else:
                value = 10.0
            matrix[left][right] = value
            matrix[right][left] = value
    return {
        "layer_index": 12,
        "state_shape": [node_count, 4],
        "distance_unit_count": node_count,
        "cosine_distance_matrix": matrix,
        "euclidean_distance_matrix": matrix,
        "structure_neighbor_cosine_distance_mean": mean_matrix_pairs(matrix, declared_edges),
        "non_neighbor_cosine_distance_mean": mean_matrix_pairs(matrix, other_edges),
        "structure_neighbor_euclidean_distance_mean": mean_matrix_pairs(matrix, declared_edges),
        "non_neighbor_euclidean_distance_mean": mean_matrix_pairs(matrix, other_edges),
    }


def diagnostic_metric_bundle() -> dict[str, Any]:
    return {
        "benchmark_id": "cyclic_weekday_month_local_benchmark_v0",
        "model_ref": {"model_key": "pythia410m"},
        "frame_policy": {"layer_indices": [12, 24], "token_position": "final_token"},
        "distance_summaries_by_prompt_set": {
            "compass_octants_v0": [matrix_for_prompt_set("compass_octants_v0", declared_edges_are_small=False)],
            "chromatic_notes_v0": [matrix_for_prompt_set("chromatic_notes_v0", declared_edges_are_small=False)],
            "chromatic_notes_shuffled_labels_v0": [
                matrix_for_prompt_set("chromatic_notes_shuffled_labels_v0", declared_edges_are_small=True)
            ],
        },
    }


def partial_topology_metric_bundle() -> dict[str, Any]:
    bundle = diagnostic_metric_bundle()
    summaries = bundle["distance_summaries_by_prompt_set"]
    summaries["compass_octants_v0"] = [partial_topology_matrix_for_prompt_set("compass_octants_v0")]
    return bundle


def report_by_prompt_set(report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {family["prompt_set_id"]: family for family in report["families"]}


def test_build_family_diagnostics_flags_compass_and_chromatic_failures() -> None:
    report = build_family_diagnostics(
        execution_plan=diagnostic_execution_plan(), metric_bundle=diagnostic_metric_bundle(), repo_root=Path.cwd()
    )

    families = report_by_prompt_set(report)

    assert report["schema_version"] == "sno.cyclic_family_diagnostics.v0"
    assert report["claim_classification"] == "diagnostic_not_benchmark_claim"
    assert report["gate_snapshot"]["g3_passed"] is False
    assert report["gate_snapshot"]["g5_passed"] is False

    compass_flags = set(families["compass_octants_v0"]["diagnostic_flags"])
    assert "positive_cycle_failed" in compass_flags
    assert "abbreviation_fullword_mismatch" in compass_flags
    assert "topology_signature_failed" in compass_flags

    chromatic_flags = set(families["chromatic_notes_v0"]["diagnostic_flags"])
    assert "positive_cycle_failed" in chromatic_flags
    assert "multi_token_label_surface" in chromatic_flags
    assert "sharp_suffix_repetition" in chromatic_flags
    assert "topology_signature_failed" in chromatic_flags

    chromatic_control_flags = set(families["chromatic_notes_shuffled_labels_v0"]["diagnostic_flags"])
    assert "shuffled_control_passed" in chromatic_control_flags
    assert "multi_token_label_surface" in chromatic_control_flags

    chromatic_pair = next(
        item for item in report["pair_diagnostics"] if item["positive_prompt_set_id"] == "chromatic_notes_v0"
    )
    assert chromatic_pair["diagnostic_flags"] == ["control_passed", "effect_delta_nonpositive", "positive_failed"]


def test_topology_rank_exact_cycle_reports_perfect_auc_and_recall() -> None:
    report = build_family_diagnostics(
        execution_plan=diagnostic_execution_plan(), metric_bundle=diagnostic_metric_bundle(), repo_root=Path.cwd()
    )
    families = report_by_prompt_set(report)
    exact_control = families["chromatic_notes_shuffled_labels_v0"]

    assert exact_control["adjacency_auc"] == 1.0
    assert exact_control["declared_edge_rank_summary"]["recall_at_edge_count"] == 1.0
    assert exact_control["declared_edge_rank_summary"]["recall_at_2x_edge_count"] == 1.0
    assert exact_control["best_layer_metric_topology_rank"] == {
        "layer_index": 12,
        "metric": "cosine_distance",
        "adjacency_auc": 1.0,
        "recall_at_edge_count": 1.0,
        "recall_at_2x_edge_count": 1.0,
        "recall_at_3x_edge_count": 1.0,
        "mean_declared_edge_percentile_rank": exact_control["declared_edge_rank_summary"][
            "mean_declared_edge_percentile_rank"
        ],
    }
    decomposition = exact_control["g5_decomposition"]
    assert decomposition["edge_rank_recovery"]["adjacency_auc"] == 1.0
    assert decomposition["thresholded_adjacency_recovery"]["declared_edge_overlap"] == 12
    assert decomposition["thresholded_adjacency_recovery"]["false_positive_edge_count"] == 0
    assert decomposition["cycle_consistency"]["shape_passed_without_edge_identity"] is True
    assert decomposition["exact_graph_signature"]["passed"] is True


def test_topology_rank_exposes_partial_signal_when_exact_g5_fails() -> None:
    report = build_family_diagnostics(
        execution_plan=diagnostic_execution_plan(), metric_bundle=partial_topology_metric_bundle(), repo_root=Path.cwd()
    )
    families = report_by_prompt_set(report)
    compass = families["compass_octants_v0"]
    rank_summary = compass["declared_edge_rank_summary"]
    false_profile = compass["false_positive_edge_profile"]

    assert compass["passed_g3_neighbor_separation"] is True
    assert compass["topology_diagnostic"]["passed_any_topology_signature"] is False
    assert rank_summary["recall_at_edge_count"] == 0.5
    assert rank_summary["recall_at_2x_edge_count"] == 1.0
    assert 0.0 < compass["adjacency_auc"] < 1.0
    assert false_profile["edge_budget"] == 8
    assert false_profile["reported_edge_count"] == 8
    assert false_profile["nearest_non_declared_structural_distance_counts"]
    assert all("structural_graph_distance" in edge for edge in false_profile["nearest_non_declared_edges"])
    decomposition = compass["g5_decomposition"]
    assert decomposition["edge_rank_recovery"]["recall_at_edge_count"] == 0.5
    assert decomposition["thresholded_adjacency_recovery"]["declared_edge_overlap"] == 4
    assert decomposition["thresholded_adjacency_recovery"]["false_positive_edge_count"] == 4
    assert decomposition["exact_graph_signature"]["passed"] is False
    assert "exact graph-signature topology remains failed" in decomposition["interpretation"]


def test_family_diagnostics_do_not_embed_prompt_or_distance_payloads() -> None:
    report = build_family_diagnostics(
        execution_plan=diagnostic_execution_plan(), metric_bundle=diagnostic_metric_bundle(), repo_root=Path.cwd()
    )

    serialized = json.dumps(report, sort_keys=True)

    assert "cosine_distance_matrix" not in serialized
    assert "euclidean_distance_matrix" not in serialized
    assert "distance_matrix" not in serialized
    assert "In the chromatic pitch-class cycle" not in serialized
    assert "Moving one step forward" not in serialized
    assert "hidden_state" not in serialized
    assert "model_output" not in serialized
    assert "logits" not in serialized


def test_cyclic_family_diagnostics_cli_writes_outside_repo(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    execution_plan_path = tmp_path / "execution_plan.json"
    metric_bundle_path = tmp_path / "metric_bundle.json"
    output_path = tmp_path / "diagnostics" / "cyclic_family_diagnostics.json"
    execution_plan_path.write_text(json.dumps(diagnostic_execution_plan(), indent=2, sort_keys=True) + "\n")
    metric_bundle_path.write_text(json.dumps(diagnostic_metric_bundle(), indent=2, sort_keys=True) + "\n")

    main(
        [
            "--repo-root",
            str(Path.cwd()),
            "--execution-plan",
            str(execution_plan_path),
            "--metric-bundle",
            str(metric_bundle_path),
            "--output",
            str(output_path),
        ]
    )

    cli_output = capsys.readouterr().out
    payload = json.loads(output_path.read_text())
    assert '"valid": true' in cli_output
    assert payload["family_count"] == 3
