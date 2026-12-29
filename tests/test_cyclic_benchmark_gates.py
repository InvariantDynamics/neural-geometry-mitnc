from __future__ import annotations

from pathlib import Path

from neural_geometry.benchmark_contracts import validate_gate_report
from neural_geometry.cyclic_benchmark_gates import (
    build_computed_gate_report,
    evaluate_control_expectations,
    evaluate_statistical_validity,
    evaluate_topology_validity,
    mean_matrix_pairs,
)
from neural_geometry.prompt_sets import load_prompt_set
from neural_geometry.smoke_gpt2 import non_neighbor_pairs, structure_neighbor_pairs


def layer_summary(*, layer_index: int, cosine_margin: float, euclidean_margin: float) -> dict[str, float | int]:
    return {
        "layer_index": layer_index,
        "structure_neighbor_cosine_distance_mean": 1.0,
        "non_neighbor_cosine_distance_mean": 1.0 + cosine_margin,
        "structure_neighbor_euclidean_distance_mean": 2.0,
        "non_neighbor_euclidean_distance_mean": 2.0 + euclidean_margin,
    }


def execution_plan() -> dict[str, object]:
    return {
        "prompt_sets": [
            {
                "prompt_set_id": "positive_v0",
                "role": "positive_control",
                "ground_truth_topology": "S1",
                "structure_type": "cycle",
            },
            {
                "prompt_set_id": "negative_v0",
                "role": "negative_control",
                "ground_truth_topology": "S1_SHUFFLED_CONTROL",
                "structure_type": "cycle",
            },
            {
                "prompt_set_id": "line_contrast_v0",
                "role": "negative_control",
                "ground_truth_topology": "I",
                "structure_type": "line",
            },
        ]
    }


def metric_bundle(*, negative_passes: bool) -> dict[str, object]:
    negative_margin = 0.1 if negative_passes else -0.1
    return {
        "benchmark_id": "cyclic_weekday_month_local_benchmark_v0",
        "model_ref": {"model_key": "pythia2_8b"},
        "metric_families": [
            "local_geometry_distortion",
            "observer_metric_error",
            "projection_shadow",
            "structural_observability",
        ],
        "distance_summaries_by_prompt_set": {
            "positive_v0": [layer_summary(layer_index=12, cosine_margin=0.2, euclidean_margin=0.3)],
            "negative_v0": [layer_summary(layer_index=12, cosine_margin=negative_margin, euclidean_margin=negative_margin)],
            "line_contrast_v0": [layer_summary(layer_index=12, cosine_margin=0.2, euclidean_margin=0.3)],
        },
    }


def real_execution_plan() -> dict[str, object]:
    return {
        "prompt_sets": [
            {
                "prompt_set_id": "weekdays_v0",
                "role": "positive_control",
                "ground_truth_topology": "S1",
                "structure_type": "cycle",
            },
            {
                "prompt_set_id": "months_v0",
                "role": "positive_control",
                "ground_truth_topology": "S1",
                "structure_type": "cycle",
            },
            {
                "prompt_set_id": "letters_multitemplate_v0",
                "role": "negative_control",
                "ground_truth_topology": "I",
                "structure_type": "line",
            },
            {
                "prompt_set_id": "weekdays_shuffled_labels_v0",
                "role": "negative_control",
                "ground_truth_topology": "S1_SHUFFLED_CONTROL",
                "structure_type": "cycle",
            },
            {
                "prompt_set_id": "months_shuffled_labels_v0",
                "role": "negative_control",
                "ground_truth_topology": "S1_SHUFFLED_CONTROL",
                "structure_type": "cycle",
            },
            {
                "prompt_set_id": "letters_multitemplate_shuffled_labels_v0",
                "role": "negative_control",
                "ground_truth_topology": "I_SHUFFLED_CONTROL",
                "structure_type": "line",
            },
        ]
    }


def matrix_for_edges(node_count: int, edges: list[tuple[int, int]]) -> list[list[float]]:
    edge_set = {tuple(sorted(edge)) for edge in edges}
    matrix = [[0.0 for _ in range(node_count)] for _ in range(node_count)]
    for left in range(node_count):
        for right in range(left + 1, node_count):
            value = 1.0 if (left, right) in edge_set else 10.0
            matrix[left][right] = value
            matrix[right][left] = value
    return matrix


def matrix_layer_summary(prompt_set_id: str, *, declared_structure: bool) -> dict[str, object]:
    prompt_set = load_prompt_set(Path.cwd(), prompt_set_id)
    node_count = len(prompt_set.structure_unit_ids or prompt_set.prompt_ids)
    if declared_structure:
        edges = structure_neighbor_pairs(prompt_set)
    else:
        edges = [(0, node) for node in range(1, node_count)]
        if prompt_set.structure and prompt_set.structure["type"] == "cycle":
            edges.append((1, 2))
    matrix = matrix_for_edges(node_count, edges)
    declared_edges = structure_neighbor_pairs(prompt_set)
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


def topology_metric_bundle() -> dict[str, object]:
    return {
        "benchmark_id": "cyclic_weekday_month_local_benchmark_v0",
        "model_ref": {"model_key": "pythia2_8b"},
        "metric_families": [
            "local_geometry_distortion",
            "observer_metric_error",
            "projection_shadow",
            "structural_observability",
        ],
        "distance_summaries_by_prompt_set": {
            "weekdays_v0": [matrix_layer_summary("weekdays_v0", declared_structure=True)],
            "months_v0": [matrix_layer_summary("months_v0", declared_structure=True)],
            "letters_multitemplate_v0": [matrix_layer_summary("letters_multitemplate_v0", declared_structure=True)],
            "weekdays_shuffled_labels_v0": [
                matrix_layer_summary("weekdays_shuffled_labels_v0", declared_structure=False)
            ],
            "months_shuffled_labels_v0": [matrix_layer_summary("months_shuffled_labels_v0", declared_structure=False)],
            "letters_multitemplate_shuffled_labels_v0": [
                matrix_layer_summary("letters_multitemplate_shuffled_labels_v0", declared_structure=False)
            ],
        },
    }


def control_mismatch_metric_bundle() -> dict[str, object]:
    bundle = topology_metric_bundle()
    summaries = bundle["distance_summaries_by_prompt_set"]
    assert isinstance(summaries, dict)
    summaries["weekdays_shuffled_labels_v0"] = [
        matrix_layer_summary("weekdays_shuffled_labels_v0", declared_structure=True)
    ]
    return bundle


def test_evaluate_control_expectations_passes_when_positive_passes_and_negative_fails() -> None:
    report = evaluate_control_expectations(execution_plan(), metric_bundle(negative_passes=False))

    assert report["passed"] is True
    assert report["positive_passed"] == 1
    assert report["shuffled_negative_failed"] == 1
    assert report["identity_negative_failed"] == 0
    assert report["identity_negative_total"] == 0
    assert report["topology_contrast_total"] == 1


def test_evaluate_control_expectations_fails_when_negative_control_passes() -> None:
    report = evaluate_control_expectations(execution_plan(), metric_bundle(negative_passes=True))

    assert report["passed"] is False
    assert report["shuffled_negative_failed"] == 0


def test_identity_controls_count_as_identity_negative_controls() -> None:
    report = evaluate_control_expectations(
        {
            "prompt_sets": [
                {
                    "prompt_set_id": "weekdays_identity_control_v0",
                    "role": "negative_control",
                    "concept_family": "weekday_cyclic_order_identity_control",
                    "ground_truth_topology": "S1_IDENTITY_CONTROL",
                    "structure_type": "cycle",
                }
            ]
        },
        {
            "distance_summaries_by_prompt_set": {
                "weekdays_identity_control_v0": [
                    layer_summary(layer_index=12, cosine_margin=-0.1, euclidean_margin=-0.1)
                ]
            }
        },
    )

    assert report["shuffled_negative_total"] == 0
    assert report["identity_negative_total"] == 1
    assert report["topology_contrast_total"] == 0
    assert report["identity_negative_failed"] == 1


def test_identity_control_pass_blocks_g3_separately_from_shuffled_controls() -> None:
    report = evaluate_control_expectations(
        {
            "prompt_sets": [
                {
                    "prompt_set_id": "positive_v0",
                    "role": "positive_control",
                    "ground_truth_topology": "S1",
                    "structure_type": "cycle",
                },
                {
                    "prompt_set_id": "negative_v0",
                    "role": "negative_control",
                    "ground_truth_topology": "S1_SHUFFLED_CONTROL",
                    "structure_type": "cycle",
                },
                {
                    "prompt_set_id": "weekdays_identity_control_v0",
                    "role": "negative_control",
                    "concept_family": "weekday_cyclic_order_identity_control",
                    "ground_truth_topology": "S1_IDENTITY_CONTROL",
                    "structure_type": "cycle",
                },
            ]
        },
        {
            "distance_summaries_by_prompt_set": {
                "positive_v0": [layer_summary(layer_index=12, cosine_margin=0.1, euclidean_margin=0.1)],
                "negative_v0": [layer_summary(layer_index=12, cosine_margin=-0.1, euclidean_margin=-0.1)],
                "weekdays_identity_control_v0": [
                    layer_summary(layer_index=12, cosine_margin=0.1, euclidean_margin=0.1)
                ],
            }
        },
    )

    assert report["passed"] is False
    assert report["shuffled_negative_failed"] == 1
    assert report["identity_negative_failed"] == 0


def test_build_computed_gate_report_blocks_claims_for_control_mismatch() -> None:
    report = build_computed_gate_report(
        execution_plan=real_execution_plan(),
        metric_bundle=control_mismatch_metric_bundle(),
        contract_validation={"valid": True},
        split_validation={"valid": True, "split_roles": ["PRIMARY_EVALUATION"]},
        report_package_validation={"valid": True},
        gate_report_id="gate_report_cyclic_weekday_month_contract_v0",
        repo_root=Path.cwd(),
    )

    assert report["overall_status"] == "FAIL"
    assert report["human_review_required"] is True
    assert "pythia2_8b" in report["limitations"][0]
    assert "Pythia 410M" not in report["limitations"][0]
    assert {gate["gate_id"]: gate["status"] for gate in report["gate_results"]}["G3_CONTROL_EXPECTATIONS"] == "FAIL"
    assert validate_gate_report(report)["valid"] is True


def test_evaluate_statistical_validity_uses_exact_cluster_relabeling() -> None:
    control_evaluation = {
        "prompt_results": [
            {"control_category": "positive_control", "cluster_effect": 4.0},
            {"control_category": "positive_control", "cluster_effect": 3.0},
            {"control_category": "positive_control", "cluster_effect": 2.0},
            {"control_category": "shuffled_negative_control", "cluster_effect": -1.0},
            {"control_category": "shuffled_negative_control", "cluster_effect": -2.0},
            {"control_category": "shuffled_negative_control", "cluster_effect": -3.0},
            {"control_category": "shuffled_negative_control", "cluster_effect": -4.0},
        ]
    }

    report = evaluate_statistical_validity(control_evaluation)

    assert report["passed"] is True
    assert report["p_upper"] <= 0.05
    assert report["comparison_cluster_count"] == 7
    assert report["identity_negative_cluster_count"] == 0


def test_evaluate_statistical_validity_reports_identity_controls_separately() -> None:
    control_evaluation = {
        "prompt_results": [
            {"control_category": "positive_control", "cluster_effect": 4.0},
            {"control_category": "positive_control", "cluster_effect": 3.0},
            {"control_category": "shuffled_negative_control", "cluster_effect": -1.0},
            {"control_category": "shuffled_negative_control", "cluster_effect": -2.0},
            {"control_category": "identity_negative_control", "cluster_effect": 0.5},
            {"control_category": "identity_negative_control", "cluster_effect": 0.25},
        ]
    }

    report = evaluate_statistical_validity(control_evaluation)

    assert report["identity_negative_cluster_count"] == 2
    assert report["shuffled_negative_cluster_count"] == 2
    assert report["identity_negative_mean_effect"] == 0.375
    assert report["comparison_negative_mean_effect"] == -0.5625


def test_evaluate_topology_validity_accepts_exact_cycle_line_and_shuffled_failures() -> None:
    report = evaluate_topology_validity(real_execution_plan(), topology_metric_bundle(), repo_root=Path.cwd())

    assert report["passed"] is True
    assert report["positive_cycle_passed"] == 2
    assert report["line_contrast_passed"] == 1
    assert report["shuffled_topology_failed"] == 3
    assert report["identity_topology_total"] == 0


def test_build_computed_gate_report_keeps_g4_claim_blocking_for_underpowered_clusters() -> None:
    report = build_computed_gate_report(
        execution_plan=real_execution_plan(),
        metric_bundle=topology_metric_bundle(),
        contract_validation={"valid": True},
        split_validation={"valid": True, "split_roles": ["PRIMARY_EVALUATION"]},
        report_package_validation={"valid": True},
        gate_report_id="gate_report_cyclic_weekday_month_contract_v0",
        repo_root=Path.cwd(),
    )

    gates = {gate["gate_id"]: gate for gate in report["gate_results"]}

    assert report["overall_status"] == "FAIL"
    assert gates["G4_STATISTICAL_VALIDITY"]["status"] == "FAIL"
    assert gates["G5_TOPOLOGY_VALIDITY"]["status"] == "PASS"
    assert validate_gate_report(report)["valid"] is True
