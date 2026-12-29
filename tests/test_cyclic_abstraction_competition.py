from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from neural_geometry.cyclic_abstraction_competition import (
    build_abstraction_competition_diagnostics,
    main,
)


def execution_plan() -> dict[str, Any]:
    return {
        "benchmark_id": "cyclic_weekday_month_local_benchmark_v0",
        "model_ref": {"model_key": "test_model"},
        "frame_policy": {"layer_indices": [12], "token_position": "final_token"},
        "prompt_sets": [
            {
                "prompt_set_id": "months_v0",
                "role": "positive_control",
                "concept_family": "month_cyclic_order",
                "ground_truth_topology": "S1",
                "structure_type": "cycle",
            },
            {
                "prompt_set_id": "months_identity_control_v0",
                "role": "negative_control",
                "concept_family": "month_cyclic_order_identity_control",
                "ground_truth_topology": "S1_IDENTITY_CONTROL",
                "structure_type": "cycle",
            },
            {
                "prompt_set_id": "weekdays_v0",
                "role": "positive_control",
                "concept_family": "weekday_cyclic_order",
                "ground_truth_topology": "S1",
                "structure_type": "cycle",
            },
            {
                "prompt_set_id": "weekdays_identity_control_v0",
                "role": "negative_control",
                "concept_family": "weekday_cyclic_order_identity_control",
                "ground_truth_topology": "S1_IDENTITY_CONTROL",
                "structure_type": "cycle",
            },
        ],
    }


def matrix_from_groups(groups: list[str]) -> list[list[float]]:
    count = len(groups)
    matrix = [[0.0 for _ in range(count)] for _ in range(count)]
    for left in range(count):
        for right in range(left + 1, count):
            value = 0.0 if groups[left] == groups[right] else 1.0
            matrix[left][right] = value
            matrix[right][left] = value
    return matrix


def matrix_from_line(count: int) -> list[list[float]]:
    matrix = [[0.0 for _ in range(count)] for _ in range(count)]
    for left in range(count):
        for right in range(left + 1, count):
            value = float(abs(left - right))
            matrix[left][right] = value
            matrix[right][left] = value
    return matrix


def layer(matrix: list[list[float]]) -> dict[str, Any]:
    return {"layer_index": 12, "cosine_distance_matrix": matrix, "euclidean_distance_matrix": matrix}


def metric_bundle() -> dict[str, Any]:
    month_quarters = ["q1", "q1", "q1", "q2", "q2", "q2", "q3", "q3", "q3", "q4", "q4", "q4"]
    weekday_groups = ["workweek", "workweek", "workweek", "workweek", "workweek", "weekend", "weekend"]
    return {
        "benchmark_id": "cyclic_weekday_month_local_benchmark_v0",
        "model_ref": {"model_key": "test_model"},
        "frame_policy": {"layer_indices": [12], "token_position": "final_token"},
        "distance_summaries_by_prompt_set": {
            "months_v0": [layer(matrix_from_groups(month_quarters))],
            "months_identity_control_v0": [layer(matrix_from_line(12))],
            "weekdays_v0": [layer(matrix_from_groups(weekday_groups))],
            "weekdays_identity_control_v0": [layer(matrix_from_line(7))],
        },
    }


def families_by_id(report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {family["prompt_set_id"]: family for family in report["families"]}


def test_abstraction_competition_identifies_calendar_clusters() -> None:
    report = build_abstraction_competition_diagnostics(
        execution_plan=execution_plan(), metric_bundle=metric_bundle(), repo_root=Path.cwd()
    )

    families = families_by_id(report)

    assert report["schema_version"] == "sno.cyclic_abstraction_competition_diagnostics.v0"
    assert report["claim_classification"] == "diagnostic_not_benchmark_claim"
    assert families["months_v0"]["best_abstraction"] == "quarter_cluster"
    assert families["weekdays_v0"]["best_abstraction"] == "workweek_weekend_cluster"
    assert families["months_v0"]["wraparound_edge_rank"] is not None
    assert report["best_abstraction_counts"] == {"quarter_cluster": 1, "workweek_weekend_cluster": 1}


def test_abstraction_competition_does_not_embed_raw_payloads() -> None:
    report = build_abstraction_competition_diagnostics(
        execution_plan=execution_plan(), metric_bundle=metric_bundle(), repo_root=Path.cwd()
    )

    serialized = json.dumps(report, sort_keys=True)

    assert "cosine_distance_matrix" not in serialized
    assert "euclidean_distance_matrix" not in serialized
    assert "January comes before" not in serialized
    assert "Monday comes before" not in serialized
    assert "top_tokens" not in serialized
    assert "source_final_token" not in serialized


def test_abstraction_competition_cli_writes_outside_repo(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    execution_plan_path = tmp_path / "execution_plan.json"
    metric_bundle_path = tmp_path / "metric_bundle.json"
    output_path = tmp_path / "diagnostics" / "abstraction_competition.json"
    execution_plan_path.write_text(json.dumps(execution_plan(), indent=2, sort_keys=True) + "\n")
    metric_bundle_path.write_text(json.dumps(metric_bundle(), indent=2, sort_keys=True) + "\n")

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
    assert payload["family_count"] == 2
