from __future__ import annotations

import math
from pathlib import Path

import pytest

from neural_geometry.prompt_sets import load_prompt_set
from neural_geometry.structure_recovery import (
    average_ranks,
    build_structure_recovery_report,
    cyclic_graph_distances,
    line_graph_distances,
    score_distance_matrix,
    spearman_correlation,
)


def circle_distance_matrix(count: int) -> list[list[float]]:
    points = [(math.cos(2 * math.pi * index / count), math.sin(2 * math.pi * index / count)) for index in range(count)]
    matrix: list[list[float]] = []
    for left_x, left_y in points:
        row: list[float] = []
        for right_x, right_y in points:
            row.append(math.sqrt((left_x - right_x) ** 2 + (left_y - right_y) ** 2))
        matrix.append(row)
    return matrix


def line_distance_matrix(count: int) -> list[list[float]]:
    return [[float(abs(left - right)) for right in range(count)] for left in range(count)]


def test_average_ranks_handles_ties() -> None:
    assert average_ranks([10.0, 20.0, 20.0, 40.0]) == [1.0, 2.5, 2.5, 4.0]


def test_spearman_correlation_matches_monotone_order() -> None:
    assert spearman_correlation([1.0, 2.0, 3.0], [10.0, 20.0, 30.0]) == pytest.approx(1.0)
    assert spearman_correlation([1.0, 2.0, 3.0], [30.0, 20.0, 10.0]) == pytest.approx(-1.0)


def test_cyclic_graph_distances_wrap_on_cycle() -> None:
    assert cyclic_graph_distances([0, 1, 2, 3], 4) == [1.0, 2.0, 1.0, 1.0, 2.0, 1.0]


def test_line_graph_distances_do_not_wrap() -> None:
    assert line_graph_distances([0, 1, 2, 3]) == [1.0, 2.0, 3.0, 1.0, 2.0, 1.0]


def test_score_distance_matrix_detects_synthetic_circle_structure() -> None:
    score = score_distance_matrix(
        circle_distance_matrix(7), list(range(7)), {"type": "cycle", "cycle_size": 7}, permutations=200, seed=11
    )

    assert score["observed_spearman"] > 0.95
    assert score["permutation_percentile"] >= 0.95
    assert score["p_upper"] <= 0.1


def test_score_distance_matrix_detects_synthetic_line_structure() -> None:
    score = score_distance_matrix(
        line_distance_matrix(8), list(range(8)), {"type": "line", "line_size": 8}, permutations=200, seed=13
    )

    assert score["observed_spearman"] == pytest.approx(1.0)
    assert score["permutation_percentile"] >= 0.95


def test_build_structure_recovery_report_emits_gate_and_no_prompt_text() -> None:
    prompt_set = load_prompt_set(Path.cwd(), "weekdays_v0")
    matrix = circle_distance_matrix(7)
    report = build_structure_recovery_report(
        run_id="run_test",
        created_at="2026-05-15T00:00:00Z",
        model_id="synthetic",
        model_revision="fixture",
        prompt_set=prompt_set,
        distance_layers=[
            {
                "layer_index": 0,
                "state_shape": [7, 2],
                "cosine_distance_matrix": matrix,
                "euclidean_distance_matrix": matrix,
            }
        ],
        permutations=100,
        seed=7,
    )

    assert report["evidence_class"] == "EXPLORATORY_STRUCTURE_RECOVERY_SMOKE"
    assert report["exploratory_gate"]["passed"] is True
    assert report["prompt_text_persisted"] is False
    assert "prompt_texts" not in report
    assert report["layers"][0]["metrics"]["euclidean_distance"]["passed_exploratory_gate"] is True


def test_build_structure_recovery_report_supports_line_structure() -> None:
    prompt_set = load_prompt_set(Path.cwd(), "letters_v0")
    matrix = line_distance_matrix(12)
    report = build_structure_recovery_report(
        run_id="run_line_test",
        created_at="2026-05-15T00:00:00Z",
        model_id="synthetic",
        model_revision="fixture",
        prompt_set=prompt_set,
        distance_layers=[
            {
                "layer_index": 0,
                "state_shape": [12, 2],
                "cosine_distance_matrix": matrix,
                "euclidean_distance_matrix": matrix,
            }
        ],
        permutations=100,
        seed=19,
    )

    assert report["ground_truth_topology"] == "I"
    assert report["structure"]["type"] == "line"
    assert report["structure_indices"] == list(range(12))
    assert report["cycle_indices"] is None
    assert report["exploratory_gate"]["passed"] is True


def test_build_structure_recovery_report_scores_grouped_line_units() -> None:
    prompt_set = load_prompt_set(Path.cwd(), "letters_multitemplate_v0")
    matrix = line_distance_matrix(12)
    report = build_structure_recovery_report(
        run_id="run_grouped_line_test",
        created_at="2026-05-15T00:00:00Z",
        model_id="synthetic",
        model_revision="fixture",
        prompt_set=prompt_set,
        distance_layers=[
            {
                "layer_index": 0,
                "state_shape": [12, 2],
                "cosine_distance_matrix": matrix,
                "euclidean_distance_matrix": matrix,
            }
        ],
        permutations=100,
        seed=23,
    )

    assert report["aggregation"] == {
        "method": "mean_final_token_state",
        "group_field": "label",
        "unit_order": "structure_index",
    }
    assert len(report["prompt_ids"]) == 48
    assert report["distance_unit_ids"] == [f"label_{letter}" for letter in "ABCDEFGHIJKL"]
    assert report["labels"] == list("ABCDEFGHIJKL")
    assert report["prompt_structure_indices"] == [index for index in range(12) for _ in range(4)]
    assert report["structure_indices"] == list(range(12))
    assert report["exploratory_gate"]["passed"] is True
    assert "prompt_texts" not in report
