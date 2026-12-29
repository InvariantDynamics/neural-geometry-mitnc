from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from neural_geometry.cyclic_abstraction_competition import candidate_abstractions, pair_values
from neural_geometry.cyclic_abstraction_decomposition import (
    build_abstraction_decomposition_diagnostics,
    contribution_shares,
    cycle_delta_after_identity_and_line,
    fit_frame_set,
    main,
    r_squared,
)
from neural_geometry.prompt_sets import load_prompt_set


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
        ],
    }


def matrix_from_vector(values: list[float], count: int) -> list[list[float]]:
    matrix = [[0.0 for _ in range(count)] for _ in range(count)]
    index = 0
    for left in range(count):
        for right in range(left + 1, count):
            matrix[left][right] = values[index]
            matrix[right][left] = values[index]
            index += 1
    return matrix


def layer(matrix: list[list[float]]) -> dict[str, Any]:
    return {"layer_index": 12, "cosine_distance_matrix": matrix, "euclidean_distance_matrix": matrix}


def synthetic_month_metric_bundle() -> dict[str, Any]:
    prompt_set = load_prompt_set(Path.cwd(), "months_v0")
    candidates = candidate_abstractions(prompt_set)
    line = pair_values(candidates["line_distance"])
    cycle = pair_values(candidates["cycle_distance"])
    quarter = pair_values(candidates["quarter_cluster"])
    observed = [(0.70 * line_value) + (0.20 * quarter_value) + (0.10 * cycle_value) for line_value, quarter_value, cycle_value in zip(line, quarter, cycle, strict=True)]
    return {
        "benchmark_id": "cyclic_weekday_month_local_benchmark_v0",
        "model_ref": {"model_key": "test_model"},
        "frame_policy": {"layer_indices": [12], "token_position": "final_token"},
        "distance_summaries_by_prompt_set": {
            "months_v0": [layer(matrix_from_vector(observed, 12))],
            "months_identity_control_v0": [layer(candidates["season_cluster"])],
        },
    }


def families_by_id(report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {family["prompt_set_id"]: family for family in report["families"]}


def test_fit_frame_set_recovers_synthetic_mixture_direction() -> None:
    candidate_vectors = {
        "line_distance": [0.0, 1.0, 2.0, 3.0, 4.0],
        "cluster_distance": [0.0, 0.0, 1.0, 1.0, 1.0],
        "cycle_distance": [0.0, 1.0, 1.0, 1.0, 0.0],
    }
    observed = [
        0.70 * line + 0.20 * cluster + 0.10 * cycle
        for line, cluster, cycle in zip(
            candidate_vectors["line_distance"], candidate_vectors["cluster_distance"], candidate_vectors["cycle_distance"], strict=True
        )
    ]

    fit = fit_frame_set(observed, candidate_vectors)

    assert fit["r2"] > 0.99
    assert fit["coefficients"]["line_distance"] > fit["coefficients"]["cluster_distance"] > 0.0


def test_r_squared_reports_negative_generalization_without_clipping() -> None:
    assert r_squared([0.0, 1.0, 2.0], [10.0, 10.0, 10.0]) < 0.0


def test_cycle_delta_requires_identity_and_line_base_frames() -> None:
    observed = [0.0, 1.0, 2.0, 3.0]
    candidates = {"line_distance": [0.0, 1.0, 2.0, 3.0], "cycle_distance": [0.0, 1.0, 1.0, 0.0]}

    assert cycle_delta_after_identity_and_line(observed, candidates) is None


def test_contribution_shares_reports_shared_collinear_explained_variance() -> None:
    shares = contribution_shares({"line_distance": 0.0, "cycle_distance": 0.0}, full_r2=1.0)

    assert shares["shared_collinear_explained"] == 1.0
    assert shares["unexplained_residual"] == 0.0


def test_abstraction_decomposition_reports_layered_frame_contributions() -> None:
    report = build_abstraction_decomposition_diagnostics(
        execution_plan=execution_plan(), metric_bundle=synthetic_month_metric_bundle(), repo_root=Path.cwd()
    )

    family = families_by_id(report)["months_v0"]
    best_decomposition = family["layer_metric_decompositions"][0]

    assert report["schema_version"] == "sno.cyclic_abstraction_decomposition_diagnostics.v0"
    assert report["diagnostic_name"] == "structural_abstraction_tomography"
    assert report["claim_classification"] == "diagnostic_not_benchmark_claim"
    assert family["dominant_frame"] == "line_distance"
    assert best_decomposition["full_r2"] > 0.99
    assert "cycle_delta_r2_after_identity_and_line" in best_decomposition
    assert "identity_control_geometry" in best_decomposition["standardized_coefficients"]
    assert "unexplained_residual" in best_decomposition["contribution_shares"]


def test_abstraction_decomposition_does_not_embed_raw_payloads() -> None:
    report = build_abstraction_decomposition_diagnostics(
        execution_plan=execution_plan(), metric_bundle=synthetic_month_metric_bundle(), repo_root=Path.cwd()
    )

    serialized = json.dumps(report, sort_keys=True)

    assert "cosine_distance_matrix" not in serialized
    assert "euclidean_distance_matrix" not in serialized
    assert "January comes before" not in serialized
    assert "top_tokens" not in serialized
    assert "source_final_token" not in serialized


def test_abstraction_decomposition_cli_writes_outside_repo(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    execution_plan_path = tmp_path / "execution_plan.json"
    metric_bundle_path = tmp_path / "metric_bundle.json"
    output_path = tmp_path / "diagnostics" / "abstraction_decomposition.json"
    execution_plan_path.write_text(json.dumps(execution_plan(), indent=2, sort_keys=True) + "\n")
    metric_bundle_path.write_text(json.dumps(synthetic_month_metric_bundle(), indent=2, sort_keys=True) + "\n")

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
    assert payload["family_count"] == 1
