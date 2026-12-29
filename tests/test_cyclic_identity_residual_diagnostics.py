from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file

from neural_geometry.cyclic_benchmark_runner import safe_key
from neural_geometry.cyclic_identity_residual_diagnostics import (
    activation_tensor_key,
    build_identity_residual_diagnostics,
    layer_summary_from_vectors,
    main,
)
from neural_geometry.prompt_sets import load_prompt_set


def residual_execution_plan() -> dict[str, Any]:
    return {
        "benchmark_id": "cyclic_weekday_month_local_benchmark_v0",
        "model_ref": {"model_key": "test_model"},
        "frame_policy": {"layer_indices": [12], "token_position": "final_token"},
        "prompt_sets": [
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


def circle_vectors(count: int) -> torch.Tensor:
    rows = []
    for index in range(count):
        angle = 2.0 * math.pi * index / count
        rows.append([math.cos(angle), math.sin(angle), 0.0, 0.0])
    return torch.tensor(rows, dtype=torch.float32)


def write_activation_fixture(path: Path, *, layer_index: int = 12) -> tuple[torch.Tensor, torch.Tensor]:
    weekday_count = 7
    identity_vectors = torch.tensor([[10.0, 0.0, 0.0, 0.0] for _ in range(weekday_count)], dtype=torch.float32)
    structural_vectors = circle_vectors(weekday_count)
    positive_vectors = identity_vectors + structural_vectors
    save_file(
        {
            activation_tensor_key("weekdays_v0", layer_index): positive_vectors.clone(),
            activation_tensor_key("weekdays_identity_control_v0", layer_index): identity_vectors.clone(),
            f"{safe_key('weekdays_v0')}__layer_{layer_index}__source_final_token": positive_vectors.clone(),
            f"{safe_key('weekdays_identity_control_v0')}__layer_{layer_index}__source_final_token": identity_vectors.clone(),
        },
        path,
    )
    return positive_vectors, identity_vectors


def residual_metric_bundle(positive_vectors: torch.Tensor, identity_vectors: torch.Tensor) -> dict[str, Any]:
    repo_root = Path.cwd()
    positive_prompt_set = load_prompt_set(repo_root, "weekdays_v0")
    identity_prompt_set = load_prompt_set(repo_root, "weekdays_identity_control_v0")
    return {
        "benchmark_id": "cyclic_weekday_month_local_benchmark_v0",
        "model_ref": {"model_key": "test_model"},
        "frame_policy": {"layer_indices": [12], "token_position": "final_token"},
        "distance_summaries_by_prompt_set": {
            "weekdays_v0": [layer_summary_from_vectors(vectors=positive_vectors, prompt_set=positive_prompt_set, layer_index=12)],
            "weekdays_identity_control_v0": [
                layer_summary_from_vectors(vectors=identity_vectors, prompt_set=identity_prompt_set, layer_index=12)
            ],
        },
    }


def test_identity_residual_diagnostics_reports_matched_pair(tmp_path: Path) -> None:
    activation_path = tmp_path / "activations.safetensors"
    positive_vectors, identity_vectors = write_activation_fixture(activation_path)

    report = build_identity_residual_diagnostics(
        execution_plan=residual_execution_plan(),
        metric_bundle=residual_metric_bundle(positive_vectors, identity_vectors),
        activation_path=activation_path,
        repo_root=Path.cwd(),
    )

    pair = report["identity_pairs"][0]

    assert report["schema_version"] == "sno.cyclic_identity_residual_diagnostics.v0"
    assert report["claim_classification"] == "diagnostic_not_benchmark_claim"
    assert report["identity_pair_count"] == 1
    assert pair["positive_prompt_set_id"] == "weekdays_v0"
    assert pair["identity_control_prompt_set_id"] == "weekdays_identity_control_v0"
    assert pair["unit_count"] == 7
    assert pair["residual_passed_any_neighbor_separation"] is True
    assert pair["residual_best_topology_rank"]["adjacency_auc"] > pair["identity_best_topology_rank"]["adjacency_auc"]
    assert pair["residual_minus_identity_adjacency_auc"] > 0.0


def test_identity_residual_diagnostics_do_not_embed_raw_payloads(tmp_path: Path) -> None:
    activation_path = tmp_path / "activations.safetensors"
    positive_vectors, identity_vectors = write_activation_fixture(activation_path)

    report = build_identity_residual_diagnostics(
        execution_plan=residual_execution_plan(),
        metric_bundle=residual_metric_bundle(positive_vectors, identity_vectors),
        activation_path=activation_path,
        repo_root=Path.cwd(),
    )

    serialized = json.dumps(report, sort_keys=True)

    assert "cosine_distance_matrix" not in serialized
    assert "euclidean_distance_matrix" not in serialized
    assert "Monday comes before" not in serialized
    assert "Monday is the same weekday as" not in serialized
    assert "source_final_token" not in serialized
    assert "top_tokens" not in serialized


def test_identity_residual_diagnostics_cli_writes_outside_repo(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    activation_path = tmp_path / "activations.safetensors"
    positive_vectors, identity_vectors = write_activation_fixture(activation_path)
    execution_plan_path = tmp_path / "execution_plan.json"
    metric_bundle_path = tmp_path / "metric_bundle.json"
    output_path = tmp_path / "diagnostics" / "identity_residual_diagnostics.json"
    execution_plan_path.write_text(json.dumps(residual_execution_plan(), indent=2, sort_keys=True) + "\n")
    metric_bundle_path.write_text(
        json.dumps(residual_metric_bundle(positive_vectors, identity_vectors), indent=2, sort_keys=True) + "\n"
    )

    main(
        [
            "--repo-root",
            str(Path.cwd()),
            "--execution-plan",
            str(execution_plan_path),
            "--metric-bundle",
            str(metric_bundle_path),
            "--activations",
            str(activation_path),
            "--output",
            str(output_path),
        ]
    )

    cli_output = capsys.readouterr().out
    payload = json.loads(output_path.read_text())
    assert '"valid": true' in cli_output
    assert payload["identity_pair_count"] == 1
