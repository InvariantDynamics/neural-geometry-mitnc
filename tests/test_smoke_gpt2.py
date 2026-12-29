from __future__ import annotations

from pathlib import Path

import pytest
import torch

from neural_geometry.smoke_gpt2 import (
    aggregate_prompt_vectors,
    assert_path_outside_repo,
    cyclic_neighbor_pairs,
    distance_unit_metadata,
    line_neighbor_pairs,
    model_cache_snapshot_path,
    non_neighbor_pairs,
    observer_frame,
    pairwise_distance_matrix,
    parse_layer_indices,
    select_final_non_padding_token,
    stable_run_id,
    structure_neighbor_pairs,
    summarize_pairwise_distances,
)
from neural_geometry.prompt_sets import load_prompt_set


def test_model_cache_snapshot_path_uses_hf_cache_layout(tmp_path: Path) -> None:
    path = model_cache_snapshot_path(tmp_path, "openai-community/gpt2", "abc123")

    assert path == tmp_path / "models--openai-community--gpt2" / "snapshots" / "abc123"


def test_observer_frame_names_no_projection_or_intervention() -> None:
    prompt_set = load_prompt_set(Path.cwd(), "weekdays_v0")
    frame = observer_frame("openai-community/gpt2", "abc123", [0, 6, 12], prompt_set)

    assert frame["model"] == "openai-community/gpt2"
    assert frame["revision"] == "abc123"
    assert frame["token_index"] == "final_token"
    assert frame["input_distribution"] == "fixed_public_weekday_sequence_prompts"
    assert frame["concept_family"] == "weekday_cyclic_order"
    assert frame["ground_truth_topology"] == "S1"
    assert frame["projection"] == "none"
    assert frame["metric"] == "summary_statistics_and_pairwise_distances"
    assert frame["intervention_family"] == "none"


def test_generated_artifacts_refuse_repo_paths(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()

    with pytest.raises(RuntimeError, match="inside repo"):
        assert_path_outside_repo(repo_root / "runs" / "bad", repo_root)

    assert_path_outside_repo(tmp_path / "lab" / "runs" / "ok", repo_root)


def test_stable_run_id_includes_prompt_set_identity() -> None:
    created_at = "2026-05-15T00:00:00.000001Z"

    positive = stable_run_id("distilgpt2", "distilbert/distilgpt2", "rev", "weekdays_v0", created_at)
    control = stable_run_id(
        "distilgpt2", "distilbert/distilgpt2", "rev", "weekdays_shuffled_labels_v0", created_at
    )

    assert positive != control


def test_parse_layer_indices_uses_model_defaults() -> None:
    assert parse_layer_indices(None, [0, 3, 6]) == [0, 3, 6]
    assert parse_layer_indices("1, 4,6", [0, 3, 6]) == [1, 4, 6]


def test_cyclic_neighbor_pairs_wraps_final_prompt() -> None:
    assert cyclic_neighbor_pairs(4) == [(0, 1), (1, 2), (2, 3), (3, 0)]
    assert non_neighbor_pairs(4, cyclic_neighbor_pairs(4)) == [(0, 2), (1, 3)]


def test_line_neighbor_pairs_do_not_wrap() -> None:
    assert line_neighbor_pairs(4) == [(0, 1), (1, 2), (2, 3)]
    assert non_neighbor_pairs(4, line_neighbor_pairs(4)) == [(0, 2), (0, 3), (1, 3)]


def test_structure_neighbor_pairs_use_declared_shuffled_cycle_indices() -> None:
    prompt_set = load_prompt_set(Path.cwd(), "weekdays_shuffled_labels_v0")

    neighbor_pairs = {tuple(sorted(pair)) for pair in structure_neighbor_pairs(prompt_set)}

    assert neighbor_pairs == {(0, 2), (0, 5), (1, 4), (1, 6), (2, 4), (3, 5), (3, 6)}


def test_adjacency_summary_uses_shuffled_structure_indices() -> None:
    prompt_set = load_prompt_set(Path.cwd(), "weekdays_shuffled_labels_v0")
    hidden_states = (torch.arange(7 * 2 * 4, dtype=torch.float32).reshape(7, 2, 4),)
    attention_mask = torch.ones((7, 2), dtype=torch.long)

    summary = summarize_pairwise_distances(hidden_states, [0], prompt_set, attention_mask)

    assert summary[0]["structure_neighbor_pair_count"] == 7
    assert summary[0]["adjacency_neighbor_rule"] == "cyclic successor in declared structure index order"


def test_pairwise_distance_matrix_cosine_and_euclidean() -> None:
    vectors = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])

    cosine = pairwise_distance_matrix(vectors, "cosine_distance")
    euclidean = pairwise_distance_matrix(vectors, "euclidean_distance")

    assert cosine.shape == (3, 3)
    assert cosine[0, 0].item() == 0.0
    assert cosine[0, 2].item() == pytest.approx(0.0)
    assert cosine[0, 1].item() == pytest.approx(1.0)
    assert euclidean[0, 2].item() == pytest.approx(0.0)
    assert euclidean[0, 1].item() == pytest.approx(2**0.5)


def test_select_final_non_padding_token_uses_attention_mask() -> None:
    hidden_state = torch.tensor(
        [
            [[1.0, 1.0], [2.0, 2.0], [99.0, 99.0]],
            [[3.0, 3.0], [4.0, 4.0], [5.0, 5.0]],
        ]
    )
    attention_mask = torch.tensor([[1, 1, 0], [1, 1, 1]])

    selected = select_final_non_padding_token(hidden_state, attention_mask)

    assert selected.tolist() == [[2.0, 2.0], [5.0, 5.0]]


def test_summarize_pairwise_distances_does_not_include_prompt_text() -> None:
    prompt_set = load_prompt_set(Path.cwd(), "weekdays_v0")
    hidden_states = tuple(torch.arange(7 * 2 * 4, dtype=torch.float32).reshape(7, 2, 4) + index for index in range(3))
    attention_mask = torch.ones((7, 2), dtype=torch.long)

    summary = summarize_pairwise_distances(hidden_states, [0, 2], prompt_set, attention_mask)

    assert [item["layer_index"] for item in summary] == [0, 2]
    assert summary[0]["state_shape"] == [7, 4]
    assert summary[0]["structure_neighbor_pair_count"] == 7
    assert summary[0]["non_neighbor_pair_count"] == 14
    assert "prompt_texts" not in summary[0]
    assert len(summary[0]["cosine_distance_matrix"]) == 7


def test_aggregate_prompt_vectors_averages_grouped_structure_units() -> None:
    prompt_set = load_prompt_set(Path.cwd(), "letters_multitemplate_v0")
    vectors = torch.arange(48 * 2, dtype=torch.float32).reshape(48, 2)

    grouped = aggregate_prompt_vectors(vectors, prompt_set)
    units = distance_unit_metadata(prompt_set)

    assert grouped.shape == (12, 2)
    assert grouped[0].tolist() == torch.mean(vectors[0:4], dim=0).tolist()
    assert grouped[1].tolist() == torch.mean(vectors[4:8], dim=0).tolist()
    assert units.unit_ids == [f"label_{letter}" for letter in "ABCDEFGHIJKL"]
    assert units.structure_indices == list(range(12))


def test_summarize_pairwise_distances_uses_grouped_units_for_multitemplate_prompt_set() -> None:
    prompt_set = load_prompt_set(Path.cwd(), "letters_multitemplate_v0")
    hidden_states = (torch.arange(48 * 2 * 4, dtype=torch.float32).reshape(48, 2, 4),)
    attention_mask = torch.ones((48, 2), dtype=torch.long)

    summary = summarize_pairwise_distances(hidden_states, [0], prompt_set, attention_mask)

    assert summary[0]["state_shape"] == [12, 4]
    assert summary[0]["source_state_shape"] == [48, 4]
    assert summary[0]["source_prompt_count"] == 48
    assert summary[0]["distance_unit_count"] == 12
    assert summary[0]["pair_count"] == 66
    assert summary[0]["structure_neighbor_pair_count"] == 11
    assert len(summary[0]["cosine_distance_matrix"]) == 12
