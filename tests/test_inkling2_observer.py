from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neural_geometry.cyclic_sno_metric_bridge import (
    build_full_rank_formal_v1_target_vector,
)
from neural_geometry.inkling2_observer import (
    FINAL_READOUT_INDEX,
    FORMAL_V1_METRIC_NAMES,
    MODEL_DIRECTORY_NAME,
    VISIT_COUNT,
    aggregate_unit_states,
    build_visit_schedule,
    capture_visit_states,
    expected_structure_distances,
    formal_v1_vector_from_prompt_states,
    formal_v1_vector_from_unit_states,
    select_observer_state,
    validate_model_config,
    validate_model_directory,
)
from neural_geometry.prompt_sets import load_prompt_set


ROOT = Path(__file__).resolve().parents[1]


def _frozen_config() -> dict:
    return {
        "architectures": ["Inkling2LoopForConditionalGeneration"],
        "model_type": "inkling2_loop",
        "eos_token_id": 200006,
        "text_config": {
            "model_type": "inkling2_loop_text",
            "hidden_size": 2304,
            "num_hidden_layers": 24,
            "vocab_size": 201024,
            "unpadded_vocab_size": 200058,
            "num_attention_heads": 24,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "sliding_window_size": 1024,
            "rel_extent": 1024,
            "n_layers_per_attn_res_block": 6,
            "loop_config": {
                "core_start": 6,
                "core_end": 18,
                "num_passes": 3,
                "is_varloop": False,
            },
        },
    }


def _unit_states(unit_count: int = 12) -> np.ndarray:
    angles = np.linspace(0.0, math.pi, unit_count)
    return np.stack(
        [
            np.cos(angles) + 1.5,
            np.sin(angles) + 0.5,
            np.linspace(0.1, 1.0, unit_count),
            np.linspace(1.0, 0.2, unit_count),
        ],
        axis=1,
    )


def test_visit_schedule_matches_omlx_loop_schedule() -> None:
    schedule = build_visit_schedule()
    assert len(schedule) == VISIT_COUNT == 48
    assert schedule[:18] == [(layer, 0) for layer in range(18)]
    assert schedule[18:30] == [(layer, 1) for layer in range(6, 18)]
    assert schedule[30:42] == [(layer, 2) for layer in range(6, 18)]
    assert schedule[42:48] == [(layer, 0) for layer in range(18, 24)]
    assert schedule[6][0] == schedule[18][0] == schedule[30][0] == 6
    assert schedule[FINAL_READOUT_INDEX - 1] == (23, 0)


def test_validate_model_config_accepts_frozen_shape_and_rejects_drift() -> None:
    report = validate_model_config(_frozen_config())
    assert report["valid"] is True
    assert report["errors"] == []
    assert report["visit_count"] == 48
    assert report["duplicate_loop_start_visits"] == [18, 30]

    drifted = _frozen_config()
    drifted["text_config"]["hidden_size"] = 1024
    report = validate_model_config(drifted)
    assert report["valid"] is False
    assert "text_config_hidden_size_mismatch" in report["errors"]

    loop_drift = _frozen_config()
    loop_drift["text_config"]["loop_config"]["num_passes"] = 2
    report = validate_model_config(loop_drift)
    assert report["valid"] is False
    assert "loop_num_passes_mismatch" in report["errors"]

    varloop = _frozen_config()
    varloop["text_config"]["loop_config"]["is_varloop"] = True
    report = validate_model_config(varloop)
    assert report["valid"] is False
    assert "loop_is_varloop_must_be_false" in report["errors"]


def test_validate_model_directory_rejects_wrong_name_and_missing_files(tmp_path: Path) -> None:
    wrong = tmp_path / "Wrong-Model-Name"
    wrong.mkdir()
    with pytest.raises(ValueError, match="directory name drifted"):
        validate_model_directory(wrong, verify_digests=False)

    incomplete = tmp_path / MODEL_DIRECTORY_NAME
    incomplete.mkdir()
    with pytest.raises(ValueError, match="model directory validation failed"):
        validate_model_directory(incomplete, verify_digests=False)


def test_capture_visit_states_maps_visits_and_final_readout() -> None:
    calls: list[dict] = []

    def fake_call(input_ids, *, capture_layer_ids, return_hidden):
        calls.append(
            {
                "input_ids": input_ids,
                "capture_layer_ids": list(capture_layer_ids),
                "return_hidden": return_hidden,
            }
        )
        return SimpleNamespace(
            hidden_states=[
                np.full((1, 3, 2), float(index), dtype=np.float32)
                for index in range(len(capture_layer_ids) + 1)
            ]
        )

    states = capture_visit_states(fake_call, np.zeros((1, 3), dtype=np.int64), [0, 12, 48])
    assert calls == [
        {
            "input_ids": calls[0]["input_ids"],
            "capture_layer_ids": [0, 12],
            "return_hidden": True,
        }
    ]
    assert sorted(states) == [0, 12, 48]
    assert states[0][0, 0, 0] == 0.0
    assert states[12][0, 0, 0] == 1.0
    assert states[48][0, 0, 0] == 2.0

    with pytest.raises(ValueError, match="must not be empty"):
        capture_visit_states(fake_call, np.zeros((1, 3), dtype=np.int64), [])
    with pytest.raises(ValueError, match="must be in 0..48"):
        capture_visit_states(fake_call, np.zeros((1, 3), dtype=np.int64), [49])

    def short_call(input_ids, *, capture_layer_ids, return_hidden):
        return SimpleNamespace(hidden_states=[np.zeros((1, 3, 2), dtype=np.float32)])

    with pytest.raises(ValueError, match="hidden-state count"):
        capture_visit_states(short_call, np.zeros((1, 3), dtype=np.int64), [0, 12])


def test_select_observer_state_supports_final_and_penultimate_with_mask() -> None:
    states = np.arange(2 * 4 * 2, dtype=np.float64).reshape(2, 4, 2)
    mask = np.array([[1, 1, 1, 1], [1, 1, 0, 0]])
    final = select_observer_state(states, token_position="final_token", attention_mask=mask)
    penultimate = select_observer_state(
        states, token_position="penultimate_token", attention_mask=mask
    )
    assert np.array_equal(final, states[[0, 1], [3, 1], :])
    assert np.array_equal(penultimate, states[[0, 1], [2, 0], :])
    with pytest.raises(ValueError, match="explicit attention mask"):
        select_observer_state(states, token_position="final_token")
    with pytest.raises(ValueError, match="unsupported token position"):
        select_observer_state(states, token_position="middle_token", attention_mask=mask)


def test_formal_v1_vector_from_unit_states_matches_g4_builder() -> None:
    prompt_set = load_prompt_set(ROOT, "clock_hours_v0")
    unit_states = _unit_states(unit_count=12)
    vector, metadata = formal_v1_vector_from_unit_states(unit_states, prompt_set)

    expected, neighbor_mask = expected_structure_distances(prompt_set)
    normalized = unit_states / np.linalg.norm(unit_states, axis=1)[:, None]
    cosine = np.clip(1.0 - normalized @ normalized.T, 0.0, None)
    np.fill_diagonal(cosine, 0.0)
    observed = [
        float(cosine[left, right])
        for left in range(12)
        for right in range(left + 1, 12)
    ]
    scale_fit = float(
        sum(a * b for a, b in zip(expected, observed))
        / sum(b * b for b in observed)
    )
    values = build_full_rank_formal_v1_target_vector(
        expected_distances=expected,
        observed_distances=observed,
        neighbor_mask=neighbor_mask,
        scale_fit=scale_fit,
        local_radius=1.0,
    )

    assert metadata["metric_names"] == list(FORMAL_V1_METRIC_NAMES)
    assert metadata["scale_fit"] == pytest.approx(scale_fit)
    assert metadata["neighbor_pair_count"] == sum(neighbor_mask)
    assert metadata["pair_count"] == 66
    assert metadata["unit_count"] == 12
    assert vector == pytest.approx([values[name] for name in FORMAL_V1_METRIC_NAMES])
    assert vector[2] != vector[3]
    assert metadata["metrics"]["LGD_v1"] != metadata["metrics"]["PSE_v1"]


def test_formal_v1_vector_from_prompt_states_aggregates_structure_units() -> None:
    prompt_set = load_prompt_set(ROOT, "compass_octants_v0")
    assert prompt_set.aggregation
    assert len(prompt_set.prompt_ids) == 24
    unit_states = _unit_states(unit_count=8)
    prompt_states = np.empty((len(prompt_set.prompt_ids), unit_states.shape[1]))
    for row, structure_index in enumerate(prompt_set.structure_indices):
        unit_positions = [
            position
            for position, unit_index in enumerate(prompt_set.structure_unit_indices)
            if unit_index == structure_index
        ]
        prompt_states[row] = unit_states[unit_positions[0]]

    aggregated, unit_indices = aggregate_unit_states(prompt_states, prompt_set)
    assert aggregated.shape == (8, 4)
    assert unit_indices == list(prompt_set.structure_unit_indices)
    assert np.allclose(aggregated, unit_states, atol=1e-12)

    vector, metadata = formal_v1_vector_from_prompt_states(prompt_states, prompt_set)
    assert metadata["prompt_count"] == 24
    assert metadata["unit_count"] == 8
    assert metadata["pair_count"] == 28
    assert len(vector) == 4


def test_formal_v1_vector_rejects_degenerate_inputs() -> None:
    prompt_set = load_prompt_set(ROOT, "clock_hours_v0")
    with pytest.raises(ValueError, match="at least three distance units"):
        formal_v1_vector_from_unit_states(_unit_states(unit_count=2)[:, :4], prompt_set)
    zero = np.zeros((12, 4))
    with pytest.raises(ValueError, match="nonzero finite norms"):
        formal_v1_vector_from_unit_states(zero, prompt_set)
    with pytest.raises(ValueError, match="prompt state count does not match"):
        aggregate_unit_states(np.zeros((3, 4)), prompt_set)
