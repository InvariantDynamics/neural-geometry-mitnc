from __future__ import annotations

import copy

import numpy as np
import pytest

from neural_geometry.system_resonance_g4_execution import (
    analyze_records,
    build_cost_ledger,
)


def _records() -> list[dict[str, object]]:
    rng = np.random.default_rng(20260801)
    inputs = rng.standard_normal((30, 4))
    coefficient = np.array(
        [
            [0.8, -0.2, 0.4, 0.1],
            [-0.3, 0.7, 0.2, -0.5],
            [0.5, 0.1, -0.6, 0.3],
            [0.2, -0.4, 0.3, 0.9],
        ]
    )
    targets = np.array([0.15, -0.25, 0.35, 0.05]) + inputs @ coefficient
    flat = np.random.default_rng(20260802).standard_normal((30, 4))
    roles = ["shortcut_training"] * 15 + ["shortcut_calibration"] * 9 + ["primary_evaluation"] * 6
    return [
        {
            "group_id": f"g4_prospective__fixture_{index:02d}",
            "role": role,
            "input_vector": inputs[index].tolist(),
            "target_vector": targets[index].tolist(),
            "direct_replay_vector_max_absolute_error": 0.0,
            "flat_feature_vector": flat[index].tolist(),
            "baseline_total_flops": 19_046_006_784,
            "shortcut_frame_flops": 7_168,
        }
        for index, role in enumerate(roles)
    ]


def test_affine_positive_control_and_dual_cost_profiles() -> None:
    records = _records()
    result = analyze_records(records)
    cost = build_cost_ledger(records, result)
    assert result["primary_gate"]["predictive_shortcut_passed"] is True
    assert result["primary_gate"]["groups_within_tolerance"] == 6
    assert result["replication_opened"] is False
    assert cost["both_profiles_reported"] is True
    assert cost["profiles_blended"] is False
    assert cost["resource_profiles"][0]["shortcut_gain"] > 0
    assert cost["resource_profiles"][1]["eligibility_status"] == "unavailable_g4_requested_generation"


def test_nonfinite_record_fails_closed() -> None:
    records = copy.deepcopy(_records())
    records[0]["input_vector"][0] = float("nan")  # type: ignore[index]
    with pytest.raises(ValueError, match="finite"):
        analyze_records(records)
