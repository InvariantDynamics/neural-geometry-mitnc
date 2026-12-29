from __future__ import annotations

import json

from neural_geometry.metric_reports import (
    build_synthetic_experiment_summary,
    build_synthetic_sensitivity_summary,
    parse_seed_list,
    sensitivity_main,
    summary_main,
)


def test_synthetic_experiment_summary_enforces_positive_and_control_split() -> None:
    summary = build_synthetic_experiment_summary(seed=0)

    assert summary["schema_version"] == "sno.synthetic_experiment_summary.v0"
    assert summary["suite_id"] == "synthetic_projection_shadow_sanity_v0"
    assert summary["passed"] is True
    assert summary["case_count"] == 4
    assert [(case["fixture_kind"], case["actual_gate_passed"]) for case in summary["cases"]] == [
        ("circle", True),
        ("line", True),
        ("tree", True),
        ("destructive_projection", False),
    ]


def test_synthetic_experiment_summary_records_metric_evidence() -> None:
    summary = build_synthetic_experiment_summary(seed=0)
    destructive = summary["cases"][-1]

    assert destructive["expected_gate_passed"] is False
    assert destructive["case_passed"] is True
    assert destructive["projection_shadow"]["value"] > destructive["projection_shadow"]["threshold"]


def test_synthetic_experiment_cli_writes_json(tmp_path) -> None:  # type: ignore[no-untyped-def]
    output = tmp_path / "summary.json"
    summary_main(["--output", str(output)])

    payload = json.loads(output.read_text())
    assert payload["passed"] is True
    assert payload["gate"]["name"] == "SYNTHETIC_EXPERIMENT_GATE"


def test_synthetic_sensitivity_summary_records_condition_level_results() -> None:
    summary = build_synthetic_sensitivity_summary(seeds=(0, 1))

    assert summary["schema_version"] == "sno.synthetic_sensitivity_summary.v0"
    assert summary["suite_id"] == "synthetic_projection_shadow_sensitivity_v0"
    assert summary["passed"] is True
    assert summary["condition_count"] == len(summary["conditions"]) == 22
    assert all(condition["condition_passed"] is True for condition in summary["conditions"])
    assert {condition["seed"] for condition in summary["conditions"]} == {0, 1}


def test_synthetic_sensitivity_summary_keeps_negative_controls_explicit() -> None:
    summary = build_synthetic_sensitivity_summary(seeds=(0,))
    destructive_conditions = [
        condition for condition in summary["conditions"] if condition["fixture_kind"] == "destructive_projection"
    ]

    assert len(destructive_conditions) == 3
    assert all(condition["expected_gate_passed"] is False for condition in destructive_conditions)
    assert all(condition["actual_gate_passed"] is False for condition in destructive_conditions)
    assert all(
        condition["projection_shadow"]["value"] > condition["projection_shadow"]["threshold"]
        for condition in destructive_conditions
    )


def test_synthetic_sensitivity_cli_writes_json(tmp_path) -> None:  # type: ignore[no-untyped-def]
    output = tmp_path / "sensitivity.json"
    sensitivity_main(["--seeds", "0", "--output", str(output)])

    payload = json.loads(output.read_text())
    assert payload["passed"] is True
    assert payload["condition_count"] == 11
    assert payload["gate"]["name"] == "SYNTHETIC_SENSITIVITY_GATE"


def test_parse_seed_list_rejects_empty_input() -> None:
    try:
        parse_seed_list(",")
    except ValueError as error:
        assert "at least one seed" in str(error)
    else:
        raise AssertionError("expected empty seed list to fail")
