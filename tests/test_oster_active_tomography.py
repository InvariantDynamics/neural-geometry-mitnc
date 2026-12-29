from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from neural_geometry.cyclic_benchmark_gates import load_json
from neural_geometry.oster_active_tomography import (
    OSTER_ACTIVE_TOMOGRAPHY_VALIDATION_EVIDENCE_CLASS,
    build_oster_active_tomography_benchmark,
    main,
    validate_main,
    validate_oster_active_tomography_benchmark,
)
from neural_geometry.oster_synthetic_reconstruction_ladder import REQUIRED_FIXTURES


def test_oster_active_tomography_validates_fixture_ladder() -> None:
    report = build_oster_active_tomography_benchmark()
    validation = validate_oster_active_tomography_benchmark(report)

    assert validation["valid"] is True
    assert validation["fixture_count"] == len(REQUIRED_FIXTURES)
    assert report["summary"]["all_active_beats_random_mean"] is True
    assert report["summary"]["all_expected_candidates_top_k_after_active"] is True
    assert report["summary"]["failed_or_ambiguous_cases_preserved"] is True
    assert sorted(item["fixture_id"] for item in report["fixtures"]) == sorted(REQUIRED_FIXTURES)


def test_oster_active_tomography_preserves_action_metadata_without_rendering_edges() -> None:
    report = build_oster_active_tomography_benchmark()

    for fixture in report["fixtures"]:
        selected = fixture["selected_observation_action"]
        control = fixture["random_baseline_control"]
        assert selected["action_edge_rendered"] is False
        assert selected["action_id"].startswith("query_action_")
        assert "__" not in selected["action_id"]
        assert "query_edge_" not in selected["action_id"]
        assert selected["expected_entropy_reduction"] > 0.0
        assert fixture["posterior"]["actual_entropy_reduction"] > control["mean_actual_entropy_reduction"]
        assert fixture["action_space_summary"]["actions_rendered"] is False
        assert any(record.get("status") == "ambiguous_before_active_observation" for record in fixture["records"])


def test_oster_active_tomography_rejects_missing_observer_frame_field() -> None:
    report = build_oster_active_tomography_benchmark()
    del report["fixtures"][0]["records"][0]["observer_frame"]["projection_operator"]

    validation = validate_oster_active_tomography_benchmark(report)

    assert validation["valid"] is False
    assert "invalid_fixture_report" in validation["errors"]
    first_fixture_validation = validation["fixture_validations"][0]
    assert "invalid_oster_records" in first_fixture_validation["errors"]
    assert any("missing_observer_frame_field:projection_operator" in item["errors"] for item in first_fixture_validation["record_errors"])


def test_oster_active_tomography_rejects_non_improving_active_policy() -> None:
    report = build_oster_active_tomography_benchmark()
    fixture = report["fixtures"][0]
    fixture["random_baseline_control"]["active_beats_random_mean"] = False
    fixture["random_baseline_control"]["active_actual_entropy_reduction"] = 0.0
    report["summary"]["all_active_beats_random_mean"] = False

    validation = validate_oster_active_tomography_benchmark(report)

    assert validation["valid"] is False
    assert "invalid_fixture_report" in validation["errors"]
    assert "not_all_active_beats_random_mean" in validation["errors"]
    assert "active_did_not_beat_random_mean" in validation["fixture_validations"][0]["errors"]


def test_oster_active_tomography_rejects_action_id_that_renders_edge_endpoint() -> None:
    report = build_oster_active_tomography_benchmark()
    report["fixtures"][0]["selected_observation_action"]["action_id"] = "query_edge_c0__c5"

    validation = validate_oster_active_tomography_benchmark(report)

    assert validation["valid"] is False
    assert "invalid_fixture_report" in validation["errors"]
    assert "selected_action_id_renders_edge_endpoint" in validation["fixture_validations"][0]["errors"]


def test_oster_active_tomography_rejects_endpoint_like_opaque_action_id() -> None:
    report = build_oster_active_tomography_benchmark()
    report["fixtures"][0]["selected_observation_action"]["action_id"] = "query_action_c0_c5"

    validation = validate_oster_active_tomography_benchmark(report)

    assert validation["valid"] is False
    assert "invalid_fixture_report" in validation["errors"]
    assert "selected_action_id_renders_edge_endpoint" in validation["fixture_validations"][0]["errors"]


def test_oster_active_tomography_rejects_raw_payload_marker() -> None:
    report = build_oster_active_tomography_benchmark()
    report["fixtures"][0]["records"][0]["hidden_states"] = [[1.0, 2.0]]

    validation = validate_oster_active_tomography_benchmark(report)

    assert validation["valid"] is False
    assert "invalid_fixture_report" in validation["errors"]
    assert "prohibited_raw_payload_or_claim_marker_present" in validation["errors"]
    assert "fixtures[0].records[0].hidden_states" in validation["prohibited_key_paths"]


def test_oster_active_tomography_cli_writes_and_validates(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    output = tmp_path / "oster_active_tomography.json"

    main(["--repo-root", str(Path.cwd()), "--output", str(output)])
    validate_main(["--report", str(output)])

    captured = capsys.readouterr().out
    report: dict[str, Any] = load_json(output)
    assert OSTER_ACTIVE_TOMOGRAPHY_VALIDATION_EVIDENCE_CLASS in captured
    assert report["summary"]["all_active_beats_random_mean"] is True
