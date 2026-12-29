from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from neural_geometry.cyclic_benchmark_gates import load_json
from neural_geometry.oster_synthetic_reconstruction_ladder import (
    REQUIRED_FIXTURES,
    build_oster_synthetic_reconstruction_ladder,
    main,
    validate_main,
    validate_oster_synthetic_reconstruction_ladder,
)


def test_oster_synthetic_reconstruction_ladder_validates_required_fixtures() -> None:
    report = build_oster_synthetic_reconstruction_ladder()
    validation = validate_oster_synthetic_reconstruction_ladder(report)

    assert validation["valid"] is True
    assert validation["fixture_count"] == len(REQUIRED_FIXTURES)
    assert validation["passed_fixture_count"] == len(REQUIRED_FIXTURES)
    assert validation["all_primary_reconstructions_passed"] is True
    assert validation["all_controls_expose_ambiguity"] is True
    assert sorted(item["fixture_id"] for item in report["fixtures"]) == sorted(REQUIRED_FIXTURES)


def test_oster_synthetic_reconstruction_ladder_rejects_missing_fixture() -> None:
    report = build_oster_synthetic_reconstruction_ladder()
    report["fixtures"] = report["fixtures"][:-1]

    validation = validate_oster_synthetic_reconstruction_ladder(report)

    assert validation["valid"] is False
    assert "missing_required_fixtures" in validation["errors"]


def test_oster_synthetic_reconstruction_ladder_rejects_incorrect_top_candidate() -> None:
    report = build_oster_synthetic_reconstruction_ladder()
    fixture = report["fixtures"][0]
    fixture["primary_reconstruction"]["rankings"].insert(0, {"candidate_geometry_id": "wrong", "heldout_edge_recall": 0.0, "score": 2.0})
    fixture["primary_reconstruction"]["top_candidate_geometry_id"] = "wrong"
    fixture["primary_reconstruction"]["passed"] = False
    report["summary"]["all_primary_reconstructions_passed"] = False

    validation = validate_oster_synthetic_reconstruction_ladder(report)

    assert validation["valid"] is False
    assert "invalid_fixture_report" in validation["errors"]
    assert "not_all_primary_reconstructions_passed" in validation["errors"]
    assert any("expected_candidate_not_top" in item["errors"] for item in validation["fixture_validations"])


def test_oster_synthetic_reconstruction_ladder_rejects_control_that_hides_ambiguity() -> None:
    report = build_oster_synthetic_reconstruction_ladder()
    report["fixtures"][0]["destructive_masked_control"]["control_exposes_ambiguity"] = False
    report["summary"]["all_controls_expose_ambiguity"] = False

    validation = validate_oster_synthetic_reconstruction_ladder(report)

    assert validation["valid"] is False
    assert "invalid_fixture_report" in validation["errors"]
    assert "not_all_controls_expose_ambiguity" in validation["errors"]


def test_oster_synthetic_reconstruction_ladder_rejects_raw_payload_marker() -> None:
    report = build_oster_synthetic_reconstruction_ladder()
    report["fixtures"][0]["records"][0]["hidden_states"] = [[1.0, 2.0]]

    validation = validate_oster_synthetic_reconstruction_ladder(report)

    assert validation["valid"] is False
    assert "invalid_fixture_report" in validation["errors"]
    assert "prohibited_raw_payload_or_claim_marker_present" in validation["errors"]
    assert "fixtures[0].records[0].hidden_states" in validation["prohibited_key_paths"]


def test_oster_synthetic_reconstruction_ladder_cli_writes_and_validates(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    output = tmp_path / "oster_synthetic_reconstruction_ladder.json"

    main(["--repo-root", str(Path.cwd()), "--output", str(output)])
    validate_main(["--report", str(output)])

    captured = capsys.readouterr().out
    report: dict[str, Any] = load_json(output)
    assert "OSTER_SYNTHETIC_RECONSTRUCTION_LADDER_VALIDATION" in captured
    assert report["summary"]["all_primary_reconstructions_passed"] is True
