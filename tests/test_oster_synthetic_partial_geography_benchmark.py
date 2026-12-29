from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from neural_geometry.cyclic_benchmark_gates import load_json
from neural_geometry.oster_synthetic_partial_geography_benchmark import (
    EXPECTED_CANDIDATE_ID,
    build_oster_synthetic_partial_geography_benchmark,
    main,
    validate_main,
    validate_oster_synthetic_partial_geography_benchmark,
)


def test_oster_synthetic_benchmark_ranks_expected_candidate_and_validates() -> None:
    report = build_oster_synthetic_partial_geography_benchmark()
    validation = validate_oster_synthetic_partial_geography_benchmark(report)

    assert validation["valid"] is True
    assert report["primary_reconstruction"]["top_candidate_geometry_id"] == EXPECTED_CANDIDATE_ID
    assert report["primary_reconstruction"]["passed"] is True
    assert report["primary_reconstruction"]["heldout_validation_used_for_ranking"] is False
    assert report["destructive_masked_control"]["control_exposes_ambiguity"] is True
    assert {record["object_type"] for record in report["records"]} >= {"TomographyObservation", "PartialGeography", "CandidateGeometry", "ReconstructionAttempt"}


def test_oster_synthetic_benchmark_rejects_missing_observer_frame_field() -> None:
    report = build_oster_synthetic_partial_geography_benchmark()
    del report["records"][0]["observer_frame"]["projection_operator"]

    validation = validate_oster_synthetic_partial_geography_benchmark(report)

    assert validation["valid"] is False
    assert "invalid_oster_records" in validation["errors"]
    assert any("missing_observer_frame_field:projection_operator" in item["errors"] for item in validation["record_errors"])


def test_oster_synthetic_benchmark_rejects_raw_payload_marker() -> None:
    report = build_oster_synthetic_partial_geography_benchmark()
    report["records"][0]["hidden_states"] = [[1.0, 2.0]]

    validation = validate_oster_synthetic_partial_geography_benchmark(report)

    assert validation["valid"] is False
    assert "invalid_oster_records" in validation["errors"]
    assert "prohibited_raw_payload_or_claim_marker_present" in validation["errors"]
    assert "records[0].hidden_states" in validation["prohibited_key_paths"]


def test_oster_synthetic_benchmark_rejects_incorrect_top_candidate() -> None:
    report = build_oster_synthetic_partial_geography_benchmark()
    report["primary_reconstruction"]["rankings"].insert(0, {"candidate_geometry_id": "tree", "heldout_edge_recall": 0.0, "score": 2.0})
    report["primary_reconstruction"]["top_candidate_geometry_id"] = "tree"
    report["primary_reconstruction"]["passed"] = False

    validation = validate_oster_synthetic_partial_geography_benchmark(report)

    assert validation["valid"] is False
    assert "expected_candidate_not_top" in validation["errors"]
    assert "primary_reconstruction_not_passed" in validation["errors"]


def test_oster_synthetic_benchmark_rejects_control_that_hides_ambiguity() -> None:
    report = build_oster_synthetic_partial_geography_benchmark()
    report["destructive_masked_control"]["control_exposes_ambiguity"] = False

    validation = validate_oster_synthetic_partial_geography_benchmark(report)

    assert validation["valid"] is False
    assert "destructive_control_did_not_expose_ambiguity" in validation["errors"]


def test_oster_synthetic_benchmark_cli_writes_and_validates(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    output = tmp_path / "oster_synthetic_partial_geography_benchmark.json"

    main(["--repo-root", str(Path.cwd()), "--output", str(output)])
    validate_main(["--report", str(output)])

    captured = capsys.readouterr().out
    report: dict[str, Any] = load_json(output)
    assert "OSTER_SYNTHETIC_PARTIAL_GEOGRAPHY_BENCHMARK_VALIDATION" in captured
    assert report["primary_reconstruction"]["top_candidate_geometry_id"] == EXPECTED_CANDIDATE_ID
