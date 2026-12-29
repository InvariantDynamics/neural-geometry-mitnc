from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from neural_geometry.cyclic_tomology_transition_matrix import (
    build_transition_matrix,
    main,
    package_main,
    validate_main,
    validate_matrix_package,
    write_matrix_package,
)


def catalog_fixture() -> dict[str, Any]:
    return {
        "schema_version": "sno.cyclic_tomology_pattern_catalog.v0",
        "claim_classification": "diagnostic_not_benchmark_claim",
        "profile_patterns": [
            {
                "model_key": "pythia70m",
                "prompt_set_id": "months_v0",
                "concept_family": "month_cyclic_order",
                "ground_truth_topology": "S1",
                "primary_pattern": "cycle_emergence",
                "last_dominant_frame": "cycle_distance",
                "assigned_patterns": [{"pattern_id": "cycle_emergence"}],
                "best_overall_layer": {"layer_index": 4, "full_r2": 0.20},
            },
            {
                "model_key": "pythia160m",
                "prompt_set_id": "months_v0",
                "concept_family": "month_cyclic_order",
                "ground_truth_topology": "S1",
                "primary_pattern": "stable_frame",
                "last_dominant_frame": "cycle_distance",
                "assigned_patterns": [{"pattern_id": "stable_frame"}],
                "best_overall_layer": {"layer_index": 6, "full_r2": 0.26},
            },
            {
                "model_key": "pythia410m",
                "prompt_set_id": "months_v0",
                "concept_family": "month_cyclic_order",
                "ground_truth_topology": "S1",
                "primary_pattern": "identity_capture",
                "last_dominant_frame": "identity_control_geometry",
                "assigned_patterns": [{"pattern_id": "identity_capture"}],
                "best_overall_layer": {"layer_index": 12, "full_r2": 0.60},
            },
            {
                "model_key": "pythia70m",
                "prompt_set_id": "weekdays_v0",
                "concept_family": "weekday_cyclic_order",
                "ground_truth_topology": "S1",
                "primary_pattern": "stable_frame",
                "last_dominant_frame": "line_distance",
                "assigned_patterns": [{"pattern_id": "stable_frame"}],
                "best_overall_layer": {"layer_index": 3, "full_r2": 0.30},
            },
        ],
    }


def test_transition_matrix_tracks_scale_sequences_without_payloads() -> None:
    matrix = build_transition_matrix(catalog_fixture())
    serialized = json.dumps(matrix, sort_keys=True)
    months = next(item for item in matrix["prompt_sequences"] if item["prompt_set_id"] == "months_v0")

    assert matrix["schema_version"] == "sno.cyclic_tomology_transition_matrix.v0"
    assert matrix["diagnostic_name"] == "structural_abstraction_tomology_transition_matrix"
    assert matrix["prompt_set_count"] == 2
    assert months["model_sequence"] == ["pythia70m", "pythia160m", "pythia410m"]
    assert months["primary_pattern_sequence"] == ["cycle_emergence", "stable_frame", "identity_capture"]
    assert months["changed_transition_count"] == 2
    assert months["identity_capture_onset_model"] == "pythia410m"
    assert months["phase_transition_candidates"]
    assert "prompt_text" not in serialized
    assert "top_tokens" not in serialized


def test_transition_matrix_cli_writes_outside_repo(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    catalog_path = tmp_path / "pattern_catalog.json"
    output_path = tmp_path / "transition_matrix.json"
    catalog_path.write_text(json.dumps(catalog_fixture(), indent=2, sort_keys=True) + "\n")

    main(["--repo-root", str(Path.cwd()), "--pattern-catalog", str(catalog_path), "--output", str(output_path)])

    output = capsys.readouterr().out
    payload = json.loads(output_path.read_text())
    assert '"valid": true' in output
    assert payload["prompt_set_count"] == 2


def test_transition_matrix_package_validation_rejects_json_payload_markers(tmp_path: Path) -> None:
    matrix = build_transition_matrix(catalog_fixture())
    report_dir = tmp_path / "transition_matrix_package"
    write_matrix_package(matrix, report_dir)

    assert validate_matrix_package(report_dir)["valid"] is True
    json_path = report_dir / "tomology_transition_matrix.json"
    tampered = json.loads(json_path.read_text())
    tampered["prompt_sequences"][0]["raw_marker"] = "prompt_text"
    json_path.write_text(json.dumps(tampered, indent=2, sort_keys=True) + "\n")

    invalid = validate_matrix_package(report_dir)
    assert invalid["valid"] is False
    assert "prohibited_raw_or_claim_text_present" in invalid["errors"]


def test_transition_matrix_package_cli_writes_and_validates(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    catalog_path = tmp_path / "pattern_catalog.json"
    report_dir = tmp_path / "transition_matrix_package"
    catalog_path.write_text(json.dumps(catalog_fixture(), indent=2, sort_keys=True) + "\n")

    package_main(["--repo-root", str(Path.cwd()), "--pattern-catalog", str(catalog_path), "--output-dir", str(report_dir)])
    validate_main(["--report-dir", str(report_dir)])

    output = capsys.readouterr().out
    assert '"valid": true' in output
    assert (report_dir / "tomology_transition_matrix.json").exists()
    assert (report_dir / "tomology_transition_matrix.md").exists()
