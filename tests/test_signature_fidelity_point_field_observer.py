from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from neural_geometry.cyclic_tomology_layer_profile import build_layer_profile
from neural_geometry.cyclic_tomology_open_registry import build_open_registry
from neural_geometry.cyclic_tomology_pattern_catalog import build_pattern_catalog
from neural_geometry.cyclic_tomology_transition_matrix import build_transition_matrix
from neural_geometry.signature_fidelity_dataset import build_signature_fidelity_dataset
from neural_geometry.signature_fidelity_point_field_observer import (
    POINT_FIELD_CLAIM_CLASSIFICATION,
    build_point_field_report,
    main,
    validate_main,
    validate_point_field_report,
)


def sample_atlas() -> dict[str, Any]:
    rows = []
    for layer, frame, full_r2, cycle, line in [
        (0, "cycle_distance", 0.20, 0.18, 0.01),
        (6, "line_distance", 0.35, 0.05, 0.25),
        (12, "cycle_distance", 0.70, 0.62, 0.02),
        (18, "line_distance", 0.74, 0.04, 0.66),
    ]:
        rows.append(
            {
                "model_key": "pythia-test",
                "benchmark_id": "cyclic_weekday_month_local_benchmark_v0",
                "prompt_set_id": "months_v0",
                "concept_family": "month_cyclic_order",
                "ground_truth_topology": "S1",
                "layer_index": layer,
                "metric": "cosine_distance",
                "dominant_frame": frame,
                "dominant_frame_r2": full_r2 - 0.01,
                "full_r2": full_r2,
                "cross_validated_r2": full_r2 - 0.05,
                "cycle_delta_r2_after_identity_and_line": 0.01,
                "cycle_share": cycle,
                "line_share": line,
                "identity_share": 0.02,
                "shared_collinear_explained_share": 0.03 + float(layer) / 100.0,
                "unexplained_residual_share": 1.0 - full_r2,
                "source_report": "decomposition.json",
            }
        )
    return {
        "schema_version": "sno.cyclic_structural_abstraction_tomography_atlas.v0",
        "claim_classification": "diagnostic_not_benchmark_claim",
        "rows": rows,
    }


def sample_dataset() -> dict[str, Any]:
    layer_profile = build_layer_profile(sample_atlas())
    pattern_catalog = build_pattern_catalog(layer_profile)
    transition_matrix = build_transition_matrix(pattern_catalog)
    registry = build_open_registry(layer_profile, pattern_catalog, transition_matrix)
    dataset = build_signature_fidelity_dataset(registry, source_registry_hash="a" * 64)
    while len(dataset["rows"]) < 4:
        duplicate = copy.deepcopy(dataset["rows"][-1])
        duplicate["row_id"] = f"{duplicate['row_id']}-copy-{len(dataset['rows'])}"
        duplicate["source_signature_id"] = f"{duplicate['source_signature_id']}-copy-{len(dataset['rows'])}"
        dataset["rows"].append(duplicate)
        dataset["row_count"] = len(dataset["rows"])
    return dataset


def test_point_field_report_is_metadata_only() -> None:
    report = build_point_field_report(sample_dataset(), k=2)
    serialized = json.dumps(report, sort_keys=True)

    assert report["schema_version"] == "sno.signature_fidelity_point_field_observer.v0"
    assert report["claim_classification"] == POINT_FIELD_CLAIM_CLASSIFICATION
    assert report["observer_frame"]["raw_coordinates_rendered"] is False
    assert report["field_summary"]["point_count"] >= 4
    assert report["field_summary"]["components"]
    control_ids = {control["control_id"] for control in report["negative_controls"]}
    assert "metric_swap_manhattan_distance" in control_ids
    assert "deterministic_shift_neighborhoods" in control_ids
    assert "prompt_text" not in serialized
    assert "top_tokens" not in serialized
    assert ".safetensors" not in serialized
    assert validate_point_field_report(report)["valid"] is True


def test_point_field_validator_rejects_raw_coordinate_rendering() -> None:
    report = build_point_field_report(sample_dataset(), k=2)
    report["observer_frame"]["raw_coordinates_rendered"] = True

    validation = validate_point_field_report(report)

    assert validation["valid"] is False
    assert "raw_coordinates_must_not_be_rendered" in validation["errors"]


def test_point_field_validator_rejects_raw_payload_markers() -> None:
    report = build_point_field_report(sample_dataset(), k=2)
    report["prompt_text"] = "raw prompt should not appear"

    validation = validate_point_field_report(report)

    assert validation["valid"] is False
    assert "prohibited_raw_payload_or_claim_marker_present" in validation["errors"]
    assert "prompt_text" in validation["prohibited_key_paths"]


def test_point_field_validator_requires_controls() -> None:
    report = build_point_field_report(sample_dataset(), k=2)
    report["negative_controls"] = []

    validation = validate_point_field_report(report)

    assert validation["valid"] is False
    assert "missing_metric_swap_control" in validation["errors"]
    assert "missing_randomized_neighborhood_control" in validation["errors"]


def test_point_field_cli_writes_and_validates_outside_repo(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    dataset_path = tmp_path / "signature_fidelity_dataset.json"
    report_path = tmp_path / "point_field_report.json"
    dataset_path.write_text(json.dumps(sample_dataset(), indent=2, sort_keys=True) + "\n")

    main([
        "--repo-root",
        str(Path.cwd()),
        "--dataset",
        str(dataset_path),
        "--output",
        str(report_path),
        "--k",
        "2",
    ])
    validate_main(["--report", str(report_path)])

    output = capsys.readouterr().out
    payload = json.loads(report_path.read_text())
    assert '"valid": true' in output
    assert payload["observer_frame"]["neighborhood_graph"] == "mutual_knn_graph"
