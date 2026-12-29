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
from neural_geometry.signature_fidelity_surrogate_comparison import (
    SURROGATE_COMPARISON_CLAIM_CLASSIFICATION,
    build_signature_fidelity_surrogate_comparison,
    main,
    package_main,
    validate_main,
    validate_package_main,
    validate_signature_fidelity_surrogate_comparison,
    validate_surrogate_comparison_package,
    write_surrogate_comparison_package,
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
    dataset = build_signature_fidelity_dataset(registry, source_registry_hash="c" * 64)
    while len(dataset["rows"]) < 4:
        duplicate = copy.deepcopy(dataset["rows"][-1])
        duplicate["row_id"] = f"{duplicate['row_id']}-copy-{len(dataset['rows'])}"
        duplicate["source_signature_id"] = f"{duplicate['source_signature_id']}-copy-{len(dataset['rows'])}"
        dataset["rows"].append(duplicate)
        dataset["row_count"] = len(dataset["rows"])
    for index, row in enumerate(dataset["rows"]):
        row["split_role"] = "METRIC_TRAINING" if index % 2 == 0 else "PRIMARY_EVALUATION"
        row["leakage_group_id"] = f"group-{index}"
    return dataset


def test_surrogate_comparison_report_is_metadata_only() -> None:
    report = build_signature_fidelity_surrogate_comparison(sample_dataset(), point_field_k=1)
    serialized = json.dumps(report, sort_keys=True)

    assert report["schema_version"] == "sno.signature_fidelity_surrogate_comparison.v0"
    assert report["claim_classification"] == SURROGATE_COMPARISON_CLAIM_CLASSIFICATION
    assert report["source_validations"]["baseline_observer_valid"] is True
    assert {row["candidate_id"] for row in report["candidates"]} == {
        "scalar_threshold",
        "nearest_centroid_metadata",
        "mfkan_metadata_basis_ridge_v0",
        "mfkan_point_field_basis_ridge_v0",
    }
    assert "mfkan_point_field_vs_metadata" in report["deltas"]
    assert report["controls"]["point_field_negative_controls"]
    assert "prompt_text" not in serialized
    assert "top_tokens" not in serialized
    assert ".safetensors" not in serialized
    assert validate_signature_fidelity_surrogate_comparison(report)["valid"] is True


def test_surrogate_comparison_validator_rejects_raw_payload_markers() -> None:
    report = build_signature_fidelity_surrogate_comparison(sample_dataset(), point_field_k=1)
    report["prompt_text"] = "raw prompt should not appear"

    validation = validate_signature_fidelity_surrogate_comparison(report)

    assert validation["valid"] is False
    assert "prohibited_raw_payload_or_claim_marker_present" in validation["errors"]
    assert "prompt_text" in validation["prohibited_key_paths"]


def test_surrogate_comparison_cli_writes_and_validates_outside_repo(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    dataset_path = tmp_path / "signature_fidelity_dataset.json"
    report_path = tmp_path / "surrogate_comparison_report.json"
    dataset_path.write_text(json.dumps(sample_dataset(), indent=2, sort_keys=True) + "\n")

    main([
        "--repo-root",
        str(Path.cwd()),
        "--dataset",
        str(dataset_path),
        "--output",
        str(report_path),
        "--point-field-k",
        "1",
    ])
    validate_main(["--report", str(report_path)])

    output = capsys.readouterr().out
    payload = json.loads(report_path.read_text())
    assert '"valid": true' in output
    assert payload["decision_boundary"]["status"] == "diagnostic_only"


def test_surrogate_comparison_package_contains_manifest_and_summary(tmp_path: Path) -> None:
    report = build_signature_fidelity_surrogate_comparison(sample_dataset(), point_field_k=1)
    paths = write_surrogate_comparison_package(report, tmp_path)
    validation = validate_surrogate_comparison_package(tmp_path)
    summary = Path(paths["summary"]).read_text()
    manifest = json.loads(Path(paths["manifest"]).read_text())

    assert validation["valid"] is True
    assert Path(paths["surrogate_comparison_report"]).exists()
    assert Path(paths["validation"]).exists()
    assert Path(paths["summary"]).exists()
    assert Path(paths["manifest"]).exists()
    assert "## Candidates" in summary
    assert "## Deltas" in summary
    assert "## Decision Boundary" in summary
    assert manifest["validation_valid"] is True
    assert set(manifest["files"]) == {"surrogate_comparison_report", "validation", "summary"}


def test_surrogate_comparison_package_validator_rejects_manifest_hash_drift(tmp_path: Path) -> None:
    write_surrogate_comparison_package(build_signature_fidelity_surrogate_comparison(sample_dataset(), point_field_k=1), tmp_path)
    (tmp_path / "summary.md").write_text("# Signature/Fidelity Surrogate Comparison Package\nmutated\n")

    validation = validate_surrogate_comparison_package(tmp_path)

    assert validation["valid"] is False
    assert "invalid_manifest_sha256_summary" in validation["errors"]


def test_surrogate_comparison_package_cli_writes_and_validates_outside_repo(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    dataset_path = tmp_path / "signature_fidelity_dataset.json"
    report_dir = tmp_path / "surrogate_comparison_package"
    dataset_path.write_text(json.dumps(sample_dataset(), indent=2, sort_keys=True) + "\n")

    package_main([
        "--repo-root",
        str(Path.cwd()),
        "--dataset",
        str(dataset_path),
        "--output-dir",
        str(report_dir),
        "--point-field-k",
        "1",
    ])
    validate_package_main(["--report-dir", str(report_dir)])

    output = capsys.readouterr().out
    assert '"valid": true' in output
    assert (report_dir / "manifest.json").exists()
