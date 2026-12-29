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
from neural_geometry.lab_index import build_lab_index, dashboard_html, validate_dashboard_content
from neural_geometry.signature_fidelity_dataset import build_signature_fidelity_dataset
from neural_geometry.signature_fidelity_mfkan_replay import (
    MFKAN_REPLAY_CLAIM_CLASSIFICATION,
    build_mfkan_replay_summary,
    build_mfkan_replay_sensitivity_summary,
    main,
    sensitivity_main,
    sensitivity_package_main,
    validate_main,
    validate_mfkan_replay_summary,
    validate_mfkan_replay_sensitivity_summary,
    validate_replay_sensitivity_package,
    validate_sensitivity_package_main,
    validate_sensitivity_main,
    write_replay_sensitivity_package,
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
    dataset = build_signature_fidelity_dataset(registry, source_registry_hash="b" * 64)
    while len(dataset["rows"]) < 6:
        duplicate = copy.deepcopy(dataset["rows"][-1])
        duplicate["row_id"] = f"{duplicate['row_id']}-copy-{len(dataset['rows'])}"
        duplicate["source_signature_id"] = f"{duplicate['source_signature_id']}-copy-{len(dataset['rows'])}"
        dataset["rows"].append(duplicate)
        dataset["row_count"] = len(dataset["rows"])
    for index, row in enumerate(dataset["rows"]):
        row["split_role"] = "METRIC_TRAINING" if index % 3 != 0 else "PRIMARY_EVALUATION"
        row["leakage_group_id"] = f"group-{index}"
    return dataset


def test_mfkan_replay_summary_is_metadata_only() -> None:
    report = build_mfkan_replay_summary(sample_dataset(), point_field_k=1, hidden_units=8, epochs=4)
    validation = validate_mfkan_replay_summary(report)
    serialized = json.dumps(report, sort_keys=True)

    assert report["schema_version"] == "sno.signature_fidelity_mfkan_replay.v0"
    assert report["claim_classification"] == MFKAN_REPLAY_CLAIM_CLASSIFICATION
    assert report["source_dataset"]["split_role_counts"] == {"METRIC_TRAINING": 4, "PRIMARY_EVALUATION": 2}
    assert report["validations"]["dataset_valid"] is True
    assert report["validations"]["mfkan_training_comparison_valid"] is True
    assert report["decision_boundary"]["status"] == "real_metadata_replay_only"
    assert set(report["candidate_metrics"]) == {
        "scalar_threshold",
        "nearest_centroid_metadata",
        "mfkan_metadata_basis_ridge_v0",
        "mfkan_point_field_basis_ridge_v0",
        "mfkan_basis_torch_mlp_v0",
    }
    assert validation["valid"] is True
    assert "prompt_text" not in serialized
    assert "top_tokens" not in serialized
    assert ".safetensors" not in serialized


def test_mfkan_replay_can_write_and_validate_comparison_package(tmp_path: Path) -> None:
    report = build_mfkan_replay_summary(
        sample_dataset(),
        point_field_k=1,
        hidden_units=8,
        epochs=4,
        comparison_package_dir=tmp_path / "comparison_package",
    )
    validation = validate_mfkan_replay_summary(report)

    assert validation["valid"] is True
    assert report["validations"]["comparison_package_valid"] is True
    assert (tmp_path / "comparison_package" / "manifest.json").exists()
    assert (tmp_path / "comparison_package" / "summary.md").exists()


def test_mfkan_replay_validator_rejects_raw_payload_markers() -> None:
    report = build_mfkan_replay_summary(sample_dataset(), point_field_k=1, hidden_units=8, epochs=4)
    report["logits"] = [0.1, 0.2]

    validation = validate_mfkan_replay_summary(report)

    assert validation["valid"] is False
    assert "prohibited_raw_payload_or_claim_marker_present" in validation["errors"]
    assert "logits" in validation["prohibited_key_paths"]


def test_mfkan_replay_cli_writes_and_validates_outside_repo(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    dataset_path = tmp_path / "signature_fidelity_dataset.json"
    report_path = tmp_path / "mfkan_replay.json"
    package_dir = tmp_path / "comparison_package"
    dataset_path.write_text(json.dumps(sample_dataset(), indent=2, sort_keys=True) + "\n")

    main([
        "--repo-root",
        str(Path.cwd()),
        "--dataset",
        str(dataset_path),
        "--output",
        str(report_path),
        "--comparison-package-dir",
        str(package_dir),
        "--point-field-k",
        "1",
        "--hidden-units",
        "8",
        "--epochs",
        "4",
    ])
    validate_main(["--report", str(report_path)])

    output = capsys.readouterr().out
    payload = json.loads(report_path.read_text())
    assert '"valid": true' in output
    assert payload["validations"]["comparison_package_valid"] is True
    assert (package_dir / "manifest.json").exists()


def test_mfkan_replay_sensitivity_summary_covers_seed_hidden_unit_grid() -> None:
    report = build_mfkan_replay_sensitivity_summary(
        sample_dataset(),
        seeds=["replay-a", "replay-b"],
        hidden_units=[4, 8],
        point_field_k=1,
        epochs=4,
    )
    validation = validate_mfkan_replay_sensitivity_summary(report)
    serialized = json.dumps(report, sort_keys=True)

    assert report["schema_version"] == "sno.signature_fidelity_mfkan_replay_sensitivity.v0"
    assert report["condition_count"] == 4
    assert {(row["seed"], row["hidden_units"]) for row in report["conditions"]} == {
        ("replay-a", 4),
        ("replay-a", 8),
        ("replay-b", 4),
        ("replay-b", 8),
    }
    assert validation["valid"] is True
    assert "prompt_text" not in serialized
    assert "top_tokens" not in serialized
    assert ".safetensors" not in serialized


def test_mfkan_replay_sensitivity_validator_rejects_condition_drift() -> None:
    report = build_mfkan_replay_sensitivity_summary(sample_dataset(), seeds=["drift"], hidden_units=[4], point_field_k=1, epochs=4)
    report["conditions"] = []

    validation = validate_mfkan_replay_sensitivity_summary(report)

    assert validation["valid"] is False
    assert "missing_conditions" in validation["errors"]
    assert "condition_count_mismatch" in validation["errors"]


def test_mfkan_replay_sensitivity_cli_writes_and_validates_outside_repo(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    dataset_path = tmp_path / "signature_fidelity_dataset.json"
    report_path = tmp_path / "mfkan_replay_sensitivity.json"
    dataset_path.write_text(json.dumps(sample_dataset(), indent=2, sort_keys=True) + "\n")

    sensitivity_main([
        "--repo-root",
        str(Path.cwd()),
        "--dataset",
        str(dataset_path),
        "--output",
        str(report_path),
        "--seeds",
        "cli-replay-a,cli-replay-b",
        "--hidden-units",
        "4,8",
        "--point-field-k",
        "1",
        "--epochs",
        "4",
    ])
    validate_sensitivity_main(["--report", str(report_path)])

    output = capsys.readouterr().out
    payload = json.loads(report_path.read_text())
    assert '"valid": true' in output
    assert payload["condition_count"] == 4


def test_mfkan_replay_sensitivity_package_writes_and_validates(tmp_path: Path) -> None:
    report = build_mfkan_replay_sensitivity_summary(sample_dataset(), seeds=["pkg-a", "pkg-b"], hidden_units=[4], point_field_k=1, epochs=4)
    paths = write_replay_sensitivity_package(report, tmp_path / "replay_sensitivity_package")
    validation = validate_replay_sensitivity_package(tmp_path / "replay_sensitivity_package")
    summary = (tmp_path / "replay_sensitivity_package" / "summary.md").read_text()

    assert validation["valid"] is True
    assert set(paths) == {"mfkan_replay_sensitivity", "validation", "summary", "manifest"}
    assert "## Sensitivity Grid" in summary
    assert "metadata-only replay sensitivity" in summary
    assert "prompt_text" not in summary
    assert "top_tokens" not in summary
    assert ".safetensors" not in summary


def test_mfkan_replay_sensitivity_package_validator_rejects_manifest_drift(tmp_path: Path) -> None:
    report = build_mfkan_replay_sensitivity_summary(sample_dataset(), seeds=["drift-pkg"], hidden_units=[4], point_field_k=1, epochs=4)
    package_dir = tmp_path / "replay_sensitivity_package"
    write_replay_sensitivity_package(report, package_dir)
    manifest_path = package_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["files"]["summary"]["sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")

    validation = validate_replay_sensitivity_package(package_dir)

    assert validation["valid"] is False
    assert "invalid_manifest_sha256_summary" in validation["errors"]


def test_mfkan_replay_sensitivity_package_cli_writes_and_validates_outside_repo(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    report_path = tmp_path / "mfkan_replay_sensitivity.json"
    package_dir = tmp_path / "replay_sensitivity_package"
    report = build_mfkan_replay_sensitivity_summary(sample_dataset(), seeds=["cli-pkg-a"], hidden_units=[4], point_field_k=1, epochs=4)
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")

    sensitivity_package_main([
        "--repo-root",
        str(Path.cwd()),
        "--sensitivity-report",
        str(report_path),
        "--output-dir",
        str(package_dir),
    ])
    validate_sensitivity_package_main(["--report-dir", str(package_dir)])

    output = capsys.readouterr().out
    assert '"valid": true' in output
    assert (package_dir / "manifest.json").exists()


def test_mfkan_replay_sensitivity_package_indexes_in_lab_dashboard(tmp_path: Path) -> None:
    package_dir = tmp_path / "replay_sensitivity_package"
    report = build_mfkan_replay_sensitivity_summary(
        sample_dataset(),
        seeds=["pipeline-a", "pipeline-b"],
        hidden_units=[4, 8],
        point_field_k=1,
        epochs=4,
    )
    write_replay_sensitivity_package(report, package_dir)

    index = build_lab_index(repo_root=Path.cwd(), scan_roots=[package_dir], lab_root=tmp_path / "lab")
    html = dashboard_html(index)
    validation = validate_dashboard_content(html, index=index)
    serialized = json.dumps(index, sort_keys=True) + html

    assert index["summary"]["mfkan_replay_sensitivity_package_count"] == 1
    assert index["mfkan_replay_sensitivity_packages"][0]["validation_valid"] is True
    assert "MFKAN replay sensitivity packages" in html
    assert validation["valid"] is True
    assert "prompt_text" not in serialized
    assert "top_tokens" not in serialized
    assert ".safetensors" not in serialized
