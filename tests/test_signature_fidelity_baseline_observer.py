from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from neural_geometry.signature_fidelity_baseline_observer import (
    BASELINE_OBSERVER_CLAIM_CLASSIFICATION,
    build_baseline_observer_report,
    main,
    package_main,
    validate_baseline_observer_report,
    validate_baseline_observer_package,
    validate_main,
    validate_package_main,
    write_baseline_observer_package,
)
from neural_geometry.signature_fidelity_dataset import build_signature_fidelity_dataset
from neural_geometry.cyclic_tomology_layer_profile import build_layer_profile
from neural_geometry.cyclic_tomology_open_registry import build_open_registry
from neural_geometry.cyclic_tomology_pattern_catalog import build_pattern_catalog
from neural_geometry.cyclic_tomology_transition_matrix import build_transition_matrix


def sample_atlas() -> dict[str, Any]:
    rows = []
    for layer, frame, full_r2, cycle, line in [
        (0, "cycle_distance", 0.20, 0.18, 0.01),
        (6, "line_distance", 0.35, 0.05, 0.25),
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


def sample_registry() -> dict[str, Any]:
    layer_profile = build_layer_profile(sample_atlas())
    pattern_catalog = build_pattern_catalog(layer_profile)
    transition_matrix = build_transition_matrix(pattern_catalog)
    return build_open_registry(layer_profile, pattern_catalog, transition_matrix)


def sample_dataset() -> dict[str, Any]:
    return build_signature_fidelity_dataset(sample_registry(), source_registry_hash="e" * 64)


def test_baseline_observer_report_is_metadata_only() -> None:
    report = build_baseline_observer_report(sample_dataset())
    serialized = json.dumps(report, sort_keys=True)

    assert report["schema_version"] == "sno.signature_fidelity_baseline_observer.v0"
    assert report["claim_classification"] == BASELINE_OBSERVER_CLAIM_CLASSIFICATION
    assert report["scope"]["mode"] == "descriptive_all_rows_only"
    assert report["scope"]["random_row_splits_used"] is False
    assert {baseline["baseline_id"] for baseline in report["baselines"]} == {"majority_class", "scalar_threshold", "nearest_centroid_metadata"}
    assert {control["control_id"] for control in report["negative_controls"]} == {"shuffled_labels", "randomized_features"}
    assert all(control["status"] == "run" for control in report["negative_controls"])
    assert "prompt_text" not in serialized
    assert "top_tokens" not in serialized
    assert ".safetensors" not in serialized
    assert validate_baseline_observer_report(report)["valid"] is True


def test_baseline_observer_uses_declared_train_eval_split() -> None:
    dataset = sample_dataset()
    original = dataset["rows"][0]
    train = dict(original)
    train["row_id"] = "train-row"
    train["source_signature_id"] = "train-signature"
    train["split_role"] = "METRIC_TRAINING"
    train["leakage_group_id"] = "train-group"
    eval_row = dict(original)
    eval_row["row_id"] = "eval-row"
    eval_row["source_signature_id"] = "eval-signature"
    eval_row["split_role"] = "PRIMARY_EVALUATION"
    eval_row["leakage_group_id"] = "eval-group"
    dataset["rows"] = [train, eval_row]
    dataset["row_count"] = 2

    report = build_baseline_observer_report(dataset)
    validation = validate_baseline_observer_report(report)

    assert report["scope"]["mode"] == "declared_train_eval_split"
    assert report["scope"]["split_ready"] is True
    assert report["scope"]["leakage_group_overlap"] == []
    assert report["baselines"][0]["result"]["row_count"] == 1
    assert validation["valid"] is True


def test_baseline_observer_negative_controls_report_accuracy() -> None:
    report = build_baseline_observer_report(sample_dataset())
    controls = {control["control_id"]: control for control in report["negative_controls"]}

    assert controls["shuffled_labels"]["scalar_threshold_accuracy"] is not None
    assert controls["shuffled_labels"]["majority_class_accuracy"] is not None
    assert controls["shuffled_labels"]["nearest_centroid_accuracy"] is not None
    assert controls["randomized_features"]["scalar_threshold_accuracy"] is not None
    assert controls["randomized_features"]["nearest_centroid_accuracy"] is not None
    assert controls["randomized_features"]["confusion_matrix"]


def test_baseline_observer_reports_calibration_diagnostics() -> None:
    report = build_baseline_observer_report(sample_dataset())
    baselines = {baseline["baseline_id"]: baseline for baseline in report["baselines"]}
    scalar = baselines["scalar_threshold"]["result"]
    centroid = baselines["nearest_centroid_metadata"]["result"]

    assert scalar["mean_confidence"] is not None
    assert scalar["multiclass_brier_score"] is not None
    assert scalar["reliability_table"]
    assert scalar["calibration_warning"] == "confidence values are deterministic heuristic proxies, not calibrated probabilities"
    assert centroid["mean_confidence"] is not None
    assert centroid["multiclass_brier_score"] is not None
    assert centroid["feature_names"]


def test_baseline_observer_nearest_centroid_uses_reference_rows() -> None:
    dataset = sample_dataset()
    original = dataset["rows"][0]
    train = dict(original)
    train["row_id"] = "train-row"
    train["source_signature_id"] = "train-signature"
    train["split_role"] = "METRIC_TRAINING"
    train["leakage_group_id"] = "train-group"
    eval_row = dict(original)
    eval_row["row_id"] = "eval-row"
    eval_row["source_signature_id"] = "eval-signature"
    eval_row["split_role"] = "PRIMARY_EVALUATION"
    eval_row["leakage_group_id"] = "eval-group"
    dataset["rows"] = [train, eval_row]
    dataset["row_count"] = 2

    report = build_baseline_observer_report(dataset)
    centroid = {baseline["baseline_id"]: baseline for baseline in report["baselines"]}["nearest_centroid_metadata"]["result"]

    assert centroid["reference_row_count"] == 1
    assert centroid["row_count"] == 1
    assert centroid["trained_label_count"] == 1


def test_baseline_observer_validator_rejects_leaky_split() -> None:
    dataset = sample_dataset()
    original = dataset["rows"][0]
    train = dict(original)
    train["row_id"] = "train-row"
    train["split_role"] = "METRIC_TRAINING"
    train["leakage_group_id"] = "shared-group"
    eval_row = dict(original)
    eval_row["row_id"] = "eval-row"
    eval_row["split_role"] = "PRIMARY_EVALUATION"
    eval_row["leakage_group_id"] = "shared-group"
    dataset["rows"] = [train, eval_row]
    dataset["row_count"] = 2

    report = build_baseline_observer_report(dataset)
    validation = validate_baseline_observer_report(report)

    assert validation["valid"] is False
    assert "train_eval_leakage_group_overlap" in validation["errors"]


def test_baseline_observer_validator_rejects_raw_payload_markers() -> None:
    report = build_baseline_observer_report(sample_dataset())
    report["prompt_text"] = "raw prompt should not appear"

    validation = validate_baseline_observer_report(report)

    assert validation["valid"] is False
    assert "prohibited_raw_payload_or_claim_marker_present" in validation["errors"]
    assert "prompt_text" in validation["prohibited_key_paths"]


def test_baseline_observer_validator_rejects_unrun_controls() -> None:
    report = build_baseline_observer_report(sample_dataset())
    report["negative_controls"][0]["status"] = "not_run"

    validation = validate_baseline_observer_report(report)

    assert validation["valid"] is False
    assert "negative_control_not_run" in validation["errors"]


def test_baseline_observer_cli_writes_and_validates_outside_repo(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    dataset_path = tmp_path / "signature_fidelity_dataset.json"
    report_path = tmp_path / "baseline_observer_report.json"
    dataset_path.write_text(json.dumps(sample_dataset(), indent=2, sort_keys=True) + "\n")

    main([
        "--repo-root",
        str(Path.cwd()),
        "--dataset",
        str(dataset_path),
        "--output",
        str(report_path),
    ])
    validate_main(["--report", str(report_path)])

    output = capsys.readouterr().out
    payload = json.loads(report_path.read_text())
    assert '"valid": true' in output
    assert payload["scope"]["mode"] == "descriptive_all_rows_only"


def test_baseline_observer_package_contains_manifest_and_summary(tmp_path: Path) -> None:
    report = build_baseline_observer_report(sample_dataset())
    paths = write_baseline_observer_package(report, tmp_path)
    validation = validate_baseline_observer_package(tmp_path)
    summary = Path(paths["summary"]).read_text()
    manifest = json.loads(Path(paths["manifest"]).read_text())

    assert validation["valid"] is True
    assert Path(paths["baseline_observer_report"]).exists()
    assert Path(paths["validation"]).exists()
    assert Path(paths["summary"]).exists()
    assert Path(paths["manifest"]).exists()
    assert "## Baselines" in summary
    assert "## Calibration Diagnostics" in summary
    assert "## Negative Controls" in summary
    assert manifest["validation_valid"] is True
    assert set(manifest["files"]) == {"baseline_observer_report", "validation", "summary"}


def test_baseline_observer_package_validator_rejects_manifest_hash_drift(tmp_path: Path) -> None:
    write_baseline_observer_package(build_baseline_observer_report(sample_dataset()), tmp_path)
    (tmp_path / "summary.md").write_text("# Signature/Fidelity Baseline Observer Package\nmutated\n")

    validation = validate_baseline_observer_package(tmp_path)

    assert validation["valid"] is False
    assert "invalid_manifest_sha256_summary" in validation["errors"]


def test_baseline_observer_package_cli_writes_and_validates_outside_repo(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    dataset_path = tmp_path / "signature_fidelity_dataset.json"
    package_dir = tmp_path / "baseline_observer_package"
    dataset_path.write_text(json.dumps(sample_dataset(), indent=2, sort_keys=True) + "\n")

    package_main([
        "--repo-root",
        str(Path.cwd()),
        "--dataset",
        str(dataset_path),
        "--output-dir",
        str(package_dir),
    ])
    validate_package_main(["--report-dir", str(package_dir)])

    output = capsys.readouterr().out
    assert '"valid": true' in output
    assert (package_dir / "manifest.json").exists()
