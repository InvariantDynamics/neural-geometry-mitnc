from __future__ import annotations

import json
from pathlib import Path

import pytest

from neural_geometry.signature_fidelity_synthetic_mfkan_gate import (
    SYNTHETIC_MFKAN_GATE_CLAIM_CLASSIFICATION,
    build_synthetic_mfkan_gate_summary,
    build_synthetic_mfkan_sensitivity_summary,
    main,
    sensitivity_main,
    validate_main,
    validate_synthetic_mfkan_gate_summary,
    validate_synthetic_mfkan_sensitivity_summary,
    validate_sensitivity_main,
)


def test_synthetic_mfkan_gate_summary_is_metadata_only_positive_control() -> None:
    report = build_synthetic_mfkan_gate_summary(count_per_label=4, seed="unit-gate", point_field_k=1, hidden_units=8, epochs=4)
    validation = validate_synthetic_mfkan_gate_summary(report)
    serialized = json.dumps(report, sort_keys=True)

    assert report["schema_version"] == "sno.signature_fidelity_synthetic_mfkan_gate.v0"
    assert report["claim_classification"] == SYNTHETIC_MFKAN_GATE_CLAIM_CLASSIFICATION
    assert report["source_dataset"]["row_count"] == 16
    assert report["source_dataset"]["split_assignment_present"] is True
    assert report["validations"]["synthetic_dataset_valid"] is True
    assert report["validations"]["mfkan_training_comparison_valid"] is True
    assert report["decision_boundary"]["status"] == "synthetic_positive_control_only"
    assert report["gate"]["status"] in {
        "pass_synthetic_signal_gate",
        "synthetic_dataset_invalid",
        "comparison_invalid",
        "missing_or_insufficient_runner_evaluation",
        "fail_no_injected_metadata_signal",
        "fail_training_control_not_degraded",
    }
    assert report["comparison_gate"]["status"] in {
        "pass_diagnostic_gate",
        "fail_no_baseline_improvement",
        "fail_control_not_degraded",
        "missing_comparable_accuracy",
        "missing_control_accuracy",
        "insufficient_rows",
    }
    assert set(report["candidate_metrics"]) == {
        "nearest_centroid_metadata",
        "mfkan_metadata_basis_ridge_v0",
        "mfkan_point_field_basis_ridge_v0",
        "mfkan_basis_torch_mlp_v0",
    }
    assert validation["valid"] is True
    assert "prompt_text" not in serialized
    assert "top_tokens" not in serialized
    assert ".safetensors" not in serialized


def test_synthetic_mfkan_gate_can_write_and_validate_comparison_package(tmp_path: Path) -> None:
    report = build_synthetic_mfkan_gate_summary(
        count_per_label=4,
        seed="package-gate",
        point_field_k=1,
        hidden_units=8,
        epochs=4,
        comparison_package_dir=tmp_path / "comparison_package",
    )
    validation = validate_synthetic_mfkan_gate_summary(report)

    assert validation["valid"] is True
    assert report["validations"]["comparison_package_valid"] is True
    assert (tmp_path / "comparison_package" / "manifest.json").exists()
    assert (tmp_path / "comparison_package" / "summary.md").exists()


def test_synthetic_mfkan_gate_validator_rejects_raw_payload_markers() -> None:
    report = build_synthetic_mfkan_gate_summary(count_per_label=4, seed="bad-gate", point_field_k=1, hidden_units=8, epochs=4)
    report["activation"] = {"path": "raw activation marker"}

    validation = validate_synthetic_mfkan_gate_summary(report)

    assert validation["valid"] is False
    assert "prohibited_raw_payload_or_claim_marker_present" in validation["errors"]
    assert "activation" in validation["prohibited_key_paths"]


def test_synthetic_mfkan_gate_cli_writes_and_validates_outside_repo(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    report_path = tmp_path / "synthetic_mfkan_gate.json"
    package_dir = tmp_path / "comparison_package"

    main([
        "--repo-root",
        str(Path.cwd()),
        "--output",
        str(report_path),
        "--comparison-package-dir",
        str(package_dir),
        "--count-per-label",
        "4",
        "--seed",
        "cli-gate",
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


def test_synthetic_mfkan_sensitivity_summary_covers_count_seed_grid() -> None:
    report = build_synthetic_mfkan_sensitivity_summary(counts=[4, 5], seeds=["sens-a", "sens-b"], point_field_k=1, hidden_units=8, epochs=4)
    validation = validate_synthetic_mfkan_sensitivity_summary(report)
    serialized = json.dumps(report, sort_keys=True)

    assert report["schema_version"] == "sno.signature_fidelity_synthetic_mfkan_sensitivity.v0"
    assert report["condition_count"] == 4
    assert {(row["count_per_label"], row["seed"]) for row in report["conditions"]} == {
        (4, "sens-a"),
        (4, "sens-b"),
        (5, "sens-a"),
        (5, "sens-b"),
    }
    assert validation["valid"] is True
    assert "prompt_text" not in serialized
    assert "top_tokens" not in serialized
    assert ".safetensors" not in serialized


def test_synthetic_mfkan_sensitivity_validator_rejects_grid_drift() -> None:
    report = build_synthetic_mfkan_sensitivity_summary(counts=[4], seeds=["sens-drift"], point_field_k=1, hidden_units=8, epochs=4)
    report["conditions"] = []

    validation = validate_synthetic_mfkan_sensitivity_summary(report)

    assert validation["valid"] is False
    assert "missing_conditions" in validation["errors"]
    assert "condition_count_mismatch" in validation["errors"]


def test_synthetic_mfkan_sensitivity_cli_writes_and_validates_outside_repo(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    report_path = tmp_path / "synthetic_mfkan_sensitivity.json"

    sensitivity_main([
        "--repo-root",
        str(Path.cwd()),
        "--output",
        str(report_path),
        "--counts",
        "4,5",
        "--seeds",
        "cli-sens-a,cli-sens-b",
        "--point-field-k",
        "1",
        "--hidden-units",
        "8",
        "--epochs",
        "4",
    ])
    validate_sensitivity_main(["--report", str(report_path)])

    output = capsys.readouterr().out
    payload = json.loads(report_path.read_text())
    assert '"valid": true' in output
    assert payload["condition_count"] == 4
