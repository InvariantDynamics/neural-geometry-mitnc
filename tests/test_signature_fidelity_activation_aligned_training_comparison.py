from __future__ import annotations
# pyright: reportImplicitRelativeImport=false, reportMissingImports=false, reportMissingTypeArgument=false

import json
from pathlib import Path

import pytest

from neural_geometry.signature_fidelity_activation_aligned_baseline_observer import build_aligned_activation_baseline_observer_report
from neural_geometry.signature_fidelity_activation_aligned_training_comparison import (
    ALIGNED_TRAINING_COMPARISON_CLAIM_CLASSIFICATION,
    build_aligned_activation_training_comparison,
    build_aligned_activation_training_sensitivity_summary,
    main,
    package_main,
    sensitivity_main,
    sensitivity_package_main,
    validate_aligned_activation_training_comparison,
    validate_aligned_activation_training_comparison_package,
    validate_aligned_activation_training_sensitivity_package,
    validate_aligned_activation_training_sensitivity_summary,
    validate_main,
    validate_package_main,
    validate_sensitivity_main,
    validate_sensitivity_package_main,
    write_aligned_activation_training_comparison_package,
    write_aligned_activation_training_sensitivity_package,
)
from neural_geometry.signature_fidelity_activation_aligned_training_runner import build_aligned_activation_training_run
from test_signature_fidelity_activation_aligned_baseline_observer import aligned_dataset
from test_signature_fidelity_activation_aligned_training_runner import valid_training_contract


def baseline_report() -> dict:
    return build_aligned_activation_baseline_observer_report(aligned_dataset())


def training_run() -> dict:
    dataset = aligned_dataset()
    return build_aligned_activation_training_run(
        aligned_rows_dataset=dataset,
        aligned_training_contract=valid_training_contract(dataset),
        hidden_units=8,
        epochs=4,
    )


def test_aligned_activation_training_comparison_is_diagnostic_and_safe() -> None:
    report = build_aligned_activation_training_comparison(
        aligned_activation_baseline_report=baseline_report(),
        aligned_activation_training_run=training_run(),
    )
    validation = validate_aligned_activation_training_comparison(report)
    serialized = json.dumps(report, sort_keys=True)

    assert report["schema_version"] == "sno.signature_fidelity_activation_aligned_training_comparison.v0"
    assert report["claim_classification"] == ALIGNED_TRAINING_COMPARISON_CLAIM_CLASSIFICATION
    assert report["source_validations"]["aligned_activation_baseline_valid"] is True
    assert report["source_validations"]["aligned_activation_training_run_valid"] is True
    assert report["scope"]["grouped_split_ready"] is True
    assert {row["candidate_id"] for row in report["candidates"]} == {
        "aligned_activation_majority_class",
        "aligned_activation_linear_ridge",
        "aligned_activation_nearest_centroid",
        "aligned_activation_neural_runner",
    }
    assert report["gate"]["status"] in {
        "pass_diagnostic_gate",
        "insufficient_rows",
        "missing_comparable_accuracy",
        "fail_no_aligned_baseline_improvement",
        "missing_comparable_brier",
        "fail_no_aligned_brier_improvement",
        "missing_control_accuracy",
        "fail_control_not_degraded",
    }
    assert "runner_vs_aligned_linear_ridge" in report["deltas"]
    assert report["controls"]["training_controls_ready"] is True
    assert report["decision_boundary"]["status"] == "diagnostic_only"
    assert "prompt_text" not in serialized
    assert "top_tokens" not in serialized
    assert ".safetensors" not in serialized
    assert ".jsonl" not in serialized
    assert validation["valid"] is True


def test_aligned_activation_training_comparison_validator_rejects_missing_control() -> None:
    run = training_run()
    run["negative_controls"] = run["negative_controls"][:1]
    report = build_aligned_activation_training_comparison(
        aligned_activation_baseline_report=baseline_report(),
        aligned_activation_training_run=run,
    )
    validation = validate_aligned_activation_training_comparison(report)

    assert validation["valid"] is False
    assert "source_report_validation_not_valid" in validation["errors"]
    assert "required_controls_not_ready" in validation["errors"]


def test_aligned_activation_training_comparison_validator_rejects_raw_payload_markers() -> None:
    report = build_aligned_activation_training_comparison(
        aligned_activation_baseline_report=baseline_report(),
        aligned_activation_training_run=training_run(),
    )
    report["activations"] = [[1.0, 2.0]]
    validation = validate_aligned_activation_training_comparison(report)

    assert validation["valid"] is False
    assert "prohibited_raw_payload_or_claim_marker_present" in validation["errors"]
    assert "activations" in validation["prohibited_key_paths"]


def test_aligned_activation_training_comparison_package_contains_gate(tmp_path: Path) -> None:
    report = build_aligned_activation_training_comparison(
        aligned_activation_baseline_report=baseline_report(),
        aligned_activation_training_run=training_run(),
    )
    paths = write_aligned_activation_training_comparison_package(report, tmp_path)
    validation = validate_aligned_activation_training_comparison_package(tmp_path)
    summary = Path(paths["summary"]).read_text()
    manifest = json.loads(Path(paths["manifest"]).read_text())

    assert validation["valid"] is True
    assert "## Diagnostic Gate" in summary
    assert "## Raw Payload Policy" in summary
    assert manifest["validation_valid"] is True
    assert set(manifest["files"]) == {"aligned_activation_training_comparison_report", "validation", "summary"}


def test_aligned_activation_training_comparison_package_validator_rejects_manifest_hash_drift(tmp_path: Path) -> None:
    report = build_aligned_activation_training_comparison(
        aligned_activation_baseline_report=baseline_report(),
        aligned_activation_training_run=training_run(),
    )
    write_aligned_activation_training_comparison_package(report, tmp_path)
    (tmp_path / "summary.md").write_text("# Signature/Fidelity Aligned Activation Training Comparison Package\nmutated\n")

    validation = validate_aligned_activation_training_comparison_package(tmp_path)

    assert validation["valid"] is False
    assert "invalid_manifest_sha256_summary" in validation["errors"]


def test_aligned_activation_training_comparison_cli_writes_and_validates_outside_repo(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    baseline_path = tmp_path / "aligned_baseline.json"
    run_path = tmp_path / "aligned_training_run.json"
    comparison_path = tmp_path / "aligned_training_comparison.json"
    baseline_path.write_text(json.dumps(baseline_report(), indent=2, sort_keys=True) + "\n")
    run_path.write_text(json.dumps(training_run(), indent=2, sort_keys=True) + "\n")

    main([
        "--repo-root",
        str(Path.cwd()),
        "--aligned-activation-baseline-report",
        str(baseline_path),
        "--aligned-activation-training-run",
        str(run_path),
        "--output",
        str(comparison_path),
    ])
    validate_main(["--report", str(comparison_path)])

    output = capsys.readouterr().out
    assert '"valid": true' in output
    assert json.loads(comparison_path.read_text())["decision_boundary"]["status"] == "diagnostic_only"


def test_aligned_activation_training_comparison_package_cli_writes_and_validates_outside_repo(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    baseline_path = tmp_path / "aligned_baseline.json"
    run_path = tmp_path / "aligned_training_run.json"
    report_dir = tmp_path / "aligned_training_comparison_package"
    baseline_path.write_text(json.dumps(baseline_report(), indent=2, sort_keys=True) + "\n")
    run_path.write_text(json.dumps(training_run(), indent=2, sort_keys=True) + "\n")

    package_main([
        "--repo-root",
        str(Path.cwd()),
        "--aligned-activation-baseline-report",
        str(baseline_path),
        "--aligned-activation-training-run",
        str(run_path),
        "--output-dir",
        str(report_dir),
    ])
    validate_package_main(["--report-dir", str(report_dir)])

    output = capsys.readouterr().out
    assert '"valid": true' in output
    assert (report_dir / "manifest.json").exists()


def test_aligned_activation_training_sensitivity_covers_seed_hidden_unit_grid() -> None:
    dataset = aligned_dataset()
    report = build_aligned_activation_training_sensitivity_summary(
        aligned_rows_dataset=dataset,
        aligned_training_contract=valid_training_contract(dataset),
        aligned_activation_baseline_report=baseline_report(),
        seeds=["sensitivity-a", "sensitivity-b"],
        hidden_units=[4, 8],
        epochs=4,
    )
    validation = validate_aligned_activation_training_sensitivity_summary(report)
    serialized = json.dumps(report, sort_keys=True)

    assert report["schema_version"] == "sno.signature_fidelity_activation_aligned_training_sensitivity.v0"
    assert report["condition_count"] == 4
    assert {(row["seed"], row["hidden_units"]) for row in report["conditions"]} == {
        ("sensitivity-a", 4),
        ("sensitivity-a", 8),
        ("sensitivity-b", 4),
        ("sensitivity-b", 8),
    }
    assert validation["valid"] is True
    assert "prompt_text" not in serialized
    assert "top_tokens" not in serialized
    assert ".safetensors" not in serialized
    assert ".jsonl" not in serialized


def test_aligned_activation_training_sensitivity_validator_rejects_condition_drift() -> None:
    dataset = aligned_dataset()
    report = build_aligned_activation_training_sensitivity_summary(
        aligned_rows_dataset=dataset,
        aligned_training_contract=valid_training_contract(dataset),
        aligned_activation_baseline_report=baseline_report(),
        seeds=["drift"],
        hidden_units=[4],
        epochs=4,
    )
    report["conditions"] = []

    validation = validate_aligned_activation_training_sensitivity_summary(report)

    assert validation["valid"] is False
    assert "missing_conditions" in validation["errors"]
    assert "condition_count_mismatch" in validation["errors"]


def test_aligned_activation_training_sensitivity_cli_writes_and_validates_outside_repo(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    dataset = aligned_dataset()
    dataset_path = tmp_path / "aligned_rows.json"
    contract_path = tmp_path / "aligned_contract.json"
    baseline_path = tmp_path / "aligned_baseline.json"
    sensitivity_path = tmp_path / "aligned_training_sensitivity.json"
    dataset_path.write_text(json.dumps(dataset, indent=2, sort_keys=True) + "\n")
    contract_path.write_text(json.dumps(valid_training_contract(dataset), indent=2, sort_keys=True) + "\n")
    baseline_path.write_text(json.dumps(baseline_report(), indent=2, sort_keys=True) + "\n")

    sensitivity_main([
        "--repo-root",
        str(Path.cwd()),
        "--aligned-rows-dataset",
        str(dataset_path),
        "--aligned-training-contract",
        str(contract_path),
        "--aligned-activation-baseline-report",
        str(baseline_path),
        "--output",
        str(sensitivity_path),
        "--seeds",
        "cli-a,cli-b",
        "--hidden-units",
        "4,8",
        "--epochs",
        "4",
    ])
    validate_sensitivity_main(["--report", str(sensitivity_path)])

    output = capsys.readouterr().out
    payload = json.loads(sensitivity_path.read_text())
    assert '"valid": true' in output
    assert payload["condition_count"] == 4


def test_aligned_activation_training_sensitivity_package_writes_and_validates(tmp_path: Path) -> None:
    dataset = aligned_dataset()
    report = build_aligned_activation_training_sensitivity_summary(
        aligned_rows_dataset=dataset,
        aligned_training_contract=valid_training_contract(dataset),
        aligned_activation_baseline_report=baseline_report(),
        seeds=["pkg-a", "pkg-b"],
        hidden_units=[4],
        epochs=4,
    )
    paths = write_aligned_activation_training_sensitivity_package(report, tmp_path / "sensitivity_package")
    validation = validate_aligned_activation_training_sensitivity_package(tmp_path / "sensitivity_package")
    summary = Path(paths["summary"]).read_text()
    manifest = json.loads(Path(paths["manifest"]).read_text())

    assert validation["valid"] is True
    assert set(paths) == {"aligned_activation_training_sensitivity", "validation", "summary", "manifest"}
    assert "## Sensitivity Grid" in summary
    assert "aligned activation aggregate-feature training sensitivity only" in summary
    assert manifest["validation_valid"] is True
    assert "prompt_text" not in summary
    assert "top_tokens" not in summary
    assert ".safetensors" not in summary


def test_aligned_activation_training_sensitivity_package_validator_rejects_manifest_drift(tmp_path: Path) -> None:
    dataset = aligned_dataset()
    report = build_aligned_activation_training_sensitivity_summary(
        aligned_rows_dataset=dataset,
        aligned_training_contract=valid_training_contract(dataset),
        aligned_activation_baseline_report=baseline_report(),
        seeds=["drift-pkg"],
        hidden_units=[4],
        epochs=4,
    )
    package_dir = tmp_path / "sensitivity_package"
    write_aligned_activation_training_sensitivity_package(report, package_dir)
    manifest_path = package_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["files"]["summary"]["sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")

    validation = validate_aligned_activation_training_sensitivity_package(package_dir)

    assert validation["valid"] is False
    assert "invalid_manifest_sha256_summary" in validation["errors"]


def test_aligned_activation_training_sensitivity_package_cli_writes_and_validates_outside_repo(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    dataset = aligned_dataset()
    dataset_path = tmp_path / "aligned_rows.json"
    contract_path = tmp_path / "aligned_contract.json"
    baseline_path = tmp_path / "aligned_baseline.json"
    report_dir = tmp_path / "sensitivity_package"
    dataset_path.write_text(json.dumps(dataset, indent=2, sort_keys=True) + "\n")
    contract_path.write_text(json.dumps(valid_training_contract(dataset), indent=2, sort_keys=True) + "\n")
    baseline_path.write_text(json.dumps(baseline_report(), indent=2, sort_keys=True) + "\n")

    sensitivity_package_main([
        "--repo-root",
        str(Path.cwd()),
        "--aligned-rows-dataset",
        str(dataset_path),
        "--aligned-training-contract",
        str(contract_path),
        "--aligned-activation-baseline-report",
        str(baseline_path),
        "--output-dir",
        str(report_dir),
        "--seeds",
        "cli-pkg-a,cli-pkg-b",
        "--hidden-units",
        "4",
        "--epochs",
        "4",
    ])
    validate_sensitivity_package_main(["--report-dir", str(report_dir)])

    output = capsys.readouterr().out
    assert '"valid": true' in output
    assert (report_dir / "manifest.json").exists()
