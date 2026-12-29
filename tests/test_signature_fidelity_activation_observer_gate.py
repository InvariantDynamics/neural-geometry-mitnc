from __future__ import annotations
# pyright: reportImplicitRelativeImport=false, reportMissingImports=false, reportMissingTypeArgument=false

import json
from pathlib import Path

import pytest

from neural_geometry.signature_fidelity_activation_aligned_comparison import build_aligned_activation_comparison_report
from neural_geometry.signature_fidelity_activation_aligned_training_comparison import (
    build_aligned_activation_training_comparison,
    build_aligned_activation_training_sensitivity_summary,
)
from neural_geometry.signature_fidelity_activation_aligned_training_runner import build_aligned_activation_training_run
from neural_geometry.signature_fidelity_activation_observer_gate import (
    ACTIVATION_OBSERVER_GATE_CLAIM_CLASSIFICATION,
    build_activation_observer_gate_report,
    main,
    package_main,
    validate_activation_observer_gate_package,
    validate_activation_observer_gate_report,
    validate_main,
    validate_package_main,
    write_activation_observer_gate_package,
)
from test_signature_fidelity_activation_aligned_baseline_observer import aligned_dataset
from test_signature_fidelity_activation_aligned_comparison import aligned_activation_baseline_report, metadata_baseline_report
from test_signature_fidelity_activation_aligned_training_comparison import baseline_report
from test_signature_fidelity_activation_aligned_training_runner import valid_training_contract


def aligned_comparison() -> dict:
    return build_aligned_activation_comparison_report(
        metadata_baseline_report=metadata_baseline_report(),
        aligned_activation_baseline_report=aligned_activation_baseline_report(),
    )


def training_comparison() -> dict:
    dataset = aligned_dataset()
    run = build_aligned_activation_training_run(
        aligned_rows_dataset=dataset,
        aligned_training_contract=valid_training_contract(dataset),
        hidden_units=8,
        epochs=4,
    )
    return build_aligned_activation_training_comparison(
        aligned_activation_baseline_report=baseline_report(),
        aligned_activation_training_run=run,
    )


def sensitivity_report() -> dict:
    dataset = aligned_dataset()
    return build_aligned_activation_training_sensitivity_summary(
        aligned_rows_dataset=dataset,
        aligned_training_contract=valid_training_contract(dataset),
        aligned_activation_baseline_report=baseline_report(),
        seeds=["gate-a", "gate-b"],
        hidden_units=[4],
        epochs=4,
    )


def gate_report() -> dict:
    return build_activation_observer_gate_report(
        aligned_activation_comparison=aligned_comparison(),
        aligned_training_comparison=training_comparison(),
        aligned_training_sensitivity=sensitivity_report(),
    )


def test_activation_observer_gate_is_claim_blocking_and_safe() -> None:
    report = gate_report()
    validation = validate_activation_observer_gate_report(report)
    serialized = json.dumps(report, sort_keys=True)

    assert report["schema_version"] == "sno.signature_fidelity_activation_observer_gate.v0"
    assert report["claim_classification"] == ACTIVATION_OBSERVER_GATE_CLAIM_CLASSIFICATION
    assert {row["gate_id"] for row in report["gate_set"]["gates"]} == {
        "G1_contract_integrity",
        "G2_grouped_split_isolation",
        "G3_metadata_to_activation_baseline_improvement",
        "G4_negative_control_degradation",
        "G5_calibration_abstention_sanity",
        "G6_sensitivity_stability",
        "G7_report_completeness_claim_boundary",
    }
    assert report["decision_boundary"]["status"] == "claim_blocking_diagnostic_gate"
    assert report["gate_set"]["overall_status"] in {
        "pass_activation_observer_signal_gate",
        "fail_activation_observer_signal_gate",
    }
    assert validation["valid"] is True
    assert "prompt_text" not in serialized
    assert "top_tokens" not in serialized
    assert ".safetensors" not in serialized
    assert ".jsonl" not in serialized


def test_activation_observer_gate_preserves_failed_conditions_without_invalidating_report() -> None:
    comparison = aligned_comparison()
    comparison["a6_gate"]["a6_dry_run_contract_allowed"] = False
    report = build_activation_observer_gate_report(
        aligned_activation_comparison=comparison,
        aligned_training_comparison=training_comparison(),
        aligned_training_sensitivity=sensitivity_report(),
    )
    validation = validate_activation_observer_gate_report(report)
    gates = {row["gate_id"]: row for row in report["gate_set"]["gates"]}

    assert gates["G3_metadata_to_activation_baseline_improvement"]["passed"] is False
    assert report["gate_set"]["overall_passed"] is False
    assert validation["valid"] is True


def test_activation_observer_gate_validator_rejects_missing_gate() -> None:
    report = gate_report()
    report["gate_set"]["gates"] = report["gate_set"]["gates"][:-1]

    validation = validate_activation_observer_gate_report(report)

    assert validation["valid"] is False
    assert "gate_set_mismatch" in validation["errors"]
    assert "gate_count_mismatch" in validation["errors"]


def test_activation_observer_gate_validator_rejects_forged_pass_state() -> None:
    report = gate_report()
    forged = next(row for row in report["gate_set"]["gates"] if row["gate_id"] == "G3_metadata_to_activation_baseline_improvement")
    forged["evidence"]["training_gate_passed"] = False
    forged["passed"] = True
    forged["status"] = "pass"

    validation = validate_activation_observer_gate_report(report)

    assert validation["valid"] is False
    assert "gate_recompute_mismatch_G3_metadata_to_activation_baseline_improvement" in validation["errors"]


def test_activation_observer_gate_validator_rejects_forged_g7_pass_state() -> None:
    report = gate_report()
    forged = next(row for row in report["gate_set"]["gates"] if row["gate_id"] == "G7_report_completeness_claim_boundary")
    forged["evidence"]["raw_payload_content_rendered"] = True
    forged["passed"] = True
    forged["status"] = "pass"

    validation = validate_activation_observer_gate_report(report)

    assert validation["valid"] is False
    assert "gate_recompute_mismatch_G7_report_completeness_claim_boundary" in validation["errors"]


def test_activation_observer_gate_validator_rejects_raw_payload_markers() -> None:
    report = gate_report()
    report["activations"] = [[1.0, 2.0]]

    validation = validate_activation_observer_gate_report(report)

    assert validation["valid"] is False
    assert "prohibited_raw_payload_or_claim_marker_present" in validation["errors"]
    assert "activations" in validation["prohibited_key_paths"]


def test_activation_observer_gate_package_contains_gate_summary(tmp_path: Path) -> None:
    paths = write_activation_observer_gate_package(gate_report(), tmp_path)
    validation = validate_activation_observer_gate_package(tmp_path)
    summary = Path(paths["summary"]).read_text()
    manifest = json.loads(Path(paths["manifest"]).read_text())

    assert validation["valid"] is True
    assert "## Gate Summary" in summary
    assert "## Raw Payload Policy" in summary
    assert manifest["raw_payload_content_packaged"] is False
    assert set(manifest["files"]) == {"activation_observer_gate", "validation", "summary"}


def test_activation_observer_gate_package_validator_rejects_hash_drift(tmp_path: Path) -> None:
    write_activation_observer_gate_package(gate_report(), tmp_path)
    (tmp_path / "summary.md").write_text("# Signature/Fidelity Activation Observer Gate Package\nmutated\n")

    validation = validate_activation_observer_gate_package(tmp_path)

    assert validation["valid"] is False
    assert "invalid_manifest_sha256_summary" in validation["errors"]


def test_activation_observer_gate_cli_writes_and_validates_outside_repo(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    aligned_path = tmp_path / "aligned_comparison.json"
    training_path = tmp_path / "training_comparison.json"
    sensitivity_path = tmp_path / "sensitivity.json"
    output_path = tmp_path / "gate.json"
    aligned_path.write_text(json.dumps(aligned_comparison(), indent=2, sort_keys=True) + "\n")
    training_path.write_text(json.dumps(training_comparison(), indent=2, sort_keys=True) + "\n")
    sensitivity_path.write_text(json.dumps(sensitivity_report(), indent=2, sort_keys=True) + "\n")

    main([
        "--repo-root",
        str(Path.cwd()),
        "--aligned-activation-comparison",
        str(aligned_path),
        "--aligned-training-comparison",
        str(training_path),
        "--aligned-training-sensitivity",
        str(sensitivity_path),
        "--output",
        str(output_path),
    ])
    validate_main(["--report", str(output_path)])

    output = capsys.readouterr().out
    assert '"valid": true' in output
    assert json.loads(output_path.read_text())["decision_boundary"]["status"] == "claim_blocking_diagnostic_gate"


def test_activation_observer_gate_package_cli_writes_and_validates_outside_repo(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    gate_path = tmp_path / "gate.json"
    report_dir = tmp_path / "gate_package"
    gate_path.write_text(json.dumps(gate_report(), indent=2, sort_keys=True) + "\n")

    package_main([
        "--repo-root",
        str(Path.cwd()),
        "--gate-report",
        str(gate_path),
        "--output-dir",
        str(report_dir),
    ])
    validate_package_main(["--report-dir", str(report_dir)])

    output = capsys.readouterr().out
    assert '"valid": true' in output
    assert (report_dir / "manifest.json").exists()
