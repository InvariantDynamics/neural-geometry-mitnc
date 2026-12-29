from __future__ import annotations
# pyright: reportImplicitRelativeImport=false, reportMissingImports=false, reportMissingTypeArgument=false

import json
from pathlib import Path

import pytest

from neural_geometry.signature_fidelity_activation_observer_readout import (
    ACTIVATION_OBSERVER_READOUT_CLAIM_CLASSIFICATION,
    build_activation_observer_scientific_readout,
    main,
    validate_activation_observer_scientific_readout,
    validate_main,
)
from test_signature_fidelity_activation_observer_family import family_report, passing_gate_report
from test_signature_fidelity_activation_observer_gate import aligned_comparison, sensitivity_report, training_comparison


def readout_report(*, include_family: bool = True, gate: dict | None = None) -> dict:
    return build_activation_observer_scientific_readout(
        aligned_activation_comparison=aligned_comparison(),
        aligned_training_comparison=training_comparison(),
        aligned_training_sensitivity=sensitivity_report(),
        activation_observer_gate=gate or passing_gate_report(),
        family_scale_up=family_report() if include_family else None,
    )


def test_activation_observer_readout_summarizes_current_experiment_without_new_claims() -> None:
    report = readout_report()
    validation = validate_activation_observer_scientific_readout(report)
    serialized = json.dumps(report, sort_keys=True)

    assert report["schema_version"] == "sno.signature_fidelity_activation_observer_readout.v0"
    assert report["claim_classification"] == ACTIVATION_OBSERVER_READOUT_CLAIM_CLASSIFICATION
    assert report["decision_boundary"]["status"] == "current_activation_observer_experiment_readout"
    assert report["readout_summary"]["decision"] in {
        "partial_family_scale_up_ready",
        "ready_for_controlled_family_scale_up",
        "blocked_family_scale_up_readiness",
    }
    assert "SNO metric validity on model activations" in report["scientific_interpretation"]["does_not_support"]
    assert validation["valid"] is True
    assert "prompt_text" not in serialized
    assert "top_tokens" not in serialized
    assert ".safetensors" not in serialized
    assert ".jsonl" not in serialized


def test_activation_observer_readout_blocks_failed_gate_before_family_scale_up() -> None:
    gate = passing_gate_report()
    gate["gate_set"]["gates"][0]["evidence"]["aligned_comparison_valid"] = False
    gate["gate_set"]["gates"][0]["passed"] = False
    gate["gate_set"]["gates"][0]["status"] = "fail_source_validation"
    gate["gate_set"]["passed_gate_count"] = len(gate["gate_set"]["gates"]) - 1
    gate["gate_set"]["failed_gate_count"] = 1
    gate["gate_set"]["overall_passed"] = False
    gate["gate_set"]["overall_status"] = "fail_activation_observer_signal_gate"

    report = readout_report(include_family=False, gate=gate)
    validation = validate_activation_observer_scientific_readout(report)

    assert report["readout_summary"]["decision"] == "blocked_failed_activation_observer_gate"
    assert report["readout_summary"]["failed_activation_observer_gates"] == ["G1_contract_integrity"]
    assert validation["valid"] is True


def test_activation_observer_readout_without_family_points_to_family_readiness_report() -> None:
    report = readout_report(include_family=False)
    validation = validate_activation_observer_scientific_readout(report)

    assert report["readout_summary"]["decision"] == "ready_to_build_family_readiness_report"
    assert report["readout_summary"]["family_scale_up"]["family_report_present"] is False
    assert validation["valid"] is True


def test_activation_observer_readout_validator_rejects_raw_payload_markers() -> None:
    report = readout_report()
    report["activations"] = [[1.0, 2.0]]

    validation = validate_activation_observer_scientific_readout(report)

    assert validation["valid"] is False
    assert "prohibited_raw_payload_or_claim_marker_present" in validation["errors"]
    assert "activations" in validation["prohibited_key_paths"]


def test_activation_observer_readout_cli_writes_and_validates_outside_repo(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    aligned_path = tmp_path / "aligned_comparison.json"
    training_path = tmp_path / "training_comparison.json"
    sensitivity_path = tmp_path / "sensitivity.json"
    gate_path = tmp_path / "gate.json"
    family_path = tmp_path / "family.json"
    output_path = tmp_path / "readout.json"
    aligned_path.write_text(json.dumps(aligned_comparison(), indent=2, sort_keys=True) + "\n")
    training_path.write_text(json.dumps(training_comparison(), indent=2, sort_keys=True) + "\n")
    sensitivity_path.write_text(json.dumps(sensitivity_report(), indent=2, sort_keys=True) + "\n")
    gate_path.write_text(json.dumps(passing_gate_report(), indent=2, sort_keys=True) + "\n")
    family_path.write_text(json.dumps(family_report(), indent=2, sort_keys=True) + "\n")

    main([
        "--repo-root",
        str(Path.cwd()),
        "--aligned-activation-comparison",
        str(aligned_path),
        "--aligned-training-comparison",
        str(training_path),
        "--aligned-training-sensitivity",
        str(sensitivity_path),
        "--activation-observer-gate",
        str(gate_path),
        "--family-scale-up",
        str(family_path),
        "--output",
        str(output_path),
    ])
    validate_main(["--report", str(output_path)])

    output = capsys.readouterr().out
    assert '"valid": true' in output
    assert json.loads(output_path.read_text())["decision_boundary"]["status"] == "current_activation_observer_experiment_readout"
