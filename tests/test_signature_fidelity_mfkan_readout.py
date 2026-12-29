from __future__ import annotations
# pyright: reportImplicitRelativeImport=false, reportMissingImports=false, reportMissingTypeArgument=false

import json
from pathlib import Path

import pytest

from neural_geometry.signature_fidelity_mfkan_readout import (
    MFKAN_READOUT_CLAIM_CLASSIFICATION,
    build_mfkan_current_experiment_readout,
    main,
    validate_main,
    validate_mfkan_current_experiment_readout,
)
from neural_geometry.signature_fidelity_mfkan_replay import build_mfkan_replay_sensitivity_summary, build_mfkan_replay_summary
from neural_geometry.signature_fidelity_mfkan_training_comparison import build_mfkan_training_comparison
from test_signature_fidelity_mfkan_replay import sample_dataset


def training_comparison() -> dict:
    return build_mfkan_training_comparison(sample_dataset(), point_field_k=1, hidden_units=8, epochs=4)


def replay_summary() -> dict:
    return build_mfkan_replay_summary(sample_dataset(), point_field_k=1, hidden_units=8, epochs=4)


def replay_sensitivity() -> dict:
    return build_mfkan_replay_sensitivity_summary(
        sample_dataset(),
        seeds=["readout-a", "readout-b"],
        hidden_units=[4, 8],
        point_field_k=1,
        epochs=4,
    )


def readout_report() -> dict:
    return build_mfkan_current_experiment_readout(
        training_comparison=training_comparison(),
        replay_summary=replay_summary(),
        replay_sensitivity=replay_sensitivity(),
    )


def test_mfkan_readout_preserves_current_experiment_boundary() -> None:
    report = readout_report()
    validation = validate_mfkan_current_experiment_readout(report)
    serialized = json.dumps(report, sort_keys=True)

    assert report["schema_version"] == "sno.signature_fidelity_mfkan_readout.v0"
    assert report["claim_classification"] == MFKAN_READOUT_CLAIM_CLASSIFICATION
    assert report["decision_boundary"]["status"] == "current_metadata_mfkan_experiment_readout"
    assert report["readout_summary"]["decision"] in {
        "redesign_features_or_labels_before_mfkan",
        "simplify_to_baselines_before_mfkan",
        "continue_metadata_mfkan_with_caution",
        "ready_to_compare_against_activation_observer_readout",
    }
    assert "actual MFKAN architecture validation" in report["scientific_interpretation"]["does_not_support"]
    assert validation["valid"] is True
    assert "prompt_text" not in serialized
    assert "top_tokens" not in serialized
    assert ".safetensors" not in serialized
    assert ".jsonl" not in serialized


def test_mfkan_readout_blocks_invalid_source_report() -> None:
    comparison = training_comparison()
    comparison["schema_version"] = "wrong"

    report = build_mfkan_current_experiment_readout(
        training_comparison=comparison,
        replay_summary=replay_summary(),
        replay_sensitivity=replay_sensitivity(),
    )
    validation = validate_mfkan_current_experiment_readout(report)

    assert report["readout_summary"]["decision"] == "blocked_invalid_source_report"
    assert validation["valid"] is False
    assert "invalid_training_comparison_schema_version" in validation["errors"]


def test_mfkan_readout_validator_rejects_raw_payload_markers() -> None:
    report = readout_report()
    report["logits"] = [0.1, 0.2]

    validation = validate_mfkan_current_experiment_readout(report)

    assert validation["valid"] is False
    assert "prohibited_raw_payload_or_claim_marker_present" in validation["errors"]
    assert "logits" in validation["prohibited_key_paths"]


def test_mfkan_readout_cli_writes_and_validates_outside_repo(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    comparison_path = tmp_path / "mfkan_training_comparison.json"
    replay_path = tmp_path / "mfkan_replay.json"
    sensitivity_path = tmp_path / "mfkan_replay_sensitivity.json"
    output_path = tmp_path / "mfkan_readout.json"
    comparison_path.write_text(json.dumps(training_comparison(), indent=2, sort_keys=True) + "\n")
    replay_path.write_text(json.dumps(replay_summary(), indent=2, sort_keys=True) + "\n")
    sensitivity_path.write_text(json.dumps(replay_sensitivity(), indent=2, sort_keys=True) + "\n")

    main([
        "--repo-root",
        str(Path.cwd()),
        "--training-comparison",
        str(comparison_path),
        "--replay-summary",
        str(replay_path),
        "--replay-sensitivity",
        str(sensitivity_path),
        "--output",
        str(output_path),
    ])
    validate_main(["--report", str(output_path)])

    output = capsys.readouterr().out
    assert '"valid": true' in output
    assert json.loads(output_path.read_text())["decision_boundary"]["status"] == "current_metadata_mfkan_experiment_readout"
