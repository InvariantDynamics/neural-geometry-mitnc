from __future__ import annotations
# pyright: reportImplicitRelativeImport=false, reportMissingImports=false, reportMissingTypeArgument=false

import json
from pathlib import Path
from typing import Any

import pytest

from neural_geometry.signature_fidelity_activation_aligned_training_contract import build_aligned_activation_training_contract
from neural_geometry.signature_fidelity_activation_aligned_training_runner import (
    ALIGNED_TRAINING_RUN_CLAIM_CLASSIFICATION,
    ALIGNED_TRAINING_RUN_SCHEMA_VERSION,
    build_aligned_activation_training_run,
    main,
    validate_aligned_activation_training_run,
    validate_main,
)
from test_signature_fidelity_activation_aligned_baseline_observer import aligned_dataset
from test_signature_fidelity_activation_aligned_training_contract import valid_comparison_report


def valid_training_contract(dataset: dict[str, Any] | None = None) -> dict[str, Any]:
    rows = dataset or aligned_dataset()
    return build_aligned_activation_training_contract(
        aligned_rows_dataset=rows,
        aligned_comparison_report=valid_comparison_report(),
        hidden_units=8,
        max_epochs=12,
    )


def test_aligned_activation_training_run_is_diagnostic_and_metadata_safe() -> None:
    dataset = aligned_dataset()
    report = build_aligned_activation_training_run(
        aligned_rows_dataset=dataset,
        aligned_training_contract=valid_training_contract(dataset),
        hidden_units=8,
        epochs=6,
    )
    serialized = json.dumps(report, sort_keys=True)

    assert report["schema_version"] == ALIGNED_TRAINING_RUN_SCHEMA_VERSION
    assert report["claim_classification"] == ALIGNED_TRAINING_RUN_CLAIM_CLASSIFICATION
    assert report["runner"]["implementation_status"] == "diagnostic_training_runner"
    assert report["runner"]["weights_rendered"] is False
    assert report["runner"]["raw_rows_rendered"] is False
    assert report["runner"]["raw_feature_vectors_rendered"] is False
    assert report["runner"]["raw_tensor_values_rendered"] is False
    assert report["training"]["epochs_completed"] == 6
    assert report["scope"]["mode"] == "declared_train_eval_split"
    assert report["scope"]["random_row_splits_used"] is False
    assert report["evaluation"]["row_count"] == 2
    assert {control["control_id"] for control in report["negative_controls"]} == {
        "shuffled_training_labels",
        "randomized_activation_features",
        "feature_family_ablation",
    }
    assert report["decision_boundary"]["status"] == "diagnostic_only"
    assert report["decision_boundary"]["runner_unblocked_by_contract"] is True
    assert "prompt_text" not in serialized
    assert "top_tokens" not in serialized
    assert ".safetensors" not in serialized
    assert ".jsonl" not in serialized
    assert validate_aligned_activation_training_run(report)["valid"] is True


def test_aligned_activation_training_run_validator_rejects_leakage() -> None:
    dataset = aligned_dataset()
    dataset["rows"][2]["leakage_group_id"] = dataset["rows"][0]["leakage_group_id"]
    report = build_aligned_activation_training_run(
        aligned_rows_dataset=dataset,
        aligned_training_contract=valid_training_contract(dataset),
        hidden_units=8,
        epochs=4,
    )
    validation = validate_aligned_activation_training_run(report)

    assert validation["valid"] is False
    assert "train_eval_leakage_group_overlap" in validation["errors"]


def test_aligned_activation_training_run_validator_rejects_raw_payload_markers() -> None:
    dataset = aligned_dataset()
    report = build_aligned_activation_training_run(
        aligned_rows_dataset=dataset,
        aligned_training_contract=valid_training_contract(dataset),
        hidden_units=8,
        epochs=4,
    )
    report["logits"] = [[0.1, 0.2]]
    validation = validate_aligned_activation_training_run(report)

    assert validation["valid"] is False
    assert "prohibited_raw_payload_or_claim_marker_present" in validation["errors"]
    assert "logits" in validation["prohibited_key_paths"]


def test_aligned_activation_training_run_cli_writes_and_validates_outside_repo(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    dataset = aligned_dataset()
    dataset_path = tmp_path / "aligned_rows.json"
    contract_path = tmp_path / "aligned_training_contract.json"
    report_path = tmp_path / "aligned_training_run.json"
    dataset_path.write_text(json.dumps(dataset, indent=2, sort_keys=True) + "\n")
    contract_path.write_text(json.dumps(valid_training_contract(dataset), indent=2, sort_keys=True) + "\n")

    main([
        "--repo-root",
        str(Path.cwd()),
        "--aligned-rows-dataset",
        str(dataset_path),
        "--aligned-training-contract",
        str(contract_path),
        "--output",
        str(report_path),
        "--hidden-units",
        "8",
        "--epochs",
        "4",
    ])
    validate_main(["--report", str(report_path)])

    output = capsys.readouterr().out
    payload = json.loads(report_path.read_text())
    assert '"valid": true' in output
    assert payload["runner"]["hidden_units"] == 8
    assert payload["training"]["epochs_completed"] == 4
