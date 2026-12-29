from __future__ import annotations
# pyright: reportImplicitRelativeImport=false, reportMissingImports=false, reportMissingTypeArgument=false

import json
from pathlib import Path
from typing import Any

import pytest

from neural_geometry.signature_fidelity_activation_aligned_comparison import build_aligned_activation_comparison_report
from neural_geometry.signature_fidelity_activation_aligned_training_contract import (
    ALIGNED_TRAINING_CONTRACT_CLAIM_CLASSIFICATION,
    build_aligned_activation_training_contract,
    main,
    validate_aligned_activation_training_contract,
    validate_main,
)
from test_signature_fidelity_activation_aligned_baseline_observer import aligned_dataset
from test_signature_fidelity_activation_aligned_comparison import aligned_activation_baseline_report, metadata_baseline_report


def valid_comparison_report() -> dict[str, Any]:
    return build_aligned_activation_comparison_report(
        metadata_baseline_report=metadata_baseline_report(),
        aligned_activation_baseline_report=aligned_activation_baseline_report(),
    )


def test_aligned_activation_training_contract_is_dry_run_only() -> None:
    contract = build_aligned_activation_training_contract(
        aligned_rows_dataset=aligned_dataset(),
        aligned_comparison_report=valid_comparison_report(),
        hidden_units=8,
    )
    serialized = json.dumps(contract, sort_keys=True)

    assert contract["schema_version"] == "sno.signature_fidelity_activation_aligned_training_contract.v0"
    assert contract["claim_classification"] == ALIGNED_TRAINING_CONTRACT_CLAIM_CLASSIFICATION
    assert contract["a5f_gate"]["a6_dry_run_contract_allowed"] is True
    assert contract["training_plan"]["dry_run_only"] is True
    assert contract["training_plan"]["no_training_performed"] is True
    assert contract["model_contract"]["hidden_units"] == 8
    assert contract["model_contract"]["input_dimension"] == contract["tensor_contract"]["lifted_feature_shape"][1]
    assert contract["scope"]["mode"] == "declared_train_eval_split"
    assert "prompt_text" not in serialized
    assert "top_tokens" not in serialized
    assert ".safetensors" not in serialized
    assert validate_aligned_activation_training_contract(contract)["valid"] is True


def test_aligned_activation_training_contract_blocks_when_a5f_gate_fails() -> None:
    comparison = valid_comparison_report()
    comparison["a6_gate"]["a6_dry_run_contract_allowed"] = False
    contract = build_aligned_activation_training_contract(
        aligned_rows_dataset=aligned_dataset(),
        aligned_comparison_report=comparison,
    )
    validation = validate_aligned_activation_training_contract(contract)

    assert contract["a5f_gate"]["a6_dry_run_contract_allowed"] is False
    assert validation["valid"] is False
    assert "a5f_gate_does_not_allow_a6_contract" in validation["errors"]


def test_aligned_activation_training_contract_validator_rejects_leakage() -> None:
    dataset = aligned_dataset()
    dataset["rows"][2]["leakage_group_id"] = dataset["rows"][0]["leakage_group_id"]
    contract = build_aligned_activation_training_contract(
        aligned_rows_dataset=dataset,
        aligned_comparison_report=valid_comparison_report(),
    )
    validation = validate_aligned_activation_training_contract(contract)

    assert validation["valid"] is False
    assert "train_eval_leakage_group_overlap" in validation["errors"]


def test_aligned_activation_training_contract_validator_rejects_raw_payload_markers() -> None:
    contract = build_aligned_activation_training_contract(
        aligned_rows_dataset=aligned_dataset(),
        aligned_comparison_report=valid_comparison_report(),
    )
    contract["hidden_states"] = [[1.0, 2.0]]
    validation = validate_aligned_activation_training_contract(contract)

    assert validation["valid"] is False
    assert "prohibited_raw_payload_or_claim_marker_present" in validation["errors"]
    assert "hidden_states" in validation["prohibited_key_paths"]


def test_aligned_activation_training_contract_cli_writes_and_validates_outside_repo(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    dataset_path = tmp_path / "aligned_rows.json"
    comparison_path = tmp_path / "aligned_comparison.json"
    contract_path = tmp_path / "aligned_training_contract.json"
    dataset_path.write_text(json.dumps(aligned_dataset(), indent=2, sort_keys=True) + "\n")
    comparison_path.write_text(json.dumps(valid_comparison_report(), indent=2, sort_keys=True) + "\n")

    main([
        "--repo-root",
        str(Path.cwd()),
        "--aligned-rows-dataset",
        str(dataset_path),
        "--aligned-comparison-report",
        str(comparison_path),
        "--output",
        str(contract_path),
        "--hidden-units",
        "12",
    ])
    validate_main(["--contract", str(contract_path)])

    output = capsys.readouterr().out
    payload = json.loads(contract_path.read_text())
    assert '"valid": true' in output
    assert payload["model_contract"]["hidden_units"] == 12
