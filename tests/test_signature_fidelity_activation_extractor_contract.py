from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from neural_geometry.cyclic_benchmark_gates import load_json
from neural_geometry.signature_fidelity_activation_extractor_contract import (
    ACTIVATION_EXTRACTOR_CONTRACT_CLAIM_CLASSIFICATION,
    REQUIRED_FEATURE_FAMILIES,
    build_activation_extractor_contract,
    main,
    validate_activation_extractor_contract,
    validate_main,
)
from neural_geometry.signature_fidelity_activation_manifest import build_activation_dataset_manifest


CONTRACT_ROOT = Path("protocols/benchmark_contracts")


def activation_dataset_manifest() -> dict[str, object]:
    activation_manifest = load_json(CONTRACT_ROOT / "cyclic_weekday_month_activation_manifest_v0.json")
    behavior_manifest = load_json(CONTRACT_ROOT / "cyclic_weekday_month_behavior_manifest_v0.json")
    metric_bundle_manifest = load_json(CONTRACT_ROOT / "cyclic_weekday_month_metric_bundle_manifest_v0.json")
    return build_activation_dataset_manifest(
        activation_manifest=activation_manifest,
        behavior_manifest=behavior_manifest,
        metric_bundle_manifest=metric_bundle_manifest,
    )


def test_activation_extractor_contract_declares_metadata_only_boundary() -> None:
    manifest = activation_dataset_manifest()
    contract = build_activation_extractor_contract(manifest)
    validation = validate_activation_extractor_contract(contract, activation_dataset_manifest=manifest)
    serialized = json.dumps(contract, sort_keys=True)

    assert contract["schema_version"] == "sno.signature_fidelity_activation_extractor_contract.v0"
    assert contract["claim_classification"] == ACTIVATION_EXTRACTOR_CONTRACT_CLAIM_CLASSIFICATION
    assert contract["allowed_inputs"]["raw_payload_reading_allowed_by_this_contract_command"] is False
    assert contract["allowed_inputs"]["raw_payload_storage_in_git_allowed"] is False
    assert contract["row_contract"]["feature_vector_rendering_allowed"] is False
    assert contract["row_contract"]["raw_rows_rendering_allowed"] is False
    assert set(contract["derived_feature_families"]) == REQUIRED_FEATURE_FAMILIES
    assert validation["valid"] is True
    assert "prompt_text" not in serialized
    assert "top_tokens" not in serialized
    assert ".safetensors" not in serialized


def test_activation_extractor_contract_rejects_source_manifest_drift() -> None:
    manifest = activation_dataset_manifest()
    contract = build_activation_extractor_contract(manifest)
    drifted = copy.deepcopy(manifest)
    drifted["manifest_id"] = "wrong"

    validation = validate_activation_extractor_contract(contract, activation_dataset_manifest=drifted)

    assert validation["valid"] is False
    assert "source_activation_dataset_manifest_id_mismatch" in validation["errors"]


def test_activation_extractor_contract_rejects_payload_permissions() -> None:
    manifest = activation_dataset_manifest()
    contract = build_activation_extractor_contract(manifest)
    contract["allowed_inputs"]["raw_payload_storage_in_git_allowed"] = True
    contract["row_contract"]["feature_vector_rendering_allowed"] = True

    validation = validate_activation_extractor_contract(contract)

    assert validation["valid"] is False
    assert "raw_payload_storage_in_git_must_be_false" in validation["errors"]
    assert "feature_vector_rendering_must_be_false" in validation["errors"]


def test_activation_extractor_contract_rejects_missing_feature_families() -> None:
    manifest = activation_dataset_manifest()
    contract = build_activation_extractor_contract(manifest)
    contract["derived_feature_families"] = ["activation_norm_summary"]

    validation = validate_activation_extractor_contract(contract)

    assert validation["valid"] is False
    assert "missing_required_feature_families" in validation["errors"]


def test_activation_extractor_contract_rejects_raw_payload_markers() -> None:
    manifest = activation_dataset_manifest()
    contract = build_activation_extractor_contract(manifest)
    contract["logits"] = [0.1, 0.2]

    validation = validate_activation_extractor_contract(contract)

    assert validation["valid"] is False
    assert "prohibited_raw_payload_or_claim_marker_present" in validation["errors"]
    assert "logits" in validation["prohibited_key_paths"]


def test_activation_extractor_contract_cli_writes_and_validates_outside_repo(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    manifest_path = tmp_path / "activation_dataset_manifest.json"
    contract_path = tmp_path / "activation_extractor_contract.json"
    manifest_path.write_text(json.dumps(activation_dataset_manifest(), indent=2, sort_keys=True))

    main([
        "--repo-root",
        str(Path.cwd()),
        "--activation-dataset-manifest",
        str(manifest_path),
        "--output",
        str(contract_path),
    ])
    validate_main([
        "--contract",
        str(contract_path),
        "--activation-dataset-manifest",
        str(manifest_path),
    ])

    payload = json.loads(contract_path.read_text())
    captured = capsys.readouterr().out
    assert '"valid": true' in captured
    assert payload["decision_boundary"]["status"] == "contract_before_activation_payload_extractor"
