from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import save_file

from neural_geometry.cyclic_benchmark_gates import load_json
from neural_geometry.signature_fidelity_activation_extraction_report import (
    build_activation_extraction_report,
    load_behavior_rows,
    write_activation_extraction_report_package,
)
from neural_geometry.signature_fidelity_activation_extractor_contract import build_activation_extractor_contract
from neural_geometry.signature_fidelity_activation_manifest import build_activation_dataset_manifest
from neural_geometry.signature_fidelity_activation_rows_contract import (
    ACTIVATION_ROWS_CONTRACT_CLAIM_CLASSIFICATION,
    REQUIRED_ROW_IDENTITY_FIELDS,
    build_activation_rows_contract,
    main,
    validate_activation_rows_contract,
    validate_main,
)
from neural_geometry.smoke_gpt2 import sha256_file


CONTRACT_ROOT = Path("protocols/benchmark_contracts")


def activation_dataset_manifest() -> dict[str, Any]:
    activation_manifest = load_json(CONTRACT_ROOT / "cyclic_weekday_month_activation_manifest_v0.json")
    behavior_manifest = load_json(CONTRACT_ROOT / "cyclic_weekday_month_behavior_manifest_v0.json")
    metric_bundle_manifest = load_json(CONTRACT_ROOT / "cyclic_weekday_month_metric_bundle_manifest_v0.json")
    return build_activation_dataset_manifest(
        activation_manifest=activation_manifest,
        behavior_manifest=behavior_manifest,
        metric_bundle_manifest=metric_bundle_manifest,
    )


def behavior_rows() -> list[dict[str, object]]:
    return [
        {
            "schema_version": "sno.cyclic_benchmark_behavior_row.v0",
            "prompt_set_id": "weekdays_v0",
            "prompt_id": "weekday_monday_v0",
            "prompt_text_persisted": False,
            "top_tokens": [{"token_id": 1, "token_text": " Monday", "probability": 0.9}],
        },
        {
            "schema_version": "sno.cyclic_benchmark_behavior_row.v0",
            "prompt_set_id": "weekdays_v0",
            "prompt_id": "weekday_tuesday_v0",
            "prompt_text_persisted": False,
            "top_tokens": [{"token_id": 2, "token_text": " Tuesday", "probability": 0.8}],
        },
    ]


def metric_bundle() -> dict[str, object]:
    return {
        "schema_version": "sno.cyclic_benchmark_metric_bundle_payload.v0",
        "metric_families": ["projection_shadow", "structural_observability"],
        "distance_summaries_by_prompt_set": {
            "weekdays_v0": [
                {
                    "layer_index": 12,
                    "state_shape": [2, 3],
                    "source_state_shape": [2, 3],
                    "source_prompt_count": 2,
                    "distance_unit_count": 2,
                    "pair_count": 1,
                    "structure_neighbor_pair_count": 1,
                    "non_neighbor_pair_count": 0,
                    "structure_neighbor_cosine_distance_mean": 0.2,
                    "non_neighbor_cosine_distance_mean": 0.3,
                    "structure_neighbor_euclidean_distance_mean": 1.0,
                    "non_neighbor_euclidean_distance_mean": 1.2,
                    "cosine_distance_matrix": [[0.0, 0.2], [0.2, 0.0]],
                    "euclidean_distance_matrix": [[0.0, 1.0], [1.0, 0.0]],
                }
            ]
        },
    }


def state_tensors() -> dict[str, torch.Tensor]:
    return {
        "weekdays_v0__layer_12__distance_unit_final_token": torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        "weekdays_v0__layer_12__source_final_token": torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
    }


def write_payloads(tmp_path: Path) -> tuple[Path, Path, Path]:
    state_path = tmp_path / "state_payload.safetensors"
    behavior_path = tmp_path / "behavior_payload.jsonl"
    metric_path = tmp_path / "metric_bundle.json"
    save_file(state_tensors(), state_path)
    behavior_path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in behavior_rows()))
    metric_path.write_text(json.dumps(metric_bundle(), indent=2, sort_keys=True) + "\n")
    return state_path, behavior_path, metric_path


def activation_extraction_report_package(tmp_path: Path) -> Path:
    state_path, behavior_path, metric_path = write_payloads(tmp_path)
    manifest = activation_dataset_manifest()
    report = build_activation_extraction_report(
        contract=build_activation_extractor_contract(manifest),
        activation_dataset_manifest=manifest,
        state_tensors=state_tensors(),
        behavior_rows=load_behavior_rows(behavior_path),
        metric_bundle=load_json(metric_path),
        state_tensor_payload_sha256=sha256_file(state_path),
        behavior_payload_sha256=sha256_file(behavior_path),
        metric_bundle_payload_sha256=sha256_file(metric_path),
    )
    package_dir = tmp_path / "activation_extraction_report_package"
    write_activation_extraction_report_package(report, package_dir)
    return package_dir


def build_contract_from_package(package_dir: Path) -> dict[str, Any]:
    report = load_json(package_dir / "report.json")
    package_manifest = load_json(package_dir / "manifest.json")
    package_validation = load_json(package_dir / "validation.json")
    return build_activation_rows_contract(
        activation_extraction_report=report,
        package_manifest=package_manifest,
        package_validation=package_validation,
    )


def test_activation_rows_contract_declares_row_schema_and_safety_boundary(tmp_path: Path) -> None:
    package_dir = activation_extraction_report_package(tmp_path)
    contract = build_contract_from_package(package_dir)
    validation = validate_activation_rows_contract(contract, activation_extraction_report_package_dir=package_dir)
    serialized = json.dumps(contract, sort_keys=True)

    assert contract["schema_version"] == "sno.signature_fidelity_activation_rows_contract.v0"
    assert contract["claim_classification"] == ACTIVATION_ROWS_CONTRACT_CLAIM_CLASSIFICATION
    assert contract["row_schema"]["required_row_identity_fields"] == REQUIRED_ROW_IDENTITY_FIELDS
    assert contract["row_schema"]["raw_rows_rendering_allowed"] is False
    assert contract["split_policy"]["random_row_splits_allowed"] is False
    assert contract["target_policy"]["not_ground_truth"] is True
    assert contract["raw_payload_policy"]["raw_feature_vectors_allowed"] is False
    assert validation["valid"] is True
    assert "prompt_text" not in serialized
    assert "top_tokens" not in serialized
    assert ".safetensors" not in serialized


def test_activation_rows_contract_rejects_source_package_drift(tmp_path: Path) -> None:
    package_dir = activation_extraction_report_package(tmp_path)
    contract = build_contract_from_package(package_dir)
    contract["source_activation_extraction_report_id"] = "wrong"

    validation = validate_activation_rows_contract(contract, activation_extraction_report_package_dir=package_dir)

    assert validation["valid"] is False
    assert "source_activation_extraction_report_id_mismatch" in validation["errors"]


def test_activation_rows_contract_rejects_random_splits_and_raw_features(tmp_path: Path) -> None:
    package_dir = activation_extraction_report_package(tmp_path)
    contract = build_contract_from_package(package_dir)
    contract["split_policy"]["random_row_splits_allowed"] = True
    contract["feature_family_contract"][0]["raw_feature_vectors_allowed"] = True

    validation = validate_activation_rows_contract(contract)

    assert validation["valid"] is False
    assert "random_row_splits_must_be_false" in validation["errors"]
    assert "feature_raw_feature_vectors_allowed_must_be_false" in validation["errors"]


def test_activation_rows_contract_rejects_missing_feature_family(tmp_path: Path) -> None:
    package_dir = activation_extraction_report_package(tmp_path)
    contract = build_contract_from_package(package_dir)
    contract["feature_family_contract"] = copy.deepcopy(contract["feature_family_contract"][:1])

    validation = validate_activation_rows_contract(contract)

    assert validation["valid"] is False
    assert "missing_required_feature_families" in validation["errors"]


def test_activation_rows_contract_rejects_raw_payload_markers(tmp_path: Path) -> None:
    package_dir = activation_extraction_report_package(tmp_path)
    contract = build_contract_from_package(package_dir)
    contract["hidden_states"] = [[1.0, 2.0]]

    validation = validate_activation_rows_contract(contract)

    assert validation["valid"] is False
    assert "prohibited_raw_payload_or_claim_marker_present" in validation["errors"]
    assert "hidden_states" in validation["prohibited_key_paths"]


def test_activation_rows_contract_cli_writes_and_validates_outside_repo(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    package_dir = activation_extraction_report_package(tmp_path)
    contract_path = tmp_path / "activation_rows_contract.json"

    main([
        "--repo-root",
        str(Path.cwd()),
        "--activation-extraction-report-package",
        str(package_dir),
        "--output",
        str(contract_path),
    ])
    validate_main([
        "--contract",
        str(contract_path),
        "--activation-extraction-report-package",
        str(package_dir),
    ])

    payload = json.loads(contract_path.read_text())
    captured = capsys.readouterr().out
    assert '"valid": true' in captured
    assert payload["decision_boundary"]["status"] == "rows_contract_before_row_emitter"
