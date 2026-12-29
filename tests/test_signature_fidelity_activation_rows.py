from __future__ import annotations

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
from neural_geometry.signature_fidelity_activation_rows import (
    ACTIVATION_ROWS_CLAIM_CLASSIFICATION,
    build_activation_rows_dataset,
    main,
    validate_activation_rows_dataset,
    validate_main,
)
from neural_geometry.signature_fidelity_activation_rows_contract import build_activation_rows_contract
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


def activation_package_and_contract(tmp_path: Path) -> tuple[Path, dict[str, Any]]:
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
    contract = build_activation_rows_contract(
        activation_extraction_report=load_json(package_dir / "report.json"),
        package_manifest=load_json(package_dir / "manifest.json"),
        package_validation=load_json(package_dir / "validation.json"),
    )
    return package_dir, contract


def activation_rows_dataset(tmp_path: Path) -> tuple[dict[str, Any], dict[str, Any], Path]:
    package_dir, contract = activation_package_and_contract(tmp_path)
    dataset = build_activation_rows_dataset(
        activation_rows_contract=contract,
        activation_extraction_report=load_json(package_dir / "report.json"),
        package_manifest=load_json(package_dir / "manifest.json"),
    )
    return dataset, contract, package_dir


def test_activation_rows_dataset_emits_metadata_safe_rows(tmp_path: Path) -> None:
    dataset, contract, package_dir = activation_rows_dataset(tmp_path)
    validation = validate_activation_rows_dataset(dataset, activation_rows_contract=contract, activation_extraction_report_package_dir=package_dir)
    serialized = json.dumps(dataset, sort_keys=True)

    assert dataset["schema_version"] == "sno.signature_fidelity_activation_rows.v0"
    assert dataset["claim_classification"] == ACTIVATION_ROWS_CLAIM_CLASSIFICATION
    assert dataset["row_count"] == 2
    assert validation["valid"] is True
    assert all(row["leakage_group_id"] for row in dataset["rows"])
    assert all(row["target"]["not_ground_truth"] is True for row in dataset["rows"])
    assert all(row["uncertainty"]["abstain_from_authority"] is True for row in dataset["rows"])
    assert "behavior_hit_rate_summary" in dataset["rows"][0]["feature_family_values"]
    assert "metric_bundle_gate_summary" in dataset["rows"][0]["feature_family_values"]
    assert "prompt_text" not in serialized
    assert "top_tokens" not in serialized
    assert "source_final_token" not in serialized
    assert ".safetensors" not in serialized
    assert ".jsonl" not in serialized


def test_activation_rows_dataset_rejects_row_count_drift(tmp_path: Path) -> None:
    dataset, contract, package_dir = activation_rows_dataset(tmp_path)
    dataset["row_count"] = 999

    validation = validate_activation_rows_dataset(dataset, activation_rows_contract=contract, activation_extraction_report_package_dir=package_dir)

    assert validation["valid"] is False
    assert "row_count_mismatch" in validation["errors"]


def test_activation_rows_dataset_rejects_missing_feature_family(tmp_path: Path) -> None:
    dataset, contract, package_dir = activation_rows_dataset(tmp_path)
    del dataset["rows"][0]["feature_family_values"]["behavior_hit_rate_summary"]

    validation = validate_activation_rows_dataset(dataset, activation_rows_contract=contract, activation_extraction_report_package_dir=package_dir)

    assert validation["valid"] is False
    assert "row_missing_feature_family_values" in validation["errors"]


def test_activation_rows_dataset_rejects_vector_like_feature_value(tmp_path: Path) -> None:
    dataset, contract, package_dir = activation_rows_dataset(tmp_path)
    dataset["rows"][0]["feature_family_values"]["activation_norm_summary"]["raw_vector"] = [1.0, 2.0]

    validation = validate_activation_rows_dataset(dataset, activation_rows_contract=contract, activation_extraction_report_package_dir=package_dir)

    assert validation["valid"] is False
    assert "forbidden_feature_value_shape" in validation["errors"]
    assert any("raw_vector" in error for error in validation["feature_value_errors"])


def test_activation_rows_dataset_rejects_raw_payload_markers(tmp_path: Path) -> None:
    dataset, contract, package_dir = activation_rows_dataset(tmp_path)
    dataset["rows"][0]["hidden_states"] = [[1.0, 2.0]]

    validation = validate_activation_rows_dataset(dataset, activation_rows_contract=contract, activation_extraction_report_package_dir=package_dir)

    assert validation["valid"] is False
    assert "prohibited_raw_payload_or_claim_marker_present" in validation["errors"]
    assert any("hidden_states" in path for path in validation["prohibited_key_paths"])


def test_activation_rows_dataset_cli_writes_and_validates_outside_repo(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    package_dir, contract = activation_package_and_contract(tmp_path)
    contract_path = tmp_path / "activation_rows_contract.json"
    dataset_path = tmp_path / "activation_rows.json"
    contract_path.write_text(json.dumps(contract, indent=2, sort_keys=True))

    main([
        "--repo-root",
        str(Path.cwd()),
        "--activation-rows-contract",
        str(contract_path),
        "--activation-extraction-report-package",
        str(package_dir),
        "--output",
        str(dataset_path),
    ])
    validate_main([
        "--dataset",
        str(dataset_path),
        "--activation-rows-contract",
        str(contract_path),
        "--activation-extraction-report-package",
        str(package_dir),
    ])

    payload = json.loads(dataset_path.read_text())
    captured = capsys.readouterr().out
    assert '"valid": true' in captured
    assert payload["row_count"] == 2
