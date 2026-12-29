from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from neural_geometry.cyclic_tomology_layer_profile import build_layer_profile
from neural_geometry.cyclic_tomology_open_registry import build_open_registry
from neural_geometry.cyclic_tomology_pattern_catalog import build_pattern_catalog
from neural_geometry.cyclic_tomology_transition_matrix import build_transition_matrix
from neural_geometry.signature_fidelity_dataset import build_signature_fidelity_dataset
from neural_geometry.signature_fidelity_mfkan_training_contract import (
    MFKAN_TRAINING_CONTRACT_CLAIM_CLASSIFICATION,
    build_mfkan_training_contract,
    main,
    validate_main,
    validate_mfkan_training_contract,
)


def sample_atlas() -> dict[str, Any]:
    rows = []
    for layer, frame, full_r2, cycle, line in [
        (0, "cycle_distance", 0.20, 0.18, 0.01),
        (6, "line_distance", 0.35, 0.05, 0.25),
        (12, "cycle_distance", 0.70, 0.62, 0.02),
        (18, "line_distance", 0.74, 0.04, 0.66),
    ]:
        rows.append(
            {
                "model_key": "pythia-test",
                "benchmark_id": "cyclic_weekday_month_local_benchmark_v0",
                "prompt_set_id": "months_v0",
                "concept_family": "month_cyclic_order",
                "ground_truth_topology": "S1",
                "layer_index": layer,
                "metric": "cosine_distance",
                "dominant_frame": frame,
                "dominant_frame_r2": full_r2 - 0.01,
                "full_r2": full_r2,
                "cross_validated_r2": full_r2 - 0.05,
                "cycle_delta_r2_after_identity_and_line": 0.01,
                "cycle_share": cycle,
                "line_share": line,
                "identity_share": 0.02,
                "shared_collinear_explained_share": 0.03 + float(layer) / 100.0,
                "unexplained_residual_share": 1.0 - full_r2,
                "source_report": "decomposition.json",
            }
        )
    return {
        "schema_version": "sno.cyclic_structural_abstraction_tomography_atlas.v0",
        "claim_classification": "diagnostic_not_benchmark_claim",
        "rows": rows,
    }


def sample_dataset() -> dict[str, Any]:
    layer_profile = build_layer_profile(sample_atlas())
    pattern_catalog = build_pattern_catalog(layer_profile)
    transition_matrix = build_transition_matrix(pattern_catalog)
    registry = build_open_registry(layer_profile, pattern_catalog, transition_matrix)
    dataset = build_signature_fidelity_dataset(registry, source_registry_hash="d" * 64)
    while len(dataset["rows"]) < 4:
        duplicate = copy.deepcopy(dataset["rows"][-1])
        duplicate["row_id"] = f"{duplicate['row_id']}-copy-{len(dataset['rows'])}"
        duplicate["source_signature_id"] = f"{duplicate['source_signature_id']}-copy-{len(dataset['rows'])}"
        dataset["rows"].append(duplicate)
        dataset["row_count"] = len(dataset["rows"])
    for index, row in enumerate(dataset["rows"]):
        row["split_role"] = "METRIC_TRAINING" if index % 2 == 0 else "PRIMARY_EVALUATION"
        row["leakage_group_id"] = f"group-{index}"
    return dataset


def test_mfkan_training_contract_is_metadata_only() -> None:
    contract = build_mfkan_training_contract(sample_dataset(), point_field_k=1)
    serialized = json.dumps(contract, sort_keys=True)

    assert contract["schema_version"] == "sno.signature_fidelity_mfkan_training_contract.v0"
    assert contract["claim_classification"] == MFKAN_TRAINING_CONTRACT_CLAIM_CLASSIFICATION
    assert contract["scope"]["mode"] == "declared_train_eval_split"
    assert contract["training_plan"]["dry_run_only"] is True
    assert contract["training_plan"]["no_training_performed"] is True
    assert contract["tensor_contract"]["include_point_field"] is True
    assert "point_field_density_proxy" in contract["tensor_contract"]["feature_names"]
    assert contract["model_contract"]["input_dimension"] == contract["tensor_contract"]["lifted_feature_shape"][1]
    assert "prompt_text" not in serialized
    assert "top_tokens" not in serialized
    assert ".safetensors" not in serialized
    assert validate_mfkan_training_contract(contract)["valid"] is True


def test_mfkan_training_contract_can_disable_point_field() -> None:
    contract = build_mfkan_training_contract(sample_dataset(), include_point_field=False)

    assert contract["tensor_contract"]["include_point_field"] is False
    assert contract["tensor_contract"]["point_field_feature_names"] == []
    assert "point_field_density_proxy" not in contract["tensor_contract"]["feature_names"]
    assert validate_mfkan_training_contract(contract)["valid"] is True


def test_mfkan_training_contract_validator_rejects_raw_payload_markers() -> None:
    contract = build_mfkan_training_contract(sample_dataset(), point_field_k=1)
    contract["prompt_text"] = "raw prompt should not appear"

    validation = validate_mfkan_training_contract(contract)

    assert validation["valid"] is False
    assert "prohibited_raw_payload_or_claim_marker_present" in validation["errors"]
    assert "prompt_text" in validation["prohibited_key_paths"]


def test_mfkan_training_contract_cli_writes_and_validates_outside_repo(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    dataset_path = tmp_path / "signature_fidelity_dataset.json"
    contract_path = tmp_path / "mfkan_training_contract.json"
    dataset_path.write_text(json.dumps(sample_dataset(), indent=2, sort_keys=True) + "\n")

    main([
        "--repo-root",
        str(Path.cwd()),
        "--dataset",
        str(dataset_path),
        "--output",
        str(contract_path),
        "--point-field-k",
        "1",
        "--hidden-units",
        "8",
    ])
    validate_main(["--contract", str(contract_path)])

    output = capsys.readouterr().out
    payload = json.loads(contract_path.read_text())
    assert '"valid": true' in output
    assert payload["model_contract"]["hidden_units"] == 8
    assert payload["next_gate"]["status"] == "blocked_until_training_runner_exists"
