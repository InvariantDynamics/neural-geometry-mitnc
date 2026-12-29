from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from neural_geometry.cyclic_benchmark_gates import load_json
from neural_geometry.oster_object_model_contract import (
    OBJECT_TYPES,
    build_oster_object_model_contract,
    main,
    validate_main,
    validate_oster_object_model_contract,
    validate_oster_record,
)


def observer_frame() -> dict[str, object]:
    return {
        "model_id": "synthetic_model_v0",
        "run_id": "run_synthetic_cycle_branch_v0",
        "prompt_family": "synthetic_probe",
        "layer_or_state_index": 0,
        "token_or_time_index": 0,
        "component": "synthetic_state",
        "projection_operator": "mask_patch_v0",
        "metric_family": "graph_distance",
        "measurement_operator": "partial_graph_observation",
    }


def provenance() -> dict[str, object]:
    return {
        "source_record_ids": [],
        "source_manifest_ids": ["synthetic_geometry_manifest_v0"],
        "producer": "test_fixture",
        "code_version_ref": "unit_test",
        "artifact_hashes": {},
    }


def uncertainty() -> dict[str, object]:
    return {
        "measurement_uncertainty": 0.05,
        "coverage_fraction": 0.4,
        "missingness_policy": "mask_observed_patch_complement",
        "confidence_score": 0.7,
    }


def raw_payload_policy() -> dict[str, bool]:
    return {
        "raw_payload_content_allowed": False,
        "raw_payload_content_packaged": False,
        "local_payload_paths_allowed": False,
        "raw_tensor_values_allowed": False,
        "raw_feature_vectors_allowed": False,
        "matrix_values_allowed": False,
        "prompt_content_allowed": False,
        "generated_text_allowed": False,
        "model_weights_allowed": False,
    }


def partial_geography_record() -> dict[str, Any]:
    return {
        "schema_version": "sno.oster_record.v0",
        "object_type": "PartialGeography",
        "record_id": "partial_geography_synthetic_cycle_branch_patch_0",
        "created_at": "2026-05-27T00:00:00Z",
        "evidence_class": "OSTER_PARTIAL_GEOGRAPHY_DIAGNOSTIC_RECORD",
        "claim_classification": "oster_partial_geography_not_research_evidence",
        "observer_frame": observer_frame(),
        "provenance": provenance(),
        "uncertainty": uncertainty(),
        "raw_payload_policy": raw_payload_policy(),
        "structure_status": "derived",
        "limitations": ["not research evidence", "not true latent geometry", "synthetic fixture only"],
        "geography_id": "synthetic_cycle_branch_patch_0",
        "observation_ids": ["observation_0"],
        "local_chart_type": "graph_patch",
        "invariants": {"metric": {"edge_count": 4}},
        "confidence": 0.7,
    }


def quantum_job_record() -> dict[str, Any]:
    record = partial_geography_record()
    record.update(
        {
            "object_type": "QuantumJobRecord",
            "record_id": "quantum_job_synthetic_qaoa_v0",
            "structure_status": "forecast",
            "quantum_job_id": "quantum_job_synthetic_qaoa_v0",
            "candidate_geometry_ids": ["candidate_cycle_two_branches"],
            "quantum_method": "qaoa",
            "backend": "aer_simulator",
            "circuit_depth": 3,
            "qubits": 6,
            "shots": 1024,
            "classical_baseline_ref": "simulated_annealing_baseline_v0",
            "simulator_precheck_completed": True,
        }
    )
    return record


def test_oster_object_model_contract_declares_required_object_types_and_policies() -> None:
    contract = build_oster_object_model_contract()
    validation = validate_oster_object_model_contract(contract)

    assert validation["valid"] is True
    assert {schema["object_type"] for schema in contract["object_schemas"]} == set(OBJECT_TYPES)
    assert contract["record_policy"]["observer_frame_required"] is True
    assert contract["record_policy"]["uncertainty_required"] is True
    assert contract["record_policy"]["provenance_required"] is True
    assert contract["record_policy"]["quantum_jobs_require_classical_baseline"] is True
    assert contract["raw_payload_policy"]["raw_tensor_values_allowed"] is False


def test_oster_contract_rejects_weakened_raw_payload_and_quantum_policy() -> None:
    contract = build_oster_object_model_contract()
    contract["raw_payload_policy"]["raw_tensor_values_allowed"] = True
    contract["record_policy"]["quantum_jobs_require_classical_baseline"] = False

    validation = validate_oster_object_model_contract(contract)

    assert validation["valid"] is False
    assert "raw_payload_policy_raw_tensor_values_allowed_must_be_false" in validation["errors"]
    assert "record_policy_quantum_jobs_require_classical_baseline_missing" in validation["errors"]


def test_oster_record_requires_observer_frame_uncertainty_and_provenance() -> None:
    record = partial_geography_record()
    validation = validate_oster_record(record)

    assert validation["valid"] is True

    del record["observer_frame"]["projection_operator"]
    del record["uncertainty"]["coverage_fraction"]
    del record["provenance"]["source_manifest_ids"]
    validation = validate_oster_record(record)

    assert validation["valid"] is False
    assert "missing_observer_frame_field:projection_operator" in validation["errors"]
    assert "missing_uncertainty_field:coverage_fraction" in validation["errors"]
    assert "missing_provenance_field:source_manifest_ids" in validation["errors"]


def test_oster_record_rejects_raw_payload_markers_and_claim_upgrade() -> None:
    record = partial_geography_record()
    record["claim_classification"] = "validated_sno_research_evidence"
    record["hidden_states"] = [[1.0, 2.0]]

    validation = validate_oster_record(record)

    assert validation["valid"] is False
    assert "claim_classification_upgrades_evidence" in validation["errors"]
    assert "prohibited_raw_payload_or_claim_marker_present" in validation["errors"]
    assert "hidden_states" in validation["prohibited_key_paths"]


def test_oster_quantum_job_requires_classical_baseline_and_simulator_precheck() -> None:
    record = quantum_job_record()
    assert validate_oster_record(record)["valid"] is True

    record["classical_baseline_ref"] = ""
    record["simulator_precheck_completed"] = False
    validation = validate_oster_record(record)

    assert validation["valid"] is False
    assert "quantum_job_missing_classical_baseline_ref" in validation["errors"]
    assert "quantum_job_missing_simulator_precheck" in validation["errors"]


def test_oster_object_model_cli_writes_and_validates_contract(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    contract_path = tmp_path / "oster_object_model_contract.json"

    main(["--repo-root", str(Path.cwd()), "--output", str(contract_path)])
    validate_main(["--contract", str(contract_path)])

    output = capsys.readouterr().out
    contract = load_json(contract_path)
    assert "OSTER_OBJECT_MODEL_CONTRACT" in output
    assert validate_oster_object_model_contract(contract)["valid"] is True
