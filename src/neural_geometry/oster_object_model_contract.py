from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from neural_geometry.cyclic_benchmark_gates import load_json, write_json
from neural_geometry.cyclic_tomography_atlas import PROHIBITED_RENDERED_SUBSTRINGS
from neural_geometry.signature_fidelity_surrogate_comparison import walk_for_prohibited_keys
from neural_geometry.smoke_gpt2 import assert_path_outside_repo, utc_timestamp


OSTER_OBJECT_MODEL_CONTRACT_SCHEMA_VERSION = "sno.oster_object_model_contract.v0"
OSTER_OBJECT_MODEL_CONTRACT_EVIDENCE_CLASS = "OSTER_OBJECT_MODEL_CONTRACT"
OSTER_OBJECT_MODEL_CONTRACT_CLAIM_CLASSIFICATION = "oster_object_model_contract_not_research_evidence"
OSTER_OBJECT_MODEL_CONTRACT_VALIDATION_SCHEMA_VERSION = "sno.oster_object_model_contract_validation.v0"
OSTER_OBJECT_MODEL_CONTRACT_VALIDATION_EVIDENCE_CLASS = "OSTER_OBJECT_MODEL_CONTRACT_VALIDATION"
OSTER_OBJECT_MODEL_CONTRACT_VALIDATION_CLAIM_CLASSIFICATION = "oster_object_model_contract_validation_not_research_evidence"

OSTER_RECORD_VALIDATION_SCHEMA_VERSION = "sno.oster_record_validation.v0"
OSTER_RECORD_VALIDATION_EVIDENCE_CLASS = "OSTER_RECORD_VALIDATION"
OSTER_RECORD_VALIDATION_CLAIM_CLASSIFICATION = "oster_record_validation_not_research_evidence"

OBJECT_TYPES = [
    "ModelSpec",
    "PromptSpec",
    "TomographyObservation",
    "PartialGeography",
    "CandidateGeometry",
    "ReconstructionAttempt",
    "QuantumJobRecord",
]

REQUIRED_COMMON_RECORD_FIELDS = [
    "schema_version",
    "object_type",
    "record_id",
    "created_at",
    "evidence_class",
    "claim_classification",
    "observer_frame",
    "provenance",
    "uncertainty",
    "raw_payload_policy",
    "structure_status",
    "limitations",
]

REQUIRED_OBSERVER_FRAME_FIELDS = [
    "model_id",
    "run_id",
    "prompt_family",
    "layer_or_state_index",
    "token_or_time_index",
    "component",
    "projection_operator",
    "metric_family",
    "measurement_operator",
]

REQUIRED_PROVENANCE_FIELDS = [
    "source_record_ids",
    "source_manifest_ids",
    "producer",
    "code_version_ref",
    "artifact_hashes",
]

REQUIRED_UNCERTAINTY_FIELDS = [
    "measurement_uncertainty",
    "coverage_fraction",
    "missingness_policy",
    "confidence_score",
]

RAW_PAYLOAD_POLICY_FIELDS = [
    "raw_payload_content_allowed",
    "raw_payload_content_packaged",
    "local_payload_paths_allowed",
    "raw_tensor_values_allowed",
    "raw_feature_vectors_allowed",
    "matrix_values_allowed",
    "prompt_content_allowed",
    "generated_text_allowed",
    "model_weights_allowed",
]

STRUCTURE_STATUSES = ["observed", "derived", "inferred", "forecast"]
REQUIRED_CONTROLS = [
    "observer_frame_required",
    "uncertainty_required",
    "provenance_required",
    "raw_payload_exclusion_required",
    "claim_classification_required",
    "observed_derived_inferred_forecast_separation_required",
    "failed_reconstruction_records_preserved",
    "quantum_jobs_require_classical_baseline",
]


def stable_contract_id(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return f"oster_object_model_contract_{hashlib.sha256(encoded).hexdigest()[:16]}"


def _object_schema(object_type: str) -> dict[str, Any]:
    type_specific: dict[str, list[str]] = {
        "ModelSpec": ["model_id", "model_family", "architecture", "checkpoint_hash", "runtime_config", "instrumentation_level"],
        "PromptSpec": ["prompt_id", "prompt_family", "perturbation_group", "experimental_intent", "expected_invariants", "prompt_content_policy"],
        "TomographyObservation": ["observation_id", "run_id", "model_id", "prompt_id", "component", "projection_operator", "measurement_ref"],
        "PartialGeography": ["geography_id", "observation_ids", "local_chart_type", "invariants", "confidence"],
        "CandidateGeometry": ["candidate_geometry_id", "source_geographies", "geometry_type", "assembly_method", "posterior_score", "validation_metrics"],
        "ReconstructionAttempt": ["reconstruction_attempt_id", "source_geographies", "candidate_geometry_ids", "method", "status", "failure_modes"],
        "QuantumJobRecord": ["quantum_job_id", "candidate_geometry_ids", "quantum_method", "backend", "circuit_depth", "qubits", "shots", "classical_baseline_ref"],
    }
    return {
        "object_type": object_type,
        "required_common_fields": REQUIRED_COMMON_RECORD_FIELDS,
        "required_type_specific_fields": type_specific[object_type],
        "required_observer_frame_fields": REQUIRED_OBSERVER_FRAME_FIELDS,
        "required_provenance_fields": REQUIRED_PROVENANCE_FIELDS,
        "required_uncertainty_fields": REQUIRED_UNCERTAINTY_FIELDS,
        "required_raw_payload_policy_fields": RAW_PAYLOAD_POLICY_FIELDS,
        "allowed_structure_statuses": STRUCTURE_STATUSES,
    }


def build_oster_object_model_contract() -> dict[str, Any]:
    identity = {"object_types": OBJECT_TYPES, "schema_version": OSTER_OBJECT_MODEL_CONTRACT_SCHEMA_VERSION}
    return {
        "schema_version": OSTER_OBJECT_MODEL_CONTRACT_SCHEMA_VERSION,
        "contract_id": stable_contract_id(identity),
        "created_at": utc_timestamp(),
        "evidence_class": OSTER_OBJECT_MODEL_CONTRACT_EVIDENCE_CLASS,
        "claim_classification": OSTER_OBJECT_MODEL_CONTRACT_CLAIM_CLASSIFICATION,
        "program_boundary": {
            "status": "contract_before_oster_storage_or_reconstruction_runtime",
            "claim_boundary": "defines OSTER object-model validation requirements only; does not collect observations, reconstruct geometry, validate SNO, prove topology recovery, establish DSSM truth, certify steering, or demonstrate quantum utility",
        },
        "object_schemas": [_object_schema(object_type) for object_type in OBJECT_TYPES],
        "record_policy": {
            "append_only_raw_layer_required": True,
            "observed_derived_inferred_forecast_separation_required": True,
            "failed_reconstruction_records_preserved": True,
            "observer_frame_required": True,
            "uncertainty_required": True,
            "provenance_required": True,
            "raw_payload_exclusion_required_for_git_artifacts": True,
            "quantum_jobs_require_classical_baseline": True,
            "quantum_hardware_requires_simulator_precheck": True,
        },
        "raw_payload_policy": {field: False for field in RAW_PAYLOAD_POLICY_FIELDS},
        "required_controls": REQUIRED_CONTROLS,
        "limitations": [
            "OSTER object-model contract only; not an implemented registry or storage layer",
            "does not collect raw observations, emit partial geographies, train reconstructors, or run quantum jobs",
            "candidate geometries are required to remain inferred or forecast structures, not true latent geometry ground truth",
            "does not validate SNO, topology recovery, DSSM truth, behavior alignment, H1, H2, steering, production readiness, or quantum advantage",
        ],
    }


def _schema_by_type(contract: dict[str, Any]) -> dict[str, dict[str, Any]]:
    raw_schemas = contract.get("object_schemas")
    schemas = raw_schemas if isinstance(raw_schemas, list) else []
    return {str(schema.get("object_type")): schema for schema in schemas if isinstance(schema, dict)}


def _dict_value(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def validate_oster_object_model_contract(contract: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    if contract.get("schema_version") != OSTER_OBJECT_MODEL_CONTRACT_SCHEMA_VERSION:
        errors.append("invalid_schema_version")
    if contract.get("evidence_class") != OSTER_OBJECT_MODEL_CONTRACT_EVIDENCE_CLASS:
        errors.append("invalid_evidence_class")
    if contract.get("claim_classification") != OSTER_OBJECT_MODEL_CONTRACT_CLAIM_CLASSIFICATION:
        errors.append("invalid_claim_classification")
    schemas = _schema_by_type(contract)
    missing_types = sorted(set(OBJECT_TYPES) - set(schemas))
    if missing_types:
        errors.append("missing_object_schemas")
    for object_type, schema in schemas.items():
        if schema.get("required_common_fields") != REQUIRED_COMMON_RECORD_FIELDS:
            errors.append(f"invalid_common_fields:{object_type}")
        if schema.get("required_observer_frame_fields") != REQUIRED_OBSERVER_FRAME_FIELDS:
            errors.append(f"invalid_observer_frame_fields:{object_type}")
        if schema.get("required_provenance_fields") != REQUIRED_PROVENANCE_FIELDS:
            errors.append(f"invalid_provenance_fields:{object_type}")
        if schema.get("required_uncertainty_fields") != REQUIRED_UNCERTAINTY_FIELDS:
            errors.append(f"invalid_uncertainty_fields:{object_type}")
        if schema.get("required_raw_payload_policy_fields") != RAW_PAYLOAD_POLICY_FIELDS:
            errors.append(f"invalid_raw_payload_policy_fields:{object_type}")
    policy = _dict_value(contract.get("record_policy"))
    for field in [
        "append_only_raw_layer_required",
        "observed_derived_inferred_forecast_separation_required",
        "failed_reconstruction_records_preserved",
        "observer_frame_required",
        "uncertainty_required",
        "provenance_required",
        "raw_payload_exclusion_required_for_git_artifacts",
        "quantum_jobs_require_classical_baseline",
        "quantum_hardware_requires_simulator_precheck",
    ]:
        if policy.get(field) is not True:
            errors.append(f"record_policy_{field}_missing")
    raw_policy = _dict_value(contract.get("raw_payload_policy"))
    for field in RAW_PAYLOAD_POLICY_FIELDS:
        if raw_policy.get(field) is not False:
            errors.append(f"raw_payload_policy_{field}_must_be_false")
    controls = set(contract.get("required_controls", [])) if isinstance(contract.get("required_controls"), list) else set()
    if set(REQUIRED_CONTROLS) - controls:
        errors.append("missing_required_controls")
    limitations = "\n".join(str(item) for item in contract.get("limitations", [])).lower()
    for text in ["not an implemented registry", "not true latent geometry", "does not validate sno", "quantum advantage"]:
        if text not in limitations:
            errors.append("missing_required_limitations")
            break
    prohibited_keys = walk_for_prohibited_keys(contract)
    combined = json.dumps(contract, sort_keys=True).lower()
    prohibited_substrings = [text for text in PROHIBITED_RENDERED_SUBSTRINGS if text in combined]
    if prohibited_keys or prohibited_substrings:
        errors.append("prohibited_raw_payload_or_claim_marker_present")
    return {
        "schema_version": OSTER_OBJECT_MODEL_CONTRACT_VALIDATION_SCHEMA_VERSION,
        "evidence_class": OSTER_OBJECT_MODEL_CONTRACT_VALIDATION_EVIDENCE_CLASS,
        "claim_classification": OSTER_OBJECT_MODEL_CONTRACT_VALIDATION_CLAIM_CLASSIFICATION,
        "valid": not errors,
        "errors": sorted(set(errors)),
        "contract_id": contract.get("contract_id"),
        "object_type_count": len(schemas),
        "prohibited_key_paths": prohibited_keys,
        "prohibited_substrings_present": prohibited_substrings,
    }


def validate_oster_record(record: dict[str, Any], *, contract: dict[str, Any] | None = None) -> dict[str, Any]:
    errors: list[str] = []
    object_type = str(record.get("object_type"))
    active_contract = contract or build_oster_object_model_contract()
    contract_validation = validate_oster_object_model_contract(active_contract)
    if not contract_validation["valid"]:
        errors.append("invalid_oster_contract")
    schemas = _schema_by_type(active_contract)
    schema = schemas.get(object_type)
    if schema is None:
        errors.append("unknown_object_type")
        schema = {"required_common_fields": REQUIRED_COMMON_RECORD_FIELDS, "required_type_specific_fields": []}
    for field in schema.get("required_common_fields", REQUIRED_COMMON_RECORD_FIELDS):
        if field not in record:
            errors.append(f"missing_common_field:{field}")
    for field in schema.get("required_type_specific_fields", []):
        if field not in record:
            errors.append(f"missing_type_field:{field}")
    claim_classification = str(record.get("claim_classification", "")).lower()
    if "not" not in claim_classification or "validated" in claim_classification:
        errors.append("claim_classification_upgrades_evidence")
    if record.get("structure_status") not in STRUCTURE_STATUSES:
        errors.append("invalid_structure_status")
    observer_frame = _dict_value(record.get("observer_frame"))
    for field in REQUIRED_OBSERVER_FRAME_FIELDS:
        if field not in observer_frame:
            errors.append(f"missing_observer_frame_field:{field}")
    provenance = _dict_value(record.get("provenance"))
    for field in REQUIRED_PROVENANCE_FIELDS:
        if field not in provenance:
            errors.append(f"missing_provenance_field:{field}")
    uncertainty = _dict_value(record.get("uncertainty"))
    for field in REQUIRED_UNCERTAINTY_FIELDS:
        if field not in uncertainty:
            errors.append(f"missing_uncertainty_field:{field}")
    raw_policy = _dict_value(record.get("raw_payload_policy"))
    for field in RAW_PAYLOAD_POLICY_FIELDS:
        if raw_policy.get(field) is not False:
            errors.append(f"raw_payload_policy_{field}_must_be_false")
    if object_type == "QuantumJobRecord":
        if not record.get("classical_baseline_ref"):
            errors.append("quantum_job_missing_classical_baseline_ref")
        if record.get("simulator_precheck_completed") is not True:
            errors.append("quantum_job_missing_simulator_precheck")
    limitations = "\n".join(str(item) for item in record.get("limitations", [])).lower()
    for required_text in ["not research evidence", "not true latent geometry"]:
        if required_text not in limitations:
            errors.append("missing_record_limitations")
            break
    prohibited_keys = walk_for_prohibited_keys(record)
    combined = json.dumps(record, sort_keys=True).lower()
    prohibited_substrings = [text for text in PROHIBITED_RENDERED_SUBSTRINGS if text in combined]
    if prohibited_keys or prohibited_substrings:
        errors.append("prohibited_raw_payload_or_claim_marker_present")
    return {
        "schema_version": OSTER_RECORD_VALIDATION_SCHEMA_VERSION,
        "evidence_class": OSTER_RECORD_VALIDATION_EVIDENCE_CLASS,
        "claim_classification": OSTER_RECORD_VALIDATION_CLAIM_CLASSIFICATION,
        "valid": not errors,
        "errors": sorted(set(errors)),
        "object_type": object_type,
        "record_id": record.get("record_id"),
        "prohibited_key_paths": prohibited_keys,
        "prohibited_substrings_present": prohibited_substrings,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build the metadata-only OSTER object-model contract.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    output = Path(args.output).resolve()
    assert_path_outside_repo(output, Path(args.repo_root).resolve())
    contract = build_oster_object_model_contract()
    write_json(output, contract)
    validation = validate_oster_object_model_contract(contract)
    print(json.dumps({"contract": str(output), "validation": validation}, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


def validate_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate an OSTER object-model contract and optionally one OSTER record.")
    parser.add_argument("--contract", required=True, type=Path)
    parser.add_argument("--record", type=Path)
    args = parser.parse_args(argv)
    contract = load_json(Path(args.contract).resolve())
    contract_validation = validate_oster_object_model_contract(contract)
    result: dict[str, Any] = {"contract_validation": contract_validation}
    if args.record:
        result["record_validation"] = validate_oster_record(load_json(Path(args.record).resolve()), contract=contract)
    print(json.dumps(result, indent=2, sort_keys=True))
    if not contract_validation["valid"] or ("record_validation" in result and not result["record_validation"]["valid"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
