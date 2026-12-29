from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from neural_geometry.cyclic_benchmark_gates import load_json, write_json
from neural_geometry.cyclic_tomography_atlas import PROHIBITED_RENDERED_SUBSTRINGS
from neural_geometry.signature_fidelity_activation_manifest import (
    ACTIVATION_DATASET_MANIFEST_CLAIM_CLASSIFICATION,
    ACTIVATION_DATASET_MANIFEST_SCHEMA_VERSION,
    validate_activation_dataset_manifest,
)
from neural_geometry.signature_fidelity_dataset import SIGNATURE_FIDELITY_DATASET_SCHEMA_VERSION
from neural_geometry.signature_fidelity_surrogate_comparison import walk_for_prohibited_keys
from neural_geometry.smoke_gpt2 import assert_path_outside_repo, utc_timestamp


ACTIVATION_EXTRACTOR_CONTRACT_SCHEMA_VERSION = "sno.signature_fidelity_activation_extractor_contract.v0"
ACTIVATION_EXTRACTOR_CONTRACT_EVIDENCE_CLASS = "SIGNATURE_FIDELITY_ACTIVATION_EXTRACTOR_CONTRACT"
ACTIVATION_EXTRACTOR_CONTRACT_CLAIM_CLASSIFICATION = "activation_extractor_contract_not_benchmark_claim"
ACTIVATION_EXTRACTOR_CONTRACT_VALIDATION_SCHEMA_VERSION = "sno.signature_fidelity_activation_extractor_contract_validation.v0"
ACTIVATION_EXTRACTOR_CONTRACT_VALIDATION_EVIDENCE_CLASS = "SIGNATURE_FIDELITY_ACTIVATION_EXTRACTOR_CONTRACT_VALIDATION"
ACTIVATION_EXTRACTOR_CONTRACT_VALIDATION_CLAIM_CLASSIFICATION = "activation_extractor_contract_validation_not_benchmark_claim"

REQUIRED_FEATURE_FAMILIES = {
    "activation_norm_summary",
    "activation_centering_summary",
    "pairwise_distance_summary",
    "neighborhood_preservation_summary",
    "declared_edge_distance_summary",
    "behavior_hit_rate_summary",
    "metric_bundle_gate_summary",
}

REQUIRED_ROW_ID_FIELDS = [
    "benchmark_id",
    "run_manifest_id",
    "split_manifest_id",
    "split_role",
    "model_key",
    "prompt_set_id",
    "layer_index",
    "unit_id",
]


def stable_contract_id(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return f"signature_fidelity_activation_extractor_contract_{hashlib.sha256(encoded).hexdigest()[:16]}"


def build_activation_extractor_contract(activation_dataset_manifest: dict[str, Any]) -> dict[str, Any]:
    source = activation_dataset_manifest.get("source_manifests") if isinstance(activation_dataset_manifest.get("source_manifests"), dict) else {}
    payload = {
        "source_activation_dataset_manifest_id": activation_dataset_manifest.get("manifest_id"),
        "source_schema_version": activation_dataset_manifest.get("schema_version"),
        "source_claim_classification": activation_dataset_manifest.get("claim_classification"),
        "source_manifests": source,
    }
    return {
        "schema_version": ACTIVATION_EXTRACTOR_CONTRACT_SCHEMA_VERSION,
        "contract_id": stable_contract_id(payload),
        "created_at": utc_timestamp(),
        "evidence_class": ACTIVATION_EXTRACTOR_CONTRACT_EVIDENCE_CLASS,
        "claim_classification": ACTIVATION_EXTRACTOR_CONTRACT_CLAIM_CLASSIFICATION,
        "source_activation_dataset_manifest_id": activation_dataset_manifest.get("manifest_id"),
        "source_activation_dataset_schema_version": activation_dataset_manifest.get("schema_version"),
        "source_activation_dataset_claim_classification": activation_dataset_manifest.get("claim_classification"),
        "source_manifests": source,
        "allowed_inputs": {
            "activation_artifact_manifest_metadata": True,
            "behavior_artifact_manifest_metadata": True,
            "metric_bundle_artifact_manifest_metadata": True,
            "activation_dataset_manifest_metadata": True,
            "raw_payload_reading_requires_explicit_command": True,
            "raw_payload_reading_allowed_by_this_contract_command": False,
            "raw_payload_storage_in_git_allowed": False,
            "outside_git_lab_root_required_for_future_payload_reads": True,
        },
        "derived_feature_families": [
            "activation_norm_summary",
            "activation_centering_summary",
            "pairwise_distance_summary",
            "neighborhood_preservation_summary",
            "declared_edge_distance_summary",
            "behavior_hit_rate_summary",
            "metric_bundle_gate_summary",
        ],
        "row_contract": {
            "output_dataset_schema_version": SIGNATURE_FIDELITY_DATASET_SCHEMA_VERSION,
            "row_id_fields": REQUIRED_ROW_ID_FIELDS,
            "row_identity_policy": "stable_hash_over_source_manifest_ids_model_split_prompt_layer_and_unit",
            "split_role_inheritance": "inherit_from_source_metric_bundle_manifest_until_explicit_grouped_split_assignment",
            "label_boundary": "diagnostic observer labels only; not latent geometry ground truth",
            "feature_vector_rendering_allowed": False,
            "aggregate_statistics_allowed": True,
            "raw_rows_rendering_allowed": False,
        },
        "future_extractor_requirements": {
            "must_run_outside_git_payload_root": True,
            "must_emit_metadata_only_dataset_manifest": True,
            "must_emit_raw_payload_leak_validation": True,
            "must_preserve_manifest_provenance_hashes": True,
            "must_preserve_split_role_and_leakage_group_fields": True,
            "must_not_emit_prompts_or_tensor_values": True,
        },
        "required_controls": [
            "source_manifest_id_drift",
            "raw_payload_marker_injection",
            "feature_family_coverage",
            "row_identity_field_coverage",
            "split_role_inheritance_check",
        ],
        "decision_boundary": {
            "status": "contract_before_activation_payload_extractor",
            "claim_boundary": "defines the future activation feature-extractor IO and safety contract only; does not read payloads, build rows, train models, validate SNO, prove topology recovery, or establish surrogate quality",
        },
        "limitations": [
            "metadata-only activation feature-extractor contract; not benchmark evidence",
            "does not read activation, behavior, metric, tensor, or model-output payloads",
            "does not build an activation-backed signature/fidelity dataset",
            "does not validate structural observability, topology recovery, DSSM behavior, H1, H2, steering, or production readiness",
        ],
    }


def validate_activation_extractor_contract(
    contract: dict[str, Any],
    *,
    activation_dataset_manifest: dict[str, Any] | None = None,
) -> dict[str, Any]:
    errors: list[str] = []
    if contract.get("schema_version") != ACTIVATION_EXTRACTOR_CONTRACT_SCHEMA_VERSION:
        errors.append("invalid_schema_version")
    if contract.get("evidence_class") != ACTIVATION_EXTRACTOR_CONTRACT_EVIDENCE_CLASS:
        errors.append("invalid_evidence_class")
    if contract.get("claim_classification") != ACTIVATION_EXTRACTOR_CONTRACT_CLAIM_CLASSIFICATION:
        errors.append("invalid_claim_classification")
    if contract.get("source_activation_dataset_schema_version") != ACTIVATION_DATASET_MANIFEST_SCHEMA_VERSION:
        errors.append("invalid_source_activation_dataset_schema_version")
    if contract.get("source_activation_dataset_claim_classification") != ACTIVATION_DATASET_MANIFEST_CLAIM_CLASSIFICATION:
        errors.append("invalid_source_activation_dataset_claim_classification")
    if activation_dataset_manifest is not None:
        source_validation = validate_activation_dataset_manifest(activation_dataset_manifest)
        if source_validation.get("valid") is not True:
            errors.append("source_activation_dataset_manifest_invalid")
        if contract.get("source_activation_dataset_manifest_id") != activation_dataset_manifest.get("manifest_id"):
            errors.append("source_activation_dataset_manifest_id_mismatch")
        if contract.get("source_manifests") != activation_dataset_manifest.get("source_manifests"):
            errors.append("source_manifest_snapshot_mismatch")
    inputs = contract.get("allowed_inputs") if isinstance(contract.get("allowed_inputs"), dict) else {}
    if inputs.get("raw_payload_reading_requires_explicit_command") is not True:
        errors.append("raw_payload_reads_must_require_explicit_command")
    if inputs.get("raw_payload_reading_allowed_by_this_contract_command") is not False:
        errors.append("contract_command_must_not_allow_payload_reads")
    if inputs.get("raw_payload_storage_in_git_allowed") is not False:
        errors.append("raw_payload_storage_in_git_must_be_false")
    feature_families = set(contract.get("derived_feature_families", [])) if isinstance(contract.get("derived_feature_families"), list) else set()
    if REQUIRED_FEATURE_FAMILIES - feature_families:
        errors.append("missing_required_feature_families")
    row_contract = contract.get("row_contract") if isinstance(contract.get("row_contract"), dict) else {}
    if row_contract.get("row_id_fields") != REQUIRED_ROW_ID_FIELDS:
        errors.append("invalid_row_id_fields")
    if row_contract.get("feature_vector_rendering_allowed") is not False:
        errors.append("feature_vector_rendering_must_be_false")
    if row_contract.get("raw_rows_rendering_allowed") is not False:
        errors.append("raw_rows_rendering_must_be_false")
    if row_contract.get("aggregate_statistics_allowed") is not True:
        errors.append("aggregate_statistics_must_be_allowed")
    future = contract.get("future_extractor_requirements") if isinstance(contract.get("future_extractor_requirements"), dict) else {}
    for field in [
        "must_run_outside_git_payload_root",
        "must_emit_metadata_only_dataset_manifest",
        "must_emit_raw_payload_leak_validation",
        "must_preserve_manifest_provenance_hashes",
        "must_preserve_split_role_and_leakage_group_fields",
        "must_not_emit_prompts_or_tensor_values",
    ]:
        if future.get(field) is not True:
            errors.append(f"future_requirement_{field}_missing")
    controls = set(contract.get("required_controls", [])) if isinstance(contract.get("required_controls"), list) else set()
    if {"source_manifest_id_drift", "raw_payload_marker_injection", "feature_family_coverage"} - controls:
        errors.append("missing_required_controls")
    prohibited_keys = walk_for_prohibited_keys(contract)
    combined = json.dumps(contract, sort_keys=True).lower()
    prohibited_substrings = [text for text in PROHIBITED_RENDERED_SUBSTRINGS if text in combined]
    if prohibited_keys or prohibited_substrings:
        errors.append("prohibited_raw_payload_or_claim_marker_present")
    return {
        "schema_version": ACTIVATION_EXTRACTOR_CONTRACT_VALIDATION_SCHEMA_VERSION,
        "evidence_class": ACTIVATION_EXTRACTOR_CONTRACT_VALIDATION_EVIDENCE_CLASS,
        "claim_classification": ACTIVATION_EXTRACTOR_CONTRACT_VALIDATION_CLAIM_CLASSIFICATION,
        "valid": not errors,
        "errors": sorted(set(errors)),
        "contract_id": contract.get("contract_id"),
        "source_activation_dataset_manifest_id": contract.get("source_activation_dataset_manifest_id"),
        "feature_family_count": len(feature_families),
        "prohibited_key_paths": prohibited_keys,
        "prohibited_substrings_present": prohibited_substrings,
        "limitations": [
            "validates metadata-only activation extractor contract shape and safety boundaries only",
            "does not read payloads, build datasets, train models, validate SNO, or establish surrogate quality",
        ],
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build a metadata-only activation feature-extractor contract.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--activation-dataset-manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    repo_root = Path(args.repo_root).resolve()
    output = Path(args.output).resolve()
    assert_path_outside_repo(output, repo_root)
    activation_dataset_manifest = load_json(Path(args.activation_dataset_manifest).resolve())
    contract = build_activation_extractor_contract(activation_dataset_manifest)
    write_json(output, contract)
    validation = validate_activation_extractor_contract(contract, activation_dataset_manifest=activation_dataset_manifest)
    print(json.dumps({"contract": str(output), "validation": validation}, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


def validate_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate a metadata-only activation feature-extractor contract.")
    parser.add_argument("--contract", required=True, type=Path)
    parser.add_argument("--activation-dataset-manifest", type=Path)
    args = parser.parse_args(argv)
    activation_dataset_manifest = load_json(Path(args.activation_dataset_manifest).resolve()) if args.activation_dataset_manifest else None
    validation = validate_activation_extractor_contract(
        load_json(Path(args.contract).resolve()),
        activation_dataset_manifest=activation_dataset_manifest,
    )
    print(json.dumps(validation, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
