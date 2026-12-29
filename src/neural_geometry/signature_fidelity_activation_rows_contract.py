from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from neural_geometry.cyclic_benchmark_gates import load_json, write_json
from neural_geometry.cyclic_tomography_atlas import PROHIBITED_RENDERED_SUBSTRINGS
from neural_geometry.signature_fidelity_activation_extraction_report import (
    ACTIVATION_EXTRACTION_REPORT_CLAIM_CLASSIFICATION,
    ACTIVATION_EXTRACTION_REPORT_PACKAGE_CLAIM_CLASSIFICATION,
    ACTIVATION_EXTRACTION_REPORT_PACKAGE_SCHEMA_VERSION,
    ACTIVATION_EXTRACTION_REPORT_SCHEMA_VERSION,
    load_activation_extraction_report_package,
    validate_activation_extraction_report_package,
)
from neural_geometry.signature_fidelity_activation_extractor_contract import REQUIRED_FEATURE_FAMILIES
from neural_geometry.signature_fidelity_surrogate_comparison import walk_for_prohibited_keys
from neural_geometry.smoke_gpt2 import assert_path_outside_repo, utc_timestamp


ACTIVATION_ROWS_CONTRACT_SCHEMA_VERSION = "sno.signature_fidelity_activation_rows_contract.v0"
ACTIVATION_ROWS_CONTRACT_EVIDENCE_CLASS = "SIGNATURE_FIDELITY_ACTIVATION_ROWS_CONTRACT"
ACTIVATION_ROWS_CONTRACT_CLAIM_CLASSIFICATION = "activation_rows_contract_not_benchmark_claim"
ACTIVATION_ROWS_CONTRACT_VALIDATION_SCHEMA_VERSION = "sno.signature_fidelity_activation_rows_contract_validation.v0"
ACTIVATION_ROWS_CONTRACT_VALIDATION_EVIDENCE_CLASS = "SIGNATURE_FIDELITY_ACTIVATION_ROWS_CONTRACT_VALIDATION"
ACTIVATION_ROWS_CONTRACT_VALIDATION_CLAIM_CLASSIFICATION = "activation_rows_contract_validation_not_benchmark_claim"

ACTIVATION_ROWS_OUTPUT_SCHEMA_VERSION = "sno.signature_fidelity_activation_rows.v0"
ACTIVATION_ROWS_FEATURE_FAMILY_VERSION = "activation_summary_aggregate_v0"

REQUIRED_ROW_IDENTITY_FIELDS = [
    "source_activation_extraction_report_id",
    "source_extractor_contract_id",
    "source_activation_dataset_manifest_id",
    "benchmark_id",
    "run_manifest_id",
    "split_manifest_id",
    "split_role",
    "model_key",
    "prompt_set_key",
    "layer_index",
    "unit_scope",
    "feature_family_version",
]

REQUIRED_ROW_FIELDS = [
    "row_id",
    "row_provenance_hash",
    "leakage_group_id",
    *REQUIRED_ROW_IDENTITY_FIELDS,
    "feature_family_values",
    "target",
    "uncertainty",
    "claim_classification",
]

REQUIRED_LEAKAGE_GROUP_FIELDS = [
    "source_activation_extraction_report_id",
    "model_key",
    "prompt_set_key",
    "split_manifest_id",
    "feature_family_version",
]

REQUIRED_CONTROLS = {
    "source_report_id_drift",
    "raw_payload_marker_injection",
    "feature_family_coverage",
    "target_boundary_not_ground_truth",
    "grouped_split_policy_required",
    "random_row_split_rejection",
}


def stable_contract_id(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return f"signature_fidelity_activation_rows_contract_{hashlib.sha256(encoded).hexdigest()[:16]}"


def sorted_unique(values: list[Any]) -> list[Any]:
    return sorted({value for value in values if value is not None}, key=lambda item: str(item))


def scalar_or_summary_feature_contract(feature_family: str) -> dict[str, Any]:
    return {
        "feature_family": feature_family,
        "feature_family_version": ACTIVATION_ROWS_FEATURE_FAMILY_VERSION,
        "allowed_value_shape": "scalar_or_named_numeric_summary_only",
        "raw_tensor_values_allowed": False,
        "raw_feature_vectors_allowed": False,
        "matrix_values_allowed": False,
        "behavior_choice_values_allowed": False,
        "prompt_content_allowed": False,
    }


def source_frame_from_report(report: dict[str, Any]) -> dict[str, Any]:
    rows: list[dict[str, Any]] = [row for row in report.get("summary_rows", []) if isinstance(row, dict)]
    source_refs: list[dict[str, Any]] = []
    for row in rows:
        raw_source_refs = row.get("source_refs")
        if isinstance(raw_source_refs, dict):
            source_refs.append(raw_source_refs)
    return {
        "benchmark_ids": sorted_unique([ref.get("benchmark_id") for ref in source_refs]),
        "run_manifest_ids": sorted_unique([ref.get("run_manifest_id") for ref in source_refs]),
        "split_manifest_ids": sorted_unique([ref.get("split_manifest_id") for ref in source_refs]),
        "split_roles": sorted_unique([ref.get("split_role") for ref in source_refs]),
        "model_keys": sorted_unique([ref.get("model_key") for ref in source_refs]),
        "prompt_set_keys": sorted_unique([row.get("tensor_prompt_set_key") for row in rows]),
        "layer_indices": sorted_unique([row.get("layer_index") for row in rows]),
        "unit_scopes": sorted_unique([row.get("unit_scope") for row in rows]),
    }


def build_activation_rows_contract(
    *,
    activation_extraction_report: dict[str, Any],
    package_manifest: dict[str, Any],
    package_validation: dict[str, Any],
) -> dict[str, Any]:
    source_frame = source_frame_from_report(activation_extraction_report)
    identity_payload = {
        "source_report_id": activation_extraction_report.get("report_id"),
        "source_contract_id": activation_extraction_report.get("source_contract_id"),
        "source_activation_dataset_manifest_id": activation_extraction_report.get("source_activation_dataset_manifest_id"),
        "source_package_schema_version": package_manifest.get("schema_version"),
        "feature_family_version": ACTIVATION_ROWS_FEATURE_FAMILY_VERSION,
        "summary_row_count": activation_extraction_report.get("summary_row_count"),
    }
    return {
        "schema_version": ACTIVATION_ROWS_CONTRACT_SCHEMA_VERSION,
        "contract_id": stable_contract_id(identity_payload),
        "created_at": utc_timestamp(),
        "evidence_class": ACTIVATION_ROWS_CONTRACT_EVIDENCE_CLASS,
        "claim_classification": ACTIVATION_ROWS_CONTRACT_CLAIM_CLASSIFICATION,
        "source_activation_extraction_report_id": activation_extraction_report.get("report_id"),
        "source_activation_extraction_report_schema_version": activation_extraction_report.get("schema_version"),
        "source_activation_extraction_report_claim_classification": activation_extraction_report.get("claim_classification"),
        "source_activation_extraction_report_package_schema_version": package_manifest.get("schema_version"),
        "source_activation_extraction_report_package_claim_classification": package_manifest.get("claim_classification"),
        "source_activation_extraction_report_package_validation_valid": package_validation.get("valid") is True,
        "source_extractor_contract_id": activation_extraction_report.get("source_contract_id"),
        "source_activation_dataset_manifest_id": activation_extraction_report.get("source_activation_dataset_manifest_id"),
        "source_summary_row_count": activation_extraction_report.get("summary_row_count"),
        "source_frame": source_frame,
        "row_schema": {
            "output_schema_version": ACTIVATION_ROWS_OUTPUT_SCHEMA_VERSION,
            "required_row_fields": REQUIRED_ROW_FIELDS,
            "required_row_identity_fields": REQUIRED_ROW_IDENTITY_FIELDS,
            "row_identity_policy": "stable_hash_over_source_report_contract_manifest_model_split_prompt_layer_unit_and_feature_family_version",
            "feature_family_version": ACTIVATION_ROWS_FEATURE_FAMILY_VERSION,
            "row_emission_status": "contract_only_no_rows_emitted",
            "raw_rows_rendering_allowed": False,
        },
        "feature_family_contract": [
            scalar_or_summary_feature_contract(feature_family) for feature_family in sorted(REQUIRED_FEATURE_FAMILIES)
        ],
        "split_policy": {
            "split_strategy": "inherit_grouped_split_roles_from_source_report_until_explicit_activation_row_split_assignment",
            "random_row_splits_allowed": False,
            "grouped_split_required_for_evidence_facing_comparisons": True,
            "leakage_group_fields": REQUIRED_LEAKAGE_GROUP_FIELDS,
            "observed_split_roles": source_frame.get("split_roles", []),
        },
        "target_policy": {
            "target_name": "diagnostic_activation_signature_fidelity_class",
            "target_kind": "diagnostic_observer_label_or_fidelity_class",
            "allowed_sources": ["ostr_status", "fidelity_class", "gate_outcome", "failure_taxonomy"],
            "not_ground_truth": True,
            "latent_geometry_ground_truth_claim_allowed": False,
        },
        "raw_payload_policy": {
            "raw_payload_content_allowed": False,
            "raw_payload_content_packaged": False,
            "local_payload_paths_allowed": False,
            "raw_tensor_values_allowed": False,
            "raw_feature_vectors_allowed": False,
            "matrix_values_allowed": False,
            "behavior_choice_values_allowed": False,
            "prompt_content_allowed": False,
        },
        "future_emitter_requirements": {
            "must_consume_activation_extraction_report_or_package": True,
            "must_not_read_raw_payload_files": True,
            "must_emit_deterministic_row_ids": True,
            "must_preserve_leakage_group_id": True,
            "must_preserve_source_manifest_ids": True,
            "must_reject_random_row_splits": True,
            "must_reject_raw_payload_markers": True,
        },
        "required_controls": sorted(REQUIRED_CONTROLS),
        "decision_boundary": {
            "status": "rows_contract_before_row_emitter",
            "claim_boundary": "defines activation-backed row identity, feature-family, target, split, and raw-payload exclusion policy only; does not emit rows, train observers, validate SNO, prove topology recovery, or establish surrogate quality",
        },
        "limitations": [
            "activation-backed row dataset contract only; not benchmark evidence",
            "does not emit rows or train a surrogate observer",
            "targets are diagnostic observer labels or fidelity classes, not true latent geometry states",
            "feature families are aggregate summaries only and exclude raw prompts, logits, hidden states, tensor values, behavior choices, distance matrices, metric arrays, model outputs, model weights, and W&B internals",
            "does not validate SNO, topology recovery, behavior alignment, H1, H2, steering, or production readiness",
        ],
    }


def validate_activation_rows_contract(
    contract: dict[str, Any],
    *,
    activation_extraction_report_package_dir: Path | None = None,
) -> dict[str, Any]:
    errors: list[str] = []
    if contract.get("schema_version") != ACTIVATION_ROWS_CONTRACT_SCHEMA_VERSION:
        errors.append("invalid_schema_version")
    if contract.get("evidence_class") != ACTIVATION_ROWS_CONTRACT_EVIDENCE_CLASS:
        errors.append("invalid_evidence_class")
    if contract.get("claim_classification") != ACTIVATION_ROWS_CONTRACT_CLAIM_CLASSIFICATION:
        errors.append("invalid_claim_classification")
    if contract.get("source_activation_extraction_report_schema_version") != ACTIVATION_EXTRACTION_REPORT_SCHEMA_VERSION:
        errors.append("invalid_source_report_schema_version")
    if contract.get("source_activation_extraction_report_claim_classification") != ACTIVATION_EXTRACTION_REPORT_CLAIM_CLASSIFICATION:
        errors.append("invalid_source_report_claim_classification")
    if contract.get("source_activation_extraction_report_package_schema_version") != ACTIVATION_EXTRACTION_REPORT_PACKAGE_SCHEMA_VERSION:
        errors.append("invalid_source_package_schema_version")
    if contract.get("source_activation_extraction_report_package_claim_classification") != ACTIVATION_EXTRACTION_REPORT_PACKAGE_CLAIM_CLASSIFICATION:
        errors.append("invalid_source_package_claim_classification")
    if contract.get("source_activation_extraction_report_package_validation_valid") is not True:
        errors.append("source_package_validation_not_valid")
    if activation_extraction_report_package_dir is not None:
        report, _markdown, package_validation, package_manifest = load_activation_extraction_report_package(activation_extraction_report_package_dir)
        fresh_package_validation = validate_activation_extraction_report_package(activation_extraction_report_package_dir)
        if fresh_package_validation.get("valid") is not True:
            errors.append("source_package_invalid")
        if contract.get("source_activation_extraction_report_id") != report.get("report_id"):
            errors.append("source_activation_extraction_report_id_mismatch")
        if contract.get("source_extractor_contract_id") != report.get("source_contract_id"):
            errors.append("source_extractor_contract_id_mismatch")
        if contract.get("source_activation_dataset_manifest_id") != report.get("source_activation_dataset_manifest_id"):
            errors.append("source_activation_dataset_manifest_id_mismatch")
        if contract.get("source_activation_extraction_report_package_schema_version") != package_manifest.get("schema_version"):
            errors.append("source_package_manifest_schema_mismatch")
        if contract.get("source_summary_row_count") != report.get("summary_row_count"):
            errors.append("source_summary_row_count_mismatch")
    raw_row_schema = contract.get("row_schema")
    row_schema: dict[str, Any] = raw_row_schema if isinstance(raw_row_schema, dict) else {}
    if row_schema.get("output_schema_version") != ACTIVATION_ROWS_OUTPUT_SCHEMA_VERSION:
        errors.append("invalid_output_rows_schema_version")
    if row_schema.get("required_row_identity_fields") != REQUIRED_ROW_IDENTITY_FIELDS:
        errors.append("invalid_required_row_identity_fields")
    if row_schema.get("required_row_fields") != REQUIRED_ROW_FIELDS:
        errors.append("invalid_required_row_fields")
    if row_schema.get("feature_family_version") != ACTIVATION_ROWS_FEATURE_FAMILY_VERSION:
        errors.append("invalid_feature_family_version")
    if row_schema.get("raw_rows_rendering_allowed") is not False:
        errors.append("raw_rows_rendering_must_be_false")
    raw_feature_contracts = contract.get("feature_family_contract")
    feature_contracts: list[Any] = raw_feature_contracts if isinstance(raw_feature_contracts, list) else []
    feature_families = {
        str(item.get("feature_family")) for item in feature_contracts if isinstance(item, dict) and item.get("feature_family")
    }
    if REQUIRED_FEATURE_FAMILIES - feature_families:
        errors.append("missing_required_feature_families")
    for item in feature_contracts:
        if not isinstance(item, dict):
            errors.append("invalid_feature_family_contract_entry")
            continue
        if item.get("allowed_value_shape") != "scalar_or_named_numeric_summary_only":
            errors.append("invalid_feature_allowed_value_shape")
        for field in [
            "raw_tensor_values_allowed",
            "raw_feature_vectors_allowed",
            "matrix_values_allowed",
            "behavior_choice_values_allowed",
            "prompt_content_allowed",
        ]:
            if item.get(field) is not False:
                errors.append(f"feature_{field}_must_be_false")
    raw_split_policy = contract.get("split_policy")
    split_policy: dict[str, Any] = raw_split_policy if isinstance(raw_split_policy, dict) else {}
    if split_policy.get("random_row_splits_allowed") is not False:
        errors.append("random_row_splits_must_be_false")
    if split_policy.get("grouped_split_required_for_evidence_facing_comparisons") is not True:
        errors.append("grouped_split_required")
    if split_policy.get("leakage_group_fields") != REQUIRED_LEAKAGE_GROUP_FIELDS:
        errors.append("invalid_leakage_group_fields")
    raw_target_policy = contract.get("target_policy")
    target_policy: dict[str, Any] = raw_target_policy if isinstance(raw_target_policy, dict) else {}
    if target_policy.get("not_ground_truth") is not True:
        errors.append("target_policy_must_be_not_ground_truth")
    if target_policy.get("latent_geometry_ground_truth_claim_allowed") is not False:
        errors.append("latent_geometry_ground_truth_claim_must_be_false")
    raw_raw_policy = contract.get("raw_payload_policy")
    raw_policy: dict[str, Any] = raw_raw_policy if isinstance(raw_raw_policy, dict) else {}
    for field in [
        "raw_payload_content_allowed",
        "raw_payload_content_packaged",
        "local_payload_paths_allowed",
        "raw_tensor_values_allowed",
        "raw_feature_vectors_allowed",
        "matrix_values_allowed",
        "behavior_choice_values_allowed",
        "prompt_content_allowed",
    ]:
        if raw_policy.get(field) is not False:
            errors.append(f"raw_payload_policy_{field}_must_be_false")
    raw_future = contract.get("future_emitter_requirements")
    future: dict[str, Any] = raw_future if isinstance(raw_future, dict) else {}
    for field in [
        "must_consume_activation_extraction_report_or_package",
        "must_not_read_raw_payload_files",
        "must_emit_deterministic_row_ids",
        "must_preserve_leakage_group_id",
        "must_preserve_source_manifest_ids",
        "must_reject_random_row_splits",
        "must_reject_raw_payload_markers",
    ]:
        if future.get(field) is not True:
            errors.append(f"future_requirement_{field}_missing")
    controls = set(contract.get("required_controls", [])) if isinstance(contract.get("required_controls"), list) else set()
    if REQUIRED_CONTROLS - controls:
        errors.append("missing_required_controls")
    limitations = "\n".join(str(item) for item in contract.get("limitations", [])).lower()
    for required_text in ["not benchmark evidence", "does not emit rows", "not true latent geometry", "does not validate sno"]:
        if required_text not in limitations:
            errors.append("missing_required_limitations")
            break
    prohibited_keys = walk_for_prohibited_keys(contract)
    combined = json.dumps(contract, sort_keys=True).lower()
    prohibited_substrings = [text for text in PROHIBITED_RENDERED_SUBSTRINGS if text in combined]
    if prohibited_keys or prohibited_substrings:
        errors.append("prohibited_raw_payload_or_claim_marker_present")
    return {
        "schema_version": ACTIVATION_ROWS_CONTRACT_VALIDATION_SCHEMA_VERSION,
        "evidence_class": ACTIVATION_ROWS_CONTRACT_VALIDATION_EVIDENCE_CLASS,
        "claim_classification": ACTIVATION_ROWS_CONTRACT_VALIDATION_CLAIM_CLASSIFICATION,
        "valid": not errors,
        "errors": sorted(set(errors)),
        "contract_id": contract.get("contract_id"),
        "source_activation_extraction_report_id": contract.get("source_activation_extraction_report_id"),
        "feature_family_count": len(feature_families),
        "required_row_identity_field_count": len(row_schema.get("required_row_identity_fields", [])) if isinstance(row_schema.get("required_row_identity_fields"), list) else 0,
        "prohibited_key_paths": prohibited_keys,
        "prohibited_substrings_present": prohibited_substrings,
        "limitations": [
            "validates activation-backed row contract shape, source package continuity, split policy, target boundary, and raw-payload exclusion only",
            "does not emit rows, train observers, validate benchmark evidence, validate SNO, or establish surrogate quality",
        ],
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build a metadata-only activation-backed row dataset contract.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--activation-extraction-report-package", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    repo_root = Path(args.repo_root).resolve()
    output = Path(args.output).resolve()
    assert_path_outside_repo(output, repo_root)
    package_dir = Path(args.activation_extraction_report_package).resolve()
    report, _markdown, package_validation, package_manifest = load_activation_extraction_report_package(package_dir)
    fresh_validation = validate_activation_extraction_report_package(package_dir)
    contract = build_activation_rows_contract(
        activation_extraction_report=report,
        package_manifest=package_manifest,
        package_validation=fresh_validation,
    )
    write_json(output, contract)
    validation = validate_activation_rows_contract(contract, activation_extraction_report_package_dir=package_dir)
    print(
        json.dumps(
            {
                "contract": str(output),
                "source_package_validation_file_valid": package_validation.get("valid"),
                "validation": validation,
            },
            indent=2,
            sort_keys=True,
        )
    )
    if not validation["valid"]:
        raise SystemExit(1)


def validate_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate a metadata-only activation-backed row dataset contract.")
    parser.add_argument("--contract", required=True, type=Path)
    parser.add_argument("--activation-extraction-report-package", type=Path)
    args = parser.parse_args(argv)
    package_dir = Path(args.activation_extraction_report_package).resolve() if args.activation_extraction_report_package else None
    validation = validate_activation_rows_contract(load_json(Path(args.contract).resolve()), activation_extraction_report_package_dir=package_dir)
    print(json.dumps(validation, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
