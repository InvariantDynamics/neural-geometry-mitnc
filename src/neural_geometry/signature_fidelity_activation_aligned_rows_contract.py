from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from neural_geometry.cyclic_benchmark_gates import load_json, write_json
from neural_geometry.cyclic_tomography_atlas import PROHIBITED_RENDERED_SUBSTRINGS
from neural_geometry.signature_fidelity_activation_aligned_target_feasibility import (
    ALIGNED_TARGET_FEASIBILITY_CLAIM_CLASSIFICATION,
    ALIGNED_TARGET_FEASIBILITY_SCHEMA_VERSION,
    FEASIBLE_STATUS,
    JOIN_POLICY_ID,
    validate_activation_aligned_target_feasibility_report,
)
from neural_geometry.signature_fidelity_activation_extractor_contract import REQUIRED_FEATURE_FAMILIES
from neural_geometry.signature_fidelity_activation_rows_contract import (
    ACTIVATION_ROWS_FEATURE_FAMILY_VERSION,
    ACTIVATION_ROWS_OUTPUT_SCHEMA_VERSION,
    REQUIRED_LEAKAGE_GROUP_FIELDS,
    REQUIRED_ROW_IDENTITY_FIELDS,
)
from neural_geometry.signature_fidelity_activation_target_alignment import SHARED_TARGET_KIND, SHARED_TARGET_NAME
from neural_geometry.signature_fidelity_dataset import SIGNATURE_FIDELITY_DATASET_SCHEMA_VERSION
from neural_geometry.signature_fidelity_surrogate_comparison import walk_for_prohibited_keys
from neural_geometry.smoke_gpt2 import assert_path_outside_repo, utc_timestamp


ALIGNED_ROWS_CONTRACT_SCHEMA_VERSION = "sno.signature_fidelity_activation_aligned_rows_contract.v0"
ALIGNED_ROWS_CONTRACT_EVIDENCE_CLASS = "SIGNATURE_FIDELITY_ACTIVATION_ALIGNED_ROWS_CONTRACT"
ALIGNED_ROWS_CONTRACT_CLAIM_CLASSIFICATION = "activation_aligned_rows_contract_not_benchmark_claim"
ALIGNED_ROWS_CONTRACT_VALIDATION_SCHEMA_VERSION = "sno.signature_fidelity_activation_aligned_rows_contract_validation.v0"
ALIGNED_ROWS_CONTRACT_VALIDATION_EVIDENCE_CLASS = "SIGNATURE_FIDELITY_ACTIVATION_ALIGNED_ROWS_CONTRACT_VALIDATION"
ALIGNED_ROWS_CONTRACT_VALIDATION_CLAIM_CLASSIFICATION = "activation_aligned_rows_contract_validation_not_benchmark_claim"

ALIGNED_ROWS_OUTPUT_SCHEMA_VERSION = "sno.signature_fidelity_activation_aligned_rows.v0"
ALIGNED_ROWS_EMITTER_STATUS = "aligned_rows_emitter_contract_only_no_rows_emitted"
READINESS_AUXILIARY_TARGET_NAME = "diagnostic_activation_summary_readiness_class"

ALIGNED_ROW_IDENTITY_FIELDS = [
    *REQUIRED_ROW_IDENTITY_FIELDS,
    "source_activation_row_id",
    "source_activation_row_provenance_hash",
    "source_metadata_dataset_id",
    "source_metadata_join_policy_id",
]

ALIGNED_ROW_FIELDS = [
    "row_id",
    "row_provenance_hash",
    "leakage_group_id",
    *ALIGNED_ROW_IDENTITY_FIELDS,
    "feature_family_values",
    "target",
    "auxiliary_targets",
    "uncertainty",
    "claim_classification",
]

REQUIRED_CONTROLS = {
    "feasible_join_report_required",
    "shared_target_label_space_check",
    "metadata_target_source_check",
    "readiness_target_auxiliary_preservation_check",
    "no_direct_readiness_label_mapping_check",
    "heldout_evaluation_label_training_guard",
    "grouped_split_policy_check",
    "row_level_mapping_rendering_rejection",
    "raw_payload_marker_rejection",
}

REQUIRED_FUTURE_EMITTER_REQUIREMENTS = {
    "must_consume_valid_aligned_target_feasibility_report",
    "must_reject_non_feasible_join_reports",
    "must_emit_shared_signature_fidelity_target_from_metadata_source",
    "must_preserve_original_activation_target_as_auxiliary",
    "must_not_map_readiness_labels_to_signature_fidelity_labels",
    "must_preserve_activation_row_identity_and_leakage_group",
    "must_preserve_grouped_split_roles",
    "must_not_use_heldout_evaluation_labels_for_training",
    "must_not_render_row_level_target_mapping_in_contract",
    "must_not_read_or_emit_raw_payload_values",
}


def stable_contract_id(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return f"signature_fidelity_activation_aligned_rows_contract_{hashlib.sha256(encoded).hexdigest()[:16]}"


def source_input(report: dict[str, Any], name: str) -> dict[str, Any]:
    raw_inputs = report.get("source_inputs")
    inputs: dict[str, Any] = raw_inputs if isinstance(raw_inputs, dict) else {}
    raw_source = inputs.get(name)
    return raw_source if isinstance(raw_source, dict) else {}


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


def build_activation_aligned_rows_contract(*, aligned_target_feasibility_report: dict[str, Any]) -> dict[str, Any]:
    feasibility_validation = validate_activation_aligned_target_feasibility_report(aligned_target_feasibility_report)
    raw_join_feasibility = aligned_target_feasibility_report.get("join_feasibility")
    raw_target_policy = aligned_target_feasibility_report.get("target_transfer_policy")
    join_feasibility: dict[str, Any] = raw_join_feasibility if isinstance(raw_join_feasibility, dict) else {}
    target_policy: dict[str, Any] = raw_target_policy if isinstance(raw_target_policy, dict) else {}
    metadata_source = source_input(aligned_target_feasibility_report, "metadata_signature_fidelity_dataset")
    activation_source = source_input(aligned_target_feasibility_report, "activation_rows_dataset")
    identity_payload = {
        "feasibility_report_id": aligned_target_feasibility_report.get("report_id"),
        "join_policy_id": join_feasibility.get("join_policy_id"),
        "output_schema_version": ALIGNED_ROWS_OUTPUT_SCHEMA_VERSION,
        "target_name": target_policy.get("output_target_name"),
        "target_kind": target_policy.get("output_target_kind"),
    }
    feasible = join_feasibility.get("status") == FEASIBLE_STATUS and feasibility_validation.get("valid") is True
    return {
        "schema_version": ALIGNED_ROWS_CONTRACT_SCHEMA_VERSION,
        "contract_id": stable_contract_id(identity_payload),
        "created_at": utc_timestamp(),
        "evidence_class": ALIGNED_ROWS_CONTRACT_EVIDENCE_CLASS,
        "claim_classification": ALIGNED_ROWS_CONTRACT_CLAIM_CLASSIFICATION,
        "source_feasibility_report": {
            "report_id": aligned_target_feasibility_report.get("report_id"),
            "schema_version": aligned_target_feasibility_report.get("schema_version"),
            "claim_classification": aligned_target_feasibility_report.get("claim_classification"),
            "validation_valid": feasibility_validation.get("valid") is True,
            "join_status": join_feasibility.get("status"),
            "join_policy_id": join_feasibility.get("join_policy_id"),
            "target_transfer_status": target_policy.get("status"),
            "metadata_dataset_id": metadata_source.get("dataset_id"),
            "activation_rows_dataset_id": activation_source.get("dataset_id"),
        },
        "row_schema": {
            "output_schema_version": ALIGNED_ROWS_OUTPUT_SCHEMA_VERSION,
            "source_activation_rows_schema_version": ACTIVATION_ROWS_OUTPUT_SCHEMA_VERSION,
            "source_metadata_dataset_schema_version": SIGNATURE_FIDELITY_DATASET_SCHEMA_VERSION,
            "required_row_fields": ALIGNED_ROW_FIELDS,
            "required_row_identity_fields": ALIGNED_ROW_IDENTITY_FIELDS,
            "row_identity_policy": "stable_hash_over_activation_row_identity_plus_metadata_join_source_without_rendering_row_level_target_mapping",
            "feature_family_version": ACTIVATION_ROWS_FEATURE_FAMILY_VERSION,
            "row_emission_status": ALIGNED_ROWS_EMITTER_STATUS,
            "raw_rows_rendering_allowed": False,
            "row_level_target_mapping_rendered": False,
        },
        "feature_family_contract": [
            scalar_or_summary_feature_contract(feature_family) for feature_family in sorted(REQUIRED_FEATURE_FAMILIES)
        ],
        "join_policy": {
            "join_policy_id": JOIN_POLICY_ID,
            "metadata_fields": ["model_key", "prompt_set_id"],
            "activation_fields": ["model_key", "prompt_set_key"],
            "source_join_status_required": FEASIBLE_STATUS,
            "unique_metadata_join_key_required": True,
            "unmatched_activation_rows_allowed": False,
            "row_level_join_table_packaged": False,
            "row_level_target_mapping_rendered": False,
        },
        "split_policy": {
            "split_strategy": "preserve_activation_grouped_split_roles_under_aligned_target_emission",
            "random_row_splits_allowed": False,
            "grouped_split_required_for_evidence_facing_comparisons": True,
            "leakage_group_fields": REQUIRED_LEAKAGE_GROUP_FIELDS,
            "activation_split_role_preserved": True,
            "metadata_split_role_must_not_override_activation_split_role": True,
        },
        "target_policy": {
            "target_name": target_policy.get("output_target_name", SHARED_TARGET_NAME),
            "target_kind": target_policy.get("output_target_kind", SHARED_TARGET_KIND),
            "allowed_labels": target_policy.get("output_allowed_labels", []),
            "allowed_target_source": target_policy.get("allowed_target_source"),
            "not_ground_truth": True,
            "latent_geometry_ground_truth_claim_allowed": False,
            "direct_readiness_label_mapping_allowed": False,
            "row_level_target_mapping_rendered": False,
            "heldout_evaluation_labels_must_not_be_used_for_training": True,
        },
        "auxiliary_target_policy": {
            "required_auxiliary_target_names": [READINESS_AUXILIARY_TARGET_NAME],
            "preserve_original_activation_target": True,
            "auxiliary_readiness_target_training_label_allowed": False,
            "auxiliary_target_source": "activation_rows_dataset.rows[].target",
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
            "row_level_target_mapping_rendered": False,
        },
        "future_emitter_requirements": {requirement: True for requirement in sorted(REQUIRED_FUTURE_EMITTER_REQUIREMENTS)},
        "a6_gate": {
            "status": "aligned_rows_emitter_contract_ready" if feasible else "blocked_until_feasible_aligned_target_report",
            "aligned_rows_emitter_allowed": feasible,
            "neural_training_allowed": False,
            "minimum_unblock_condition": "validated aligned activation rows must be emitted and compared under shared diagnostic_signature_fidelity_class labels before A6 dry-run neural contracts may proceed",
        },
        "required_controls": sorted(REQUIRED_CONTROLS),
        "decision_boundary": {
            "status": "aligned_rows_contract_before_row_emitter",
            "claim_boundary": "defines aligned activation row schema, join, target, auxiliary-target, split, and raw-payload exclusion policy only; does not emit rows, train observers, validate SNO, prove topology recovery, or establish activation-backed improvement",
        },
        "limitations": [
            "aligned activation row emitter contract only; not benchmark evidence",
            "does not emit aligned rows or render row-level target mappings",
            "does not permit using activation readiness labels as signature/fidelity labels",
            "targets remain diagnostic labels, not true latent geometry states",
            "does not train, calibrate, or certify a neural surrogate observer",
            "does not validate SNO, topology recovery, behavior alignment, H1, H2, steering, or production readiness",
        ],
    }


def validate_activation_aligned_rows_contract(
    contract: dict[str, Any],
    *,
    aligned_target_feasibility_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    errors: list[str] = []
    if contract.get("schema_version") != ALIGNED_ROWS_CONTRACT_SCHEMA_VERSION:
        errors.append("invalid_schema_version")
    if contract.get("evidence_class") != ALIGNED_ROWS_CONTRACT_EVIDENCE_CLASS:
        errors.append("invalid_evidence_class")
    if contract.get("claim_classification") != ALIGNED_ROWS_CONTRACT_CLAIM_CLASSIFICATION:
        errors.append("invalid_claim_classification")

    raw_source = contract.get("source_feasibility_report")
    source: dict[str, Any] = raw_source if isinstance(raw_source, dict) else {}
    if source.get("schema_version") != ALIGNED_TARGET_FEASIBILITY_SCHEMA_VERSION:
        errors.append("invalid_source_feasibility_schema_version")
    if source.get("claim_classification") != ALIGNED_TARGET_FEASIBILITY_CLAIM_CLASSIFICATION:
        errors.append("invalid_source_feasibility_claim_classification")
    if source.get("validation_valid") is not True:
        errors.append("source_feasibility_validation_not_valid")
    if source.get("join_status") != FEASIBLE_STATUS:
        errors.append("source_feasibility_not_feasible")
    if source.get("join_policy_id") != JOIN_POLICY_ID:
        errors.append("invalid_source_join_policy_id")
    if aligned_target_feasibility_report is not None:
        validation = validate_activation_aligned_target_feasibility_report(aligned_target_feasibility_report)
        if validation.get("valid") is not True:
            errors.append("aligned_target_feasibility_report_invalid")
        if source.get("report_id") != aligned_target_feasibility_report.get("report_id"):
            errors.append("source_feasibility_report_id_mismatch")

    raw_row_schema = contract.get("row_schema")
    row_schema: dict[str, Any] = raw_row_schema if isinstance(raw_row_schema, dict) else {}
    if row_schema.get("output_schema_version") != ALIGNED_ROWS_OUTPUT_SCHEMA_VERSION:
        errors.append("invalid_output_rows_schema_version")
    if row_schema.get("source_activation_rows_schema_version") != ACTIVATION_ROWS_OUTPUT_SCHEMA_VERSION:
        errors.append("invalid_source_activation_rows_schema_version")
    if row_schema.get("source_metadata_dataset_schema_version") != SIGNATURE_FIDELITY_DATASET_SCHEMA_VERSION:
        errors.append("invalid_source_metadata_dataset_schema_version")
    if row_schema.get("required_row_fields") != ALIGNED_ROW_FIELDS:
        errors.append("invalid_required_row_fields")
    if row_schema.get("required_row_identity_fields") != ALIGNED_ROW_IDENTITY_FIELDS:
        errors.append("invalid_required_row_identity_fields")
    if row_schema.get("row_emission_status") != ALIGNED_ROWS_EMITTER_STATUS:
        errors.append("invalid_row_emission_status")
    if row_schema.get("raw_rows_rendering_allowed") is not False:
        errors.append("raw_rows_rendering_must_be_false")
    if row_schema.get("row_level_target_mapping_rendered") is not False:
        errors.append("row_level_target_mapping_must_not_be_rendered")

    raw_feature_contracts = contract.get("feature_family_contract")
    feature_contracts: list[Any] = raw_feature_contracts if isinstance(raw_feature_contracts, list) else []
    feature_families = {str(item.get("feature_family")) for item in feature_contracts if isinstance(item, dict) and item.get("feature_family")}
    if REQUIRED_FEATURE_FAMILIES - feature_families:
        errors.append("missing_required_feature_families")
    for item in feature_contracts:
        if not isinstance(item, dict):
            errors.append("invalid_feature_family_contract_entry")
            continue
        if item.get("allowed_value_shape") != "scalar_or_named_numeric_summary_only":
            errors.append("invalid_feature_allowed_value_shape")
        for field in ["raw_tensor_values_allowed", "raw_feature_vectors_allowed", "matrix_values_allowed", "behavior_choice_values_allowed", "prompt_content_allowed"]:
            if item.get(field) is not False:
                errors.append(f"feature_{field}_must_be_false")

    raw_join_policy = contract.get("join_policy")
    join_policy: dict[str, Any] = raw_join_policy if isinstance(raw_join_policy, dict) else {}
    if join_policy.get("join_policy_id") != JOIN_POLICY_ID:
        errors.append("invalid_join_policy_id")
    if join_policy.get("source_join_status_required") != FEASIBLE_STATUS:
        errors.append("invalid_required_join_status")
    if join_policy.get("unique_metadata_join_key_required") is not True:
        errors.append("unique_metadata_join_key_required")
    if join_policy.get("unmatched_activation_rows_allowed") is not False:
        errors.append("unmatched_activation_rows_must_be_false")
    if join_policy.get("row_level_join_table_packaged") is not False:
        errors.append("row_level_join_table_must_not_be_packaged")
    if join_policy.get("row_level_target_mapping_rendered") is not False:
        errors.append("join_policy_row_level_mapping_must_not_be_rendered")

    raw_split_policy = contract.get("split_policy")
    split_policy: dict[str, Any] = raw_split_policy if isinstance(raw_split_policy, dict) else {}
    if split_policy.get("random_row_splits_allowed") is not False:
        errors.append("random_row_splits_must_be_false")
    if split_policy.get("grouped_split_required_for_evidence_facing_comparisons") is not True:
        errors.append("grouped_split_required")
    if split_policy.get("leakage_group_fields") != REQUIRED_LEAKAGE_GROUP_FIELDS:
        errors.append("invalid_leakage_group_fields")
    if split_policy.get("activation_split_role_preserved") is not True:
        errors.append("activation_split_role_must_be_preserved")
    if split_policy.get("metadata_split_role_must_not_override_activation_split_role") is not True:
        errors.append("metadata_split_role_override_guard_missing")

    raw_target_policy = contract.get("target_policy")
    target_policy: dict[str, Any] = raw_target_policy if isinstance(raw_target_policy, dict) else {}
    if target_policy.get("target_name") != SHARED_TARGET_NAME:
        errors.append("invalid_target_name")
    if target_policy.get("target_kind") != SHARED_TARGET_KIND:
        errors.append("invalid_target_kind")
    if not isinstance(target_policy.get("allowed_labels"), list) or not target_policy.get("allowed_labels"):
        errors.append("missing_target_allowed_labels")
    if target_policy.get("not_ground_truth") is not True:
        errors.append("target_policy_must_be_not_ground_truth")
    if target_policy.get("latent_geometry_ground_truth_claim_allowed") is not False:
        errors.append("latent_geometry_ground_truth_claim_must_be_false")
    if target_policy.get("direct_readiness_label_mapping_allowed") is not False:
        errors.append("direct_readiness_label_mapping_must_be_false")
    if target_policy.get("row_level_target_mapping_rendered") is not False:
        errors.append("target_policy_row_level_mapping_must_not_be_rendered")
    if target_policy.get("heldout_evaluation_labels_must_not_be_used_for_training") is not True:
        errors.append("heldout_evaluation_label_training_guard_missing")

    raw_auxiliary_policy = contract.get("auxiliary_target_policy")
    auxiliary_policy: dict[str, Any] = raw_auxiliary_policy if isinstance(raw_auxiliary_policy, dict) else {}
    if READINESS_AUXILIARY_TARGET_NAME not in set(auxiliary_policy.get("required_auxiliary_target_names", [])):
        errors.append("readiness_auxiliary_target_missing")
    if auxiliary_policy.get("preserve_original_activation_target") is not True:
        errors.append("original_activation_target_must_be_preserved")
    if auxiliary_policy.get("auxiliary_readiness_target_training_label_allowed") is not False:
        errors.append("auxiliary_readiness_target_training_label_must_be_false")

    raw_policy = contract.get("raw_payload_policy")
    raw_payload_policy: dict[str, Any] = raw_policy if isinstance(raw_policy, dict) else {}
    for field in [
        "raw_payload_content_allowed",
        "raw_payload_content_packaged",
        "local_payload_paths_allowed",
        "raw_tensor_values_allowed",
        "raw_feature_vectors_allowed",
        "matrix_values_allowed",
        "behavior_choice_values_allowed",
        "prompt_content_allowed",
        "row_level_target_mapping_rendered",
    ]:
        if raw_payload_policy.get(field) is not False:
            errors.append(f"raw_payload_policy_{field}_must_be_false")

    raw_future = contract.get("future_emitter_requirements")
    future: dict[str, Any] = raw_future if isinstance(raw_future, dict) else {}
    for requirement in REQUIRED_FUTURE_EMITTER_REQUIREMENTS:
        if future.get(requirement) is not True:
            errors.append(f"future_requirement_{requirement}_missing")
    raw_gate = contract.get("a6_gate")
    gate: dict[str, Any] = raw_gate if isinstance(raw_gate, dict) else {}
    if gate.get("neural_training_allowed") is not False:
        errors.append("neural_training_must_not_be_allowed_by_contract")
    if source.get("join_status") == FEASIBLE_STATUS:
        if gate.get("status") != "aligned_rows_emitter_contract_ready":
            errors.append("a6_gate_status_must_be_contract_ready")
        if gate.get("aligned_rows_emitter_allowed") is not True:
            errors.append("aligned_rows_emitter_must_be_allowed_when_feasible")
    controls = set(contract.get("required_controls", [])) if isinstance(contract.get("required_controls"), list) else set()
    if REQUIRED_CONTROLS - controls:
        errors.append("missing_required_controls")
    limitations = "\n".join(str(item) for item in contract.get("limitations", [])).lower()
    for required_text in ["not benchmark evidence", "does not emit aligned rows", "does not permit using activation readiness labels", "does not validate sno"]:
        if required_text not in limitations:
            errors.append("missing_required_limitations")
            break
    prohibited_keys = walk_for_prohibited_keys(contract)
    combined = json.dumps(contract, sort_keys=True).lower()
    prohibited_substrings = [text for text in PROHIBITED_RENDERED_SUBSTRINGS if text in combined]
    if prohibited_keys or prohibited_substrings:
        errors.append("prohibited_raw_payload_or_claim_marker_present")
    return {
        "schema_version": ALIGNED_ROWS_CONTRACT_VALIDATION_SCHEMA_VERSION,
        "evidence_class": ALIGNED_ROWS_CONTRACT_VALIDATION_EVIDENCE_CLASS,
        "claim_classification": ALIGNED_ROWS_CONTRACT_VALIDATION_CLAIM_CLASSIFICATION,
        "valid": not errors,
        "errors": sorted(set(errors)),
        "contract_id": contract.get("contract_id"),
        "source_feasibility_report_id": source.get("report_id"),
        "output_schema_version": row_schema.get("output_schema_version"),
        "a6_gate_status": gate.get("status"),
        "prohibited_key_paths": prohibited_keys,
        "prohibited_substrings_present": prohibited_substrings,
        "limitations": [
            "validates aligned activation rows contract shape, source feasibility, target transfer policy, split policy, and raw-payload exclusion only",
            "does not emit rows, train observers, validate benchmark evidence, validate SNO, or establish surrogate quality",
        ],
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build a metadata-only aligned activation rows emitter contract.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--aligned-target-feasibility-report", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    repo_root = Path(args.repo_root).resolve()
    output = Path(args.output).resolve()
    assert_path_outside_repo(output, repo_root)
    report = load_json(Path(args.aligned_target_feasibility_report).resolve())
    contract = build_activation_aligned_rows_contract(aligned_target_feasibility_report=report)
    write_json(output, contract)
    validation = validate_activation_aligned_rows_contract(contract, aligned_target_feasibility_report=report)
    print(json.dumps({"contract": str(output), "validation": validation}, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


def validate_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate a metadata-only aligned activation rows emitter contract.")
    parser.add_argument("--contract", required=True, type=Path)
    parser.add_argument("--aligned-target-feasibility-report", type=Path)
    args = parser.parse_args(argv)
    report = load_json(Path(args.aligned_target_feasibility_report).resolve()) if args.aligned_target_feasibility_report else None
    validation = validate_activation_aligned_rows_contract(load_json(Path(args.contract).resolve()), aligned_target_feasibility_report=report)
    print(json.dumps(validation, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
