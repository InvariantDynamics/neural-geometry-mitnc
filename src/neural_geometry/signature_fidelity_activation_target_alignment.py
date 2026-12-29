from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from neural_geometry.cyclic_benchmark_gates import load_json, write_json
from neural_geometry.cyclic_tomography_atlas import PROHIBITED_RENDERED_SUBSTRINGS
from neural_geometry.signature_fidelity_activation_rows import (
    ACTIVATION_ROWS_CLAIM_CLASSIFICATION,
    validate_activation_rows_dataset,
)
from neural_geometry.signature_fidelity_activation_rows_contract import ACTIVATION_ROWS_OUTPUT_SCHEMA_VERSION
from neural_geometry.signature_fidelity_dataset import (
    SIGNATURE_FIDELITY_DATASET_CLAIM_CLASSIFICATION,
    SIGNATURE_FIDELITY_DATASET_SCHEMA_VERSION,
    validate_signature_fidelity_dataset,
)
from neural_geometry.signature_fidelity_surrogate_comparison import walk_for_prohibited_keys
from neural_geometry.smoke_gpt2 import assert_path_outside_repo, utc_timestamp


ACTIVATION_TARGET_ALIGNMENT_SCHEMA_VERSION = "sno.signature_fidelity_activation_target_alignment_contract.v0"
ACTIVATION_TARGET_ALIGNMENT_EVIDENCE_CLASS = "SIGNATURE_FIDELITY_ACTIVATION_TARGET_ALIGNMENT_CONTRACT"
ACTIVATION_TARGET_ALIGNMENT_CLAIM_CLASSIFICATION = "activation_target_alignment_contract_not_benchmark_claim"
ACTIVATION_TARGET_ALIGNMENT_VALIDATION_SCHEMA_VERSION = "sno.signature_fidelity_activation_target_alignment_contract_validation.v0"
ACTIVATION_TARGET_ALIGNMENT_VALIDATION_EVIDENCE_CLASS = "SIGNATURE_FIDELITY_ACTIVATION_TARGET_ALIGNMENT_CONTRACT_VALIDATION"
ACTIVATION_TARGET_ALIGNMENT_VALIDATION_CLAIM_CLASSIFICATION = "activation_target_alignment_contract_validation_not_benchmark_claim"

SHARED_TARGET_NAME = "diagnostic_signature_fidelity_class"
SHARED_TARGET_KIND = "diagnostic_label_from_ostr_or_aligned_activation_signature_fidelity_source"
METADATA_OSTR_TARGET_KIND = "diagnostic_label_from_ostr_status"
REQUIRED_CONTROLS = {
    "label_space_equivalence_check",
    "target_source_boundary_check",
    "no_target_leakage_check",
    "grouped_split_policy_check",
    "activation_reemission_required_on_mismatch",
    "raw_payload_marker_rejection",
}
REQUIRED_FUTURE_REQUIREMENTS = {
    "must_emit_shared_target_name",
    "must_emit_shared_allowed_labels",
    "must_preserve_original_readiness_target_as_auxiliary_diagnostic",
    "must_not_use_heldout_evaluation_labels_as_targets",
    "must_preserve_grouped_split_roles_and_leakage_groups",
    "must_not_read_or_emit_raw_payload_values",
    "must_block_a6_when_label_space_mismatch_persists",
}


def stable_contract_id(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return f"signature_fidelity_activation_target_alignment_{hashlib.sha256(encoded).hexdigest()[:16]}"


def target_definition(dataset: dict[str, Any]) -> dict[str, Any]:
    raw_target = dataset.get("target_definition")
    return raw_target if isinstance(raw_target, dict) else {}


def allowed_labels(dataset: dict[str, Any]) -> list[str]:
    target = target_definition(dataset)
    raw_labels = target.get("allowed_labels")
    if isinstance(raw_labels, list) and raw_labels:
        return sorted(str(label) for label in raw_labels)
    labels: set[str] = set()
    for row in dataset.get("rows", []) if isinstance(dataset.get("rows"), list) else []:
        if not isinstance(row, dict):
            continue
        raw_target = row.get("target")
        row_target = raw_target if isinstance(raw_target, dict) else {}
        if row_target.get("label") is not None:
            labels.add(str(row_target.get("label")))
    return sorted(labels)


def source_target_summary(dataset: dict[str, Any], *, validation_valid: bool) -> dict[str, Any]:
    target = target_definition(dataset)
    return {
        "dataset_id": dataset.get("dataset_id"),
        "schema_version": dataset.get("schema_version"),
        "claim_classification": dataset.get("claim_classification"),
        "dataset_validation_valid": validation_valid,
        "target_name": target.get("target_name"),
        "target_kind": target.get("target_kind"),
        "label_source": target.get("label_source"),
        "allowed_labels": allowed_labels(dataset),
        "not_ground_truth": target.get("not_ground_truth") is True,
    }


def label_space_aligned(metadata_summary: dict[str, Any], activation_summary: dict[str, Any]) -> bool:
    return (
        metadata_summary.get("target_name") == SHARED_TARGET_NAME
        and activation_summary.get("target_name") == SHARED_TARGET_NAME
        and metadata_summary.get("target_kind") in {METADATA_OSTR_TARGET_KIND, SHARED_TARGET_KIND}
        and activation_summary.get("target_kind") == SHARED_TARGET_KIND
        and metadata_summary.get("allowed_labels") == activation_summary.get("allowed_labels")
        and metadata_summary.get("not_ground_truth") is True
        and activation_summary.get("not_ground_truth") is True
    )


def build_activation_target_alignment_contract(
    *,
    metadata_dataset: dict[str, Any],
    activation_rows_dataset: dict[str, Any],
) -> dict[str, Any]:
    metadata_validation = validate_signature_fidelity_dataset(metadata_dataset)
    activation_validation = validate_activation_rows_dataset(activation_rows_dataset)
    metadata_summary = source_target_summary(metadata_dataset, validation_valid=bool(metadata_validation.get("valid")))
    activation_summary = source_target_summary(activation_rows_dataset, validation_valid=bool(activation_validation.get("valid")))
    aligned = label_space_aligned(metadata_summary, activation_summary)
    identity_payload = {
        "metadata_dataset_id": metadata_dataset.get("dataset_id"),
        "activation_dataset_id": activation_rows_dataset.get("dataset_id"),
        "metadata_target": metadata_summary.get("target_name"),
        "activation_target": activation_summary.get("target_name"),
        "metadata_labels": metadata_summary.get("allowed_labels"),
        "activation_labels": activation_summary.get("allowed_labels"),
    }
    return {
        "schema_version": ACTIVATION_TARGET_ALIGNMENT_SCHEMA_VERSION,
        "contract_id": stable_contract_id(identity_payload),
        "created_at": utc_timestamp(),
        "evidence_class": ACTIVATION_TARGET_ALIGNMENT_EVIDENCE_CLASS,
        "claim_classification": ACTIVATION_TARGET_ALIGNMENT_CLAIM_CLASSIFICATION,
        "source_datasets": {
            "metadata_signature_fidelity": metadata_summary,
            "activation_rows": activation_summary,
        },
        "shared_target_contract": {
            "target_name": SHARED_TARGET_NAME,
            "target_kind": SHARED_TARGET_KIND,
            "allowed_labels": metadata_summary.get("allowed_labels", []),
            "not_ground_truth": True,
            "latent_geometry_ground_truth_claim_allowed": False,
            "direct_readiness_label_mapping_allowed": False,
            "label_source_policy": "activation rows must be re-emitted with explicit signature/fidelity labels or a validated auxiliary target source before A6",
        },
        "alignment": {
            "label_space_aligned": aligned,
            "metadata_target_name": metadata_summary.get("target_name"),
            "activation_target_name": activation_summary.get("target_name"),
            "metadata_allowed_labels": metadata_summary.get("allowed_labels", []),
            "activation_allowed_labels": activation_summary.get("allowed_labels", []),
            "status": "aligned_for_diagnostic_training_contract" if aligned else "blocked_label_space_mismatch",
            "activation_rows_reemission_required": not aligned,
            "blocked_reason": None if aligned else "activation rows currently expose readiness/coverage labels rather than shared signature/fidelity labels",
        },
        "a6_gate": {
            "status": "allowed_to_build_dry_run_contract_only" if aligned else "blocked_until_shared_target_reemission",
            "neural_training_allowed": False,
            "dry_run_contract_allowed_when_blocked": True,
            "minimum_unblock_condition": "activation-backed rows expose the shared diagnostic_signature_fidelity_class label space under grouped split policy and raw-payload exclusion",
        },
        "future_emitter_requirements": {requirement: True for requirement in sorted(REQUIRED_FUTURE_REQUIREMENTS)},
        "required_controls": sorted(REQUIRED_CONTROLS),
        "decision_boundary": {
            "status": "target_alignment_precondition_before_a6",
            "claim_boundary": "defines target comparability and A6 blocking policy only; does not re-label rows, train observers, validate SNO, prove topology recovery, or establish activation-backed improvement",
        },
        "limitations": [
            "activation target-alignment contract only; not benchmark evidence",
            "does not re-emit rows or create new labels",
            "does not permit using activation readiness labels as signature/fidelity labels",
            "targets remain diagnostic labels, not true latent geometry states",
            "does not train, calibrate, or certify a neural surrogate observer",
            "does not validate SNO, topology recovery, behavior alignment, H1, H2, steering, or production readiness",
        ],
    }


def validate_activation_target_alignment_contract(
    contract: dict[str, Any],
    *,
    metadata_dataset: dict[str, Any] | None = None,
    activation_rows_dataset: dict[str, Any] | None = None,
) -> dict[str, Any]:
    errors: list[str] = []
    if contract.get("schema_version") != ACTIVATION_TARGET_ALIGNMENT_SCHEMA_VERSION:
        errors.append("invalid_schema_version")
    if contract.get("evidence_class") != ACTIVATION_TARGET_ALIGNMENT_EVIDENCE_CLASS:
        errors.append("invalid_evidence_class")
    if contract.get("claim_classification") != ACTIVATION_TARGET_ALIGNMENT_CLAIM_CLASSIFICATION:
        errors.append("invalid_claim_classification")
    raw_sources = contract.get("source_datasets")
    sources: dict[str, Any] = raw_sources if isinstance(raw_sources, dict) else {}
    raw_metadata_source = sources.get("metadata_signature_fidelity")
    raw_activation_source = sources.get("activation_rows")
    metadata_source: dict[str, Any] = raw_metadata_source if isinstance(raw_metadata_source, dict) else {}
    activation_source: dict[str, Any] = raw_activation_source if isinstance(raw_activation_source, dict) else {}
    if metadata_source.get("schema_version") != SIGNATURE_FIDELITY_DATASET_SCHEMA_VERSION:
        errors.append("invalid_metadata_source_schema_version")
    if metadata_source.get("claim_classification") != SIGNATURE_FIDELITY_DATASET_CLAIM_CLASSIFICATION:
        errors.append("invalid_metadata_source_claim_classification")
    if activation_source.get("schema_version") != ACTIVATION_ROWS_OUTPUT_SCHEMA_VERSION:
        errors.append("invalid_activation_source_schema_version")
    if activation_source.get("claim_classification") != ACTIVATION_ROWS_CLAIM_CLASSIFICATION:
        errors.append("invalid_activation_source_claim_classification")
    if metadata_source.get("dataset_validation_valid") is not True or activation_source.get("dataset_validation_valid") is not True:
        errors.append("source_dataset_validation_not_valid")
    if metadata_dataset is not None:
        validation = validate_signature_fidelity_dataset(metadata_dataset)
        if validation.get("valid") is not True:
            errors.append("metadata_dataset_invalid")
        if metadata_source.get("dataset_id") != metadata_dataset.get("dataset_id"):
            errors.append("metadata_dataset_id_mismatch")
        if metadata_source.get("allowed_labels") != allowed_labels(metadata_dataset):
            errors.append("metadata_allowed_labels_mismatch")
    if activation_rows_dataset is not None:
        validation = validate_activation_rows_dataset(activation_rows_dataset)
        if validation.get("valid") is not True:
            errors.append("activation_rows_dataset_invalid")
        if activation_source.get("dataset_id") != activation_rows_dataset.get("dataset_id"):
            errors.append("activation_rows_dataset_id_mismatch")
        if activation_source.get("allowed_labels") != allowed_labels(activation_rows_dataset):
            errors.append("activation_allowed_labels_mismatch")
    raw_shared = contract.get("shared_target_contract")
    shared = raw_shared if isinstance(raw_shared, dict) else {}
    if shared.get("target_name") != SHARED_TARGET_NAME:
        errors.append("invalid_shared_target_name")
    if shared.get("target_kind") != SHARED_TARGET_KIND:
        errors.append("invalid_shared_target_kind")
    if shared.get("not_ground_truth") is not True:
        errors.append("shared_target_must_be_not_ground_truth")
    if shared.get("latent_geometry_ground_truth_claim_allowed") is not False:
        errors.append("latent_geometry_ground_truth_claim_must_be_false")
    if shared.get("direct_readiness_label_mapping_allowed") is not False:
        errors.append("direct_readiness_label_mapping_must_be_false")
    raw_alignment = contract.get("alignment")
    alignment = raw_alignment if isinstance(raw_alignment, dict) else {}
    aligned = alignment.get("label_space_aligned") is True
    if not aligned:
        if alignment.get("status") != "blocked_label_space_mismatch":
            errors.append("label_space_mismatch_must_block_alignment")
        if alignment.get("activation_rows_reemission_required") is not True:
            errors.append("activation_reemission_required_on_mismatch")
    else:
        if alignment.get("status") != "aligned_for_diagnostic_training_contract":
            errors.append("aligned_label_space_must_use_aligned_status")
        if alignment.get("activation_rows_reemission_required") is not False:
            errors.append("aligned_label_space_must_not_require_reemission")
    raw_gate = contract.get("a6_gate")
    gate = raw_gate if isinstance(raw_gate, dict) else {}
    if gate.get("neural_training_allowed") is not False:
        errors.append("neural_training_must_not_be_allowed_by_contract")
    if not aligned and gate.get("status") != "blocked_until_shared_target_reemission":
        errors.append("a6_gate_must_block_on_label_mismatch")
    if aligned and gate.get("status") != "allowed_to_build_dry_run_contract_only":
        errors.append("aligned_a6_gate_must_allow_dry_run_contract_only")
    raw_future = contract.get("future_emitter_requirements")
    future = raw_future if isinstance(raw_future, dict) else {}
    for requirement in REQUIRED_FUTURE_REQUIREMENTS:
        if future.get(requirement) is not True:
            errors.append(f"future_requirement_{requirement}_missing")
    controls = set(contract.get("required_controls", [])) if isinstance(contract.get("required_controls"), list) else set()
    if REQUIRED_CONTROLS - controls:
        errors.append("missing_required_controls")
    limitations = "\n".join(str(item) for item in contract.get("limitations", [])).lower()
    for required_text in ["not benchmark evidence", "does not re-emit rows", "does not permit using activation readiness labels", "does not validate sno"]:
        if required_text not in limitations:
            errors.append("missing_required_limitations")
            break
    prohibited_keys = walk_for_prohibited_keys(contract)
    combined = json.dumps(contract, sort_keys=True).lower()
    prohibited_substrings = [text for text in PROHIBITED_RENDERED_SUBSTRINGS if text in combined]
    if prohibited_keys or prohibited_substrings:
        errors.append("prohibited_raw_payload_or_claim_marker_present")
    return {
        "schema_version": ACTIVATION_TARGET_ALIGNMENT_VALIDATION_SCHEMA_VERSION,
        "evidence_class": ACTIVATION_TARGET_ALIGNMENT_VALIDATION_EVIDENCE_CLASS,
        "claim_classification": ACTIVATION_TARGET_ALIGNMENT_VALIDATION_CLAIM_CLASSIFICATION,
        "valid": not errors,
        "errors": sorted(set(errors)),
        "contract_id": contract.get("contract_id"),
        "alignment_status": alignment.get("status"),
        "label_space_aligned": aligned,
        "a6_gate_status": gate.get("status"),
        "prohibited_key_paths": prohibited_keys,
        "prohibited_substrings_present": prohibited_substrings,
        "limitations": [
            "validates target-alignment contract shape, source continuity, A6 blocking policy, controls, and raw-payload exclusion only",
            "does not re-label rows, train observers, validate activation improvement, benchmark evidence, SNO, or model behavior",
        ],
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build a metadata-only activation target-alignment contract before A6.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--metadata-dataset", required=True, type=Path)
    parser.add_argument("--activation-rows-dataset", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    repo_root = Path(args.repo_root).resolve()
    output = Path(args.output).resolve()
    assert_path_outside_repo(output, repo_root)
    metadata_dataset = load_json(Path(args.metadata_dataset).resolve())
    activation_rows_dataset = load_json(Path(args.activation_rows_dataset).resolve())
    contract = build_activation_target_alignment_contract(
        metadata_dataset=metadata_dataset,
        activation_rows_dataset=activation_rows_dataset,
    )
    write_json(output, contract)
    validation = validate_activation_target_alignment_contract(contract, metadata_dataset=metadata_dataset, activation_rows_dataset=activation_rows_dataset)
    print(json.dumps({"contract": str(output), "validation": validation}, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


def validate_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate a metadata-only activation target-alignment contract.")
    parser.add_argument("--contract", required=True, type=Path)
    parser.add_argument("--metadata-dataset", type=Path)
    parser.add_argument("--activation-rows-dataset", type=Path)
    args = parser.parse_args(argv)
    metadata_dataset = load_json(Path(args.metadata_dataset).resolve()) if args.metadata_dataset else None
    activation_rows_dataset = load_json(Path(args.activation_rows_dataset).resolve()) if args.activation_rows_dataset else None
    validation = validate_activation_target_alignment_contract(
        load_json(Path(args.contract).resolve()),
        metadata_dataset=metadata_dataset,
        activation_rows_dataset=activation_rows_dataset,
    )
    print(json.dumps(validation, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
