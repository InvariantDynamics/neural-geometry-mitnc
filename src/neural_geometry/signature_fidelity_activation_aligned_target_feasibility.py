from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from neural_geometry.cyclic_benchmark_gates import load_json, write_json
from neural_geometry.cyclic_tomography_atlas import PROHIBITED_RENDERED_SUBSTRINGS
from neural_geometry.signature_fidelity_activation_rows import (
    ACTIVATION_ROWS_CLAIM_CLASSIFICATION,
    validate_activation_rows_dataset,
)
from neural_geometry.signature_fidelity_activation_rows_contract import ACTIVATION_ROWS_OUTPUT_SCHEMA_VERSION
from neural_geometry.signature_fidelity_activation_target_alignment import (
    ACTIVATION_TARGET_ALIGNMENT_CLAIM_CLASSIFICATION,
    ACTIVATION_TARGET_ALIGNMENT_SCHEMA_VERSION,
    SHARED_TARGET_KIND,
    SHARED_TARGET_NAME,
    validate_activation_target_alignment_contract,
)
from neural_geometry.signature_fidelity_dataset import (
    SIGNATURE_FIDELITY_DATASET_CLAIM_CLASSIFICATION,
    SIGNATURE_FIDELITY_DATASET_SCHEMA_VERSION,
    validate_signature_fidelity_dataset,
)
from neural_geometry.signature_fidelity_surrogate_comparison import walk_for_prohibited_keys
from neural_geometry.smoke_gpt2 import assert_path_outside_repo, utc_timestamp


ALIGNED_TARGET_FEASIBILITY_SCHEMA_VERSION = "sno.signature_fidelity_activation_aligned_target_feasibility.v0"
ALIGNED_TARGET_FEASIBILITY_EVIDENCE_CLASS = "SIGNATURE_FIDELITY_ACTIVATION_ALIGNED_TARGET_FEASIBILITY"
ALIGNED_TARGET_FEASIBILITY_CLAIM_CLASSIFICATION = "activation_aligned_target_feasibility_not_benchmark_claim"
ALIGNED_TARGET_FEASIBILITY_VALIDATION_SCHEMA_VERSION = "sno.signature_fidelity_activation_aligned_target_feasibility_validation.v0"
ALIGNED_TARGET_FEASIBILITY_VALIDATION_EVIDENCE_CLASS = "SIGNATURE_FIDELITY_ACTIVATION_ALIGNED_TARGET_FEASIBILITY_VALIDATION"
ALIGNED_TARGET_FEASIBILITY_VALIDATION_CLAIM_CLASSIFICATION = "activation_aligned_target_feasibility_validation_not_benchmark_claim"

JOIN_POLICY_ID = "model_key_prompt_set_v0"
FEASIBLE_STATUS = "feasible_to_emit_aligned_rows_contract_only"
BLOCKED_SOURCE_VALIDATION_STATUS = "blocked_source_validation_failed"
BLOCKED_ALIGNMENT_CONTRACT_STATUS = "blocked_target_alignment_contract_invalid"
BLOCKED_METADATA_AMBIGUOUS_STATUS = "blocked_metadata_join_key_ambiguous"
BLOCKED_ACTIVATION_MISSING_KEY_STATUS = "blocked_activation_join_key_missing"
BLOCKED_ACTIVATION_UNMATCHED_STATUS = "blocked_activation_rows_unmatched"
BLOCKED_JOIN_FEASIBILITY_STATUS = "blocked_join_feasibility"

REQUIRED_CONTROLS = {
    "source_dataset_validation_check",
    "target_alignment_contract_validation_check",
    "unique_metadata_join_key_check",
    "activation_join_coverage_check",
    "readiness_target_auxiliary_preservation_check",
    "no_direct_readiness_label_mapping_check",
    "grouped_split_policy_check",
    "row_level_target_mapping_rendering_rejection",
    "raw_payload_marker_rejection",
}


def stable_report_id(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return f"signature_fidelity_activation_aligned_target_feasibility_{hashlib.sha256(encoded).hexdigest()[:16]}"


def rows(dataset: dict[str, Any]) -> list[dict[str, Any]]:
    raw_rows = dataset.get("rows")
    return [row for row in raw_rows if isinstance(row, dict)] if isinstance(raw_rows, list) else []


def target_definition(dataset: dict[str, Any]) -> dict[str, Any]:
    raw_target = dataset.get("target_definition")
    return raw_target if isinstance(raw_target, dict) else {}


def allowed_labels(dataset: dict[str, Any]) -> list[str]:
    raw_labels = target_definition(dataset).get("allowed_labels")
    if isinstance(raw_labels, list) and raw_labels:
        return sorted(str(label) for label in raw_labels)
    labels: set[str] = set()
    for row in rows(dataset):
        raw_target = row.get("target")
        target = raw_target if isinstance(raw_target, dict) else {}
        if target.get("label") is not None:
            labels.add(str(target.get("label")))
    return sorted(labels)


def nonempty_text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def metadata_join_key(row: dict[str, Any]) -> tuple[str, str] | None:
    model_key = nonempty_text(row.get("model_key"))
    prompt_set_id = nonempty_text(row.get("prompt_set_id"))
    if model_key is None or prompt_set_id is None:
        return None
    return (model_key, prompt_set_id)


def activation_join_key(row: dict[str, Any]) -> tuple[str, str] | None:
    model_key = nonempty_text(row.get("model_key"))
    prompt_set_key = nonempty_text(row.get("prompt_set_key"))
    if model_key is None or prompt_set_key is None:
        return None
    return (model_key, prompt_set_key)


def render_join_key(key: tuple[str, str]) -> str:
    return "::".join(key)


def label_for_metadata_row(row: dict[str, Any]) -> str | None:
    raw_target = row.get("target")
    target = raw_target if isinstance(raw_target, dict) else {}
    return nonempty_text(target.get("label"))


def build_join_analysis(
    *,
    metadata_dataset: dict[str, Any],
    activation_rows_dataset: dict[str, Any],
    source_validation_valid: bool,
    target_alignment_contract_validation_valid: bool,
) -> dict[str, Any]:
    metadata_rows = rows(metadata_dataset)
    activation_rows = rows(activation_rows_dataset)
    metadata_index: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    metadata_missing_key_row_ids: list[str] = []
    for row in metadata_rows:
        key = metadata_join_key(row)
        if key is None:
            metadata_missing_key_row_ids.append(str(row.get("row_id")))
            continue
        metadata_index[key].append(row)

    duplicate_metadata_keys = sorted(render_join_key(key) for key, key_rows in metadata_index.items() if len(key_rows) > 1)
    activation_missing_key_row_ids: list[str] = []
    unmatched_activation_row_ids: list[str] = []
    ambiguous_activation_row_ids: list[str] = []
    matched_target_labels: list[str] = []
    activation_key_counts: Counter[str] = Counter()
    for row in activation_rows:
        key = activation_join_key(row)
        if key is None:
            activation_missing_key_row_ids.append(str(row.get("row_id")))
            continue
        activation_key_counts[render_join_key(key)] += 1
        candidates = metadata_index.get(key, [])
        if not candidates:
            unmatched_activation_row_ids.append(str(row.get("row_id")))
            continue
        if len(candidates) > 1:
            ambiguous_activation_row_ids.append(str(row.get("row_id")))
            continue
        label = label_for_metadata_row(candidates[0])
        if label is None:
            unmatched_activation_row_ids.append(str(row.get("row_id")))
            continue
        matched_target_labels.append(label)

    blocking_reasons: list[str] = []
    if not source_validation_valid:
        blocking_reasons.append("source_validation_failed")
    if not target_alignment_contract_validation_valid:
        blocking_reasons.append("target_alignment_contract_invalid")
    if metadata_missing_key_row_ids:
        blocking_reasons.append("metadata_join_key_missing")
    if duplicate_metadata_keys:
        blocking_reasons.append("metadata_join_key_ambiguous")
    if activation_missing_key_row_ids:
        blocking_reasons.append("activation_join_key_missing")
    if unmatched_activation_row_ids:
        blocking_reasons.append("activation_rows_unmatched")
    if ambiguous_activation_row_ids:
        blocking_reasons.append("activation_rows_ambiguous")

    if not blocking_reasons:
        status = FEASIBLE_STATUS
    elif "source_validation_failed" in blocking_reasons:
        status = BLOCKED_SOURCE_VALIDATION_STATUS
    elif "target_alignment_contract_invalid" in blocking_reasons:
        status = BLOCKED_ALIGNMENT_CONTRACT_STATUS
    elif "metadata_join_key_ambiguous" in blocking_reasons:
        status = BLOCKED_METADATA_AMBIGUOUS_STATUS
    elif "activation_join_key_missing" in blocking_reasons:
        status = BLOCKED_ACTIVATION_MISSING_KEY_STATUS
    elif "activation_rows_unmatched" in blocking_reasons or "activation_rows_ambiguous" in blocking_reasons:
        status = BLOCKED_ACTIVATION_UNMATCHED_STATUS
    else:
        status = BLOCKED_JOIN_FEASIBILITY_STATUS

    return {
        "status": status,
        "blocking_reasons": sorted(blocking_reasons),
        "join_policy_id": JOIN_POLICY_ID,
        "join_key": {
            "metadata_fields": ["model_key", "prompt_set_id"],
            "activation_fields": ["model_key", "prompt_set_key"],
            "metadata_concept_family_available_but_not_joinable_from_activation_rows": True,
            "duplicate_metadata_keys_block_alignment": True,
            "activation_duplicate_keys_allowed": True,
        },
        "metadata_row_count": len(metadata_rows),
        "activation_row_count": len(activation_rows),
        "matched_activation_row_count": len(matched_target_labels),
        "metadata_missing_join_key_row_count": len(metadata_missing_key_row_ids),
        "activation_missing_join_key_row_count": len(activation_missing_key_row_ids),
        "unmatched_activation_row_count": len(unmatched_activation_row_ids),
        "ambiguous_activation_row_count": len(ambiguous_activation_row_ids),
        "duplicate_metadata_join_key_count": len(duplicate_metadata_keys),
        "metadata_missing_join_key_row_ids": sorted(metadata_missing_key_row_ids),
        "activation_missing_join_key_row_ids": sorted(activation_missing_key_row_ids),
        "unmatched_activation_row_ids": sorted(unmatched_activation_row_ids),
        "ambiguous_activation_row_ids": sorted(ambiguous_activation_row_ids),
        "duplicate_metadata_join_keys": duplicate_metadata_keys,
        "activation_join_key_duplicate_count": sum(1 for count in activation_key_counts.values() if count > 1),
        "matched_target_label_distribution": dict(sorted(Counter(matched_target_labels).items())),
        "row_level_target_mapping_rendered": False,
    }


def build_activation_aligned_target_feasibility_report(
    *,
    metadata_dataset: dict[str, Any],
    activation_rows_dataset: dict[str, Any],
    target_alignment_contract: dict[str, Any],
) -> dict[str, Any]:
    metadata_validation = validate_signature_fidelity_dataset(metadata_dataset)
    activation_validation = validate_activation_rows_dataset(activation_rows_dataset)
    target_alignment_validation = validate_activation_target_alignment_contract(
        target_alignment_contract,
        metadata_dataset=metadata_dataset,
        activation_rows_dataset=activation_rows_dataset,
    )
    source_validation_valid = metadata_validation.get("valid") is True and activation_validation.get("valid") is True
    join_analysis = build_join_analysis(
        metadata_dataset=metadata_dataset,
        activation_rows_dataset=activation_rows_dataset,
        source_validation_valid=source_validation_valid,
        target_alignment_contract_validation_valid=target_alignment_validation.get("valid") is True,
    )
    feasible = join_analysis.get("status") == FEASIBLE_STATUS
    identity_payload = {
        "metadata_dataset_id": metadata_dataset.get("dataset_id"),
        "activation_dataset_id": activation_rows_dataset.get("dataset_id"),
        "target_alignment_contract_id": target_alignment_contract.get("contract_id"),
        "join_policy_id": JOIN_POLICY_ID,
        "join_status": join_analysis.get("status"),
    }
    raw_alignment = target_alignment_contract.get("alignment")
    alignment = raw_alignment if isinstance(raw_alignment, dict) else {}
    return {
        "schema_version": ALIGNED_TARGET_FEASIBILITY_SCHEMA_VERSION,
        "report_id": stable_report_id(identity_payload),
        "created_at": utc_timestamp(),
        "evidence_class": ALIGNED_TARGET_FEASIBILITY_EVIDENCE_CLASS,
        "claim_classification": ALIGNED_TARGET_FEASIBILITY_CLAIM_CLASSIFICATION,
        "source_inputs": {
            "metadata_signature_fidelity_dataset": {
                "dataset_id": metadata_dataset.get("dataset_id"),
                "schema_version": metadata_dataset.get("schema_version"),
                "claim_classification": metadata_dataset.get("claim_classification"),
                "validation_valid": metadata_validation.get("valid") is True,
                "target_name": target_definition(metadata_dataset).get("target_name"),
                "target_kind": target_definition(metadata_dataset).get("target_kind"),
                "allowed_labels": allowed_labels(metadata_dataset),
            },
            "activation_rows_dataset": {
                "dataset_id": activation_rows_dataset.get("dataset_id"),
                "schema_version": activation_rows_dataset.get("schema_version"),
                "claim_classification": activation_rows_dataset.get("claim_classification"),
                "validation_valid": activation_validation.get("valid") is True,
                "target_name": target_definition(activation_rows_dataset).get("target_name"),
                "target_kind": target_definition(activation_rows_dataset).get("target_kind"),
                "allowed_labels": allowed_labels(activation_rows_dataset),
            },
            "target_alignment_contract": {
                "contract_id": target_alignment_contract.get("contract_id"),
                "schema_version": target_alignment_contract.get("schema_version"),
                "claim_classification": target_alignment_contract.get("claim_classification"),
                "validation_valid": target_alignment_validation.get("valid") is True,
                "alignment_status": alignment.get("status"),
            },
        },
        "join_feasibility": join_analysis,
        "target_transfer_policy": {
            "status": "target_source_join_feasible" if feasible else "target_source_join_blocked",
            "output_target_name": SHARED_TARGET_NAME,
            "output_target_kind": SHARED_TARGET_KIND,
            "output_allowed_labels": allowed_labels(metadata_dataset),
            "allowed_target_source": "metadata_signature_fidelity_dataset.rows[].target joined by model_key and prompt_set_id/prompt_set_key",
            "direct_readiness_label_mapping_allowed": False,
            "readiness_target_preserved_as_auxiliary_required": True,
            "row_level_target_mapping_rendered": False,
            "heldout_evaluation_labels_must_not_be_used_for_training": True,
        },
        "a6_gate": {
            "status": "allowed_to_build_aligned_rows_emitter_contract_only" if feasible else "blocked_until_join_feasibility",
            "aligned_rows_emission_contract_allowed": feasible,
            "neural_training_allowed": False,
            "minimum_unblock_condition": "a metadata-safe aligned-row emitter preserves readiness targets as auxiliary diagnostics and emits shared diagnostic_signature_fidelity_class labels from a validated metadata target source",
        },
        "required_controls": sorted(REQUIRED_CONTROLS),
        "decision_boundary": {
            "status": "aligned_target_join_feasibility_before_row_reemission",
            "claim_boundary": "checks whether activation rows can be joined to metadata signature/fidelity targets; does not emit aligned rows, map readiness labels, train observers, validate SNO, or establish activation-backed improvement",
        },
        "limitations": [
            "aligned target feasibility report only; not benchmark evidence",
            "does not emit aligned rows or render row-level target mappings",
            "does not permit using activation readiness labels as signature/fidelity labels",
            "does not train, calibrate, or certify a neural surrogate observer",
            "does not validate SNO, topology recovery, behavior alignment, H1, H2, steering, or production readiness",
        ],
    }


def validate_activation_aligned_target_feasibility_report(
    report: dict[str, Any],
    *,
    metadata_dataset: dict[str, Any] | None = None,
    activation_rows_dataset: dict[str, Any] | None = None,
    target_alignment_contract: dict[str, Any] | None = None,
) -> dict[str, Any]:
    errors: list[str] = []
    if report.get("schema_version") != ALIGNED_TARGET_FEASIBILITY_SCHEMA_VERSION:
        errors.append("invalid_schema_version")
    if report.get("evidence_class") != ALIGNED_TARGET_FEASIBILITY_EVIDENCE_CLASS:
        errors.append("invalid_evidence_class")
    if report.get("claim_classification") != ALIGNED_TARGET_FEASIBILITY_CLAIM_CLASSIFICATION:
        errors.append("invalid_claim_classification")
    raw_inputs = report.get("source_inputs")
    inputs: dict[str, Any] = raw_inputs if isinstance(raw_inputs, dict) else {}
    raw_metadata_source = inputs.get("metadata_signature_fidelity_dataset")
    raw_activation_source = inputs.get("activation_rows_dataset")
    raw_alignment_source = inputs.get("target_alignment_contract")
    metadata_source: dict[str, Any] = raw_metadata_source if isinstance(raw_metadata_source, dict) else {}
    activation_source: dict[str, Any] = raw_activation_source if isinstance(raw_activation_source, dict) else {}
    alignment_source: dict[str, Any] = raw_alignment_source if isinstance(raw_alignment_source, dict) else {}
    if metadata_source.get("schema_version") != SIGNATURE_FIDELITY_DATASET_SCHEMA_VERSION:
        errors.append("invalid_metadata_source_schema_version")
    if metadata_source.get("claim_classification") != SIGNATURE_FIDELITY_DATASET_CLAIM_CLASSIFICATION:
        errors.append("invalid_metadata_source_claim_classification")
    if activation_source.get("schema_version") != ACTIVATION_ROWS_OUTPUT_SCHEMA_VERSION:
        errors.append("invalid_activation_source_schema_version")
    if activation_source.get("claim_classification") != ACTIVATION_ROWS_CLAIM_CLASSIFICATION:
        errors.append("invalid_activation_source_claim_classification")
    if alignment_source.get("schema_version") != ACTIVATION_TARGET_ALIGNMENT_SCHEMA_VERSION:
        errors.append("invalid_target_alignment_source_schema_version")
    if alignment_source.get("claim_classification") != ACTIVATION_TARGET_ALIGNMENT_CLAIM_CLASSIFICATION:
        errors.append("invalid_target_alignment_source_claim_classification")
    if metadata_source.get("validation_valid") is not True or activation_source.get("validation_valid") is not True:
        errors.append("source_dataset_validation_not_valid")
    if alignment_source.get("validation_valid") is not True:
        errors.append("target_alignment_contract_validation_not_valid")

    if metadata_dataset is not None:
        metadata_validation = validate_signature_fidelity_dataset(metadata_dataset)
        if metadata_validation.get("valid") is not True:
            errors.append("metadata_dataset_invalid")
        if metadata_source.get("dataset_id") != metadata_dataset.get("dataset_id"):
            errors.append("metadata_dataset_id_mismatch")
        if metadata_source.get("allowed_labels") != allowed_labels(metadata_dataset):
            errors.append("metadata_allowed_labels_mismatch")
    if activation_rows_dataset is not None:
        activation_validation = validate_activation_rows_dataset(activation_rows_dataset)
        if activation_validation.get("valid") is not True:
            errors.append("activation_rows_dataset_invalid")
        if activation_source.get("dataset_id") != activation_rows_dataset.get("dataset_id"):
            errors.append("activation_rows_dataset_id_mismatch")
    if target_alignment_contract is not None:
        if alignment_source.get("contract_id") != target_alignment_contract.get("contract_id"):
            errors.append("target_alignment_contract_id_mismatch")
        if metadata_dataset is not None and activation_rows_dataset is not None:
            alignment_validation = validate_activation_target_alignment_contract(
                target_alignment_contract,
                metadata_dataset=metadata_dataset,
                activation_rows_dataset=activation_rows_dataset,
            )
            if alignment_validation.get("valid") is not True:
                errors.append("target_alignment_contract_invalid")
    if metadata_dataset is not None and activation_rows_dataset is not None and target_alignment_contract is not None:
        recomputed = build_join_analysis(
            metadata_dataset=metadata_dataset,
            activation_rows_dataset=activation_rows_dataset,
            source_validation_valid=True,
            target_alignment_contract_validation_valid=True,
        )
        raw_join = report.get("join_feasibility")
        join: dict[str, Any] = raw_join if isinstance(raw_join, dict) else {}
        for field in [
            "status",
            "blocking_reasons",
            "matched_activation_row_count",
            "metadata_row_count",
            "activation_row_count",
            "unmatched_activation_row_count",
            "duplicate_metadata_join_key_count",
        ]:
            if join.get(field) != recomputed.get(field):
                errors.append(f"join_feasibility_{field}_mismatch")

    raw_join = report.get("join_feasibility")
    join: dict[str, Any] = raw_join if isinstance(raw_join, dict) else {}
    status = join.get("status")
    feasible = status == FEASIBLE_STATUS
    if feasible and join.get("blocking_reasons") not in ([], None):
        errors.append("feasible_status_must_not_have_blocking_reasons")
    if join.get("row_level_target_mapping_rendered") is not False:
        errors.append("row_level_target_mapping_must_not_be_rendered")
    raw_policy = report.get("target_transfer_policy")
    policy: dict[str, Any] = raw_policy if isinstance(raw_policy, dict) else {}
    if policy.get("output_target_name") != SHARED_TARGET_NAME:
        errors.append("invalid_output_target_name")
    if policy.get("output_target_kind") != SHARED_TARGET_KIND:
        errors.append("invalid_output_target_kind")
    if policy.get("direct_readiness_label_mapping_allowed") is not False:
        errors.append("direct_readiness_label_mapping_must_be_false")
    if policy.get("readiness_target_preserved_as_auxiliary_required") is not True:
        errors.append("readiness_target_auxiliary_preservation_required")
    if policy.get("row_level_target_mapping_rendered") is not False:
        errors.append("policy_row_level_target_mapping_must_not_be_rendered")
    if policy.get("heldout_evaluation_labels_must_not_be_used_for_training") is not True:
        errors.append("heldout_evaluation_labels_training_guard_missing")
    raw_gate = report.get("a6_gate")
    gate: dict[str, Any] = raw_gate if isinstance(raw_gate, dict) else {}
    if gate.get("neural_training_allowed") is not False:
        errors.append("neural_training_must_not_be_allowed_by_feasibility_report")
    expected_gate_status = "allowed_to_build_aligned_rows_emitter_contract_only" if feasible else "blocked_until_join_feasibility"
    if gate.get("status") != expected_gate_status:
        errors.append("a6_gate_status_inconsistent_with_join_feasibility")
    if gate.get("aligned_rows_emission_contract_allowed") is not feasible:
        errors.append("aligned_rows_emission_contract_gate_inconsistent")
    controls = set(report.get("required_controls", [])) if isinstance(report.get("required_controls"), list) else set()
    if REQUIRED_CONTROLS - controls:
        errors.append("missing_required_controls")
    limitations = "\n".join(str(item) for item in report.get("limitations", [])).lower()
    for required_text in ["not benchmark evidence", "does not emit aligned rows", "does not permit using activation readiness labels", "does not validate sno"]:
        if required_text not in limitations:
            errors.append("missing_required_limitations")
            break
    prohibited_keys = walk_for_prohibited_keys(report)
    combined = json.dumps(report, sort_keys=True).lower()
    prohibited_substrings = [text for text in PROHIBITED_RENDERED_SUBSTRINGS if text in combined]
    if prohibited_keys or prohibited_substrings:
        errors.append("prohibited_raw_payload_or_claim_marker_present")
    return {
        "schema_version": ALIGNED_TARGET_FEASIBILITY_VALIDATION_SCHEMA_VERSION,
        "evidence_class": ALIGNED_TARGET_FEASIBILITY_VALIDATION_EVIDENCE_CLASS,
        "claim_classification": ALIGNED_TARGET_FEASIBILITY_VALIDATION_CLAIM_CLASSIFICATION,
        "valid": not errors,
        "errors": sorted(set(errors)),
        "report_id": report.get("report_id"),
        "join_status": status,
        "a6_gate_status": gate.get("status"),
        "prohibited_key_paths": prohibited_keys,
        "prohibited_substrings_present": prohibited_substrings,
        "limitations": [
            "validates aligned-target feasibility shape, source continuity, join coverage, A6 blocking policy, and raw-payload exclusion only",
            "does not emit rows, train observers, validate activation improvement, benchmark evidence, SNO, or model behavior",
        ],
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build a metadata-only activation aligned-target feasibility report before row re-emission.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--metadata-dataset", required=True, type=Path)
    parser.add_argument("--activation-rows-dataset", required=True, type=Path)
    parser.add_argument("--target-alignment-contract", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    repo_root = Path(args.repo_root).resolve()
    output = Path(args.output).resolve()
    assert_path_outside_repo(output, repo_root)
    metadata_dataset = load_json(Path(args.metadata_dataset).resolve())
    activation_rows_dataset = load_json(Path(args.activation_rows_dataset).resolve())
    target_alignment_contract = load_json(Path(args.target_alignment_contract).resolve())
    report = build_activation_aligned_target_feasibility_report(
        metadata_dataset=metadata_dataset,
        activation_rows_dataset=activation_rows_dataset,
        target_alignment_contract=target_alignment_contract,
    )
    write_json(output, report)
    validation = validate_activation_aligned_target_feasibility_report(
        report,
        metadata_dataset=metadata_dataset,
        activation_rows_dataset=activation_rows_dataset,
        target_alignment_contract=target_alignment_contract,
    )
    print(json.dumps({"report": str(output), "validation": validation}, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


def validate_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate a metadata-only activation aligned-target feasibility report.")
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--metadata-dataset", type=Path)
    parser.add_argument("--activation-rows-dataset", type=Path)
    parser.add_argument("--target-alignment-contract", type=Path)
    args = parser.parse_args(argv)
    metadata_dataset = load_json(Path(args.metadata_dataset).resolve()) if args.metadata_dataset else None
    activation_rows_dataset = load_json(Path(args.activation_rows_dataset).resolve()) if args.activation_rows_dataset else None
    target_alignment_contract = load_json(Path(args.target_alignment_contract).resolve()) if args.target_alignment_contract else None
    validation = validate_activation_aligned_target_feasibility_report(
        load_json(Path(args.report).resolve()),
        metadata_dataset=metadata_dataset,
        activation_rows_dataset=activation_rows_dataset,
        target_alignment_contract=target_alignment_contract,
    )
    print(json.dumps(validation, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
