from __future__ import annotations

import argparse
import copy
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from neural_geometry.cyclic_benchmark_gates import load_json, write_json
from neural_geometry.cyclic_tomography_atlas import PROHIBITED_RENDERED_SUBSTRINGS
from neural_geometry.signature_fidelity_activation_aligned_rows_contract import (
    ALIGNED_ROW_FIELDS,
    ALIGNED_ROW_IDENTITY_FIELDS,
    ALIGNED_ROWS_CONTRACT_CLAIM_CLASSIFICATION,
    ALIGNED_ROWS_CONTRACT_SCHEMA_VERSION,
    ALIGNED_ROWS_OUTPUT_SCHEMA_VERSION,
    READINESS_AUXILIARY_TARGET_NAME,
    validate_activation_aligned_rows_contract,
)
from neural_geometry.signature_fidelity_activation_aligned_target_feasibility import (
    ALIGNED_TARGET_FEASIBILITY_CLAIM_CLASSIFICATION,
    ALIGNED_TARGET_FEASIBILITY_SCHEMA_VERSION,
    FEASIBLE_STATUS,
    JOIN_POLICY_ID,
    activation_join_key,
    metadata_join_key,
    validate_activation_aligned_target_feasibility_report,
)
from neural_geometry.signature_fidelity_activation_extractor_contract import REQUIRED_FEATURE_FAMILIES
from neural_geometry.signature_fidelity_activation_rows import (
    ACTIVATION_ROWS_CLAIM_CLASSIFICATION,
    TARGET_LABELS as READINESS_TARGET_LABELS,
    feature_value_violations,
    validate_activation_rows_dataset,
)
from neural_geometry.signature_fidelity_activation_rows_contract import (
    ACTIVATION_ROWS_FEATURE_FAMILY_VERSION,
    ACTIVATION_ROWS_OUTPUT_SCHEMA_VERSION,
    REQUIRED_LEAKAGE_GROUP_FIELDS,
    REQUIRED_ROW_IDENTITY_FIELDS,
)
from neural_geometry.signature_fidelity_activation_target_alignment import SHARED_TARGET_KIND, SHARED_TARGET_NAME
from neural_geometry.signature_fidelity_dataset import (
    ALLOWED_SPLIT_ROLES,
    SIGNATURE_FIDELITY_DATASET_CLAIM_CLASSIFICATION,
    SIGNATURE_FIDELITY_DATASET_SCHEMA_VERSION,
    validate_signature_fidelity_dataset,
)
from neural_geometry.signature_fidelity_surrogate_comparison import walk_for_prohibited_keys
from neural_geometry.smoke_gpt2 import assert_path_outside_repo, utc_timestamp


ALIGNED_ROWS_DATASET_EVIDENCE_CLASS = "SIGNATURE_FIDELITY_ACTIVATION_ALIGNED_ROWS_DATASET"
ALIGNED_ROWS_DATASET_CLAIM_CLASSIFICATION = "activation_aligned_rows_dataset_not_benchmark_claim"
ALIGNED_ROWS_VALIDATION_SCHEMA_VERSION = "sno.signature_fidelity_activation_aligned_rows_validation.v0"
ALIGNED_ROWS_VALIDATION_EVIDENCE_CLASS = "SIGNATURE_FIDELITY_ACTIVATION_ALIGNED_ROWS_DATASET_VALIDATION"
ALIGNED_ROWS_VALIDATION_CLAIM_CLASSIFICATION = "activation_aligned_rows_dataset_validation_not_benchmark_claim"

ALIGNED_ROW_ID_PREFIX = "signature_fidelity_activation_aligned_row_"


def stable_hash(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def dataset_rows(dataset: dict[str, Any]) -> list[dict[str, Any]]:
    raw_rows = dataset.get("rows")
    return [row for row in raw_rows if isinstance(row, dict)] if isinstance(raw_rows, list) else []


def target_definition(dataset: dict[str, Any]) -> dict[str, Any]:
    raw_target = dataset.get("target_definition")
    return raw_target if isinstance(raw_target, dict) else {}


def contract_target_policy(contract: dict[str, Any]) -> dict[str, Any]:
    raw_policy = contract.get("target_policy")
    return raw_policy if isinstance(raw_policy, dict) else {}


def source_report(contract: dict[str, Any]) -> dict[str, Any]:
    raw_source = contract.get("source_feasibility_report")
    return raw_source if isinstance(raw_source, dict) else {}


def allowed_signature_labels(contract: dict[str, Any], metadata_dataset: dict[str, Any]) -> list[str]:
    raw_labels = contract_target_policy(contract).get("allowed_labels")
    if isinstance(raw_labels, list) and raw_labels:
        return [str(label) for label in raw_labels]
    metadata_labels = target_definition(metadata_dataset).get("allowed_labels")
    return [str(label) for label in metadata_labels] if isinstance(metadata_labels, list) else []


def row_target_label(row: dict[str, Any]) -> str:
    raw_target = row.get("target")
    target = raw_target if isinstance(raw_target, dict) else {}
    return str(target.get("label"))


def label_distribution(rows: list[dict[str, Any]], labels: list[str]) -> dict[str, int]:
    counts = Counter(row_target_label(row) for row in rows)
    return {label: counts.get(label, 0) for label in labels}


def metadata_index(metadata_dataset: dict[str, Any]) -> dict[tuple[str, str], dict[str, Any]]:
    index: dict[tuple[str, str], dict[str, Any]] = {}
    for row in dataset_rows(metadata_dataset):
        key = metadata_join_key(row)
        if key is not None:
            index[key] = row
    return index


def source_validation_errors(
    *,
    aligned_rows_contract: dict[str, Any],
    aligned_target_feasibility_report: dict[str, Any],
    metadata_dataset: dict[str, Any],
    activation_rows_dataset: dict[str, Any],
) -> list[str]:
    errors: list[str] = []
    contract_validation = validate_activation_aligned_rows_contract(
        aligned_rows_contract,
        aligned_target_feasibility_report=aligned_target_feasibility_report,
    )
    if contract_validation.get("valid") is not True:
        errors.append("aligned_rows_contract_invalid")

    feasibility_validation = validate_activation_aligned_target_feasibility_report(
        aligned_target_feasibility_report,
        metadata_dataset=metadata_dataset,
        activation_rows_dataset=activation_rows_dataset,
    )
    if feasibility_validation.get("valid") is not True:
        errors.append("aligned_target_feasibility_report_invalid")

    metadata_validation = validate_signature_fidelity_dataset(metadata_dataset)
    if metadata_validation.get("valid") is not True:
        errors.append("metadata_dataset_invalid")
    activation_validation = validate_activation_rows_dataset(activation_rows_dataset)
    if activation_validation.get("valid") is not True:
        errors.append("activation_rows_dataset_invalid")

    raw_join = aligned_target_feasibility_report.get("join_feasibility")
    join = raw_join if isinstance(raw_join, dict) else {}
    if join.get("status") != FEASIBLE_STATUS:
        errors.append("source_feasibility_not_feasible")

    contract_source = source_report(aligned_rows_contract)
    if contract_source.get("report_id") != aligned_target_feasibility_report.get("report_id"):
        errors.append("contract_source_feasibility_report_id_mismatch")
    if contract_source.get("metadata_dataset_id") != metadata_dataset.get("dataset_id"):
        errors.append("contract_metadata_dataset_id_mismatch")
    if contract_source.get("activation_rows_dataset_id") != activation_rows_dataset.get("dataset_id"):
        errors.append("contract_activation_rows_dataset_id_mismatch")
    return sorted(set(errors))


def assert_sources_ready(
    *,
    aligned_rows_contract: dict[str, Any],
    aligned_target_feasibility_report: dict[str, Any],
    metadata_dataset: dict[str, Any],
    activation_rows_dataset: dict[str, Any],
) -> None:
    errors = source_validation_errors(
        aligned_rows_contract=aligned_rows_contract,
        aligned_target_feasibility_report=aligned_target_feasibility_report,
        metadata_dataset=metadata_dataset,
        activation_rows_dataset=activation_rows_dataset,
    )
    if errors:
        raise ValueError("aligned activation row emission blocked: " + ", ".join(errors))


def aligned_row_identity(activation_row: dict[str, Any], *, metadata_dataset: dict[str, Any]) -> dict[str, Any]:
    identity = {field: activation_row.get(field) for field in REQUIRED_ROW_IDENTITY_FIELDS}
    identity.update(
        {
            "source_activation_row_id": activation_row.get("row_id"),
            "source_activation_row_provenance_hash": activation_row.get("row_provenance_hash"),
            "source_metadata_dataset_id": metadata_dataset.get("dataset_id"),
            "source_metadata_join_policy_id": JOIN_POLICY_ID,
        }
    )
    return identity


def leakage_group_id(identity: dict[str, Any]) -> str:
    return "__".join(str(identity.get(field, "unknown")) for field in REQUIRED_LEAKAGE_GROUP_FIELDS)


def aligned_target(metadata_row: dict[str, Any], *, allowed_labels: list[str]) -> dict[str, Any]:
    raw_target = metadata_row.get("target")
    source_target = raw_target if isinstance(raw_target, dict) else {}
    label = str(source_target.get("label", ""))
    if label not in allowed_labels:
        raise ValueError(f"metadata target label is not allowed for aligned rows: {label}")
    return {
        "target_name": SHARED_TARGET_NAME,
        "target_kind": SHARED_TARGET_KIND,
        "label": label,
        "source_open_set_status": source_target.get("source_open_set_status"),
        "label_source": "metadata_signature_fidelity_dataset.rows[].target joined by model_key and prompt_set_id/prompt_set_key",
        "not_ground_truth": True,
    }


def readiness_auxiliary_target(activation_row: dict[str, Any]) -> dict[str, Any]:
    raw_target = activation_row.get("target")
    return copy.deepcopy(raw_target) if isinstance(raw_target, dict) else {}


def aligned_uncertainty(metadata_row: dict[str, Any], activation_row: dict[str, Any]) -> dict[str, Any]:
    metadata_uncertainty = metadata_row.get("uncertainty")
    activation_uncertainty = activation_row.get("uncertainty")
    return {
        "confidence": (metadata_uncertainty if isinstance(metadata_uncertainty, dict) else {}).get("confidence", "very_low"),
        "abstain_from_authority": True,
        "diagnostic_only": True,
        "target_source": "metadata_signature_fidelity_dataset_join",
        "feature_source": "activation_rows_dataset_aggregate_summary",
        "metadata_uncertainty": copy.deepcopy(metadata_uncertainty) if isinstance(metadata_uncertainty, dict) else {},
        "activation_readiness_uncertainty": copy.deepcopy(activation_uncertainty) if isinstance(activation_uncertainty, dict) else {},
        "heldout_evaluation_labels_must_not_be_used_for_training": True,
    }


def aligned_feature_family_values(activation_row: dict[str, Any]) -> dict[str, Any]:
    raw_values = activation_row.get("feature_family_values")
    values = raw_values if isinstance(raw_values, dict) else {}
    return {family: copy.deepcopy(values.get(family)) for family in sorted(REQUIRED_FEATURE_FAMILIES)}


def aligned_row(
    *,
    activation_row: dict[str, Any],
    metadata_row: dict[str, Any],
    metadata_dataset: dict[str, Any],
    allowed_labels: list[str],
) -> dict[str, Any]:
    identity = aligned_row_identity(activation_row, metadata_dataset=metadata_dataset)
    provenance_hash = stable_hash(identity)
    return {
        "row_id": f"{ALIGNED_ROW_ID_PREFIX}{provenance_hash[:16]}",
        "row_provenance_hash": provenance_hash,
        "leakage_group_id": leakage_group_id(identity),
        **identity,
        "feature_family_values": aligned_feature_family_values(activation_row),
        "target": aligned_target(metadata_row, allowed_labels=allowed_labels),
        "auxiliary_targets": {READINESS_AUXILIARY_TARGET_NAME: readiness_auxiliary_target(activation_row)},
        "uncertainty": aligned_uncertainty(metadata_row, activation_row),
        "claim_classification": ALIGNED_ROWS_DATASET_CLAIM_CLASSIFICATION,
    }


def build_activation_aligned_rows_dataset(
    *,
    aligned_rows_contract: dict[str, Any],
    aligned_target_feasibility_report: dict[str, Any],
    metadata_dataset: dict[str, Any],
    activation_rows_dataset: dict[str, Any],
) -> dict[str, Any]:
    assert_sources_ready(
        aligned_rows_contract=aligned_rows_contract,
        aligned_target_feasibility_report=aligned_target_feasibility_report,
        metadata_dataset=metadata_dataset,
        activation_rows_dataset=activation_rows_dataset,
    )
    index = metadata_index(metadata_dataset)
    labels = allowed_signature_labels(aligned_rows_contract, metadata_dataset)
    aligned_rows: list[dict[str, Any]] = []
    for activation_row in dataset_rows(activation_rows_dataset):
        key = activation_join_key(activation_row)
        if key is None or key not in index:
            raise ValueError(f"activation row lacks feasible metadata join target: {activation_row.get('row_id')}")
        aligned_rows.append(
            aligned_row(
                activation_row=activation_row,
                metadata_row=index[key],
                metadata_dataset=metadata_dataset,
                allowed_labels=labels,
            )
        )
    identity_payload = {
        "contract_id": aligned_rows_contract.get("contract_id"),
        "feasibility_report_id": aligned_target_feasibility_report.get("report_id"),
        "metadata_dataset_id": metadata_dataset.get("dataset_id"),
        "activation_rows_dataset_id": activation_rows_dataset.get("dataset_id"),
        "row_count": len(aligned_rows),
        "target_name": SHARED_TARGET_NAME,
        "target_kind": SHARED_TARGET_KIND,
    }
    return {
        "schema_version": ALIGNED_ROWS_OUTPUT_SCHEMA_VERSION,
        "created_at": utc_timestamp(),
        "evidence_class": ALIGNED_ROWS_DATASET_EVIDENCE_CLASS,
        "claim_classification": ALIGNED_ROWS_DATASET_CLAIM_CLASSIFICATION,
        "dataset_id": f"signature_fidelity_activation_aligned_rows_{stable_hash(identity_payload)[:16]}",
        "source_aligned_rows_contract_id": aligned_rows_contract.get("contract_id"),
        "source_aligned_rows_contract_schema_version": aligned_rows_contract.get("schema_version"),
        "source_aligned_rows_contract_claim_classification": aligned_rows_contract.get("claim_classification"),
        "source_aligned_target_feasibility_report_id": aligned_target_feasibility_report.get("report_id"),
        "source_aligned_target_feasibility_schema_version": aligned_target_feasibility_report.get("schema_version"),
        "source_aligned_target_feasibility_claim_classification": aligned_target_feasibility_report.get("claim_classification"),
        "source_metadata_dataset_id": metadata_dataset.get("dataset_id"),
        "source_metadata_dataset_schema_version": metadata_dataset.get("schema_version"),
        "source_metadata_dataset_claim_classification": metadata_dataset.get("claim_classification"),
        "source_activation_rows_dataset_id": activation_rows_dataset.get("dataset_id"),
        "source_activation_rows_dataset_schema_version": activation_rows_dataset.get("schema_version"),
        "source_activation_rows_dataset_claim_classification": activation_rows_dataset.get("claim_classification"),
        "row_count": len(aligned_rows),
        "feature_family_version": ACTIVATION_ROWS_FEATURE_FAMILY_VERSION,
        "feature_families": sorted(REQUIRED_FEATURE_FAMILIES),
        "target_definition": {
            "target_name": SHARED_TARGET_NAME,
            "target_kind": SHARED_TARGET_KIND,
            "allowed_labels": labels,
            "label_source": "metadata_signature_fidelity_dataset.rows[].target joined onto activation rows by model_key and prompt_set_id/prompt_set_key",
            "not_ground_truth": True,
            "direct_readiness_label_mapping_allowed": False,
        },
        "auxiliary_target_definition": {
            "required_auxiliary_target_names": [READINESS_AUXILIARY_TARGET_NAME],
            "preserved_target_name": READINESS_AUXILIARY_TARGET_NAME,
            "allowed_labels": READINESS_TARGET_LABELS,
            "training_label_allowed": False,
            "not_ground_truth": True,
        },
        "join_policy": {
            "join_policy_id": JOIN_POLICY_ID,
            "metadata_fields": ["model_key", "prompt_set_id"],
            "activation_fields": ["model_key", "prompt_set_key"],
            "row_level_join_table_packaged": False,
            "row_level_target_mapping_rendered": False,
        },
        "split_policy": {
            "split_strategy": "preserve_activation_grouped_split_roles_under_aligned_target_emission",
            "allowed_split_roles": sorted(ALLOWED_SPLIT_ROLES),
            "leakage_group_fields": REQUIRED_LEAKAGE_GROUP_FIELDS,
            "random_row_splits_allowed": False,
            "grouped_split_required_for_evidence_facing_comparisons": True,
            "metadata_split_role_must_not_override_activation_split_role": True,
        },
        "label_distribution": label_distribution(aligned_rows, labels),
        "rows": aligned_rows,
        "a6_gate": {
            "status": "aligned_rows_emitted_neural_training_still_blocked",
            "neural_training_allowed": False,
            "minimum_unblock_condition": "run aligned-row baseline and activation-vs-metadata comparison gates before A6 dry-run neural contracts proceed",
        },
        "decision_boundary": {
            "status": "aligned_activation_rows_emitted_before_observer_comparison",
            "claim_boundary": "emits metadata-safe activation rows under the shared diagnostic_signature_fidelity_class target; does not train observers, validate SNO, prove topology recovery, or establish activation-backed improvement",
        },
        "limitations": [
            "aligned activation row dataset; not benchmark evidence",
            "targets are joined diagnostic signature/fidelity labels from metadata, not true latent geometry states",
            "preserves activation readiness labels only as auxiliary diagnostics and does not map readiness labels to signature/fidelity labels",
            "does not render row-level join tables or target mappings outside the emitted row targets required for the dataset",
            "does not include raw prompts, logits, hidden states, tensor values, behavior choices, distance matrices, metric arrays, model outputs, model weights, or W&B internals",
            "does not train, evaluate, calibrate, or certify a surrogate observer",
            "does not validate SNO, topology recovery, behavior alignment, H1, H2, steering, or production readiness",
        ],
    }


def validate_activation_aligned_rows_dataset(
    dataset: dict[str, Any],
    *,
    aligned_rows_contract: dict[str, Any] | None = None,
    aligned_target_feasibility_report: dict[str, Any] | None = None,
    metadata_dataset: dict[str, Any] | None = None,
    activation_rows_dataset: dict[str, Any] | None = None,
) -> dict[str, Any]:
    errors: list[str] = []
    if dataset.get("schema_version") != ALIGNED_ROWS_OUTPUT_SCHEMA_VERSION:
        errors.append("invalid_schema_version")
    if dataset.get("evidence_class") != ALIGNED_ROWS_DATASET_EVIDENCE_CLASS:
        errors.append("invalid_evidence_class")
    if dataset.get("claim_classification") != ALIGNED_ROWS_DATASET_CLAIM_CLASSIFICATION:
        errors.append("invalid_claim_classification")
    if dataset.get("source_aligned_rows_contract_schema_version") != ALIGNED_ROWS_CONTRACT_SCHEMA_VERSION:
        errors.append("invalid_source_contract_schema_version")
    if dataset.get("source_aligned_rows_contract_claim_classification") != ALIGNED_ROWS_CONTRACT_CLAIM_CLASSIFICATION:
        errors.append("invalid_source_contract_claim_classification")
    if dataset.get("source_aligned_target_feasibility_schema_version") != ALIGNED_TARGET_FEASIBILITY_SCHEMA_VERSION:
        errors.append("invalid_source_feasibility_schema_version")
    if dataset.get("source_aligned_target_feasibility_claim_classification") != ALIGNED_TARGET_FEASIBILITY_CLAIM_CLASSIFICATION:
        errors.append("invalid_source_feasibility_claim_classification")
    if dataset.get("source_metadata_dataset_schema_version") != SIGNATURE_FIDELITY_DATASET_SCHEMA_VERSION:
        errors.append("invalid_source_metadata_schema_version")
    if dataset.get("source_metadata_dataset_claim_classification") != SIGNATURE_FIDELITY_DATASET_CLAIM_CLASSIFICATION:
        errors.append("invalid_source_metadata_claim_classification")
    if dataset.get("source_activation_rows_dataset_schema_version") != ACTIVATION_ROWS_OUTPUT_SCHEMA_VERSION:
        errors.append("invalid_source_activation_rows_schema_version")
    if dataset.get("source_activation_rows_dataset_claim_classification") != ACTIVATION_ROWS_CLAIM_CLASSIFICATION:
        errors.append("invalid_source_activation_rows_claim_classification")

    if aligned_rows_contract is not None:
        validation = validate_activation_aligned_rows_contract(
            aligned_rows_contract,
            aligned_target_feasibility_report=aligned_target_feasibility_report,
        )
        if validation.get("valid") is not True:
            errors.append("source_aligned_rows_contract_invalid")
        if dataset.get("source_aligned_rows_contract_id") != aligned_rows_contract.get("contract_id"):
            errors.append("source_aligned_rows_contract_id_mismatch")
    if aligned_target_feasibility_report is not None:
        feasibility_validation = validate_activation_aligned_target_feasibility_report(
            aligned_target_feasibility_report,
            metadata_dataset=metadata_dataset,
            activation_rows_dataset=activation_rows_dataset,
        )
        if feasibility_validation.get("valid") is not True:
            errors.append("source_aligned_target_feasibility_report_invalid")
        if dataset.get("source_aligned_target_feasibility_report_id") != aligned_target_feasibility_report.get("report_id"):
            errors.append("source_aligned_target_feasibility_report_id_mismatch")
    if metadata_dataset is not None:
        metadata_validation = validate_signature_fidelity_dataset(metadata_dataset)
        if metadata_validation.get("valid") is not True:
            errors.append("source_metadata_dataset_invalid")
        if dataset.get("source_metadata_dataset_id") != metadata_dataset.get("dataset_id"):
            errors.append("source_metadata_dataset_id_mismatch")
    if activation_rows_dataset is not None:
        activation_validation = validate_activation_rows_dataset(activation_rows_dataset)
        if activation_validation.get("valid") is not True:
            errors.append("source_activation_rows_dataset_invalid")
        if dataset.get("source_activation_rows_dataset_id") != activation_rows_dataset.get("dataset_id"):
            errors.append("source_activation_rows_dataset_id_mismatch")

    raw_rows = dataset.get("rows")
    rows = raw_rows if isinstance(raw_rows, list) else []
    if not rows:
        errors.append("missing_rows")
    if dataset.get("row_count") != len(rows):
        errors.append("row_count_mismatch")

    raw_feature_families = dataset.get("feature_families")
    feature_families = set(raw_feature_families) if isinstance(raw_feature_families, list) else set()
    if REQUIRED_FEATURE_FAMILIES - feature_families:
        errors.append("missing_feature_family_coverage")

    target_def = target_definition(dataset)
    allowed_labels = [str(label) for label in target_def.get("allowed_labels", [])] if isinstance(target_def.get("allowed_labels"), list) else []
    if target_def.get("target_name") != SHARED_TARGET_NAME:
        errors.append("invalid_target_name")
    if target_def.get("target_kind") != SHARED_TARGET_KIND:
        errors.append("invalid_target_kind")
    if target_def.get("not_ground_truth") is not True:
        errors.append("target_definition_must_be_not_ground_truth")
    if target_def.get("direct_readiness_label_mapping_allowed") is not False:
        errors.append("direct_readiness_label_mapping_must_be_false")
    if not allowed_labels:
        errors.append("missing_target_allowed_labels")

    raw_auxiliary_def = dataset.get("auxiliary_target_definition")
    auxiliary_def = raw_auxiliary_def if isinstance(raw_auxiliary_def, dict) else {}
    if READINESS_AUXILIARY_TARGET_NAME not in set(auxiliary_def.get("required_auxiliary_target_names", [])):
        errors.append("readiness_auxiliary_target_definition_missing")
    if auxiliary_def.get("training_label_allowed") is not False:
        errors.append("readiness_auxiliary_training_label_must_be_false")

    raw_split_policy = dataset.get("split_policy")
    split_policy = raw_split_policy if isinstance(raw_split_policy, dict) else {}
    if split_policy.get("random_row_splits_allowed") is not False:
        errors.append("random_row_splits_must_be_false")
    if split_policy.get("grouped_split_required_for_evidence_facing_comparisons") is not True:
        errors.append("grouped_split_required")
    if split_policy.get("leakage_group_fields") != REQUIRED_LEAKAGE_GROUP_FIELDS:
        errors.append("invalid_leakage_group_fields")
    if split_policy.get("metadata_split_role_must_not_override_activation_split_role") is not True:
        errors.append("metadata_split_role_override_guard_missing")

    source_activation_by_id = {str(row.get("row_id")): row for row in dataset_rows(activation_rows_dataset or {})}
    source_metadata_by_key = metadata_index(metadata_dataset or {})
    row_ids: set[str] = set()
    feature_value_errors: list[str] = []
    for row in rows:
        if not isinstance(row, dict):
            errors.append("invalid_row_type")
            continue
        if not all(field in row for field in ALIGNED_ROW_FIELDS):
            errors.append("incomplete_row")
        raw_row_id = row.get("row_id")
        if raw_row_id in row_ids:
            errors.append("duplicate_row_id")
        row_ids.add(str(raw_row_id))
        if row.get("claim_classification") != ALIGNED_ROWS_DATASET_CLAIM_CLASSIFICATION:
            errors.append("invalid_row_claim_classification")
        if row.get("split_role") not in ALLOWED_SPLIT_ROLES:
            errors.append("invalid_row_split_role")
        identity = {field: row.get(field) for field in ALIGNED_ROW_IDENTITY_FIELDS}
        expected_hash = stable_hash(identity)
        if row.get("row_provenance_hash") != expected_hash:
            errors.append("row_provenance_hash_mismatch")
        if row.get("row_id") != f"{ALIGNED_ROW_ID_PREFIX}{expected_hash[:16]}":
            errors.append("row_id_mismatch")
        if row.get("leakage_group_id") != leakage_group_id(identity):
            errors.append("leakage_group_id_mismatch")

        raw_target = row.get("target")
        target = raw_target if isinstance(raw_target, dict) else {}
        if target.get("target_name") != SHARED_TARGET_NAME:
            errors.append("row_invalid_target_name")
        if target.get("target_kind") != SHARED_TARGET_KIND:
            errors.append("row_invalid_target_kind")
        if target.get("not_ground_truth") is not True:
            errors.append("row_target_must_be_not_ground_truth")
        if target.get("label") not in allowed_labels:
            errors.append("row_target_label_not_allowed")

        raw_auxiliary_targets = row.get("auxiliary_targets")
        auxiliary_targets = raw_auxiliary_targets if isinstance(raw_auxiliary_targets, dict) else {}
        raw_readiness = auxiliary_targets.get(READINESS_AUXILIARY_TARGET_NAME)
        readiness = raw_readiness if isinstance(raw_readiness, dict) else {}
        if not readiness:
            errors.append("readiness_auxiliary_target_missing")
        if readiness.get("target_name") != READINESS_AUXILIARY_TARGET_NAME:
            errors.append("invalid_readiness_auxiliary_target_name")
        if readiness.get("label") not in READINESS_TARGET_LABELS:
            errors.append("invalid_readiness_auxiliary_label")
        if readiness.get("not_ground_truth") is not True:
            errors.append("readiness_auxiliary_must_be_not_ground_truth")

        raw_uncertainty = row.get("uncertainty")
        uncertainty = raw_uncertainty if isinstance(raw_uncertainty, dict) else {}
        if uncertainty.get("abstain_from_authority") is not True:
            errors.append("row_uncertainty_must_abstain_from_authority")
        if uncertainty.get("heldout_evaluation_labels_must_not_be_used_for_training") is not True:
            errors.append("heldout_evaluation_label_training_guard_missing")

        raw_values = row.get("feature_family_values")
        values = raw_values if isinstance(raw_values, dict) else {}
        if REQUIRED_FEATURE_FAMILIES - set(values):
            errors.append("row_missing_feature_family_values")
        feature_value_errors.extend(feature_value_violations(values, str(row.get("row_id", "row"))))

        source_activation = source_activation_by_id.get(str(row.get("source_activation_row_id")))
        if activation_rows_dataset is not None and source_activation is None:
            errors.append("source_activation_row_missing")
        if isinstance(source_activation, dict):
            if row.get("source_activation_row_provenance_hash") != source_activation.get("row_provenance_hash"):
                errors.append("source_activation_row_provenance_hash_mismatch")
            if row.get("leakage_group_id") != source_activation.get("leakage_group_id"):
                errors.append("source_activation_leakage_group_not_preserved")
            if readiness != source_activation.get("target"):
                errors.append("source_activation_readiness_target_not_preserved")
            if values != aligned_feature_family_values(source_activation):
                errors.append("source_activation_feature_values_not_preserved")
            source_activation_key = activation_join_key(source_activation)
            metadata_row = source_metadata_by_key.get(source_activation_key) if source_activation_key is not None else None
            if metadata_dataset is not None and metadata_row is None:
                errors.append("source_metadata_join_target_missing")
            if isinstance(metadata_row, dict):
                expected_label = row_target_label(metadata_row)
                if target.get("label") != expected_label:
                    errors.append("source_metadata_target_label_not_preserved")

    if feature_value_errors:
        errors.append("forbidden_feature_value_shape")
    if dataset.get("label_distribution") != label_distribution([row for row in rows if isinstance(row, dict)], allowed_labels):
        errors.append("label_distribution_mismatch")

    if all(source is not None for source in [aligned_rows_contract, aligned_target_feasibility_report, metadata_dataset, activation_rows_dataset]):
        try:
            expected = build_activation_aligned_rows_dataset(
                aligned_rows_contract=aligned_rows_contract or {},
                aligned_target_feasibility_report=aligned_target_feasibility_report or {},
                metadata_dataset=metadata_dataset or {},
                activation_rows_dataset=activation_rows_dataset or {},
            )
        except ValueError:
            errors.append("source_rebuild_failed")
        else:
            expected_rows = [row for row in expected.get("rows", []) if isinstance(row, dict)]
            dataset_rows_for_compare = [row for row in rows if isinstance(row, dict)]
            if [row.get("row_id") for row in dataset_rows_for_compare] != [row.get("row_id") for row in expected_rows]:
                errors.append("aligned_row_ids_mismatch")
            if dataset.get("dataset_id") != expected.get("dataset_id"):
                errors.append("dataset_id_mismatch")

    prohibited_keys = walk_for_prohibited_keys(dataset)
    combined = json.dumps(dataset, sort_keys=True).lower()
    prohibited_substrings = [text for text in PROHIBITED_RENDERED_SUBSTRINGS if text in combined]
    if prohibited_keys or prohibited_substrings:
        errors.append("prohibited_raw_payload_or_claim_marker_present")
    limitations = "\n".join(str(item) for item in dataset.get("limitations", [])).lower()
    for required_text in ["not benchmark evidence", "not true latent geometry states", "does not train", "does not validate sno"]:
        if required_text not in limitations:
            errors.append("missing_required_limitations")
            break
    return {
        "schema_version": ALIGNED_ROWS_VALIDATION_SCHEMA_VERSION,
        "evidence_class": ALIGNED_ROWS_VALIDATION_EVIDENCE_CLASS,
        "claim_classification": ALIGNED_ROWS_VALIDATION_CLAIM_CLASSIFICATION,
        "valid": not errors,
        "errors": sorted(set(errors)),
        "dataset_id": dataset.get("dataset_id"),
        "row_count": len(rows),
        "target_name": target_def.get("target_name"),
        "label_distribution": dataset.get("label_distribution"),
        "feature_value_errors": feature_value_errors,
        "prohibited_key_paths": prohibited_keys,
        "prohibited_substrings_present": prohibited_substrings,
        "limitations": [
            "validates metadata-safe aligned activation rows, source continuity, target transfer, auxiliary readiness preservation, split policy, and raw-payload exclusion only",
            "does not validate benchmark evidence, activation improvement, surrogate observer quality, calibration, SNO, topology recovery, or model behavior",
        ],
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build metadata-safe aligned activation rows with shared signature/fidelity targets.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--aligned-rows-contract", required=True, type=Path)
    parser.add_argument("--aligned-target-feasibility-report", required=True, type=Path)
    parser.add_argument("--metadata-dataset", required=True, type=Path)
    parser.add_argument("--activation-rows-dataset", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    repo_root = Path(args.repo_root).resolve()
    output = Path(args.output).resolve()
    assert_path_outside_repo(output, repo_root)
    contract = load_json(Path(args.aligned_rows_contract).resolve())
    feasibility_report = load_json(Path(args.aligned_target_feasibility_report).resolve())
    metadata_dataset = load_json(Path(args.metadata_dataset).resolve())
    activation_rows_dataset = load_json(Path(args.activation_rows_dataset).resolve())
    dataset = build_activation_aligned_rows_dataset(
        aligned_rows_contract=contract,
        aligned_target_feasibility_report=feasibility_report,
        metadata_dataset=metadata_dataset,
        activation_rows_dataset=activation_rows_dataset,
    )
    write_json(output, dataset)
    validation = validate_activation_aligned_rows_dataset(
        dataset,
        aligned_rows_contract=contract,
        aligned_target_feasibility_report=feasibility_report,
        metadata_dataset=metadata_dataset,
        activation_rows_dataset=activation_rows_dataset,
    )
    print(json.dumps({"dataset": str(output), "validation": validation}, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


def validate_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate metadata-safe aligned activation rows.")
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--aligned-rows-contract", type=Path)
    parser.add_argument("--aligned-target-feasibility-report", type=Path)
    parser.add_argument("--metadata-dataset", type=Path)
    parser.add_argument("--activation-rows-dataset", type=Path)
    args = parser.parse_args(argv)
    contract = load_json(Path(args.aligned_rows_contract).resolve()) if args.aligned_rows_contract else None
    feasibility_report = load_json(Path(args.aligned_target_feasibility_report).resolve()) if args.aligned_target_feasibility_report else None
    metadata_dataset = load_json(Path(args.metadata_dataset).resolve()) if args.metadata_dataset else None
    activation_rows_dataset = load_json(Path(args.activation_rows_dataset).resolve()) if args.activation_rows_dataset else None
    validation = validate_activation_aligned_rows_dataset(
        load_json(Path(args.dataset).resolve()),
        aligned_rows_contract=contract,
        aligned_target_feasibility_report=feasibility_report,
        metadata_dataset=metadata_dataset,
        activation_rows_dataset=activation_rows_dataset,
    )
    print(json.dumps(validation, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
