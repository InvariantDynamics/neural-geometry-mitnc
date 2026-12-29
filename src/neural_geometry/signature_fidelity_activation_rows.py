from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from neural_geometry.cyclic_benchmark_gates import load_json, write_json
from neural_geometry.cyclic_tomography_atlas import PROHIBITED_RENDERED_SUBSTRINGS
from neural_geometry.signature_fidelity_activation_extraction_report import load_activation_extraction_report_package
from neural_geometry.signature_fidelity_activation_extractor_contract import REQUIRED_FEATURE_FAMILIES
from neural_geometry.signature_fidelity_activation_rows_contract import (
    ACTIVATION_ROWS_CONTRACT_CLAIM_CLASSIFICATION,
    ACTIVATION_ROWS_CONTRACT_SCHEMA_VERSION,
    ACTIVATION_ROWS_FEATURE_FAMILY_VERSION,
    ACTIVATION_ROWS_OUTPUT_SCHEMA_VERSION,
    REQUIRED_LEAKAGE_GROUP_FIELDS,
    REQUIRED_ROW_FIELDS,
    REQUIRED_ROW_IDENTITY_FIELDS,
    validate_activation_rows_contract,
)
from neural_geometry.signature_fidelity_dataset import ALLOWED_SPLIT_ROLES
from neural_geometry.signature_fidelity_surrogate_comparison import walk_for_prohibited_keys
from neural_geometry.smoke_gpt2 import assert_path_outside_repo, utc_timestamp


ACTIVATION_ROWS_EVIDENCE_CLASS = "SIGNATURE_FIDELITY_ACTIVATION_ROWS_DATASET"
ACTIVATION_ROWS_CLAIM_CLASSIFICATION = "activation_rows_dataset_not_benchmark_claim"
ACTIVATION_ROWS_VALIDATION_SCHEMA_VERSION = "sno.signature_fidelity_activation_rows_validation.v0"
ACTIVATION_ROWS_VALIDATION_EVIDENCE_CLASS = "SIGNATURE_FIDELITY_ACTIVATION_ROWS_DATASET_VALIDATION"
ACTIVATION_ROWS_VALIDATION_CLAIM_CLASSIFICATION = "activation_rows_dataset_validation_not_benchmark_claim"

TARGET_LABELS = [
    "aggregate_summary_with_metric_context",
    "aggregate_summary_without_metric_context",
    "insufficient_evidence",
]


def stable_hash(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def sorted_unique(values: list[Any]) -> list[Any]:
    return sorted({value for value in values if value is not None}, key=lambda item: str(item))


def row_identity(summary_row: dict[str, Any], report: dict[str, Any], contract: dict[str, Any]) -> dict[str, Any]:
    raw_source_refs = summary_row.get("source_refs")
    source_refs: dict[str, Any] = raw_source_refs if isinstance(raw_source_refs, dict) else {}
    return {
        "source_activation_extraction_report_id": report.get("report_id"),
        "source_extractor_contract_id": report.get("source_contract_id"),
        "source_activation_dataset_manifest_id": report.get("source_activation_dataset_manifest_id"),
        "benchmark_id": source_refs.get("benchmark_id"),
        "run_manifest_id": source_refs.get("run_manifest_id"),
        "split_manifest_id": source_refs.get("split_manifest_id"),
        "split_role": source_refs.get("split_role"),
        "model_key": source_refs.get("model_key"),
        "prompt_set_key": summary_row.get("tensor_prompt_set_key"),
        "layer_index": summary_row.get("layer_index"),
        "unit_scope": summary_row.get("unit_scope"),
        "feature_family_version": contract.get("row_schema", {}).get("feature_family_version", ACTIVATION_ROWS_FEATURE_FAMILY_VERSION)
        if isinstance(contract.get("row_schema"), dict)
        else ACTIVATION_ROWS_FEATURE_FAMILY_VERSION,
    }


def leakage_group_id(identity: dict[str, Any]) -> str:
    return "__".join(
        str(identity.get(field, "unknown"))
        for field in REQUIRED_LEAKAGE_GROUP_FIELDS
    )


def diagnostic_target(summary_row: dict[str, Any]) -> dict[str, Any]:
    raw_values = summary_row.get("feature_family_values")
    values: dict[str, Any] = raw_values if isinstance(raw_values, dict) else {}
    metric_context = any(
        isinstance(values.get(name), dict) and bool(values.get(name))
        for name in ["neighborhood_preservation_summary", "declared_edge_distance_summary"]
    )
    label = "aggregate_summary_with_metric_context" if metric_context else "aggregate_summary_without_metric_context"
    return {
        "target_name": "diagnostic_activation_summary_readiness_class",
        "target_kind": "diagnostic_label_from_failure_taxonomy_feature_coverage",
        "label": label,
        "label_source": "activation_extraction_report.summary_rows[].feature_family_values coverage",
        "not_ground_truth": True,
    }


def uncertainty_for_row(summary_row: dict[str, Any]) -> dict[str, Any]:
    target = diagnostic_target(summary_row)
    return {
        "confidence": "very_low",
        "abstain_from_authority": True,
        "summary_only": True,
        "metric_context_present": target["label"] == "aggregate_summary_with_metric_context",
        "reason": "activation row target is a diagnostic readiness label over aggregate summaries, not a latent geometry state",
    }


def feature_family_values_for_row(summary_row: dict[str, Any], report: dict[str, Any]) -> dict[str, Any]:
    raw_values = summary_row.get("feature_family_values")
    values: dict[str, Any] = dict(raw_values) if isinstance(raw_values, dict) else {}
    values["behavior_hit_rate_summary"] = report.get("behavior_hit_rate_summary")
    values["metric_bundle_gate_summary"] = report.get("metric_bundle_gate_summary")
    return {name: values.get(name) for name in sorted(REQUIRED_FEATURE_FAMILIES)}


def activation_dataset_row(summary_row: dict[str, Any], *, report: dict[str, Any], contract: dict[str, Any]) -> dict[str, Any]:
    identity = row_identity(summary_row, report, contract)
    provenance_hash = stable_hash(identity)
    return {
        "row_id": f"signature_fidelity_activation_row_{provenance_hash[:16]}",
        "row_provenance_hash": provenance_hash,
        "leakage_group_id": leakage_group_id(identity),
        **identity,
        "feature_family_values": feature_family_values_for_row(summary_row, report),
        "target": diagnostic_target(summary_row),
        "uncertainty": uncertainty_for_row(summary_row),
        "claim_classification": ACTIVATION_ROWS_CLAIM_CLASSIFICATION,
    }


def build_activation_rows_dataset(
    *,
    activation_rows_contract: dict[str, Any],
    activation_extraction_report: dict[str, Any],
    package_manifest: dict[str, Any],
) -> dict[str, Any]:
    rows = [
        activation_dataset_row(summary_row, report=activation_extraction_report, contract=activation_rows_contract)
        for summary_row in activation_extraction_report.get("summary_rows", [])
        if isinstance(summary_row, dict)
    ]
    return {
        "schema_version": ACTIVATION_ROWS_OUTPUT_SCHEMA_VERSION,
        "created_at": utc_timestamp(),
        "evidence_class": ACTIVATION_ROWS_EVIDENCE_CLASS,
        "claim_classification": ACTIVATION_ROWS_CLAIM_CLASSIFICATION,
        "dataset_id": f"signature_fidelity_activation_rows_{stable_hash({'contract': activation_rows_contract.get('contract_id'), 'report': activation_extraction_report.get('report_id')})[:16]}",
        "source_activation_rows_contract_id": activation_rows_contract.get("contract_id"),
        "source_activation_rows_contract_schema_version": activation_rows_contract.get("schema_version"),
        "source_activation_rows_contract_claim_classification": activation_rows_contract.get("claim_classification"),
        "source_activation_extraction_report_id": activation_extraction_report.get("report_id"),
        "source_activation_extraction_report_schema_version": activation_extraction_report.get("schema_version"),
        "source_activation_extraction_report_claim_classification": activation_extraction_report.get("claim_classification"),
        "source_activation_extraction_report_package_schema_version": package_manifest.get("schema_version"),
        "source_activation_extraction_report_package_claim_classification": package_manifest.get("claim_classification"),
        "row_count": len(rows),
        "feature_family_version": activation_rows_contract.get("row_schema", {}).get("feature_family_version", ACTIVATION_ROWS_FEATURE_FAMILY_VERSION)
        if isinstance(activation_rows_contract.get("row_schema"), dict)
        else ACTIVATION_ROWS_FEATURE_FAMILY_VERSION,
        "feature_families": sorted(REQUIRED_FEATURE_FAMILIES),
        "target_definition": {
            "target_name": "diagnostic_activation_summary_readiness_class",
            "target_kind": "diagnostic_label_from_failure_taxonomy_feature_coverage",
            "allowed_labels": TARGET_LABELS,
            "label_source": "activation_extraction_report.summary_rows[].feature_family_values coverage",
            "not_ground_truth": True,
        },
        "split_policy": {
            "split_strategy": "inherited_grouped_split_roles_from_activation_rows_contract",
            "allowed_split_roles": sorted(ALLOWED_SPLIT_ROLES),
            "leakage_group_fields": REQUIRED_LEAKAGE_GROUP_FIELDS,
            "random_row_splits_allowed": False,
            "grouped_split_required_for_evidence_facing_comparisons": True,
        },
        "baseline_registry": [
            {"baseline_id": "majority_class", "status": "planned"},
            {"baseline_id": "scalar_threshold", "status": "planned"},
            {"baseline_id": "logistic_or_ridge", "status": "planned"},
            {"baseline_id": "nearest_centroid", "status": "planned"},
        ],
        "rows": rows,
        "limitations": [
            "activation-backed aggregate row dataset; not benchmark evidence",
            "targets are diagnostic readiness labels from aggregate feature coverage, not true latent geometry labels",
            "does not read raw payload files and does not include raw prompts, logits, hidden states, tensor values, behavior choices, distance matrices, metric arrays, model outputs, model weights, or W&B internals",
            "does not train, evaluate, calibrate, or certify a surrogate observer",
            "does not validate SNO, topology recovery, behavior alignment, H1, H2, steering, or production readiness",
        ],
    }


def feature_value_violations(value: Any, path: str = "") -> list[str]:
    errors: list[str] = []
    if isinstance(value, dict):
        for key, child in value.items():
            child_path = f"{path}.{key}" if path else str(key)
            errors.extend(feature_value_violations(child, child_path))
    elif isinstance(value, list):
        if path.endswith("state_shape") or path.endswith("shape"):
            if not all(isinstance(item, int) and not isinstance(item, bool) and item >= 0 for item in value):
                errors.append(f"invalid_shape_metadata:{path}")
        else:
            errors.append(f"vector_or_matrix_value_forbidden:{path}")
    elif value is None or isinstance(value, str) or isinstance(value, int | float | bool):
        return errors
    else:
        errors.append(f"unsupported_feature_value_type:{path}")
    return errors


def validate_activation_rows_dataset(
    dataset: dict[str, Any],
    *,
    activation_rows_contract: dict[str, Any] | None = None,
    activation_extraction_report_package_dir: Path | None = None,
) -> dict[str, Any]:
    errors: list[str] = []
    if dataset.get("schema_version") != ACTIVATION_ROWS_OUTPUT_SCHEMA_VERSION:
        errors.append("invalid_schema_version")
    if dataset.get("evidence_class") != ACTIVATION_ROWS_EVIDENCE_CLASS:
        errors.append("invalid_evidence_class")
    if dataset.get("claim_classification") != ACTIVATION_ROWS_CLAIM_CLASSIFICATION:
        errors.append("invalid_claim_classification")
    if dataset.get("source_activation_rows_contract_schema_version") != ACTIVATION_ROWS_CONTRACT_SCHEMA_VERSION:
        errors.append("invalid_source_contract_schema_version")
    if dataset.get("source_activation_rows_contract_claim_classification") != ACTIVATION_ROWS_CONTRACT_CLAIM_CLASSIFICATION:
        errors.append("invalid_source_contract_claim_classification")
    report: dict[str, Any] | None = None
    if activation_rows_contract is not None:
        contract_validation = validate_activation_rows_contract(activation_rows_contract, activation_extraction_report_package_dir=activation_extraction_report_package_dir)
        if contract_validation.get("valid") is not True:
            errors.append("source_activation_rows_contract_invalid")
        if dataset.get("source_activation_rows_contract_id") != activation_rows_contract.get("contract_id"):
            errors.append("source_activation_rows_contract_id_mismatch")
    if activation_extraction_report_package_dir is not None:
        report, _markdown, _package_validation, package_manifest = load_activation_extraction_report_package(activation_extraction_report_package_dir)
        if dataset.get("source_activation_extraction_report_id") != report.get("report_id"):
            errors.append("source_activation_extraction_report_id_mismatch")
        if dataset.get("source_activation_extraction_report_package_schema_version") != package_manifest.get("schema_version"):
            errors.append("source_package_schema_version_mismatch")
    raw_rows = dataset.get("rows")
    rows: list[Any] = raw_rows if isinstance(raw_rows, list) else []
    if not rows:
        errors.append("missing_rows")
    if dataset.get("row_count") != len(rows):
        errors.append("row_count_mismatch")
    if report is not None and dataset.get("row_count") != report.get("summary_row_count"):
        errors.append("source_summary_row_count_mismatch")
    raw_feature_families = dataset.get("feature_families")
    feature_families = set(raw_feature_families) if isinstance(raw_feature_families, list) else set()
    if REQUIRED_FEATURE_FAMILIES - feature_families:
        errors.append("missing_feature_family_coverage")
    raw_target_definition = dataset.get("target_definition")
    target_definition: dict[str, Any] = raw_target_definition if isinstance(raw_target_definition, dict) else {}
    if target_definition.get("not_ground_truth") is not True:
        errors.append("target_definition_must_be_not_ground_truth")
    raw_split_policy = dataset.get("split_policy")
    split_policy: dict[str, Any] = raw_split_policy if isinstance(raw_split_policy, dict) else {}
    if split_policy.get("random_row_splits_allowed") is not False:
        errors.append("random_row_splits_must_be_false")
    if split_policy.get("grouped_split_required_for_evidence_facing_comparisons") is not True:
        errors.append("grouped_split_required")
    if split_policy.get("leakage_group_fields") != REQUIRED_LEAKAGE_GROUP_FIELDS:
        errors.append("invalid_leakage_group_fields")
    row_ids: set[str] = set()
    feature_value_errors: list[str] = []
    for row in rows:
        if not isinstance(row, dict):
            errors.append("invalid_row_type")
            continue
        if not all(field in row for field in REQUIRED_ROW_FIELDS):
            errors.append("incomplete_row")
        raw_row_id = row.get("row_id")
        if raw_row_id in row_ids:
            errors.append("duplicate_row_id")
        row_ids.add(str(raw_row_id))
        if row.get("split_role") not in ALLOWED_SPLIT_ROLES:
            errors.append("invalid_row_split_role")
        if row.get("claim_classification") != ACTIVATION_ROWS_CLAIM_CLASSIFICATION:
            errors.append("invalid_row_claim_classification")
        raw_target = row.get("target")
        target: dict[str, Any] = raw_target if isinstance(raw_target, dict) else {}
        if target.get("not_ground_truth") is not True:
            errors.append("row_target_must_be_not_ground_truth")
        if target.get("label") not in TARGET_LABELS:
            errors.append("invalid_row_target_label")
        raw_uncertainty = row.get("uncertainty")
        uncertainty: dict[str, Any] = raw_uncertainty if isinstance(raw_uncertainty, dict) else {}
        if uncertainty.get("abstain_from_authority") is not True:
            errors.append("row_uncertainty_must_abstain_from_authority")
        identity = {field: row.get(field) for field in REQUIRED_ROW_IDENTITY_FIELDS}
        if row.get("row_provenance_hash") != stable_hash(identity):
            errors.append("row_provenance_hash_mismatch")
        if row.get("leakage_group_id") != leakage_group_id(identity):
            errors.append("leakage_group_id_mismatch")
        raw_values = row.get("feature_family_values")
        values: dict[str, Any] = raw_values if isinstance(raw_values, dict) else {}
        if REQUIRED_FEATURE_FAMILIES - set(values):
            errors.append("row_missing_feature_family_values")
        feature_value_errors.extend(feature_value_violations(values, str(row.get("row_id", "row"))))
    if feature_value_errors:
        errors.append("forbidden_feature_value_shape")
    prohibited_keys = walk_for_prohibited_keys(dataset)
    combined = json.dumps(dataset, sort_keys=True).lower()
    prohibited_substrings = [text for text in PROHIBITED_RENDERED_SUBSTRINGS if text in combined]
    if prohibited_keys or prohibited_substrings:
        errors.append("prohibited_raw_payload_or_claim_marker_present")
    return {
        "schema_version": ACTIVATION_ROWS_VALIDATION_SCHEMA_VERSION,
        "evidence_class": ACTIVATION_ROWS_VALIDATION_EVIDENCE_CLASS,
        "claim_classification": ACTIVATION_ROWS_VALIDATION_CLAIM_CLASSIFICATION,
        "valid": not errors,
        "errors": sorted(set(errors)),
        "dataset_id": dataset.get("dataset_id"),
        "row_count": len(rows),
        "feature_family_count": len(feature_families),
        "feature_value_errors": feature_value_errors,
        "prohibited_key_paths": prohibited_keys,
        "prohibited_substrings_present": prohibited_substrings,
        "limitations": [
            "validates metadata-safe activation-backed rows, source continuity, split policy, target boundary, and raw-payload exclusion only",
            "does not validate benchmark evidence, surrogate observer quality, calibration, SNO, topology recovery, or model behavior",
        ],
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build metadata-safe activation-backed signature/fidelity rows from an extraction report package.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--activation-rows-contract", required=True, type=Path)
    parser.add_argument("--activation-extraction-report-package", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    repo_root = Path(args.repo_root).resolve()
    output = Path(args.output).resolve()
    assert_path_outside_repo(output, repo_root)
    contract = load_json(Path(args.activation_rows_contract).resolve())
    package_dir = Path(args.activation_extraction_report_package).resolve()
    report, _markdown, _package_validation, package_manifest = load_activation_extraction_report_package(package_dir)
    dataset = build_activation_rows_dataset(
        activation_rows_contract=contract,
        activation_extraction_report=report,
        package_manifest=package_manifest,
    )
    write_json(output, dataset)
    validation = validate_activation_rows_dataset(dataset, activation_rows_contract=contract, activation_extraction_report_package_dir=package_dir)
    print(json.dumps({"dataset": str(output), "validation": validation}, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


def validate_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate metadata-safe activation-backed signature/fidelity rows.")
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--activation-rows-contract", type=Path)
    parser.add_argument("--activation-extraction-report-package", type=Path)
    args = parser.parse_args(argv)
    contract = load_json(Path(args.activation_rows_contract).resolve()) if args.activation_rows_contract else None
    package_dir = Path(args.activation_extraction_report_package).resolve() if args.activation_extraction_report_package else None
    validation = validate_activation_rows_dataset(load_json(Path(args.dataset).resolve()), activation_rows_contract=contract, activation_extraction_report_package_dir=package_dir)
    print(json.dumps(validation, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
