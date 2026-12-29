from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from neural_geometry.cli_validation import emit_validation_result
from neural_geometry.smoke_gpt2 import assert_path_outside_repo, utc_timestamp
from neural_geometry.tomographic_feature_dataset import FEATURE_DATASET_SCHEMA_VERSION, validate_feature_dataset
from neural_geometry.tomographic_scan import write_json


SPLIT_CONTRACT_SCHEMA_VERSION = "sno.tomographic_feature_split_contract.v0"
SPLIT_CONTRACT_EVIDENCE_CLASS = "DIAGNOSTIC_TOMOGRAPHIC_FEATURE_SPLIT_CONTRACT"
SPLIT_CONTRACT_CLAIM_CLASSIFICATION = "tomographic_feature_split_contract_not_model_evidence"

DEFAULT_HOLDOUT_MODEL_KEY = "tinyllama_1_1b_chat_v1"
DEFAULT_DEV_MODEL_KEY = "pythia12b"
TARGET_DERIVED_FIELDS = [
    "observed_spearman",
    "permutation_percentile",
    "passed_exploratory_gate",
    "positive_control_spearman_delta",
]
LEAKAGE_SENSITIVE_FIELDS = [
    "paired_control_passed",
    "zoom_target_membership",
    "zoom_priority",
    "role",
    "prompt_set_id",
]
ALLOWED_INPUT_FEATURES = {
    "categorical": ["model_family", "panel_family", "metric", "resolution_level", "ground_truth_topology", "concept_family"],
    "numeric": [
        "model_scale_rank",
        "hidden_state_tensor_count",
        "layer_index",
        "normalized_layer_depth",
        "structure_neighbor_distance_mean",
        "non_neighbor_distance_mean",
        "neighbor_non_neighbor_margin",
        "neighbor_non_neighbor_ratio",
        "distance_unit_count",
        "pair_count",
        "structure_neighbor_pair_count",
        "non_neighbor_pair_count",
        "activation_mean",
        "activation_std",
        "activation_min",
        "activation_max",
        "activation_l2_norm_mean",
    ],
}


def _counts(rows: list[dict[str, Any]], field: str) -> dict[str, int]:
    return dict(sorted(Counter(str(row.get(field)) for row in rows).items()))


def _class_balance(rows: list[dict[str, Any]]) -> dict[str, int]:
    return dict(sorted(Counter("pass" if row.get("passed_exploratory_gate") else "fail" for row in rows).items()))


def _assign_default_split(row: dict[str, Any], *, holdout_model_key: str, dev_model_key: str | None) -> str:
    model_key = str(row.get("model_key"))
    if model_key == holdout_model_key:
        return "TEST_HELDOUT_MODEL"
    if dev_model_key and model_key == dev_model_key:
        return "DEV_HELDOUT_MODEL"
    return "TRAIN"


def _split_summary(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    by_split: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_split.setdefault(str(row["split_role"]), []).append(row)
    return {
        split_role: {
            "row_count": len(split_rows),
            "model_counts": _counts(split_rows, "model_key"),
            "source_scan_counts": _counts(split_rows, "source_scan_id"),
            "role_counts": _counts(split_rows, "role"),
            "class_balance": _class_balance(split_rows),
        }
        for split_role, split_rows in sorted(by_split.items())
    }


def _leakage_group_overlap(rows: list[dict[str, Any]]) -> list[str]:
    by_role: dict[str, set[str]] = {}
    for row in rows:
        by_role.setdefault(str(row["split_role"]), set()).add(str(row["leakage_group_id"]))
    overlaps: set[str] = set()
    roles = sorted(by_role)
    for index, left in enumerate(roles):
        for right in roles[index + 1 :]:
            overlaps.update(by_role[left] & by_role[right])
    return sorted(overlaps)


def _leave_one_model_folds(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    model_keys = sorted({str(row.get("model_key")) for row in rows})
    folds: list[dict[str, Any]] = []
    for model_key in model_keys:
        train_rows = [row for row in rows if str(row.get("model_key")) != model_key]
        test_rows = [row for row in rows if str(row.get("model_key")) == model_key]
        folds.append(
            {
                "fold_id": f"leave_one_model_out__{model_key}",
                "heldout_model_key": model_key,
                "train_row_count": len(train_rows),
                "test_row_count": len(test_rows),
                "train_model_count": len({str(row.get("model_key")) for row in train_rows}),
                "test_class_balance": _class_balance(test_rows),
            }
        )
    return folds


def build_feature_split_contract(
    *,
    dataset: dict[str, Any],
    holdout_model_key: str = DEFAULT_HOLDOUT_MODEL_KEY,
    dev_model_key: str | None = DEFAULT_DEV_MODEL_KEY,
) -> dict[str, Any]:
    validation = validate_feature_dataset(dataset)
    if not validation["valid"]:
        raise ValueError(f"invalid feature dataset: {validation['errors']}")
    if dataset.get("schema_version") != FEATURE_DATASET_SCHEMA_VERSION:
        raise ValueError("unsupported feature dataset schema")
    rows = [dict(row) for row in dataset["rows"]]
    model_keys = sorted({str(row.get("model_key")) for row in rows})
    if holdout_model_key not in model_keys:
        raise ValueError(f"holdout model {holdout_model_key!r} is not present in feature dataset")
    if dev_model_key is not None and dev_model_key not in model_keys:
        dev_model_key = None
    assignments: list[dict[str, Any]] = []
    rows_with_split: list[dict[str, Any]] = []
    for row in rows:
        split_role = _assign_default_split(row, holdout_model_key=holdout_model_key, dev_model_key=dev_model_key)
        leakage_group_id = f"model::{row['model_key']}"
        row_with_split = {**row, "split_role": split_role, "leakage_group_id": leakage_group_id}
        rows_with_split.append(row_with_split)
        assignments.append(
            {
                "row_id": row["row_id"],
                "model_key": row["model_key"],
                "source_scan_id": row["source_scan_id"],
                "prompt_set_id": row["prompt_set_id"],
                "split_role": split_role,
                "leakage_group_id": leakage_group_id,
            }
        )
    return {
        "schema_version": SPLIT_CONTRACT_SCHEMA_VERSION,
        "created_at": utc_timestamp(),
        "evidence_class": SPLIT_CONTRACT_EVIDENCE_CLASS,
        "claim_classification": SPLIT_CONTRACT_CLAIM_CLASSIFICATION,
        "source_dataset_schema_version": dataset.get("schema_version"),
        "source_dataset_row_count": dataset.get("row_count"),
        "source_scan_roots": dataset.get("source_scan_roots", []),
        "model_keys": model_keys,
        "holdout_policy": {
            "primary_test_group": "model_key",
            "holdout_model_key": holdout_model_key,
            "dev_model_key": dev_model_key,
            "random_row_splits_allowed": False,
            "entity_disjoint_split_required": True,
        },
        "row_count": len(assignments),
        "split_summary": _split_summary(rows_with_split),
        "assignments": assignments,
        "leakage_audit": {
            "leakage_group_field": "model_key",
            "leakage_group_overlap": _leakage_group_overlap(rows_with_split),
            "target_derived_fields_forbidden_as_inputs": TARGET_DERIVED_FIELDS,
            "leakage_sensitive_fields_excluded_by_default": LEAKAGE_SENSITIVE_FIELDS,
            "raw_feature_vectors_rendered": False,
            "random_row_splits_used": False,
        },
        "feature_policy": {
            "allowed_input_features": ALLOWED_INPUT_FEATURES,
            "forbidden_input_features": TARGET_DERIVED_FIELDS,
            "excluded_by_default_pending_ablation": LEAKAGE_SENSITIVE_FIELDS,
            "target_fields": ["passed_exploratory_gate", "observed_spearman", "permutation_percentile", "zoom_priority"],
        },
        "fold_plan": {
            "required_primary_eval": "holdout_model_test",
            "secondary_folds": _leave_one_model_folds(rows),
            "minimum_baselines_before_neural_observer": [
                "majority_pass_rate_on_train",
                "panel_family_rate_on_train",
                "model_family_rate_on_train",
                "nearest_centroid_aggregate_features_train_only",
            ],
        },
        "limitations": [
            "split contract only; does not train or evaluate a surrogate observer",
            "held-out TinyLlama evaluates public Llama-architecture plumbing generalization, not Meta Llama scientific validity",
            "feature rows are aggregate observer-frame diagnostics, not latent geometry truth",
            "does not validate SNO, topology recovery, arithmetic mechanisms, behavior alignment, steering, or production readiness",
        ],
    }


def validate_feature_split_contract(contract: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    if contract.get("schema_version") != SPLIT_CONTRACT_SCHEMA_VERSION:
        errors.append("invalid_schema_version")
    if contract.get("evidence_class") != SPLIT_CONTRACT_EVIDENCE_CLASS:
        errors.append("invalid_evidence_class")
    if contract.get("claim_classification") != SPLIT_CONTRACT_CLAIM_CLASSIFICATION:
        errors.append("invalid_claim_classification")
    assignments = contract.get("assignments")
    if not isinstance(assignments, list) or not assignments:
        errors.append("missing_assignments")
    else:
        row_ids = [item.get("row_id") for item in assignments if isinstance(item, dict)]
        if len(row_ids) != len(set(row_ids)):
            errors.append("duplicate_row_assignment")
        split_roles = {str(item.get("split_role")) for item in assignments if isinstance(item, dict)}
        if "TEST_HELDOUT_MODEL" not in split_roles or "TRAIN" not in split_roles:
            errors.append("missing_required_split_roles")
    leakage = contract.get("leakage_audit") if isinstance(contract.get("leakage_audit"), dict) else {}
    if leakage.get("random_row_splits_used") is not False:
        errors.append("random_row_splits_must_not_be_used")
    if leakage.get("leakage_group_overlap"):
        errors.append("leakage_group_overlap")
    if leakage.get("raw_feature_vectors_rendered") is not False:
        errors.append("raw_feature_vectors_rendered")
    feature_policy = contract.get("feature_policy") if isinstance(contract.get("feature_policy"), dict) else {}
    forbidden = set(feature_policy.get("forbidden_input_features", []))
    allowed_values = feature_policy.get("allowed_input_features", {})
    allowed = set()
    if isinstance(allowed_values, dict):
        for values in allowed_values.values():
            if isinstance(values, list):
                allowed.update(str(value) for value in values)
    if forbidden & allowed:
        errors.append("forbidden_features_in_allowed_inputs")
    serialized = json.dumps(contract, sort_keys=True).lower()
    for marker in ["validated sno", "production ready", "steering safe", "raw activations"]:
        if marker in serialized:
            errors.append(f"prohibited_marker:{marker}")
    return {
        "schema_version": "sno.tomographic_feature_split_contract_validation.v0",
        "valid": not errors,
        "errors": sorted(set(errors)),
        "row_count": contract.get("row_count"),
        "split_roles": sorted({str(item.get("split_role")) for item in assignments}) if isinstance(assignments, list) else [],
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build a grouped split contract for cross-architecture tomographic feature rows.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--holdout-model-key", default=DEFAULT_HOLDOUT_MODEL_KEY)
    parser.add_argument("--dev-model-key", default=DEFAULT_DEV_MODEL_KEY)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    output = args.output.expanduser().resolve()
    assert_path_outside_repo(output, args.repo_root.resolve())
    contract = build_feature_split_contract(
        dataset=json.loads(args.dataset.read_text()),
        holdout_model_key=args.holdout_model_key,
        dev_model_key=args.dev_model_key,
    )
    validation = validate_feature_split_contract(contract)
    if not validation["valid"]:
        raise ValueError(f"invalid tomographic feature split contract: {validation['errors']}")
    write_json(output, contract)
    print(json.dumps({"output": str(output), "validation": validation}, indent=2, sort_keys=True))


def validate_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate a grouped split contract for tomographic feature rows.")
    parser.add_argument("--contract", required=True, type=Path)
    args = parser.parse_args(argv)
    emit_validation_result(validate_feature_split_contract(json.loads(args.contract.read_text())))
