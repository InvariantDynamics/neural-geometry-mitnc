from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from neural_geometry.cyclic_benchmark_gates import load_json, write_json
from neural_geometry.cyclic_tomography_atlas import PROHIBITED_RENDERED_SUBSTRINGS
from neural_geometry.signature_fidelity_baseline_observer import (
    EVAL_ROLES,
    TARGET_LABELS,
    TRAIN_ROLE,
    label_for_row,
    split_rows,
)
from neural_geometry.signature_fidelity_dataset import (
    PROHIBITED_DATASET_KEYS,
    SIGNATURE_FIDELITY_DATASET_CLAIM_CLASSIFICATION,
    SIGNATURE_FIDELITY_DATASET_SCHEMA_VERSION,
    validate_signature_fidelity_dataset,
)
from neural_geometry.signature_fidelity_mfkan_surrogate import DEFAULT_KNOTS, augmented_feature_vectors, mfkan_feature_lift
from neural_geometry.signature_fidelity_point_field_observer import POINT_FIELD_SURROGATE_FEATURE_NAMES
from neural_geometry.smoke_gpt2 import assert_path_outside_repo, utc_timestamp


MFKAN_TRAINING_CONTRACT_SCHEMA_VERSION = "sno.signature_fidelity_mfkan_training_contract.v0"
MFKAN_TRAINING_CONTRACT_EVIDENCE_CLASS = "SIGNATURE_FIDELITY_MFKAN_TRAINING_CONTRACT"
MFKAN_TRAINING_CONTRACT_CLAIM_CLASSIFICATION = "metadata_mfkan_training_contract_not_benchmark_claim"
MFKAN_TRAINING_CONTRACT_VALIDATION_SCHEMA_VERSION = "sno.signature_fidelity_mfkan_training_contract_validation.v0"
MFKAN_TRAINING_CONTRACT_VALIDATION_EVIDENCE_CLASS = "SIGNATURE_FIDELITY_MFKAN_TRAINING_CONTRACT_VALIDATION"
MFKAN_TRAINING_CONTRACT_VALIDATION_CLAIM_CLASSIFICATION = "metadata_mfkan_training_contract_validation_not_benchmark_claim"


def split_training_rows(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
    by_role = split_rows(rows)
    train_rows = by_role.get(TRAIN_ROLE, [])
    eval_rows = [row for role in EVAL_ROLES for row in by_role.get(role, [])]
    if train_rows and eval_rows:
        return train_rows, eval_rows, "declared_train_eval_split"
    return rows, rows, "descriptive_all_rows_only"


def label_indices(rows: list[dict[str, Any]]) -> list[int]:
    label_to_index = {label: index for index, label in enumerate(TARGET_LABELS)}
    return [label_to_index[label_for_row(row)] for row in rows]


def vector_shape(vectors: list[list[float]]) -> list[int]:
    return [len(vectors), len(vectors[0]) if vectors else 0]


def label_distribution_from_indices(indices: list[int]) -> dict[str, int]:
    return {label: indices.count(index) for index, label in enumerate(TARGET_LABELS)}


def leakage_overlap(train_rows: list[dict[str, Any]], eval_rows: list[dict[str, Any]]) -> list[str]:
    train_groups = {str(row.get("leakage_group_id")) for row in train_rows}
    eval_groups = {str(row.get("leakage_group_id")) for row in eval_rows}
    return sorted(train_groups & eval_groups)


def feature_contract(rows: list[dict[str, Any]], *, include_point_field: bool, point_field_k: int) -> tuple[list[str], list[list[float]], list[list[float]]]:
    feature_names, vectors = augmented_feature_vectors(rows, include_point_field=include_point_field, point_field_k=point_field_k)
    lifted = [mfkan_feature_lift(vector) for vector in vectors]
    return feature_names, vectors, lifted


def walk_for_prohibited_keys(value: Any, path: str = "") -> list[str]:
    findings: list[str] = []
    if isinstance(value, dict):
        for key, child in value.items():
            key_text = str(key)
            child_path = f"{path}.{key_text}" if path else key_text
            if key_text.lower() in PROHIBITED_DATASET_KEYS:
                findings.append(child_path)
            findings.extend(walk_for_prohibited_keys(child, child_path))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            findings.extend(walk_for_prohibited_keys(child, f"{path}[{index}]"))
    return findings


def build_mfkan_training_contract(dataset: dict[str, Any], *, include_point_field: bool = True, point_field_k: int = 3, hidden_units: int = 16, max_epochs: int = 200, seed: str = "signature_fidelity_mfkan_training_v0") -> dict[str, Any]:
    dataset_validation = validate_signature_fidelity_dataset(dataset)
    rows = [row for row in dataset.get("rows", []) if isinstance(row, dict)]
    train_rows, eval_rows, scope_mode = split_training_rows(rows)
    feature_names, train_vectors, train_lifted = feature_contract(train_rows, include_point_field=include_point_field, point_field_k=point_field_k)
    _, eval_vectors, eval_lifted = feature_contract(eval_rows, include_point_field=include_point_field, point_field_k=point_field_k)
    train_labels = label_indices(train_rows)
    eval_labels = label_indices(eval_rows)
    return {
        "schema_version": MFKAN_TRAINING_CONTRACT_SCHEMA_VERSION,
        "created_at": utc_timestamp(),
        "evidence_class": MFKAN_TRAINING_CONTRACT_EVIDENCE_CLASS,
        "claim_classification": MFKAN_TRAINING_CONTRACT_CLAIM_CLASSIFICATION,
        "source_dataset_schema_version": dataset.get("schema_version"),
        "source_dataset_claim_classification": dataset.get("claim_classification"),
        "source_dataset_id": dataset.get("dataset_id"),
        "dataset_validation_valid": bool(dataset_validation.get("valid")),
        "scope": {
            "mode": scope_mode,
            "random_row_splits_used": False,
            "train_row_count": len(train_rows),
            "evaluation_row_count": len(eval_rows),
            "leakage_group_overlap": leakage_overlap(train_rows, eval_rows) if scope_mode == "declared_train_eval_split" else [],
        },
        "tensor_contract": {
            "feature_names": feature_names,
            "target_labels": TARGET_LABELS,
            "label_encoding": {label: index for index, label in enumerate(TARGET_LABELS)},
            "include_point_field": include_point_field,
            "point_field_feature_names": POINT_FIELD_SURROGATE_FEATURE_NAMES if include_point_field else [],
            "point_field_k": point_field_k if include_point_field else None,
            "base_feature_shape": vector_shape(train_vectors),
            "lifted_feature_shape": vector_shape(train_lifted),
            "evaluation_base_feature_shape": vector_shape(eval_vectors),
            "evaluation_lifted_feature_shape": vector_shape(eval_lifted),
            "label_shape": [len(train_labels)],
            "evaluation_label_shape": [len(eval_labels)],
            "label_distribution": {
                "train": label_distribution_from_indices(train_labels),
                "evaluation": label_distribution_from_indices(eval_labels),
            },
            "raw_rows_rendered": False,
            "raw_feature_vectors_rendered": False,
        },
        "model_contract": {
            "model_family": "mfkan_additive_basis_classifier",
            "implementation_status": "planned_dry_run_contract_only",
            "basis_family": "per_feature_triangular_spline_lift",
            "knots": DEFAULT_KNOTS,
            "input_dimension": len(train_lifted[0]) if train_lifted else 0,
            "hidden_units": hidden_units,
            "output_dimension": len(TARGET_LABELS),
            "nonlinearity": "silu",
            "loss": "cross_entropy",
            "optimizer": "adamw",
            "calibration_plan": "temperature_scaling_after_calibration_split_when_available",
            "abstention_plan": "max_probability_threshold_or_entropy_threshold_after_calibration",
        },
        "training_plan": {
            "dry_run_only": True,
            "seed": seed,
            "max_epochs": max_epochs,
            "early_stopping_metric": "calibration_or_primary_evaluation_brier_score",
            "required_baselines": ["majority_class", "scalar_threshold", "nearest_centroid_metadata", "mfkan_metadata_basis_ridge_v0"],
            "required_controls": ["shuffled_labels", "randomized_features", "rotated_point_field_descriptors", "deterministic_shift_neighborhoods", "metric_swap_manhattan_distance"],
            "no_training_performed": True,
        },
        "next_gate": {
            "status": "blocked_until_training_runner_exists",
            "minimum_acceptance_rule": "runner must preserve grouped split isolation, beat simple baselines on held-out scoring rows, and retain negative-control degradation before claim escalation",
        },
        "limitations": [
            "metadata-only MFKAN training contract; no neural model is trained or evaluated",
            "targets are diagnostic OSTR-derived labels, not true latent geometry labels",
            "tensor shapes are report-safe summaries; raw rows and feature vectors are not rendered",
            "does not validate neural MFKAN quality, DSSM behavior, SNO, topology recovery, H1, H2, steering, or production readiness",
        ],
    }


def validate_mfkan_training_contract(contract: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    if contract.get("schema_version") != MFKAN_TRAINING_CONTRACT_SCHEMA_VERSION:
        errors.append("invalid_schema_version")
    if contract.get("evidence_class") != MFKAN_TRAINING_CONTRACT_EVIDENCE_CLASS:
        errors.append("invalid_evidence_class")
    if contract.get("claim_classification") != MFKAN_TRAINING_CONTRACT_CLAIM_CLASSIFICATION:
        errors.append("invalid_claim_classification")
    if contract.get("source_dataset_schema_version") != SIGNATURE_FIDELITY_DATASET_SCHEMA_VERSION:
        errors.append("invalid_source_dataset_schema_version")
    if contract.get("source_dataset_claim_classification") != SIGNATURE_FIDELITY_DATASET_CLAIM_CLASSIFICATION:
        errors.append("invalid_source_dataset_claim_classification")
    if contract.get("dataset_validation_valid") is not True:
        errors.append("source_dataset_validation_not_valid")
    raw_scope = contract.get("scope")
    scope: dict[str, Any] = raw_scope if isinstance(raw_scope, dict) else {}
    if scope.get("random_row_splits_used") is not False:
        errors.append("random_row_splits_must_not_be_used")
    if scope.get("leakage_group_overlap"):
        errors.append("train_eval_leakage_group_overlap")
    raw_tensor = contract.get("tensor_contract")
    tensor: dict[str, Any] = raw_tensor if isinstance(raw_tensor, dict) else {}
    if tensor.get("raw_rows_rendered") is not False or tensor.get("raw_feature_vectors_rendered") is not False:
        errors.append("raw_tensor_payload_must_not_be_rendered")
    if not tensor.get("feature_names") or not tensor.get("target_labels"):
        errors.append("missing_tensor_contract_fields")
    raw_model = contract.get("model_contract")
    model: dict[str, Any] = raw_model if isinstance(raw_model, dict) else {}
    if model.get("implementation_status") != "planned_dry_run_contract_only":
        errors.append("invalid_model_implementation_status")
    raw_training = contract.get("training_plan")
    training: dict[str, Any] = raw_training if isinstance(raw_training, dict) else {}
    if training.get("dry_run_only") is not True or training.get("no_training_performed") is not True:
        errors.append("training_must_be_dry_run_only")
    required_controls = set(training.get("required_controls", [])) if isinstance(training.get("required_controls"), list) else set()
    if {"shuffled_labels", "randomized_features", "rotated_point_field_descriptors"} - required_controls:
        errors.append("missing_required_controls")
    prohibited_keys = walk_for_prohibited_keys(contract)
    combined = json.dumps(contract, sort_keys=True).lower()
    prohibited_substrings = [text for text in PROHIBITED_RENDERED_SUBSTRINGS if text in combined]
    if prohibited_keys or prohibited_substrings:
        errors.append("prohibited_raw_payload_or_claim_marker_present")
    return {
        "schema_version": MFKAN_TRAINING_CONTRACT_VALIDATION_SCHEMA_VERSION,
        "evidence_class": MFKAN_TRAINING_CONTRACT_VALIDATION_EVIDENCE_CLASS,
        "claim_classification": MFKAN_TRAINING_CONTRACT_VALIDATION_CLAIM_CLASSIFICATION,
        "valid": not errors,
        "errors": sorted(set(errors)),
        "train_row_count": scope.get("train_row_count"),
        "evaluation_row_count": scope.get("evaluation_row_count"),
        "input_dimension": model.get("input_dimension"),
        "prohibited_key_paths": prohibited_keys,
        "prohibited_substrings_present": prohibited_substrings,
        "limitations": [
            "validates dry-run MFKAN training contract shape and raw-payload exclusion only",
            "does not validate neural model training, calibration, benchmark evidence, or scientific claims",
        ],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build a dry-run MFKAN training contract for signature/fidelity rows.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--without-point-field", action="store_true")
    parser.add_argument("--point-field-k", type=int, default=3)
    parser.add_argument("--hidden-units", type=int, default=16)
    parser.add_argument("--max-epochs", type=int, default=200)
    parser.add_argument("--seed", default="signature_fidelity_mfkan_training_v0")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    repo_root = Path(args.repo_root).resolve()
    output = Path(args.output).resolve()
    assert_path_outside_repo(output, repo_root)
    contract = build_mfkan_training_contract(
        load_json(Path(args.dataset).resolve()),
        include_point_field=not bool(args.without_point_field),
        point_field_k=int(args.point_field_k),
        hidden_units=int(args.hidden_units),
        max_epochs=int(args.max_epochs),
        seed=str(args.seed),
    )
    write_json(output, contract)
    validation = validate_mfkan_training_contract(contract)
    print(json.dumps({"contract": str(output), "validation": validation}, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


def validate_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate a dry-run MFKAN training contract for signature/fidelity rows.")
    parser.add_argument("--contract", required=True, type=Path)
    contract = load_json(Path(parser.parse_args(argv).contract).resolve())
    validation = validate_mfkan_training_contract(contract)
    print(json.dumps(validation, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
