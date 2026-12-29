from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from neural_geometry.cyclic_benchmark_gates import load_json, write_json
from neural_geometry.cyclic_tomography_atlas import PROHIBITED_RENDERED_SUBSTRINGS
from neural_geometry.signature_fidelity_activation_aligned_baseline_observer import (
    EVAL_ROLES,
    TARGET_LABELS,
    TRAIN_ROLE,
    feature_names_for_rows,
    feature_vector,
    label_for_row,
    leakage_overlap,
    split_rows,
)
from neural_geometry.signature_fidelity_activation_aligned_comparison import (
    ALIGNED_ACTIVATION_COMPARISON_CLAIM_CLASSIFICATION,
    ALIGNED_ACTIVATION_COMPARISON_SCHEMA_VERSION,
    validate_aligned_activation_comparison_report,
)
from neural_geometry.signature_fidelity_activation_aligned_rows import (
    ALIGNED_ROWS_DATASET_CLAIM_CLASSIFICATION,
    validate_activation_aligned_rows_dataset,
)
from neural_geometry.signature_fidelity_activation_aligned_rows_contract import ALIGNED_ROWS_OUTPUT_SCHEMA_VERSION
from neural_geometry.signature_fidelity_mfkan_surrogate import DEFAULT_KNOTS, mfkan_feature_lift
from neural_geometry.signature_fidelity_surrogate_comparison import walk_for_prohibited_keys
from neural_geometry.smoke_gpt2 import assert_path_outside_repo, utc_timestamp


ALIGNED_TRAINING_CONTRACT_SCHEMA_VERSION = "sno.signature_fidelity_activation_aligned_training_contract.v0"
ALIGNED_TRAINING_CONTRACT_EVIDENCE_CLASS = "SIGNATURE_FIDELITY_ACTIVATION_ALIGNED_TRAINING_CONTRACT"
ALIGNED_TRAINING_CONTRACT_CLAIM_CLASSIFICATION = "activation_aligned_training_contract_not_benchmark_claim"
ALIGNED_TRAINING_CONTRACT_VALIDATION_SCHEMA_VERSION = "sno.signature_fidelity_activation_aligned_training_contract_validation.v0"
ALIGNED_TRAINING_CONTRACT_VALIDATION_EVIDENCE_CLASS = "SIGNATURE_FIDELITY_ACTIVATION_ALIGNED_TRAINING_CONTRACT_VALIDATION"
ALIGNED_TRAINING_CONTRACT_VALIDATION_CLAIM_CLASSIFICATION = "activation_aligned_training_contract_validation_not_benchmark_claim"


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


def activation_feature_contract(rows: list[dict[str, Any]], *, feature_names: list[str]) -> tuple[list[list[float]], list[list[float]]]:
    vectors = [feature_vector(row, feature_names) for row in rows]
    lifted = [mfkan_feature_lift(vector) for vector in vectors]
    return vectors, lifted


def comparison_allows_a6_contract(comparison_report: dict[str, Any]) -> bool:
    raw_gate = comparison_report.get("a6_gate")
    gate = raw_gate if isinstance(raw_gate, dict) else {}
    validation = validate_aligned_activation_comparison_report(comparison_report)
    return validation.get("valid") is True and gate.get("a6_dry_run_contract_allowed") is True


def build_aligned_activation_training_contract(
    *,
    aligned_rows_dataset: dict[str, Any],
    aligned_comparison_report: dict[str, Any],
    hidden_units: int = 16,
    max_epochs: int = 120,
    seed: str = "signature_fidelity_activation_aligned_training_contract_v0",
) -> dict[str, Any]:
    dataset_validation = validate_activation_aligned_rows_dataset(aligned_rows_dataset)
    comparison_validation = validate_aligned_activation_comparison_report(aligned_comparison_report)
    rows = [row for row in aligned_rows_dataset.get("rows", []) if isinstance(row, dict)]
    train_rows, eval_rows, scope_mode = split_training_rows(rows)
    feature_names = feature_names_for_rows(train_rows + eval_rows)
    train_vectors, train_lifted = activation_feature_contract(train_rows, feature_names=feature_names)
    eval_vectors, eval_lifted = activation_feature_contract(eval_rows, feature_names=feature_names)
    train_labels = label_indices(train_rows)
    eval_labels = label_indices(eval_rows)
    a6_contract_allowed = comparison_allows_a6_contract(aligned_comparison_report)
    raw_decision = aligned_comparison_report.get("decision_boundary")
    decision = raw_decision if isinstance(raw_decision, dict) else {}
    return {
        "schema_version": ALIGNED_TRAINING_CONTRACT_SCHEMA_VERSION,
        "created_at": utc_timestamp(),
        "evidence_class": ALIGNED_TRAINING_CONTRACT_EVIDENCE_CLASS,
        "claim_classification": ALIGNED_TRAINING_CONTRACT_CLAIM_CLASSIFICATION,
        "source_dataset_schema_version": aligned_rows_dataset.get("schema_version"),
        "source_dataset_claim_classification": aligned_rows_dataset.get("claim_classification"),
        "source_dataset_id": aligned_rows_dataset.get("dataset_id"),
        "source_comparison_schema_version": aligned_comparison_report.get("schema_version"),
        "source_comparison_claim_classification": aligned_comparison_report.get("claim_classification"),
        "dataset_validation_valid": bool(dataset_validation.get("valid")),
        "comparison_validation_valid": bool(comparison_validation.get("valid")),
        "a5f_gate": {
            "a6_dry_run_contract_allowed": a6_contract_allowed,
            "source_comparison_decision_status": decision.get("status"),
        },
        "scope": {
            "mode": scope_mode,
            "random_row_splits_used": False,
            "train_row_count": len(train_rows),
            "evaluation_row_count": len(eval_rows),
            "leakage_group_overlap": leakage_overlap(train_rows, eval_rows) if scope_mode == "declared_train_eval_split" else [],
        },
        "tensor_contract": {
            "feature_source": "aligned_activation_aggregate_summary_features",
            "target_name": "diagnostic_signature_fidelity_class",
            "feature_names": feature_names,
            "target_labels": TARGET_LABELS,
            "label_encoding": {label: index for index, label in enumerate(TARGET_LABELS)},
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
            "raw_tensor_values_rendered": False,
        },
        "model_contract": {
            "model_family": "aligned_activation_mfkan_additive_basis_classifier",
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
            "required_baselines": ["majority_class", "linear_ridge_ovr_aligned", "nearest_centroid_activation_aligned", "abstention_policy", "metadata_nearest_centroid"],
            "required_controls": ["shuffled_training_labels", "randomized_activation_features", "feature_family_ablation", "metadata_only_comparison", "grouped_split_leakage_rejection"],
            "no_training_performed": True,
        },
        "next_gate": {
            "status": "blocked_until_aligned_training_runner_exists" if a6_contract_allowed else "blocked_until_a5f_comparison_valid",
            "minimum_acceptance_rule": "runner must preserve grouped split isolation, beat aligned linear/centroid baselines on held-out scoring rows, and retain negative-control degradation before claim escalation",
        },
        "limitations": [
            "aligned activation neural training contract; no neural model is trained or evaluated",
            "targets are metadata-transferred diagnostic signature/fidelity labels, not true latent geometry labels",
            "tensor shapes and feature names are report-safe summaries; raw rows, raw feature vectors, tensor values, activations, logits, prompts, model outputs, and weights are not rendered",
            "does not validate neural MFKAN quality, DSSM behavior, SNO, topology recovery, H1, H2, steering, or production readiness",
        ],
    }


def validate_aligned_activation_training_contract(contract: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    if contract.get("schema_version") != ALIGNED_TRAINING_CONTRACT_SCHEMA_VERSION:
        errors.append("invalid_schema_version")
    if contract.get("evidence_class") != ALIGNED_TRAINING_CONTRACT_EVIDENCE_CLASS:
        errors.append("invalid_evidence_class")
    if contract.get("claim_classification") != ALIGNED_TRAINING_CONTRACT_CLAIM_CLASSIFICATION:
        errors.append("invalid_claim_classification")
    if contract.get("source_dataset_schema_version") != ALIGNED_ROWS_OUTPUT_SCHEMA_VERSION:
        errors.append("invalid_source_dataset_schema_version")
    if contract.get("source_dataset_claim_classification") != ALIGNED_ROWS_DATASET_CLAIM_CLASSIFICATION:
        errors.append("invalid_source_dataset_claim_classification")
    if contract.get("source_comparison_schema_version") != ALIGNED_ACTIVATION_COMPARISON_SCHEMA_VERSION:
        errors.append("invalid_source_comparison_schema_version")
    if contract.get("source_comparison_claim_classification") != ALIGNED_ACTIVATION_COMPARISON_CLAIM_CLASSIFICATION:
        errors.append("invalid_source_comparison_claim_classification")
    if contract.get("dataset_validation_valid") is not True or contract.get("comparison_validation_valid") is not True:
        errors.append("source_validation_not_valid")
    raw_gate = contract.get("a5f_gate")
    gate = raw_gate if isinstance(raw_gate, dict) else {}
    if gate.get("a6_dry_run_contract_allowed") is not True:
        errors.append("a5f_gate_does_not_allow_a6_contract")
    raw_scope = contract.get("scope")
    scope = raw_scope if isinstance(raw_scope, dict) else {}
    if scope.get("random_row_splits_used") is not False:
        errors.append("random_row_splits_must_not_be_used")
    if scope.get("leakage_group_overlap"):
        errors.append("train_eval_leakage_group_overlap")
    raw_tensor = contract.get("tensor_contract")
    tensor = raw_tensor if isinstance(raw_tensor, dict) else {}
    if tensor.get("raw_rows_rendered") is not False or tensor.get("raw_feature_vectors_rendered") is not False or tensor.get("raw_tensor_values_rendered") is not False:
        errors.append("raw_tensor_payload_must_not_be_rendered")
    if not tensor.get("feature_names") or tensor.get("target_labels") != TARGET_LABELS:
        errors.append("missing_tensor_contract_fields")
    raw_model = contract.get("model_contract")
    model = raw_model if isinstance(raw_model, dict) else {}
    if model.get("implementation_status") != "planned_dry_run_contract_only":
        errors.append("invalid_model_implementation_status")
    raw_training = contract.get("training_plan")
    training = raw_training if isinstance(raw_training, dict) else {}
    if training.get("dry_run_only") is not True or training.get("no_training_performed") is not True:
        errors.append("training_must_be_dry_run_only")
    required_controls = set(training.get("required_controls", [])) if isinstance(training.get("required_controls"), list) else set()
    if {"shuffled_training_labels", "randomized_activation_features", "metadata_only_comparison"} - required_controls:
        errors.append("missing_required_controls")
    prohibited_keys = walk_for_prohibited_keys(contract)
    combined = json.dumps(contract, sort_keys=True).lower()
    prohibited_substrings = [text for text in PROHIBITED_RENDERED_SUBSTRINGS if text in combined]
    if prohibited_keys or prohibited_substrings:
        errors.append("prohibited_raw_payload_or_claim_marker_present")
    return {
        "schema_version": ALIGNED_TRAINING_CONTRACT_VALIDATION_SCHEMA_VERSION,
        "evidence_class": ALIGNED_TRAINING_CONTRACT_VALIDATION_EVIDENCE_CLASS,
        "claim_classification": ALIGNED_TRAINING_CONTRACT_VALIDATION_CLAIM_CLASSIFICATION,
        "valid": not errors,
        "errors": sorted(set(errors)),
        "train_row_count": scope.get("train_row_count"),
        "evaluation_row_count": scope.get("evaluation_row_count"),
        "input_dimension": model.get("input_dimension"),
        "prohibited_key_paths": prohibited_keys,
        "prohibited_substrings_present": prohibited_substrings,
        "limitations": [
            "validates dry-run aligned activation training contract shape and raw-payload exclusion only",
            "does not validate neural model training, calibration, benchmark evidence, or scientific claims",
        ],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build an A6 dry-run aligned activation neural training contract.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--aligned-rows-dataset", required=True, type=Path)
    parser.add_argument("--aligned-comparison-report", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--hidden-units", type=int, default=16)
    parser.add_argument("--max-epochs", type=int, default=120)
    parser.add_argument("--seed", default="signature_fidelity_activation_aligned_training_contract_v0")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    repo_root = Path(args.repo_root).resolve()
    output = Path(args.output).resolve()
    assert_path_outside_repo(output, repo_root)
    contract = build_aligned_activation_training_contract(
        aligned_rows_dataset=load_json(Path(args.aligned_rows_dataset).resolve()),
        aligned_comparison_report=load_json(Path(args.aligned_comparison_report).resolve()),
        hidden_units=int(args.hidden_units),
        max_epochs=int(args.max_epochs),
        seed=str(args.seed),
    )
    write_json(output, contract)
    validation = validate_aligned_activation_training_contract(contract)
    print(json.dumps({"contract": str(output), "validation": validation}, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


def validate_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate an A6 dry-run aligned activation neural training contract.")
    parser.add_argument("--contract", required=True, type=Path)
    contract = load_json(Path(parser.parse_args(argv).contract).resolve())
    validation = validate_aligned_activation_training_contract(contract)
    print(json.dumps(validation, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
