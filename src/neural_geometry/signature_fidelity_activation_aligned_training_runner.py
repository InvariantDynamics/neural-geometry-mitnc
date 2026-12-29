from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from neural_geometry.cyclic_benchmark_gates import load_json, write_json
from neural_geometry.cyclic_tomography_atlas import PROHIBITED_RENDERED_SUBSTRINGS
from neural_geometry.signature_fidelity_activation_aligned_baseline_observer import (
    evaluate_predictions,
    feature_names_for_rows,
    feature_vector,
    leakage_overlap,
    randomized_feature_rows,
)
from neural_geometry.signature_fidelity_activation_extractor_contract import REQUIRED_FEATURE_FAMILIES
from neural_geometry.signature_fidelity_baseline_observer import TARGET_LABELS
from neural_geometry.signature_fidelity_activation_aligned_rows import (
    ALIGNED_ROWS_DATASET_CLAIM_CLASSIFICATION,
    validate_activation_aligned_rows_dataset,
)
from neural_geometry.signature_fidelity_activation_aligned_rows_contract import ALIGNED_ROWS_OUTPUT_SCHEMA_VERSION
from neural_geometry.signature_fidelity_activation_aligned_training_contract import (
    ALIGNED_TRAINING_CONTRACT_CLAIM_CLASSIFICATION,
    ALIGNED_TRAINING_CONTRACT_SCHEMA_VERSION,
    label_indices,
    split_training_rows,
    validate_aligned_activation_training_contract,
)
from neural_geometry.signature_fidelity_mfkan_surrogate import mfkan_feature_lift
from neural_geometry.signature_fidelity_mfkan_training_runner import BasisClassifier, shuffled_labels, tensor_from_vectors, train_model
from neural_geometry.signature_fidelity_surrogate_comparison import walk_for_prohibited_keys
from neural_geometry.smoke_gpt2 import assert_path_outside_repo, utc_timestamp


ALIGNED_TRAINING_RUN_SCHEMA_VERSION = "sno.signature_fidelity_activation_aligned_training_run.v0"
ALIGNED_TRAINING_RUN_EVIDENCE_CLASS = "SIGNATURE_FIDELITY_ACTIVATION_ALIGNED_TRAINING_RUN_DIAGNOSTIC"
ALIGNED_TRAINING_RUN_CLAIM_CLASSIFICATION = "activation_aligned_training_run_not_benchmark_claim"
ALIGNED_TRAINING_RUN_VALIDATION_SCHEMA_VERSION = "sno.signature_fidelity_activation_aligned_training_run_validation.v0"
ALIGNED_TRAINING_RUN_VALIDATION_EVIDENCE_CLASS = "SIGNATURE_FIDELITY_ACTIVATION_ALIGNED_TRAINING_RUN_VALIDATION"
ALIGNED_TRAINING_RUN_VALIDATION_CLAIM_CLASSIFICATION = "activation_aligned_training_run_validation_not_benchmark_claim"


def probabilities_to_dicts(probabilities: list[list[float]]) -> list[dict[str, float]]:
    return [
        {label: round(float(row[index]), 6) for index, label in enumerate(TARGET_LABELS)}
        for row in probabilities
    ]


def prediction_summary(probabilities: list[dict[str, float]], rows: list[dict[str, Any]]) -> dict[str, Any]:
    predictions = [sorted(row.items(), key=lambda item: (-item[1], item[0]))[0][0] for row in probabilities]
    confidences = [max(row.values()) if row else 0.0 for row in probabilities]
    return evaluate_predictions(rows, predictions, probabilities, confidences)


def lifted_vectors(rows: list[dict[str, Any]], feature_names: list[str], *, excluded_families: set[str] | None = None) -> list[list[float]]:
    vectors = [feature_vector(row, feature_names, excluded_families=excluded_families) for row in rows]
    return [mfkan_feature_lift(vector) for vector in vectors]


def evaluate_model(model: BasisClassifier, vectors: list[list[float]], rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not vectors:
        return prediction_summary([], rows)
    with torch.no_grad():
        probabilities = F.softmax(model(tensor_from_vectors(vectors)), dim=1).cpu().tolist()
    return prediction_summary(probabilities_to_dicts(probabilities), rows)


def train_aligned_model(train_vectors: list[list[float]], train_rows: list[dict[str, Any]], *, hidden_units: int, epochs: int, learning_rate: float, weight_decay: float, seed: str) -> tuple[BasisClassifier, dict[str, Any]]:
    return train_model(
        train_vectors,
        label_indices(train_rows),
        hidden_units=hidden_units,
        epochs=epochs,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        seed=seed,
    )


def feature_family_ablation_runs(train_rows: list[dict[str, Any]], eval_rows: list[dict[str, Any]], *, hidden_units: int, epochs: int, learning_rate: float, weight_decay: float, seed: str) -> list[dict[str, Any]]:
    runs: list[dict[str, Any]] = []
    for family in sorted(REQUIRED_FEATURE_FAMILIES):
        excluded = {family}
        names = feature_names_for_rows(train_rows + eval_rows, excluded_families=excluded)
        train_vectors = lifted_vectors(train_rows, names, excluded_families=excluded)
        eval_vectors = lifted_vectors(eval_rows, names, excluded_families=excluded)
        model, training = train_aligned_model(
            train_vectors,
            train_rows,
            hidden_units=hidden_units,
            epochs=epochs,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            seed=f"{seed}::ablation::{family}",
        )
        evaluation = evaluate_model(model, eval_vectors, eval_rows)
        runs.append(
            {
                "removed_feature_family": family,
                "feature_count": len(names),
                "training": training,
                "evaluation": {
                    "row_count": evaluation.get("row_count"),
                    "accuracy": evaluation.get("accuracy"),
                    "macro_f1": evaluation.get("macro_f1"),
                    "multiclass_brier_score": evaluation.get("multiclass_brier_score"),
                },
            }
        )
    return runs


def contract_allows_runner(contract: dict[str, Any]) -> bool:
    validation = validate_aligned_activation_training_contract(contract)
    raw_next_gate = contract.get("next_gate")
    next_gate = raw_next_gate if isinstance(raw_next_gate, dict) else {}
    return validation.get("valid") is True and next_gate.get("status") == "blocked_until_aligned_training_runner_exists"


def build_aligned_activation_training_run(
    *,
    aligned_rows_dataset: dict[str, Any],
    aligned_training_contract: dict[str, Any],
    hidden_units: int = 16,
    epochs: int = 80,
    learning_rate: float = 0.01,
    weight_decay: float = 0.001,
    seed: str = "signature_fidelity_activation_aligned_training_run_v0",
) -> dict[str, Any]:
    dataset_validation = validate_activation_aligned_rows_dataset(aligned_rows_dataset)
    contract_validation = validate_aligned_activation_training_contract(aligned_training_contract)
    rows = [row for row in aligned_rows_dataset.get("rows", []) if isinstance(row, dict)]
    train_rows, eval_rows, scope_mode = split_training_rows(rows)
    feature_names = feature_names_for_rows(train_rows + eval_rows)
    train_vectors = lifted_vectors(train_rows, feature_names)
    eval_vectors = lifted_vectors(eval_rows, feature_names)
    model, training_summary = train_aligned_model(
        train_vectors,
        train_rows,
        hidden_units=hidden_units,
        epochs=epochs,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        seed=seed,
    )
    train_evaluation = evaluate_model(model, train_vectors, train_rows)
    evaluation = evaluate_model(model, eval_vectors, eval_rows)

    train_labels = label_indices(train_rows)
    control_labels = shuffled_labels(train_labels, seed=f"{seed}::shuffled_labels")
    control_model, control_training = train_model(
        train_vectors,
        control_labels,
        hidden_units=hidden_units,
        epochs=epochs,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        seed=f"{seed}::shuffled_control",
    )
    shuffled_control_evaluation = evaluate_model(control_model, eval_vectors, eval_rows)

    randomized_eval_rows = randomized_feature_rows(eval_rows, seed=f"{seed}::randomized_features")
    randomized_eval_vectors = lifted_vectors(randomized_eval_rows, feature_names)
    randomized_feature_evaluation = evaluate_model(model, randomized_eval_vectors, eval_rows)

    return {
        "schema_version": ALIGNED_TRAINING_RUN_SCHEMA_VERSION,
        "created_at": utc_timestamp(),
        "evidence_class": ALIGNED_TRAINING_RUN_EVIDENCE_CLASS,
        "claim_classification": ALIGNED_TRAINING_RUN_CLAIM_CLASSIFICATION,
        "source_dataset_schema_version": aligned_rows_dataset.get("schema_version"),
        "source_dataset_claim_classification": aligned_rows_dataset.get("claim_classification"),
        "source_dataset_id": aligned_rows_dataset.get("dataset_id"),
        "source_contract_schema_version": aligned_training_contract.get("schema_version"),
        "source_contract_claim_classification": aligned_training_contract.get("claim_classification"),
        "dataset_validation_valid": bool(dataset_validation.get("valid")),
        "contract_validation_valid": bool(contract_validation.get("valid")),
        "scope": {
            "mode": scope_mode,
            "random_row_splits_used": False,
            "train_row_count": len(train_rows),
            "evaluation_row_count": len(eval_rows),
            "leakage_group_overlap": leakage_overlap(train_rows, eval_rows) if scope_mode == "declared_train_eval_split" else [],
        },
        "runner": {
            "runner_id": "aligned_activation_mfkan_basis_torch_mlp_v0",
            "implementation_status": "diagnostic_training_runner",
            "model_family": "aligned_activation_mfkan_additive_basis_classifier",
            "basis_family": "per_feature_triangular_spline_lift",
            "feature_source": "aligned_activation_aggregate_summary_features",
            "feature_names": feature_names,
            "target_name": "diagnostic_signature_fidelity_class",
            "target_labels": TARGET_LABELS,
            "input_dimension": len(train_vectors[0]) if train_vectors else 0,
            "hidden_units": hidden_units,
            "output_dimension": len(TARGET_LABELS),
            "weights_rendered": False,
            "raw_rows_rendered": False,
            "raw_feature_vectors_rendered": False,
            "raw_tensor_values_rendered": False,
        },
        "training": {
            "seed": seed,
            "optimizer": "adamw",
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            **training_summary,
        },
        "train_evaluation": train_evaluation,
        "evaluation": evaluation,
        "negative_controls": [
            {
                "control_id": "shuffled_training_labels",
                "status": "run",
                "purpose": "train same runner on deterministically rotated training labels while preserving aligned evaluation rows",
                "training": control_training,
                "evaluation": shuffled_control_evaluation,
            },
            {
                "control_id": "randomized_activation_features",
                "status": "run",
                "purpose": "evaluate trained runner after deterministic scrambling of activation aggregate feature-family values without changing labels or splits",
                "evaluation": randomized_feature_evaluation,
            },
            {
                "control_id": "feature_family_ablation",
                "status": "run",
                "purpose": "remove one aggregate activation feature family at a time and rerun the diagnostic neural classifier",
                "ablations": feature_family_ablation_runs(
                    train_rows,
                    eval_rows,
                    hidden_units=hidden_units,
                    epochs=max(1, min(epochs, 20)),
                    learning_rate=learning_rate,
                    weight_decay=weight_decay,
                    seed=seed,
                ),
            },
        ],
        "decision_boundary": {
            "status": "diagnostic_only",
            "runner_unblocked_by_contract": contract_allows_runner(aligned_training_contract),
            "minimum_acceptance_rule": "future claim escalation requires held-out improvement over aligned linear/centroid baselines, calibrated risk, and negative-control degradation on larger grouped splits",
            "claim_boundary": "trains a diagnostic runner over aligned activation aggregate summaries only; it does not establish activation-backed scientific validity or benchmark evidence",
        },
        "limitations": [
            "diagnostic neural runner over aligned activation aggregate summary features only",
            "targets are metadata-transferred diagnostic signature/fidelity labels, not true latent geometry labels",
            "small local rows can overfit; train metrics are not evidence of generalization",
            "does not render weights, raw rows, raw feature vectors, tensor values, activations, logits, prompts, model outputs, or model weights",
            "does not validate SNO, topology recovery, DSSM behavior, H1, H2, steering, or production readiness",
        ],
    }


def validate_aligned_activation_training_run(report: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    if report.get("schema_version") != ALIGNED_TRAINING_RUN_SCHEMA_VERSION:
        errors.append("invalid_schema_version")
    if report.get("evidence_class") != ALIGNED_TRAINING_RUN_EVIDENCE_CLASS:
        errors.append("invalid_evidence_class")
    if report.get("claim_classification") != ALIGNED_TRAINING_RUN_CLAIM_CLASSIFICATION:
        errors.append("invalid_claim_classification")
    if report.get("source_dataset_schema_version") != ALIGNED_ROWS_OUTPUT_SCHEMA_VERSION:
        errors.append("invalid_source_dataset_schema_version")
    if report.get("source_dataset_claim_classification") != ALIGNED_ROWS_DATASET_CLAIM_CLASSIFICATION:
        errors.append("invalid_source_dataset_claim_classification")
    if report.get("source_contract_schema_version") != ALIGNED_TRAINING_CONTRACT_SCHEMA_VERSION:
        errors.append("invalid_source_contract_schema_version")
    if report.get("source_contract_claim_classification") != ALIGNED_TRAINING_CONTRACT_CLAIM_CLASSIFICATION:
        errors.append("invalid_source_contract_claim_classification")
    if report.get("dataset_validation_valid") is not True or report.get("contract_validation_valid") is not True:
        errors.append("source_or_contract_validation_not_valid")
    raw_scope = report.get("scope")
    scope = raw_scope if isinstance(raw_scope, dict) else {}
    if scope.get("random_row_splits_used") is not False:
        errors.append("random_row_splits_must_not_be_used")
    if scope.get("leakage_group_overlap"):
        errors.append("train_eval_leakage_group_overlap")
    raw_runner = report.get("runner")
    runner = raw_runner if isinstance(raw_runner, dict) else {}
    if runner.get("implementation_status") != "diagnostic_training_runner":
        errors.append("invalid_runner_implementation_status")
    if runner.get("weights_rendered") is not False or runner.get("raw_rows_rendered") is not False or runner.get("raw_feature_vectors_rendered") is not False or runner.get("raw_tensor_values_rendered") is not False:
        errors.append("raw_model_or_tensor_payload_must_not_be_rendered")
    if runner.get("target_labels") != TARGET_LABELS or not runner.get("feature_names"):
        errors.append("missing_runner_fields")
    controls = {str(control.get("control_id")): control for control in report.get("negative_controls", []) if isinstance(control, dict)}
    required_controls = {"shuffled_training_labels", "randomized_activation_features", "feature_family_ablation"}
    if required_controls - set(controls):
        errors.append("missing_required_controls")
    elif any(controls[control_id].get("status") != "run" for control_id in required_controls):
        errors.append("required_control_not_run")
    raw_decision = report.get("decision_boundary")
    decision = raw_decision if isinstance(raw_decision, dict) else {}
    if decision.get("status") != "diagnostic_only":
        errors.append("invalid_decision_boundary_status")
    prohibited_keys = walk_for_prohibited_keys(report)
    combined = json.dumps(report, sort_keys=True).lower()
    prohibited_substrings = [text for text in PROHIBITED_RENDERED_SUBSTRINGS if text in combined]
    if prohibited_keys or prohibited_substrings:
        errors.append("prohibited_raw_payload_or_claim_marker_present")
    return {
        "schema_version": ALIGNED_TRAINING_RUN_VALIDATION_SCHEMA_VERSION,
        "evidence_class": ALIGNED_TRAINING_RUN_VALIDATION_EVIDENCE_CLASS,
        "claim_classification": ALIGNED_TRAINING_RUN_VALIDATION_CLAIM_CLASSIFICATION,
        "valid": not errors,
        "errors": sorted(set(errors)),
        "train_row_count": scope.get("train_row_count"),
        "evaluation_row_count": scope.get("evaluation_row_count"),
        "input_dimension": runner.get("input_dimension"),
        "prohibited_key_paths": prohibited_keys,
        "prohibited_substrings_present": prohibited_substrings,
        "limitations": [
            "validates diagnostic aligned activation training-run report shape and raw-payload exclusion only",
            "does not validate benchmark evidence, calibration, SNO, DSSM behavior, steering, or production readiness",
        ],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a diagnostic aligned activation neural basis classifier.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--aligned-rows-dataset", required=True, type=Path)
    parser.add_argument("--aligned-training-contract", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--hidden-units", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--weight-decay", type=float, default=0.001)
    parser.add_argument("--seed", default="signature_fidelity_activation_aligned_training_run_v0")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    repo_root = Path(args.repo_root).resolve()
    output = Path(args.output).resolve()
    assert_path_outside_repo(output, repo_root)
    report = build_aligned_activation_training_run(
        aligned_rows_dataset=load_json(Path(args.aligned_rows_dataset).resolve()),
        aligned_training_contract=load_json(Path(args.aligned_training_contract).resolve()),
        hidden_units=int(args.hidden_units),
        epochs=int(args.epochs),
        learning_rate=float(args.learning_rate),
        weight_decay=float(args.weight_decay),
        seed=str(args.seed),
    )
    write_json(output, report)
    validation = validate_aligned_activation_training_run(report)
    print(json.dumps({"report": str(output), "validation": validation}, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


def validate_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate a diagnostic aligned activation training-run report.")
    parser.add_argument("--report", required=True, type=Path)
    report = load_json(Path(parser.parse_args(argv).report).resolve())
    validation = validate_aligned_activation_training_run(report)
    print(json.dumps(validation, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
