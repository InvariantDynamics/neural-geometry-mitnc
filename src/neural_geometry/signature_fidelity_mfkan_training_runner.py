from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import torch

from neural_geometry.cyclic_benchmark_gates import load_json, write_json
from neural_geometry.cyclic_tomography_atlas import PROHIBITED_RENDERED_SUBSTRINGS
from neural_geometry.signature_fidelity_baseline_observer import (
    TARGET_LABELS,
    accuracy,
    confusion_matrix,
    label_for_row,
    multiclass_brier_score,
    reliability_table,
)
from neural_geometry.signature_fidelity_dataset import (
    PROHIBITED_DATASET_KEYS,
    SIGNATURE_FIDELITY_DATASET_CLAIM_CLASSIFICATION,
    SIGNATURE_FIDELITY_DATASET_SCHEMA_VERSION,
    validate_signature_fidelity_dataset,
)
from neural_geometry.signature_fidelity_mfkan_surrogate import augmented_feature_vectors, mfkan_feature_lift
from neural_geometry.signature_fidelity_mfkan_training_contract import (
    build_mfkan_training_contract,
    label_indices,
    split_training_rows,
    validate_mfkan_training_contract,
    walk_for_prohibited_keys,
)
from neural_geometry.smoke_gpt2 import assert_path_outside_repo, utc_timestamp


MFKAN_TRAINING_RUN_SCHEMA_VERSION = "sno.signature_fidelity_mfkan_training_run.v0"
MFKAN_TRAINING_RUN_EVIDENCE_CLASS = "SIGNATURE_FIDELITY_MFKAN_TRAINING_RUN_DIAGNOSTIC"
MFKAN_TRAINING_RUN_CLAIM_CLASSIFICATION = "metadata_mfkan_training_run_not_benchmark_claim"
MFKAN_TRAINING_RUN_VALIDATION_SCHEMA_VERSION = "sno.signature_fidelity_mfkan_training_run_validation.v0"
MFKAN_TRAINING_RUN_VALIDATION_EVIDENCE_CLASS = "SIGNATURE_FIDELITY_MFKAN_TRAINING_RUN_VALIDATION"
MFKAN_TRAINING_RUN_VALIDATION_CLAIM_CLASSIFICATION = "metadata_mfkan_training_run_validation_not_benchmark_claim"


class BasisClassifier(torch.nn.Module):
    def __init__(self, input_dimension: int, hidden_units: int, output_dimension: int) -> None:
        super().__init__()
        self.layers = torch.nn.Sequential(
            torch.nn.Linear(input_dimension, hidden_units),
            torch.nn.SiLU(),
            torch.nn.Linear(hidden_units, output_dimension),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.layers(inputs)


def seed_to_int(seed: str) -> int:
    return int(hashlib.sha256(seed.encode("utf-8")).hexdigest()[:8], 16)


def tensor_from_vectors(vectors: list[list[float]]) -> torch.Tensor:
    return torch.tensor(vectors, dtype=torch.float32)


def probabilities_to_dicts(probabilities: list[list[float]]) -> list[dict[str, float]]:
    return [
        {label: round(float(row[index]), 6) for index, label in enumerate(TARGET_LABELS)}
        for row in probabilities
    ]


def prediction_summary(probabilities: list[dict[str, float]], rows: list[dict[str, Any]]) -> dict[str, Any]:
    predictions = [sorted(row.items(), key=lambda item: (-item[1], item[0]))[0][0] for row in probabilities]
    confidences = [max(row.values()) if row else 0.0 for row in probabilities]
    return {
        "row_count": len(rows),
        "accuracy": accuracy(rows, predictions),
        "mean_confidence": sum(confidences) / len(confidences) if confidences else None,
        "multiclass_brier_score": multiclass_brier_score(rows, probabilities),
        "reliability_table": reliability_table(rows, predictions, confidences),
        "confusion_matrix": confusion_matrix(rows, predictions),
    }


def lift_rows(rows: list[dict[str, Any]], *, include_point_field: bool, point_field_k: int) -> tuple[list[str], list[list[float]]]:
    feature_names, vectors = augmented_feature_vectors(rows, include_point_field=include_point_field, point_field_k=point_field_k)
    return feature_names, [mfkan_feature_lift(vector) for vector in vectors]


def train_model(train_vectors: list[list[float]], train_labels: list[int], *, hidden_units: int, epochs: int, learning_rate: float, weight_decay: float, seed: str) -> tuple[BasisClassifier, dict[str, Any]]:
    if not train_vectors:
        raise ValueError("cannot train MFKAN runner with zero training rows")
    torch.manual_seed(seed_to_int(seed))
    model = BasisClassifier(len(train_vectors[0]), hidden_units, len(TARGET_LABELS))
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    criterion = torch.nn.CrossEntropyLoss()
    x_train = tensor_from_vectors(train_vectors)
    y_train = torch.tensor(train_labels, dtype=torch.long)
    first_loss: float | None = None
    last_loss: float | None = None
    min_loss: float | None = None
    for epoch in range(max(1, epochs)):
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(x_train), y_train)
        loss.backward()
        optimizer.step()
        value = float(loss.detach().cpu().item())
        if epoch == 0:
            first_loss = value
        last_loss = value
        min_loss = value if min_loss is None else min(min_loss, value)
    return model, {
        "epochs_completed": max(1, epochs),
        "first_loss": first_loss,
        "last_loss": last_loss,
        "min_loss": min_loss,
        "loss_decreased": first_loss is not None and last_loss is not None and last_loss <= first_loss,
    }


def evaluate_model(model: BasisClassifier, vectors: list[list[float]], rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not vectors:
        return prediction_summary([], rows)
    with torch.no_grad():
        probabilities = torch.softmax(model(tensor_from_vectors(vectors)), dim=1).cpu().tolist()
    return prediction_summary(probabilities_to_dicts(probabilities), rows)


def shuffled_labels(labels: list[int], *, seed: str) -> list[int]:
    if len(labels) <= 1:
        return labels[:]
    offset = seed_to_int(seed) % len(labels)
    if offset == 0:
        offset = 1
    return labels[offset:] + labels[:offset]


def build_mfkan_training_run(dataset: dict[str, Any], *, include_point_field: bool = True, point_field_k: int = 3, hidden_units: int = 16, epochs: int = 80, learning_rate: float = 0.01, weight_decay: float = 0.001, seed: str = "signature_fidelity_mfkan_training_run_v0") -> dict[str, Any]:
    dataset_validation = validate_signature_fidelity_dataset(dataset)
    contract = build_mfkan_training_contract(
        dataset,
        include_point_field=include_point_field,
        point_field_k=point_field_k,
        hidden_units=hidden_units,
        max_epochs=epochs,
        seed=seed,
    )
    contract_validation = validate_mfkan_training_contract(contract)
    rows = [row for row in dataset.get("rows", []) if isinstance(row, dict)]
    train_rows, eval_rows, scope_mode = split_training_rows(rows)
    feature_names, train_vectors = lift_rows(train_rows, include_point_field=include_point_field, point_field_k=point_field_k)
    _, eval_vectors = lift_rows(eval_rows, include_point_field=include_point_field, point_field_k=point_field_k)
    train_labels = label_indices(train_rows)
    model, training_summary = train_model(
        train_vectors,
        train_labels,
        hidden_units=hidden_units,
        epochs=epochs,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        seed=seed,
    )
    train_evaluation = evaluate_model(model, train_vectors, train_rows)
    evaluation = evaluate_model(model, eval_vectors, eval_rows)
    control_labels = shuffled_labels(train_labels, seed=f"{seed}::shuffled_labels")
    control_model, control_training = train_model(
        train_vectors,
        control_labels,
        hidden_units=hidden_units,
        epochs=epochs,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        seed=f"{seed}::control",
    )
    control_evaluation = evaluate_model(control_model, eval_vectors, eval_rows)
    return {
        "schema_version": MFKAN_TRAINING_RUN_SCHEMA_VERSION,
        "created_at": utc_timestamp(),
        "evidence_class": MFKAN_TRAINING_RUN_EVIDENCE_CLASS,
        "claim_classification": MFKAN_TRAINING_RUN_CLAIM_CLASSIFICATION,
        "source_dataset_schema_version": dataset.get("schema_version"),
        "source_dataset_claim_classification": dataset.get("claim_classification"),
        "source_dataset_id": dataset.get("dataset_id"),
        "dataset_validation_valid": bool(dataset_validation.get("valid")),
        "contract_validation_valid": bool(contract_validation.get("valid")),
        "scope": {
            "mode": scope_mode,
            "random_row_splits_used": False,
            "train_row_count": len(train_rows),
            "evaluation_row_count": len(eval_rows),
        },
        "runner": {
            "runner_id": "mfkan_basis_torch_mlp_v0",
            "implementation_status": "diagnostic_training_runner",
            "basis_family": "per_feature_triangular_spline_lift",
            "feature_names": feature_names,
            "target_labels": TARGET_LABELS,
            "input_dimension": len(train_vectors[0]) if train_vectors else 0,
            "hidden_units": hidden_units,
            "output_dimension": len(TARGET_LABELS),
            "include_point_field": include_point_field,
            "point_field_k": point_field_k if include_point_field else None,
            "weights_rendered": False,
            "raw_feature_vectors_rendered": False,
            "raw_rows_rendered": False,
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
                "purpose": "train same runner on deterministically rotated training labels while preserving evaluation rows",
                "training": control_training,
                "evaluation": control_evaluation,
            }
        ],
        "decision_boundary": {
            "status": "diagnostic_only",
            "minimum_acceptance_rule": "future claim escalation requires held-out improvement over simple baselines, calibrated risk, and negative-control degradation on larger grouped splits",
        },
        "limitations": [
            "diagnostic neural runner over metadata-derived signature/fidelity features only",
            "targets are OSTR-derived diagnostic labels, not direct latent geometry labels",
            "small local rows can overfit; train metrics are not evidence of generalization",
            "does not render weights, raw rows, or raw feature vectors",
            "does not validate SNO, topology recovery, DSSM behavior, H1, H2, steering, or production readiness",
        ],
    }


def validate_mfkan_training_run(report: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    if report.get("schema_version") != MFKAN_TRAINING_RUN_SCHEMA_VERSION:
        errors.append("invalid_schema_version")
    if report.get("evidence_class") != MFKAN_TRAINING_RUN_EVIDENCE_CLASS:
        errors.append("invalid_evidence_class")
    if report.get("claim_classification") != MFKAN_TRAINING_RUN_CLAIM_CLASSIFICATION:
        errors.append("invalid_claim_classification")
    if report.get("source_dataset_schema_version") != SIGNATURE_FIDELITY_DATASET_SCHEMA_VERSION:
        errors.append("invalid_source_dataset_schema_version")
    if report.get("source_dataset_claim_classification") != SIGNATURE_FIDELITY_DATASET_CLAIM_CLASSIFICATION:
        errors.append("invalid_source_dataset_claim_classification")
    if report.get("dataset_validation_valid") is not True or report.get("contract_validation_valid") is not True:
        errors.append("source_or_contract_validation_not_valid")
    raw_scope = report.get("scope")
    scope: dict[str, Any] = raw_scope if isinstance(raw_scope, dict) else {}
    if scope.get("random_row_splits_used") is not False:
        errors.append("random_row_splits_must_not_be_used")
    raw_runner = report.get("runner")
    runner: dict[str, Any] = raw_runner if isinstance(raw_runner, dict) else {}
    if runner.get("weights_rendered") is not False or runner.get("raw_feature_vectors_rendered") is not False or runner.get("raw_rows_rendered") is not False:
        errors.append("raw_model_or_tensor_payload_must_not_be_rendered")
    if runner.get("implementation_status") != "diagnostic_training_runner":
        errors.append("invalid_runner_implementation_status")
    if not report.get("negative_controls"):
        errors.append("missing_negative_controls")
    prohibited_keys = walk_for_prohibited_keys(report)
    combined = json.dumps(report, sort_keys=True).lower()
    prohibited_substrings = [text for text in PROHIBITED_RENDERED_SUBSTRINGS if text in combined]
    if prohibited_keys or prohibited_substrings:
        errors.append("prohibited_raw_payload_or_claim_marker_present")
    return {
        "schema_version": MFKAN_TRAINING_RUN_VALIDATION_SCHEMA_VERSION,
        "evidence_class": MFKAN_TRAINING_RUN_VALIDATION_EVIDENCE_CLASS,
        "claim_classification": MFKAN_TRAINING_RUN_VALIDATION_CLAIM_CLASSIFICATION,
        "valid": not errors,
        "errors": sorted(set(errors)),
        "train_row_count": scope.get("train_row_count"),
        "evaluation_row_count": scope.get("evaluation_row_count"),
        "input_dimension": runner.get("input_dimension"),
        "prohibited_key_paths": prohibited_keys,
        "prohibited_substrings_present": prohibited_substrings,
        "limitations": [
            "validates diagnostic MFKAN training-run report shape and raw-payload exclusion only",
            "does not validate benchmark evidence, calibration, SNO, DSSM behavior, or production readiness",
        ],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a diagnostic neural MFKAN basis classifier over signature/fidelity rows.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--without-point-field", action="store_true")
    parser.add_argument("--point-field-k", type=int, default=3)
    parser.add_argument("--hidden-units", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--weight-decay", type=float, default=0.001)
    parser.add_argument("--seed", default="signature_fidelity_mfkan_training_run_v0")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    repo_root = Path(args.repo_root).resolve()
    output = Path(args.output).resolve()
    assert_path_outside_repo(output, repo_root)
    report = build_mfkan_training_run(
        load_json(Path(args.dataset).resolve()),
        include_point_field=not bool(args.without_point_field),
        point_field_k=int(args.point_field_k),
        hidden_units=int(args.hidden_units),
        epochs=int(args.epochs),
        learning_rate=float(args.learning_rate),
        weight_decay=float(args.weight_decay),
        seed=str(args.seed),
    )
    write_json(output, report)
    validation = validate_mfkan_training_run(report)
    print(json.dumps({"report": str(output), "validation": validation}, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


def validate_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate a diagnostic neural MFKAN training-run report.")
    parser.add_argument("--report", required=True, type=Path)
    report = load_json(Path(parser.parse_args(argv).report).resolve())
    validation = validate_mfkan_training_run(report)
    print(json.dumps(validation, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
