from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import torch

from neural_geometry.cli_validation import emit_validation_result
from neural_geometry.smoke_gpt2 import assert_path_outside_repo, utc_timestamp
from neural_geometry.tomographic_feature_baseline_observer import BASELINE_SCHEMA_VERSION, validate_feature_baseline_observer
from neural_geometry.tomographic_feature_dataset import FEATURE_DATASET_SCHEMA_VERSION, validate_feature_dataset
from neural_geometry.tomographic_feature_split_contract import SPLIT_CONTRACT_SCHEMA_VERSION, validate_feature_split_contract
from neural_geometry.tomographic_scan import write_json


FEATURE_MFKAN_SCHEMA_VERSION = "sno.tomographic_feature_mfkan_observer.v0"
FEATURE_MFKAN_EVIDENCE_CLASS = "DIAGNOSTIC_TOMOGRAPHIC_FEATURE_MFKAN_OBSERVER"
FEATURE_MFKAN_CLAIM_CLASSIFICATION = "tomographic_feature_mfkan_observer_not_model_evidence"


class AdditiveBasisObserver(torch.nn.Module):
    def __init__(self, input_dimension: int, hidden_units: int) -> None:
        super().__init__()
        self.layers = torch.nn.Sequential(
            torch.nn.Linear(input_dimension, hidden_units),
            torch.nn.SiLU(),
            torch.nn.Linear(hidden_units, hidden_units),
            torch.nn.SiLU(),
            torch.nn.Linear(hidden_units, 1),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.layers(inputs).squeeze(-1)


def _seed(seed: str) -> int:
    return int(hashlib.sha256(seed.encode("utf-8")).hexdigest()[:8], 16)


def _basis(value: float) -> list[float]:
    return [value, value * value, math.sin(math.pi * value), math.cos(math.pi * value)]


def _labels(rows: list[dict[str, Any]]) -> list[float]:
    return [1.0 if row["passed_exploratory_gate"] else 0.0 for row in rows]


def _attach_splits(dataset: dict[str, Any], split_contract: dict[str, Any]) -> list[dict[str, Any]]:
    by_row = {item["row_id"]: item for item in split_contract["assignments"]}
    rows: list[dict[str, Any]] = []
    for row in dataset["rows"]:
        assignment = by_row.get(row["row_id"])
        if assignment:
            rows.append({**row, "split_role": assignment["split_role"], "leakage_group_id": assignment["leakage_group_id"]})
    return rows


def _split_rows(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {"TRAIN": [], "DEV_HELDOUT_MODEL": [], "TEST_HELDOUT_MODEL": []}
    for row in rows:
        out.setdefault(str(row["split_role"]), []).append(row)
    return out


def _feature_schema(train_rows: list[dict[str, Any]], allowed: dict[str, Any]) -> dict[str, Any]:
    categorical = [str(field) for field in allowed.get("categorical", [])]
    numeric = [str(field) for field in allowed.get("numeric", [])]
    categories = {field: sorted({str(row.get(field)) for row in train_rows}) for field in categorical}
    return {"categorical": categorical, "numeric": numeric, "categories": categories}


def _number(row: dict[str, Any], field: str) -> float:
    value = row.get(field)
    if not isinstance(value, int | float):
        return 0.0
    number = float(value)
    if field == "hidden_state_tensor_count":
        return number / 64.0
    if field in {"layer_index", "distance_unit_count", "pair_count", "structure_neighbor_pair_count", "non_neighbor_pair_count"}:
        return number / 100.0
    return number


def _vector(row: dict[str, Any], schema: dict[str, Any]) -> list[float]:
    vector: list[float] = []
    for field in schema["numeric"]:
        vector.extend(_basis(_number(row, field)))
    for field in schema["categorical"]:
        value = str(row.get(field))
        vector.extend(1.0 if value == category else 0.0 for category in schema["categories"][field])
    return vector


def _tensor(vectors: list[list[float]]) -> torch.Tensor:
    return torch.tensor(vectors, dtype=torch.float32)


def _train_model(train_rows: list[dict[str, Any]], schema: dict[str, Any], *, hidden_units: int, epochs: int, learning_rate: float, weight_decay: float, seed: str) -> tuple[AdditiveBasisObserver, dict[str, Any]]:
    if not train_rows:
        raise ValueError("cannot train feature MFKAN observer with zero train rows")
    torch.manual_seed(_seed(seed))
    vectors = [_vector(row, schema) for row in train_rows]
    model = AdditiveBasisObserver(len(vectors[0]), hidden_units)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    criterion = torch.nn.BCEWithLogitsLoss()
    x_train = _tensor(vectors)
    y_train = torch.tensor(_labels(train_rows), dtype=torch.float32)
    first_loss: float | None = None
    last_loss: float | None = None
    for epoch in range(max(1, epochs)):
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(x_train), y_train)
        loss.backward()
        optimizer.step()
        value = float(loss.detach().cpu().item())
        if epoch == 0:
            first_loss = value
        last_loss = value
    return model, {"epochs_completed": max(1, epochs), "first_loss": first_loss, "last_loss": last_loss, "loss_decreased": bool(last_loss is not None and first_loss is not None and last_loss <= first_loss)}


def _predict(model: AdditiveBasisObserver, rows: list[dict[str, Any]], schema: dict[str, Any]) -> list[float]:
    if not rows:
        return []
    with torch.no_grad():
        return torch.sigmoid(model(_tensor([_vector(row, schema) for row in rows]))).cpu().tolist()


def _accuracy(labels: list[float], predictions: list[float]) -> float | None:
    return sum((prediction >= 0.5) == bool(label) for label, prediction in zip(labels, predictions, strict=True)) / len(labels) if labels else None


def _brier(labels: list[float], predictions: list[float]) -> float | None:
    return sum((prediction - label) ** 2 for label, prediction in zip(labels, predictions, strict=True)) / len(labels) if labels else None


def _evaluate(rows: list[dict[str, Any]], probabilities: list[float]) -> dict[str, Any]:
    labels = _labels(rows)
    return {
        "row_count": len(rows),
        "accuracy": round(_accuracy(labels, probabilities) or 0.0, 6) if labels else None,
        "brier_score": round(_brier(labels, probabilities) or 0.0, 6) if labels else None,
        "mean_prediction": round(sum(probabilities) / len(probabilities), 6) if probabilities else None,
        "prediction_values_rendered": False,
    }


def _baseline_lookup(baseline_report: dict[str, Any], split_name: str) -> dict[str, dict[str, Any]]:
    reports = baseline_report.get("evaluation_reports", {}).get(split_name, [])
    return {str(item.get("observer_name")): item for item in reports if isinstance(item, dict)}


def _comparison_for_split(mfkan_eval: dict[str, Any], baseline_report: dict[str, Any], split_name: str) -> dict[str, Any]:
    baselines = _baseline_lookup(baseline_report, split_name)
    nearest = baselines.get("nearest_centroid_aggregate_features_train_only", {})
    panel = baselines.get("panel_family_rate_on_train", {})
    leakage_role = baselines.get("role_rate_leakage_diagnostic_excluded_by_default", {})
    raw_mfkan_acc = mfkan_eval.get("accuracy")
    raw_mfkan_brier = mfkan_eval.get("brier_score")
    raw_nearest_acc = nearest.get("accuracy")
    raw_nearest_brier = nearest.get("brier_score")
    acc_comparable = isinstance(raw_mfkan_acc, int | float) and isinstance(raw_nearest_acc, int | float)
    brier_comparable = isinstance(raw_mfkan_brier, int | float) and isinstance(raw_nearest_brier, int | float)
    return {
        "split_name": split_name,
        "mfkan_accuracy": raw_mfkan_acc,
        "mfkan_brier_score": raw_mfkan_brier,
        "nearest_centroid_accuracy": raw_nearest_acc,
        "nearest_centroid_brier_score": raw_nearest_brier,
        "panel_family_accuracy": panel.get("accuracy"),
        "role_leakage_accuracy": leakage_role.get("accuracy"),
        "accuracy_minus_nearest_centroid": round(float(raw_mfkan_acc) - float(raw_nearest_acc), 6) if acc_comparable else None,
        "brier_minus_nearest_centroid": round(float(raw_mfkan_brier) - float(raw_nearest_brier), 6) if brier_comparable else None,
        "beats_nearest_centroid_accuracy": bool(acc_comparable and float(raw_mfkan_acc) > float(raw_nearest_acc)),
        "beats_nearest_centroid_brier": bool(brier_comparable and float(raw_mfkan_brier) < float(raw_nearest_brier)),
        "baseline_missing_fail_closed": not (acc_comparable and brier_comparable),
    }


def build_feature_mfkan_observer(*, dataset: dict[str, Any], split_contract: dict[str, Any], baseline_report: dict[str, Any], hidden_units: int = 24, epochs: int = 120, learning_rate: float = 0.01, weight_decay: float = 0.001, seed: str = "tomographic_feature_mfkan_v0") -> dict[str, Any]:
    dataset_validation = validate_feature_dataset(dataset)
    if not dataset_validation["valid"]:
        raise ValueError(f"invalid feature dataset: {dataset_validation['errors']}")
    split_validation = validate_feature_split_contract(split_contract)
    if not split_validation["valid"]:
        raise ValueError(f"invalid split contract: {split_validation['errors']}")
    baseline_validation = validate_feature_baseline_observer(baseline_report)
    if not baseline_validation["valid"]:
        raise ValueError(f"invalid baseline report: {baseline_validation['errors']}")
    if dataset.get("schema_version") != FEATURE_DATASET_SCHEMA_VERSION or split_contract.get("schema_version") != SPLIT_CONTRACT_SCHEMA_VERSION or baseline_report.get("schema_version") != BASELINE_SCHEMA_VERSION:
        raise ValueError("unsupported dataset, split, or baseline schema")
    rows = _attach_splits(dataset, split_contract)
    by_split = _split_rows(rows)
    train_rows = by_split.get("TRAIN", [])
    dev_rows = by_split.get("DEV_HELDOUT_MODEL", [])
    test_rows = by_split.get("TEST_HELDOUT_MODEL", [])
    allowed = split_contract.get("feature_policy", {}).get("allowed_input_features", {})
    schema = _feature_schema(train_rows, allowed if isinstance(allowed, dict) else {})
    model, training = _train_model(train_rows, schema, hidden_units=hidden_units, epochs=epochs, learning_rate=learning_rate, weight_decay=weight_decay, seed=seed)
    train_eval = _evaluate(train_rows, _predict(model, train_rows, schema))
    dev_eval = _evaluate(dev_rows, _predict(model, dev_rows, schema))
    test_eval = _evaluate(test_rows, _predict(model, test_rows, schema))
    control_train_rows = [
        {**row, "passed_exploratory_gate": not bool(row.get("passed_exploratory_gate"))}
        for row in train_rows
    ]
    control_model, _ = _train_model(
        control_train_rows,
        schema,
        hidden_units=hidden_units,
        epochs=epochs,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        seed=f"{seed}::inverted_label_control",
    )
    negative_control_eval = {
        "control_id": "inverted_train_label_control_v0",
        "dev_heldout_model": _evaluate(dev_rows, _predict(control_model, dev_rows, schema)),
        "test_heldout_model": _evaluate(test_rows, _predict(control_model, test_rows, schema)),
    }
    dev_comparison = _comparison_for_split(dev_eval, baseline_report, "dev_heldout_model")
    test_comparison = _comparison_for_split(test_eval, baseline_report, "test_heldout_model")
    gate_checks = {
        "test_beats_nearest_centroid_accuracy": test_comparison["beats_nearest_centroid_accuracy"],
        "test_beats_nearest_centroid_brier": test_comparison["beats_nearest_centroid_brier"],
        "dev_brier_not_degenerate": isinstance(dev_eval.get("brier_score"), int | float) and float(dev_eval["brier_score"]) < 0.35,
        "weights_not_rendered": True,
        "raw_feature_vectors_not_rendered": True,
    }
    return {
        "schema_version": FEATURE_MFKAN_SCHEMA_VERSION,
        "created_at": utc_timestamp(),
        "evidence_class": FEATURE_MFKAN_EVIDENCE_CLASS,
        "claim_classification": FEATURE_MFKAN_CLAIM_CLASSIFICATION,
        "source_dataset_schema_version": dataset.get("schema_version"),
        "source_split_contract_schema_version": split_contract.get("schema_version"),
        "source_baseline_schema_version": baseline_report.get("schema_version"),
        "source_row_count": dataset.get("row_count"),
        "runner": {
            "runner_id": "tomographic_feature_additive_basis_mlp_v0",
            "architecture_kind": "two_layer_silu_mlp_over_fourier_poly_basis_not_kan",
            "implementation_status": "diagnostic_training_runner",
            "hidden_units": hidden_units,
            "input_dimension": len(_vector(train_rows[0], schema)) if train_rows else 0,
            "feature_schema": schema,
            "weights_rendered": False,
            "raw_feature_vectors_rendered": False,
            "raw_rows_rendered": False,
        },
        "training_parameters": {"epochs": epochs, "learning_rate": learning_rate, "weight_decay": weight_decay, "seed": seed},
        "training": training,
        "evaluations": {
            "train": train_eval,
            "dev_heldout_model": dev_eval,
            "test_heldout_model": test_eval,
        },
        "baseline_comparisons": {
            "dev_heldout_model": dev_comparison,
            "test_heldout_model": test_comparison,
        },
        "negative_controls": [negative_control_eval],
        "decision_gate": {
            "gate_id": "tomographic_feature_mfkan_grouped_escalation_gate_v0",
            "passed": all(bool(value) for value in gate_checks.values()),
            "checks": gate_checks,
            "decision": "eligible_for_ablation_package" if all(bool(value) for value in gate_checks.values()) else "hold_as_diagnostic_runner",
            "rationale": "Neural observer must beat train-only aggregate baselines on held-out architecture before interpretive escalation; passing remains diagnostic-only.",
        },
        "limitations": [
            "diagnostic neural observer over aggregate tomographic feature rows only",
            "held-out TinyLlama evaluates public Llama-architecture plumbing generalization, not Meta Llama scientific validity",
            "does not render weights, raw rows, raw feature vectors, prompts, activations, logits, or distance matrices",
            "does not validate SNO, topology recovery, arithmetic mechanisms, behavior alignment, steering, or production readiness",
        ],
    }


def validate_feature_mfkan_observer(report: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    if report.get("schema_version") != FEATURE_MFKAN_SCHEMA_VERSION:
        errors.append("invalid_schema_version")
    if report.get("evidence_class") != FEATURE_MFKAN_EVIDENCE_CLASS:
        errors.append("invalid_evidence_class")
    if report.get("claim_classification") != FEATURE_MFKAN_CLAIM_CLASSIFICATION:
        errors.append("invalid_claim_classification")
    runner = report.get("runner", {}) if isinstance(report.get("runner"), dict) else {}
    if runner.get("weights_rendered") is not False or runner.get("raw_feature_vectors_rendered") is not False or runner.get("raw_rows_rendered") is not False:
        errors.append("raw_or_weight_payload_rendered")
    if not isinstance(report.get("decision_gate", {}).get("checks"), dict):
        errors.append("missing_gate_checks")
    serialized = json.dumps(report, sort_keys=True).lower()
    for marker in ["prompt_text", ".safetensors", "validated sno", "production ready", "steering safe", "raw activations"]:
        if marker in serialized:
            errors.append(f"prohibited_marker:{marker}")
    return {
        "schema_version": "sno.tomographic_feature_mfkan_observer_validation.v0",
        "valid": not errors,
        "errors": sorted(set(errors)),
        "source_row_count": report.get("source_row_count"),
        "gate_passed": report.get("decision_gate", {}).get("passed"),
        "decision": report.get("decision_gate", {}).get("decision"),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run diagnostic additive-basis neural observer over cross-architecture tomographic feature rows.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--split-contract", required=True, type=Path)
    parser.add_argument("--baseline-report", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--hidden-units", type=int, default=24)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--weight-decay", type=float, default=0.001)
    parser.add_argument("--seed", default="tomographic_feature_mfkan_v0")
    args = parser.parse_args(argv)
    output = args.output.expanduser().resolve()
    assert_path_outside_repo(output, args.repo_root.resolve())
    report = build_feature_mfkan_observer(
        dataset=json.loads(args.dataset.read_text()),
        split_contract=json.loads(args.split_contract.read_text()),
        baseline_report=json.loads(args.baseline_report.read_text()),
        hidden_units=args.hidden_units,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        seed=args.seed,
    )
    validation = validate_feature_mfkan_observer(report)
    if not validation["valid"]:
        raise ValueError(f"invalid tomographic feature MFKAN observer: {validation['errors']}")
    write_json(output, report)
    print(json.dumps({"output": str(output), "validation": validation}, indent=2, sort_keys=True))


def validate_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate diagnostic tomographic feature MFKAN observer report.")
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args(argv)
    emit_validation_result(validate_feature_mfkan_observer(json.loads(args.report.read_text())))
