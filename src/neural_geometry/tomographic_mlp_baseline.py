from __future__ import annotations

import hashlib
from typing import Any

import torch

from neural_geometry.smoke_gpt2 import utc_timestamp
from neural_geometry.tomographic_mfkan_training_contract import (
    CONTRACT_SCHEMA_VERSION,
    validate_training_contract,
)
from neural_geometry.tomographic_mfkan_training_runner import (
    RUN_CLAIM_CLASSIFICATION,
    RUN_EVIDENCE_CLASS,
    RUN_SCHEMA_VERSION,
    _labels,
    _split_train_z1_test_z2,
    evaluate,
    feature_schema,
    validate_training_run,
    vectorize,
)
from neural_geometry.tomographic_surrogate_dataset import validate_surrogate_dataset


MLP_BASELINE_RUNNER_ID = "tomographic_mlp_baseline_v0"
MLP_BASELINE_BACKEND = "torch_silu_mlp_over_fourier_poly_basis"
MLP_BASELINE_ARCHITECTURE_KIND = "two_layer_silu_mlp_over_fourier_poly_basis_not_kan"


class TomographicMLPBaseline(torch.nn.Module):
    """Historical additive-basis MLP baseline retained only for explicit comparison."""

    def __init__(self, input_dimension: int, hidden_units: int) -> None:
        super().__init__()
        self.layers = torch.nn.Sequential(
            torch.nn.Linear(input_dimension, hidden_units),
            torch.nn.SiLU(),
            torch.nn.Linear(hidden_units, 1),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.layers(inputs).squeeze(-1)


def _seed(seed: str) -> int:
    return int(hashlib.sha256(seed.encode("utf-8")).hexdigest()[:8], 16)


def _train_mlp(
    train_vectors: list[list[float]],
    train_labels: list[float],
    *,
    hidden_units: int,
    epochs: int,
    learning_rate: float,
    weight_decay: float,
    seed: str,
) -> tuple[TomographicMLPBaseline, dict[str, Any]]:
    if not train_vectors:
        raise ValueError("cannot train tomographic MLP baseline with zero rows")
    torch.manual_seed(_seed(seed))
    model = TomographicMLPBaseline(len(train_vectors[0]), int(hidden_units))
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    criterion = torch.nn.BCEWithLogitsLoss()
    x_train = torch.tensor(train_vectors, dtype=torch.float32)
    y_train = torch.tensor(train_labels, dtype=torch.float32)
    first_loss: float | None = None
    last_loss: float | None = None
    for epoch in range(max(1, int(epochs))):
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(x_train), y_train)
        loss.backward()
        optimizer.step()
        value = float(loss.detach().cpu().item())
        if epoch == 0:
            first_loss = value
        last_loss = value
    return model, {
        "epochs_completed": max(1, int(epochs)),
        "first_loss": first_loss,
        "last_loss": last_loss,
        "loss_decreased": bool(
            last_loss is not None and first_loss is not None and last_loss <= first_loss
        ),
    }


def _predict_mlp(model: TomographicMLPBaseline, vectors: list[list[float]]) -> list[float]:
    if not vectors:
        return []
    with torch.no_grad():
        return torch.sigmoid(model(torch.tensor(vectors, dtype=torch.float32))).cpu().tolist()


def _run_mlp_split(
    split_id: str,
    train_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
    schema: dict[str, Any],
    *,
    hidden_units: int,
    epochs: int,
    learning_rate: float,
    weight_decay: float,
    seed: str,
) -> dict[str, Any]:
    train_vectors = [vectorize(row, schema) for row in train_rows]
    eval_vectors = [vectorize(row, schema) for row in eval_rows]
    model, training = _train_mlp(
        train_vectors,
        _labels(train_rows),
        hidden_units=hidden_units,
        epochs=epochs,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        seed=f"{seed}::{split_id}",
    )
    return {
        "split_id": split_id,
        "train_row_count": len(train_rows),
        "evaluation_row_count": len(eval_rows),
        "training": training,
        "train_evaluation": evaluate(train_rows, _predict_mlp(model, train_vectors)),
        "evaluation": evaluate(eval_rows, _predict_mlp(model, eval_vectors)),
    }


def _grouped_mlp_splits(
    rows: list[dict[str, Any]],
    field: str,
    schema: dict[str, Any],
    *,
    hidden_units: int,
    epochs: int,
    learning_rate: float,
    weight_decay: float,
    seed: str,
    limit: int = 6,
) -> list[dict[str, Any]]:
    reports: list[dict[str, Any]] = []
    for value in sorted({str(row.get(field)) for row in rows})[:limit]:
        train = [row for row in rows if str(row.get(field)) != value]
        test = [row for row in rows if str(row.get(field)) == value]
        if train and test:
            reports.append(
                _run_mlp_split(
                    f"holdout_{field}_{value}",
                    train,
                    test,
                    schema,
                    hidden_units=hidden_units,
                    epochs=epochs,
                    learning_rate=learning_rate,
                    weight_decay=weight_decay,
                    seed=seed,
                )
            )
    return reports


def build_mlp_baseline_run(
    *,
    dataset: dict[str, Any],
    contract: dict[str, Any],
    hidden_units: int = 16,
    epochs: int = 80,
    learning_rate: float = 0.01,
    weight_decay: float = 0.001,
    seed: str = "tomographic_mlp_baseline_v0",
) -> dict[str, Any]:
    """Build the fail-closed MLP/Fourier-poly baseline run on the tomographic rows."""

    validate_surrogate_dataset(dataset)
    validate_training_contract(contract)
    if contract.get("schema_version") != CONTRACT_SCHEMA_VERSION:
        raise ValueError("unsupported MFKAN training contract schema")
    rows = [row for row in dataset.get("rows", []) if isinstance(row, dict)]
    schema = feature_schema(rows)
    train_rows, eval_rows = _split_train_z1_test_z2(rows)
    primary = _run_mlp_split(
        "train_z1_test_z2",
        train_rows,
        eval_rows,
        schema,
        hidden_units=hidden_units,
        epochs=epochs,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        seed=seed,
    )
    model_splits = _grouped_mlp_splits(
        rows,
        "model_key",
        schema,
        hidden_units=hidden_units,
        epochs=max(1, epochs // 2),
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        seed=seed,
    )
    family_splits = _grouped_mlp_splits(
        rows,
        "panel_family",
        schema,
        hidden_units=hidden_units,
        epochs=max(1, epochs // 2),
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        seed=seed,
    )
    panel_splits = _grouped_mlp_splits(
        rows,
        "prompt_set_id",
        schema,
        hidden_units=hidden_units,
        epochs=max(1, epochs // 2),
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        seed=seed,
    )
    return {
        "schema_version": RUN_SCHEMA_VERSION,
        "created_at": utc_timestamp(),
        "evidence_class": RUN_EVIDENCE_CLASS,
        "claim_classification": RUN_CLAIM_CLASSIFICATION,
        "source_dataset_schema_version": dataset.get("schema_version"),
        "source_contract_schema_version": contract.get("schema_version"),
        "source_row_count": dataset.get("row_count"),
        "runner": {
            "runner_id": MLP_BASELINE_RUNNER_ID,
            "implementation_status": "diagnostic_training_runner",
            "backend": MLP_BASELINE_BACKEND,
            "architecture": {
                "architecture_kind": MLP_BASELINE_ARCHITECTURE_KIND,
                "basis": "fourier_polynomial_lift",
                "analytical_first_and_second_derivatives": False,
            },
            "hidden_units": int(hidden_units),
            "input_dimension": len(vectorize(rows[0], schema)) if rows else 0,
            "feature_schema": schema,
            "weights_rendered": False,
            "raw_feature_vectors_rendered": False,
            "raw_rows_rendered": False,
        },
        "training_parameters": {
            "epochs": epochs,
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "seed": seed,
        },
        "primary_split": primary,
        "grouped_split_reports": {
            "leave_one_model_out": model_splits,
            "leave_one_family_out": family_splits,
            "leave_one_prompt_panel_out_limited": panel_splits,
        },
        "baseline_reference": contract.get("baseline_summary"),
        "decision_boundary": {
            "status": "diagnostic_only",
            "minimum_acceptance_rule": "MLP/Fourier-poly baseline must pass the same metadata-only and grouped-split checks before comparison against B-spline MFKAN.",
        },
        "limitations": [
            "explicit historical MLP/Fourier-poly baseline; not the MFKAN candidate",
            "does not render model weights, raw rows, or raw feature vectors",
            "diagnostic only; does not validate SNO, topology recovery, arithmetic mechanisms, behavior alignment, steering, or production readiness",
        ],
    }


def validate_mlp_baseline_run(report: dict[str, Any]) -> dict[str, Any]:
    """Fail-closed validation for an explicit tomographic MLP baseline run."""

    base = validate_training_run(report)
    errors = list(base.get("errors", []))
    runner = report.get("runner") if isinstance(report.get("runner"), dict) else {}
    if runner.get("runner_id") != MLP_BASELINE_RUNNER_ID:
        errors.append("unexpected_runner_id")
    if runner.get("backend") != MLP_BASELINE_BACKEND:
        errors.append("unexpected_backend")
    architecture = runner.get("architecture") if isinstance(runner.get("architecture"), dict) else {}
    if architecture.get("architecture_kind") != MLP_BASELINE_ARCHITECTURE_KIND:
        errors.append("unexpected_architecture_kind")
    primary = report.get("primary_split") if isinstance(report.get("primary_split"), dict) else {}
    training = primary.get("training") if isinstance(primary.get("training"), dict) else {}
    if training.get("loss_decreased") is not True:
        errors.append("mlp_training_loss_not_decreased")
    grouped = report.get("grouped_split_reports") if isinstance(report.get("grouped_split_reports"), dict) else {}
    for split_name in ("leave_one_model_out", "leave_one_family_out", "leave_one_prompt_panel_out_limited"):
        if not isinstance(grouped.get(split_name), list) or not grouped.get(split_name):
            errors.append(f"missing_grouped_split:{split_name}")
    return {
        "schema_version": "sno.tomographic_mlp_baseline_validation.v0",
        "valid": not errors,
        "errors": sorted(set(errors)),
        "runner_id": runner.get("runner_id"),
        "source_row_count": report.get("source_row_count"),
        "primary_split_id": primary.get("split_id"),
    }
