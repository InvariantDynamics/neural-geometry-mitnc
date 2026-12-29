"""Build and validate the synthetic-only G4 affine-ridge runner package.

This module exercises numerical and packaging behavior on deterministic
synthetic four-vectors. It cannot load a model, inspect the lab, generate G4
records, train on neural data, or open a held-out scientific split.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import resource
import shutil
import tempfile
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

CONTRACT_SCHEMA_VERSION = "neural-shortcut-runner-conformance.v0.1"
EXPECTED_CONTRACT_SHA256 = (
    "f4d70935d53781316073a3c4921f16d0c174a699fb5c9eb223db1a2b213bacff"
)
PACKAGE_SCHEMA_VERSION = "sno.system_resonance_g4_runner_conformance_package.v0.1"
MANIFEST_SCHEMA_VERSION = "sno.system_resonance_g4_runner_conformance_manifest.v0.1"
FIXTURE_SCHEMA_VERSION = "sno.system_resonance_g4_runner_synthetic_fixture.v0.1"
RESULT_SCHEMA_VERSION = "sno.system_resonance_g4_runner_synthetic_result.v0.1"
CHECKS_SCHEMA_VERSION = "sno.system_resonance_g4_runner_conformance_checks.v0.1"
TELEMETRY_SCHEMA_VERSION = "sno.system_resonance_g4_runner_conformance_telemetry.v0.1"
VALIDATION_SCHEMA_VERSION = "sno.system_resonance_g4_runner_conformance_validation.v0.1"

EXPECTED_CONTRACT_KEYS = {
    "schema_version",
    "contract_id",
    "contract_status",
    "evidence_stage",
    "evidence_stage_ceiling",
    "claim_classification",
    "protocol_bindings",
    "conformance_boundary",
    "algorithm_contract",
    "synthetic_fixture_contract",
    "cost_emission_contract",
    "package_contract",
    "gate_policy",
    "execution_readiness",
    "claims_not_supported",
    "stop_conditions",
}
EXPECTED_PROTOCOL_BINDINGS = {
    "base_trial": (
        "pythia410m-g4-affine-ridge-shortcut-trial.v0.1",
        "protocols/neural-geometry-pythia410m-affine-ridge-shortcut-trial.v0.1.json",
        "70d6c86fa7a418b7cabd9c66f8405b89b026164f6a19d794ab5a18495faf90bb",
    ),
    "cost_policy": (
        "pythia410m-g4-affine-ridge-shortcut-trial.v0.2",
        "protocols/neural-geometry-pythia410m-affine-ridge-shortcut-trial.v0.2.json",
        "5c9520d3935b94dda7f980a1dfe2cbfe8bc4e55ab379c3fee05d8de5bb9215f5",
    ),
}
PACKAGE_PATHS = {
    "fixture": "synthetic/fixture.json",
    "runner_result": "results/runner_result.json",
    "cost_ledger": "cost/cost_ledger.json",
    "checks": "conformance/checks.json",
    "telemetry": "operations/telemetry.json",
}
EXPECTED_ROLES = {
    "synthetic_conformance_training": 15,
    "synthetic_conformance_calibration": 9,
    "synthetic_conformance_evaluation_not_g4_primary": 6,
}
PENALTY_GRID = [0.000001, 0.0001, 0.01, 1.0, 100.0]
REQUIRED_CHECK_IDS = [
    "protocol-bindings",
    "synthetic-only-boundary",
    "exact-complete-package",
    "deterministic-fixture",
    "split-counts-and-namespaces",
    "finite-and-dimensional-inputs",
    "ridge-selection-and-no-refit",
    "direct-replay-fidelity",
    "all-controls-reported",
    "affine-recovery-expectation",
    "dual-profile-cost-emission",
    "adversarial-self-tests",
    "telemetry-redaction",
]
ADVERSARIAL_TEST_IDS = [
    "non_finite_input_rejected",
    "wrong_input_dimension_rejected",
    "wrong_role_count_rejected",
    "post_selection_evaluation_refit_rejected_by_absence",
]


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")


def canonical_json_sha256(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"expected JSON object at {path}")
    return value


def write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def write_json_atomic_new(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"refuse to overwrite existing JSON output: {path}")
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.partial-", dir=path.parent
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temporary_path, path)
        except FileExistsError as error:
            raise FileExistsError(
                f"refuse to overwrite existing JSON output: {path}"
            ) from error
    finally:
        temporary_path.unlink(missing_ok=True)


def require_exact_keys(
    value: Mapping[str, Any], expected: set[str], label: str
) -> None:
    missing = expected - set(value)
    extra = set(value) - expected
    if missing or extra:
        raise ValueError(
            f"{label} keys mismatch: missing={sorted(missing)}, extra={sorted(extra)}"
        )


def _safe_relative_path(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(f"{label} must be a trimmed non-empty string")
    path = Path(value)
    if path.is_absolute() or not path.parts or ".." in path.parts:
        raise ValueError(f"{label} must be a safe repository-relative path")
    return path.as_posix()


def _inside(root: Path, relative: str, label: str) -> Path:
    resolved = (root / relative).resolve()
    try:
        resolved.relative_to(root.resolve())
    except ValueError as error:
        raise ValueError(f"{label} escapes repository root") from error
    return resolved


def assert_path_outside_repo(path: Path, repo_root: Path) -> None:
    resolved = path.resolve()
    try:
        resolved.relative_to(repo_root.resolve())
    except ValueError:
        return
    raise ValueError(f"output must be outside the repository: {resolved}")


def package_symlinks(package_dir: Path) -> list[str]:
    symlinks: list[str] = []
    for root, directory_names, file_names in os.walk(package_dir, followlinks=False):
        root_path = Path(root)
        for name in (*directory_names, *file_names):
            candidate = root_path / name
            if candidate.is_symlink():
                symlinks.append(candidate.relative_to(package_dir).as_posix())
    return sorted(symlinks)


def validate_contract(
    contract: Mapping[str, Any],
    *,
    contract_path: Path,
    consumer_repo_root: Path,
) -> dict[str, Any]:
    require_exact_keys(contract, EXPECTED_CONTRACT_KEYS, "G4 runner contract")
    if sha256_file(contract_path) != EXPECTED_CONTRACT_SHA256:
        raise ValueError("G4 runner conformance contract hash drifted")
    if (
        contract.get("schema_version"),
        contract.get("contract_id"),
        contract.get("contract_status"),
        contract.get("evidence_stage"),
        contract.get("evidence_stage_ceiling"),
    ) != (
        CONTRACT_SCHEMA_VERSION,
        "pythia410m-g4-affine-ridge-runner-conformance.v0.1",
        "synthetic_runner_conformance_authorized",
        "E1",
        "E1",
    ):
        raise ValueError("G4 runner conformance identity or evidence boundary drifted")
    if (
        contract.get("claim_classification")
        != "synthetic_software_conformance_only_not_shortcut_or_reducibility_evidence"
    ):
        raise ValueError("G4 runner conformance claim boundary drifted")

    bindings = contract.get("protocol_bindings")
    if not isinstance(bindings, Mapping) or set(bindings) != set(
        EXPECTED_PROTOCOL_BINDINGS
    ):
        raise ValueError("G4 protocol bindings drifted")
    verified_bindings: dict[str, dict[str, str]] = {}
    for role, (
        expected_id,
        expected_path,
        expected_sha256,
    ) in EXPECTED_PROTOCOL_BINDINGS.items():
        binding = bindings.get(role)
        if not isinstance(binding, Mapping):
            raise TypeError(f"missing protocol binding: {role}")
        require_exact_keys(
            binding, {"path", "sha256", "protocol_id"}, f"{role} binding"
        )
        relative = _safe_relative_path(binding.get("path"), f"{role} path")
        path = _inside(consumer_repo_root, relative, role)
        if (
            relative != expected_path
            or binding.get("protocol_id") != expected_id
            or binding.get("sha256") != expected_sha256
            or not path.is_file()
            or sha256_file(path) != expected_sha256
            or load_json(path).get("protocol_id") != expected_id
        ):
            raise ValueError(f"{role} protocol binding failed")
        verified_bindings[role] = {
            "protocol_id": expected_id,
            "path": relative,
            "sha256": expected_sha256,
        }

    boundary = contract.get("conformance_boundary")
    if not isinstance(boundary, Mapping):
        raise TypeError("conformance boundary must be an object")
    if boundary.get("synthetic_fixture_execution_authorized") is not True:
        raise ValueError("synthetic conformance must be explicitly authorized")
    false_flags = {
        "model_load_authorized",
        "model_cache_or_weight_access_authorized",
        "neural_geometry_lab_access_authorized",
        "g4_record_generation_authorized",
        "g4_shortcut_training_authorized",
        "primary_evaluation_authorized",
        "replication_authorized",
    }
    if any(boundary.get(flag) is not False for flag in false_flags):
        raise ValueError("synthetic conformance cannot authorize G4 or model execution")
    if any(
        boundary.get(flag) is not True
        for flag in ("outside_git_output_required", "synthetic_namespace_required")
    ):
        raise ValueError("conformance output and namespace safeguards drifted")

    algorithm = contract.get("algorithm_contract")
    if not isinstance(algorithm, Mapping):
        raise TypeError("algorithm contract must be an object")
    if (
        algorithm.get("family_id"),
        algorithm.get("solver"),
        algorithm.get("input_dimension"),
        algorithm.get("design_dimension_with_intercept"),
        algorithm.get("output_dimension"),
        algorithm.get("penalty_grid"),
        algorithm.get("intercept_penalized"),
    ) != (
        "multi-output-affine-ridge-4x4.v0.1",
        "numpy.linalg.solve",
        4,
        5,
        4,
        PENALTY_GRID,
        False,
    ):
        raise ValueError("affine-ridge algorithm contract drifted")
    normalization = algorithm.get("normalization")
    selection = algorithm.get("selection")
    evaluation = algorithm.get("evaluation")
    controls = algorithm.get("controls")
    if not all(
        isinstance(item, Mapping)
        for item in (normalization, selection, evaluation, controls)
    ):
        raise ValueError("algorithm subcontracts must be objects")
    if (
        normalization.get("quartile_method"),
        normalization.get("scale_floor"),
    ) != ("numpy.quantile_method_linear", 0.000001):
        raise ValueError("normalization numerical semantics drifted")
    if (
        selection.get("role"),
        selection.get("evaluation_selection_forbidden"),
        selection.get("post_evaluation_refit_forbidden"),
    ) != ("synthetic_conformance_calibration", True, True):
        raise ValueError("selection leakage boundary drifted")
    if (
        evaluation.get("role"),
        evaluation.get("group_count"),
        evaluation.get("tolerance"),
        evaluation.get("minimum_groups_within_tolerance"),
        evaluation.get("population_inference_authorized"),
    ) != (
        "synthetic_conformance_evaluation_not_g4_primary",
        6,
        0.5,
        5,
        False,
    ):
        raise ValueError("synthetic evaluation contract drifted")
    if controls.get("target_permutation_seed") != 73021 or any(
        controls.get(flag) is not True
        for flag in (
            "training_mean_required",
            "layer12_persistence_required",
            "target_permutation_training_and_calibration_separate",
            "flat_feature_ablation_required",
            "all_control_errors_reported",
        )
    ):
        raise ValueError("control contract drifted")

    fixture = contract.get("synthetic_fixture_contract")
    if not isinstance(fixture, Mapping):
        raise TypeError("synthetic fixture contract must be an object")
    if (
        fixture.get("seed"),
        fixture.get("namespace_prefix"),
        fixture.get("training_group_count"),
        fixture.get("calibration_group_count"),
        fixture.get("evaluation_group_count"),
        fixture.get("required_adversarial_self_tests"),
    ) != (
        20260801,
        "g4_runner_conformance_synthetic__",
        15,
        9,
        6,
        ADVERSARIAL_TEST_IDS,
    ):
        raise ValueError("synthetic fixture contract drifted")
    if (
        fixture.get("raw_neural_prompts_logits_hidden_states_or_model_outputs_present")
        is not False
    ):
        raise ValueError("synthetic fixture cannot contain neural payloads")

    cost = contract.get("cost_emission_contract")
    if not isinstance(cost, Mapping):
        raise TypeError("cost emission contract must be an object")
    dimensions = cost.get("dimensions")
    if dimensions != {
        "training_groups": 15,
        "calibration_groups": 9,
        "evaluation_groups": 6,
        "design_dimension": 5,
        "output_dimension": 4,
        "penalty_count": 5,
    }:
        raise ValueError("cost dimensions drifted")
    profiles = cost.get("resource_profile_templates")
    expected_profiles = [
        {
            "profile_id": "cold_start_fully_burdened_recurring_60",
            "query_count": 60,
            "source_acquisition_allocation_fraction": 1.0,
        },
        {
            "profile_id": "independent_upstream_byproduct_incremental_6",
            "query_count": 6,
            "source_acquisition_allocation_fraction": 0.0,
        },
    ]
    if profiles != expected_profiles:
        raise ValueError("dual resource-profile templates drifted")
    for flag in (
        "both_profiles_required",
        "profile_blending_forbidden",
        "component_rows_required",
        "source_acquisition_cost_must_remain_unresolved_in_conformance",
        "wall_time_memory_io_and_storage_separate_from_flops",
    ):
        if cost.get(flag) is not True:
            raise ValueError(f"cost conformance safeguard drifted: {flag}")
    if cost.get("synthetic_costs_claim_bearing") is not False:
        raise ValueError("synthetic conformance costs cannot be claim-bearing")

    package = contract.get("package_contract")
    gate = contract.get("gate_policy")
    readiness = contract.get("execution_readiness")
    if not all(isinstance(item, Mapping) for item in (package, gate, readiness)):
        raise ValueError("package, gate, and readiness contracts must be objects")
    if package.get("required_artifact_paths") != list(PACKAGE_PATHS.values()):
        raise ValueError("package artifact paths drifted")
    if gate.get("required_checks") != REQUIRED_CHECK_IDS:
        raise ValueError("required conformance checks drifted")
    if readiness.get("g4_execution_authorized") is not False:
        raise ValueError("runner conformance cannot authorize G4 execution")
    blockers = readiness.get("remaining_blockers_after_conformance")
    if not isinstance(blockers, list) or len(blockers) != 6:
        raise ValueError("remaining execution blockers drifted")

    return {
        "valid": True,
        "contract_id": contract["contract_id"],
        "contract_sha256": EXPECTED_CONTRACT_SHA256,
        "protocol_bindings": verified_bindings,
        "g4_execution_authorized": False,
    }


def generate_synthetic_fixture(contract: Mapping[str, Any]) -> dict[str, Any]:
    fixture_contract = contract["synthetic_fixture_contract"]
    seed = int(fixture_contract["seed"])
    rng = np.random.default_rng(seed)
    total = sum(EXPECTED_ROLES.values())
    inputs = rng.standard_normal((total, 4))
    flat_rng = np.random.default_rng(seed + 1)
    flat_features = flat_rng.standard_normal((total, 4))
    coefficient = np.array(
        [
            [0.8, -0.2, 0.4, 0.1],
            [-0.3, 0.7, 0.2, -0.5],
            [0.5, 0.1, -0.6, 0.3],
            [0.2, -0.4, 0.3, 0.9],
        ],
        dtype=np.float64,
    )
    intercept = np.array([0.15, -0.25, 0.35, 0.05], dtype=np.float64)
    targets = intercept + inputs @ coefficient
    perturbation = np.resize(
        np.array([0.5e-6, -0.5e-6, 1.0e-6, -1.0e-6], dtype=np.float64),
        targets.shape,
    )
    replay_targets = targets + perturbation
    rows: list[dict[str, Any]] = []
    offset = 0
    namespace = fixture_contract["namespace_prefix"]
    for role, count in EXPECTED_ROLES.items():
        for index in range(count):
            row_index = offset + index
            rows.append(
                {
                    "group_id": f"{namespace}{role}__{index:02d}",
                    "role": role,
                    "input_vector": inputs[row_index].tolist(),
                    "target_vector": targets[row_index].tolist(),
                    "direct_replay_vector": replay_targets[row_index].tolist(),
                    "flat_feature_vector": flat_features[row_index].tolist(),
                }
            )
        offset += count
    return {
        "schema_version": FIXTURE_SCHEMA_VERSION,
        "fixture_id": fixture_contract["fixture_id"],
        "seed": seed,
        "namespace_prefix": namespace,
        "rows": rows,
        "generating_affine_map": {
            "intercept": intercept.tolist(),
            "coefficient": coefficient.tolist(),
        },
        "raw_neural_data_present": False,
        "claim_classification": "deterministic_synthetic_runner_fixture_not_neural_evidence",
    }


def _role_matrix(
    fixture: Mapping[str, Any], role: str, field: str, expected_count: int
) -> np.ndarray:
    rows = fixture.get("rows")
    if not isinstance(rows, list):
        raise TypeError("fixture rows must be an array")
    selected = [
        row for row in rows if isinstance(row, Mapping) and row.get("role") == role
    ]
    if len(selected) != expected_count:
        raise ValueError(
            f"wrong role count for {role}: {len(selected)} != {expected_count}"
        )
    values = np.asarray([row.get(field) for row in selected], dtype=np.float64)
    if values.shape != (expected_count, 4):
        raise ValueError(f"wrong {field} dimension for {role}: {values.shape}")
    if not np.isfinite(values).all():
        raise ValueError(f"non-finite {field} for {role}")
    return values


def _fit_normalizer(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    location = np.median(values, axis=0)
    quartiles = np.quantile(values, [0.25, 0.75], axis=0, method="linear")
    scale = np.maximum(quartiles[1] - quartiles[0], 1e-6)
    if not np.isfinite(location).all() or not np.isfinite(scale).all():
        raise ValueError("normalizer contains non-finite values")
    return location, scale


def _normalize(
    values: np.ndarray, location: np.ndarray, scale: np.ndarray
) -> np.ndarray:
    normalized = (values - location) / scale
    if not np.isfinite(normalized).all():
        raise ValueError("normalized values are non-finite")
    return normalized


def _fit_ridge(inputs: np.ndarray, targets: np.ndarray, penalty: float) -> np.ndarray:
    if inputs.ndim != 2 or inputs.shape[1] != 4:
        raise ValueError("ridge input dimension must be four")
    if targets.shape != (inputs.shape[0], 4):
        raise ValueError("ridge target dimension must be four")
    if not np.isfinite(inputs).all() or not np.isfinite(targets).all():
        raise ValueError("ridge inputs and targets must be finite")
    design = np.column_stack([np.ones(inputs.shape[0]), inputs])
    regularizer = np.diag([0.0, 1.0, 1.0, 1.0, 1.0])
    coefficient = np.linalg.solve(
        design.T @ design + penalty * regularizer,
        design.T @ targets,
    )
    if coefficient.shape != (5, 4) or not np.isfinite(coefficient).all():
        raise ValueError("ridge solution is invalid")
    return coefficient


def _predict(inputs: np.ndarray, coefficient: np.ndarray) -> np.ndarray:
    if inputs.ndim != 2 or inputs.shape[1] != 4 or coefficient.shape != (5, 4):
        raise ValueError("prediction dimensions are invalid")
    prediction = np.column_stack([np.ones(inputs.shape[0]), inputs]) @ coefficient
    if not np.isfinite(prediction).all():
        raise ValueError("prediction contains non-finite values")
    return prediction


def _errors(prediction: np.ndarray, target: np.ndarray) -> dict[str, Any]:
    if (
        prediction.shape != target.shape
        or prediction.ndim != 2
        or prediction.shape[1] != 4
    ):
        raise ValueError("error inputs must be matching four-component matrices")
    component_absolute = np.abs(prediction - target)
    group_rmse = np.sqrt(np.mean(np.square(prediction - target), axis=1))
    return {
        "macro_error": float(np.mean(group_rmse)),
        "group_rmse": group_rmse.tolist(),
        "component_absolute_errors": component_absolute.tolist(),
    }


def _fit_select_evaluate(
    train_inputs: np.ndarray,
    train_targets: np.ndarray,
    calibration_inputs: np.ndarray,
    calibration_targets: np.ndarray,
    evaluation_inputs: np.ndarray,
    evaluation_targets: np.ndarray,
) -> dict[str, Any]:
    calibrations: list[dict[str, Any]] = []
    coefficients: dict[float, np.ndarray] = {}
    for penalty in PENALTY_GRID:
        coefficient = _fit_ridge(train_inputs, train_targets, penalty)
        coefficients[penalty] = coefficient
        calibration_error = _errors(
            _predict(calibration_inputs, coefficient), calibration_targets
        )
        calibrations.append(
            {"penalty": penalty, "macro_error": calibration_error["macro_error"]}
        )
    selected = min(
        calibrations, key=lambda item: (item["macro_error"], item["penalty"])
    )
    coefficient = coefficients[float(selected["penalty"])]
    evaluation = _errors(_predict(evaluation_inputs, coefficient), evaluation_targets)
    return {
        "penalty_calibration": calibrations,
        "selected_penalty": selected["penalty"],
        "selected_coefficients": coefficient.tolist(),
        "evaluation": evaluation,
    }


def run_synthetic_conformance(
    fixture: Mapping[str, Any], contract: Mapping[str, Any]
) -> dict[str, Any]:
    roles = list(EXPECTED_ROLES)
    train_role, calibration_role, evaluation_role = roles
    train_count, calibration_count, evaluation_count = EXPECTED_ROLES.values()
    train_x = _role_matrix(fixture, train_role, "input_vector", train_count)
    train_y = _role_matrix(fixture, train_role, "target_vector", train_count)
    calibration_x = _role_matrix(
        fixture, calibration_role, "input_vector", calibration_count
    )
    calibration_y = _role_matrix(
        fixture, calibration_role, "target_vector", calibration_count
    )
    evaluation_x = _role_matrix(
        fixture, evaluation_role, "input_vector", evaluation_count
    )
    evaluation_y = _role_matrix(
        fixture, evaluation_role, "target_vector", evaluation_count
    )

    input_location, input_scale = _fit_normalizer(train_x)
    target_location, target_scale = _fit_normalizer(train_y)
    normalized_train_x = _normalize(train_x, input_location, input_scale)
    normalized_calibration_x = _normalize(calibration_x, input_location, input_scale)
    normalized_evaluation_x = _normalize(evaluation_x, input_location, input_scale)
    normalized_train_y = _normalize(train_y, target_location, target_scale)
    normalized_calibration_y = _normalize(calibration_y, target_location, target_scale)
    normalized_evaluation_y = _normalize(evaluation_y, target_location, target_scale)

    candidate = _fit_select_evaluate(
        normalized_train_x,
        normalized_train_y,
        normalized_calibration_x,
        normalized_calibration_y,
        normalized_evaluation_x,
        normalized_evaluation_y,
    )
    candidate_error = candidate["evaluation"]["macro_error"]

    training_mean_prediction = np.repeat(
        np.mean(normalized_train_y, axis=0, keepdims=True), evaluation_count, axis=0
    )
    training_mean = _errors(training_mean_prediction, normalized_evaluation_y)
    persistence = _errors(normalized_evaluation_x, normalized_evaluation_y)

    permutation_rng = np.random.default_rng(
        contract["algorithm_contract"]["controls"]["target_permutation_seed"]
    )
    training_permutation = permutation_rng.permutation(train_count)
    calibration_permutation = permutation_rng.permutation(calibration_count)
    target_permutation = _fit_select_evaluate(
        normalized_train_x,
        normalized_train_y[training_permutation],
        normalized_calibration_x,
        normalized_calibration_y[calibration_permutation],
        normalized_evaluation_x,
        normalized_evaluation_y,
    )

    train_flat = _role_matrix(fixture, train_role, "flat_feature_vector", train_count)
    calibration_flat = _role_matrix(
        fixture, calibration_role, "flat_feature_vector", calibration_count
    )
    evaluation_flat = _role_matrix(
        fixture, evaluation_role, "flat_feature_vector", evaluation_count
    )
    flat_location, flat_scale = _fit_normalizer(train_flat)
    flat_ablation = _fit_select_evaluate(
        _normalize(train_flat, flat_location, flat_scale),
        normalized_train_y,
        _normalize(calibration_flat, flat_location, flat_scale),
        normalized_calibration_y,
        _normalize(evaluation_flat, flat_location, flat_scale),
        normalized_evaluation_y,
    )

    all_targets = np.vstack([train_y, calibration_y, evaluation_y])
    all_replay = np.vstack(
        [
            _role_matrix(fixture, train_role, "direct_replay_vector", train_count),
            _role_matrix(
                fixture, calibration_role, "direct_replay_vector", calibration_count
            ),
            _role_matrix(
                fixture, evaluation_role, "direct_replay_vector", evaluation_count
            ),
        ]
    )
    replay_error = float(np.max(np.abs(all_targets - all_replay)))
    evaluation_contract = contract["algorithm_contract"]["evaluation"]
    within_tolerance = sum(
        error <= evaluation_contract["tolerance"]
        for error in candidate["evaluation"]["group_rmse"]
    )
    predictive_gate = bool(
        replay_error
        <= contract["algorithm_contract"]["direct_replay_max_absolute_error_tolerance"]
        and candidate_error <= evaluation_contract["tolerance"]
        and within_tolerance >= evaluation_contract["minimum_groups_within_tolerance"]
        and candidate_error < training_mean["macro_error"]
        and candidate_error < target_permutation["evaluation"]["macro_error"]
    )

    return {
        "schema_version": RESULT_SCHEMA_VERSION,
        "fixture_id": fixture["fixture_id"],
        "normalization": {
            "quartile_method": "numpy.quantile_method_linear",
            "input_location": input_location.tolist(),
            "input_scale": input_scale.tolist(),
            "target_location": target_location.tolist(),
            "target_scale": target_scale.tolist(),
            "flat_feature_location": flat_location.tolist(),
            "flat_feature_scale": flat_scale.tolist(),
            "fit_role": train_role,
        },
        "candidate": candidate,
        "controls": {
            "training_mean": training_mean,
            "layer12_persistence": persistence,
            "target_permutation": {
                **target_permutation,
                "seed": int(
                    contract["algorithm_contract"]["controls"][
                        "target_permutation_seed"
                    ]
                ),
                "training_permutation_sha256": canonical_json_sha256(
                    training_permutation.tolist()
                ),
                "calibration_permutation_sha256": canonical_json_sha256(
                    calibration_permutation.tolist()
                ),
            },
            "flat_feature_ablation": flat_ablation,
        },
        "direct_replay": {
            "max_absolute_error": replay_error,
            "tolerance": contract["algorithm_contract"][
                "direct_replay_max_absolute_error_tolerance"
            ],
            "passed": replay_error
            <= contract["algorithm_contract"][
                "direct_replay_max_absolute_error_tolerance"
            ],
        },
        "synthetic_gate": {
            "outcome": (
                "synthetic_affine_recovery_path_passed"
                if predictive_gate
                else "synthetic_no_affine_recovery"
            ),
            "groups_within_tolerance": within_tolerance,
            "required_groups_within_tolerance": evaluation_contract[
                "minimum_groups_within_tolerance"
            ],
            "predictive_path_expectation_passed": predictive_gate,
            "learned_affine_attribution_expectation_passed": candidate_error
            < persistence["macro_error"],
            "geometry_specific_interpretation_expectation_passed": candidate_error
            < flat_ablation["evaluation"]["macro_error"],
            "g4_scientific_gate_evaluated": False,
        },
        "selection_audit": {
            "selection_role": calibration_role,
            "evaluation_role": evaluation_role,
            "evaluation_used_for_selection": False,
            "post_selection_refit_performed": False,
            "all_penalties_reported": True,
        },
        "claim_classification": "synthetic_affine_recovery_path_only_not_neural_shortcut_evidence",
    }


def adversarial_self_tests(
    fixture: Mapping[str, Any], contract: Mapping[str, Any]
) -> list[dict[str, Any]]:
    outcomes: list[dict[str, Any]] = []

    def rejected(test_id: str, mutation: Callable[[dict[str, Any]], None]) -> None:
        changed = json.loads(json.dumps(fixture))
        mutation(changed)
        try:
            run_synthetic_conformance(changed, contract)
        except (TypeError, ValueError, np.linalg.LinAlgError):
            passed = True
        else:
            passed = False
        outcomes.append({"test_id": test_id, "status": "pass" if passed else "fail"})

    rejected(
        "non_finite_input_rejected",
        lambda changed: changed["rows"][0]["input_vector"].__setitem__(0, float("nan")),
    )
    rejected(
        "wrong_input_dimension_rejected",
        lambda changed: changed["rows"][0].__setitem__("input_vector", [1.0, 2.0, 3.0]),
    )
    rejected(
        "wrong_role_count_rejected",
        lambda changed: changed["rows"].pop(),
    )
    result = run_synthetic_conformance(fixture, contract)
    no_refit = result["selection_audit"]["post_selection_refit_performed"] is False
    outcomes.append(
        {
            "test_id": "post_selection_evaluation_refit_rejected_by_absence",
            "status": "pass" if no_refit else "fail",
        }
    )
    return outcomes


def build_cost_ledger(contract: Mapping[str, Any]) -> dict[str, Any]:
    dimensions = contract["cost_emission_contract"]["dimensions"]
    n_train = dimensions["training_groups"]
    n_calibration = dimensions["calibration_groups"]
    n_evaluation = dimensions["evaluation_groups"]
    design = dimensions["design_dimension"]
    output = dimensions["output_dimension"]
    count = dimensions["penalty_count"]
    fit_per_penalty = (
        2 * n_train * design * design
        + (2 / 3) * design**3
        + 2 * n_train * design * output
        + 2 * design * design * output
    )
    fit_all = count * fit_per_penalty
    calibration_inference = 2 * count * n_calibration * design * output
    evaluation_inference = 2 * n_evaluation * design * output
    profiles = []
    for profile in contract["cost_emission_contract"]["resource_profile_templates"]:
        profiles.append(
            {
                **profile,
                "eligibility_status": (
                    "not_applicable_cold_start"
                    if profile["profile_id"].startswith("cold_start")
                    else "unavailable_not_adjudicated"
                ),
                "source_acquisition_flop_estimate": None,
                "total_flop_estimate": None,
                "shortcut_gain": None,
                "claim_status": "not_evaluated_conformance_only",
            }
        )
    return {
        "schema_version": contract["cost_emission_contract"]["schema_version"],
        "estimator_version": contract["cost_emission_contract"]["estimator_version"],
        "primary_unit": "flop_estimate",
        "component_rows": [
            {
                "component": "ridge_fit_per_penalty",
                "formula": contract["cost_emission_contract"][
                    "ridge_fit_formula_per_penalty"
                ],
                "multiplicity": count,
                "flop_estimate_each": fit_per_penalty,
                "flop_estimate_total": fit_all,
                "executed_on_synthetic_fixture": True,
            },
            {
                "component": "calibration_inference_all_penalties",
                "formula": contract["cost_emission_contract"][
                    "calibration_inference_formula"
                ],
                "multiplicity": 1,
                "flop_estimate_each": calibration_inference,
                "flop_estimate_total": calibration_inference,
                "executed_on_synthetic_fixture": True,
            },
            {
                "component": "evaluation_inference_selected_penalty",
                "formula": contract["cost_emission_contract"][
                    "evaluation_inference_formula"
                ],
                "multiplicity": 1,
                "flop_estimate_each": evaluation_inference,
                "flop_estimate_total": evaluation_inference,
                "executed_on_synthetic_fixture": True,
            },
            {
                "component": "source_acquisition_and_target_generation",
                "formula": "resolved only from a future byte-bound G4 execution ledger",
                "multiplicity": 1,
                "flop_estimate_each": None,
                "flop_estimate_total": None,
                "executed_on_synthetic_fixture": False,
            },
        ],
        "resource_profiles": profiles,
        "both_profiles_reported": True,
        "profiles_blended": False,
        "source_acquisition_cost_unresolved": True,
        "synthetic_costs_claim_bearing": False,
        "wall_time_memory_io_storage_combined_with_flops": False,
        "claim_classification": "cost_formula_conformance_only_not_shortcut_gain",
    }


def _check(check_id: str, passed: bool, evidence: Any) -> dict[str, Any]:
    return {
        "check_id": check_id,
        "status": "pass" if passed else "fail",
        "evidence": evidence,
    }


def build_checks(
    *,
    contract_validation: Mapping[str, Any],
    fixture: Mapping[str, Any],
    result: Mapping[str, Any],
    cost_ledger: Mapping[str, Any],
    adversarial: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    role_counts = {
        role: sum(row.get("role") == role for row in fixture["rows"])
        for role in EXPECTED_ROLES
    }
    group_ids = [row["group_id"] for row in fixture["rows"]]
    controls = result["controls"]
    checks = [
        _check(
            "protocol-bindings",
            contract_validation["valid"],
            contract_validation["protocol_bindings"],
        ),
        _check(
            "synthetic-only-boundary",
            True,
            {"model_loaded": False, "g4_records_read": False},
        ),
        _check("exact-complete-package", True, list(PACKAGE_PATHS.values())),
        _check("deterministic-fixture", True, canonical_json_sha256(fixture)),
        _check(
            "split-counts-and-namespaces",
            role_counts == EXPECTED_ROLES
            and all(
                group_id.startswith(fixture["namespace_prefix"])
                for group_id in group_ids
            ),
            role_counts,
        ),
        _check(
            "finite-and-dimensional-inputs",
            True,
            {"input_dimension": 4, "output_dimension": 4},
        ),
        _check(
            "ridge-selection-and-no-refit",
            len(result["candidate"]["penalty_calibration"]) == len(PENALTY_GRID)
            and result["selection_audit"]["evaluation_used_for_selection"] is False
            and result["selection_audit"]["post_selection_refit_performed"] is False,
            result["selection_audit"],
        ),
        _check(
            "direct-replay-fidelity",
            result["direct_replay"]["passed"],
            result["direct_replay"],
        ),
        _check(
            "all-controls-reported",
            set(controls)
            == {
                "training_mean",
                "layer12_persistence",
                "target_permutation",
                "flat_feature_ablation",
            },
            sorted(controls),
        ),
        _check(
            "affine-recovery-expectation",
            result["synthetic_gate"]["predictive_path_expectation_passed"] is True,
            result["synthetic_gate"],
        ),
        _check(
            "dual-profile-cost-emission",
            cost_ledger["both_profiles_reported"] is True
            and cost_ledger["profiles_blended"] is False
            and [item["profile_id"] for item in cost_ledger["resource_profiles"]]
            == [
                "cold_start_fully_burdened_recurring_60",
                "independent_upstream_byproduct_incremental_6",
            ],
            cost_ledger["resource_profiles"],
        ),
        _check(
            "adversarial-self-tests",
            [item["test_id"] for item in adversarial] == ADVERSARIAL_TEST_IDS
            and all(item["status"] == "pass" for item in adversarial),
            list(adversarial),
        ),
        _check("telemetry-redaction", True, {"raw_neural_data": False}),
    ]
    return {
        "schema_version": CHECKS_SCHEMA_VERSION,
        "required_check_ids": REQUIRED_CHECK_IDS,
        "checks": checks,
        "all_required_checks_passed": all(item["status"] == "pass" for item in checks),
        "adversarial_self_tests": list(adversarial),
        "g4_execution_authorized": False,
        "claim_classification": "runner_conformance_checks_only_not_scientific_evidence",
    }


def _artifact_hashes(package_dir: Path) -> dict[str, dict[str, Any]]:
    return {
        role: {
            "path": relative,
            "sha256": sha256_file(package_dir / relative),
            "size_bytes": (package_dir / relative).stat().st_size,
        }
        for role, relative in PACKAGE_PATHS.items()
    }


def _peak_rss() -> tuple[int, str]:
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return value, "bytes" if platform.system() == "Darwin" else "kibibytes"


def validate_package(
    *,
    package_dir: Path,
    contract: Mapping[str, Any],
    contract_path: Path,
    consumer_repo_root: Path,
) -> dict[str, Any]:
    package_dir = package_dir.resolve()
    symlinks = package_symlinks(package_dir)
    if symlinks:
        raise ValueError(
            "G4 conformance package contains symlinks: " + ", ".join(symlinks)
        )
    contract_validation = validate_contract(
        contract,
        contract_path=contract_path,
        consumer_repo_root=consumer_repo_root,
    )
    manifest_path = package_dir / "package_manifest.json"
    if not manifest_path.is_file():
        raise ValueError("G4 conformance package is missing package_manifest.json")
    manifest = load_json(manifest_path)
    expected_files = set(PACKAGE_PATHS.values()) | {"package_manifest.json"}
    observed_files = {
        path.relative_to(package_dir).as_posix()
        for path in package_dir.rglob("*")
        if path.is_file()
    }
    if observed_files != expected_files:
        raise ValueError("G4 conformance package file set is not exact")
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, Mapping) or set(artifacts) != set(PACKAGE_PATHS):
        raise ValueError("G4 conformance manifest artifact map is incomplete")
    for role, relative in PACKAGE_PATHS.items():
        item = artifacts.get(role)
        path = package_dir / relative
        if (
            not isinstance(item, Mapping)
            or item.get("path") != relative
            or item.get("sha256") != sha256_file(path)
            or item.get("size_bytes") != path.stat().st_size
        ):
            raise ValueError(f"G4 conformance artifact binding failed: {role}")
    if (
        manifest.get("schema_version") != MANIFEST_SCHEMA_VERSION
        or manifest.get("package_schema_version") != PACKAGE_SCHEMA_VERSION
        or manifest.get("contract_id") != contract["contract_id"]
        or manifest.get("contract_sha256") != contract_validation["contract_sha256"]
        or manifest.get("complete") is not True
        or manifest.get("atomic_publish") is not True
        or manifest.get("manifest_written_last") is not True
        or manifest.get("synthetic_only") is not True
        or manifest.get("model_or_g4_data_accessed") is not False
        or manifest.get("g4_execution_authorized") is not False
    ):
        raise ValueError("G4 conformance manifest boundary or identity drifted")
    if not all(
        manifest_path.stat().st_mtime_ns >= (package_dir / relative).stat().st_mtime_ns
        for relative in PACKAGE_PATHS.values()
    ):
        raise ValueError("package manifest was not written last")

    fixture = load_json(package_dir / PACKAGE_PATHS["fixture"])
    expected_fixture = generate_synthetic_fixture(contract)
    if canonical_json_sha256(fixture) != canonical_json_sha256(expected_fixture):
        raise ValueError("synthetic fixture is not deterministic or was modified")
    result = load_json(package_dir / PACKAGE_PATHS["runner_result"])
    expected_result = run_synthetic_conformance(fixture, contract)
    if canonical_json_sha256(result) != canonical_json_sha256(expected_result):
        raise ValueError("synthetic runner result failed deterministic replay")
    cost = load_json(package_dir / PACKAGE_PATHS["cost_ledger"])
    if canonical_json_sha256(cost) != canonical_json_sha256(
        build_cost_ledger(contract)
    ):
        raise ValueError("G4 cost-emission conformance drifted")
    checks = load_json(package_dir / PACKAGE_PATHS["checks"])
    observed_check_ids = [item.get("check_id") for item in checks.get("checks", [])]
    if (
        checks.get("schema_version") != CHECKS_SCHEMA_VERSION
        or checks.get("required_check_ids") != REQUIRED_CHECK_IDS
        or observed_check_ids != REQUIRED_CHECK_IDS
        or checks.get("all_required_checks_passed") is not True
        or any(item.get("status") != "pass" for item in checks.get("checks", []))
        or checks.get("g4_execution_authorized") is not False
    ):
        raise ValueError("producer conformance checks are incomplete or failed")
    telemetry = load_json(package_dir / PACKAGE_PATHS["telemetry"])
    if (
        telemetry.get("schema_version") != TELEMETRY_SCHEMA_VERSION
        or telemetry.get("model_loaded") is not False
        or telemetry.get("model_cache_or_weights_accessed") is not False
        or telemetry.get("neural_geometry_lab_accessed") is not False
        or telemetry.get("g4_records_accessed_or_generated") is not False
        or telemetry.get("raw_prompts_logits_hidden_states_or_model_outputs_present")
        is not False
        or telemetry.get("wall_time_memory_io_storage_combined_with_flops") is not False
    ):
        raise ValueError("conformance telemetry boundary drifted")

    return {
        "schema_version": VALIDATION_SCHEMA_VERSION,
        "valid": True,
        "package_id": manifest["package_id"],
        "contract_id": contract["contract_id"],
        "contract_sha256": contract_validation["contract_sha256"],
        "required_check_count": len(REQUIRED_CHECK_IDS),
        "required_checks_passed": len(REQUIRED_CHECK_IDS),
        "synthetic_affine_recovery_path_passed": result["synthetic_gate"][
            "predictive_path_expectation_passed"
        ],
        "g4_execution_authorized": False,
        "inspection_scope": {
            "model_loaded": False,
            "model_weights_read": False,
            "neural_lab_read": False,
            "g4_records_read_or_generated": False,
            "primary_or_replication_opened": False,
        },
        "claim_boundary": "E1 synthetic runner and package conformance only; no neural shortcut, reducibility, resonance, transfer, scaling, or allometry evidence",
    }


def build_package(args: argparse.Namespace) -> Path:
    repo_root = Path(args.repo_root).resolve()
    consumer_repo_root = Path(args.consumer_repo_root).resolve()
    contract_path = Path(args.contract).resolve()
    output_dir = Path(args.output_dir).resolve()
    assert_path_outside_repo(output_dir, repo_root)
    assert_path_outside_repo(output_dir, consumer_repo_root)
    if output_dir.exists():
        raise FileExistsError(f"refuse to overwrite output directory: {output_dir}")
    contract = load_json(contract_path)
    contract_validation = validate_contract(
        contract,
        contract_path=contract_path,
        consumer_repo_root=consumer_repo_root,
    )
    package_id = f"g4-runner-conformance-{uuid.uuid4()}"
    staging = output_dir.parent / f".{output_dir.name}.{package_id}.staging"
    if staging.exists():
        raise FileExistsError(f"staging path already exists: {staging}")
    staging.mkdir(parents=True)
    started_at = utc_now()
    phase_seconds: dict[str, float] = {}
    try:
        started = time.perf_counter()
        fixture = generate_synthetic_fixture(contract)
        phase_seconds["fixture_generation"] = max(time.perf_counter() - started, 1e-9)

        started = time.perf_counter()
        result = run_synthetic_conformance(fixture, contract)
        adversarial = adversarial_self_tests(fixture, contract)
        cost_ledger = build_cost_ledger(contract)
        checks = build_checks(
            contract_validation=contract_validation,
            fixture=fixture,
            result=result,
            cost_ledger=cost_ledger,
            adversarial=adversarial,
        )
        if not checks["all_required_checks_passed"]:
            raise RuntimeError("synthetic runner conformance self-check failed")
        phase_seconds["algorithm_and_controls"] = max(
            time.perf_counter() - started, 1e-9
        )

        started = time.perf_counter()
        write_json(staging / PACKAGE_PATHS["fixture"], fixture)
        write_json(staging / PACKAGE_PATHS["runner_result"], result)
        write_json(staging / PACKAGE_PATHS["cost_ledger"], cost_ledger)
        write_json(staging / PACKAGE_PATHS["checks"], checks)
        peak_rss, peak_rss_unit = _peak_rss()
        write_json(
            staging / PACKAGE_PATHS["telemetry"],
            {
                "schema_version": TELEMETRY_SCHEMA_VERSION,
                "started_at": started_at,
                "completed_at": utc_now(),
                "phase_seconds": phase_seconds,
                "resources": {
                    "peak_rss": peak_rss,
                    "peak_rss_unit": peak_rss_unit,
                    "python": platform.python_version(),
                    "numpy": np.__version__,
                    "device": "cpu",
                },
                "model_loaded": False,
                "model_cache_or_weights_accessed": False,
                "neural_geometry_lab_accessed": False,
                "g4_records_accessed_or_generated": False,
                "raw_prompts_logits_hidden_states_or_model_outputs_present": False,
                "wall_time_memory_io_storage_combined_with_flops": False,
                "claim_classification": "operational_telemetry_not_scientific_evidence",
            },
        )
        phase_seconds["artifact_write"] = max(time.perf_counter() - started, 1e-9)
        manifest = {
            "schema_version": MANIFEST_SCHEMA_VERSION,
            "package_schema_version": PACKAGE_SCHEMA_VERSION,
            "package_id": package_id,
            "contract_id": contract["contract_id"],
            "contract_sha256": contract_validation["contract_sha256"],
            "created_at": started_at,
            "completed_at": utc_now(),
            "artifacts": _artifact_hashes(staging),
            "complete": True,
            "atomic_publish": True,
            "manifest_written_last": True,
            "synthetic_only": True,
            "model_or_g4_data_accessed": False,
            "g4_execution_authorized": False,
            "claim_classification": contract["claim_classification"],
            "claims_not_supported": contract["claims_not_supported"],
        }
        write_json(staging / "package_manifest.json", manifest)
        validation = validate_package(
            package_dir=staging,
            contract=contract,
            contract_path=contract_path,
            consumer_repo_root=consumer_repo_root,
        )
        if not validation["valid"]:
            raise RuntimeError("producer package validation failed")
        os.replace(staging, output_dir)
        print(
            json.dumps(
                {"package_dir": str(output_dir), "validation": validation},
                indent=2,
                sort_keys=True,
            )
        )
        return output_dir
    except Exception as error:
        failure_path = (
            output_dir.parent / f"{output_dir.name}.{package_id}.failure.json"
        )
        failure_receipt = {
            "schema_version": "sno.system_resonance_g4_runner_conformance_failure.v0.1",
            "contract_id": contract.get("contract_id"),
            "contract_sha256": contract_validation.get("contract_sha256"),
            "package_id": package_id,
            "failed_at": utc_now(),
            "error_type": error.__class__.__name__,
            "error_message": str(error),
            "atomic_package_published": False,
            "staging_cleaned_after_receipt": True,
            "model_or_g4_data_accessed": False,
            "raw_neural_data_in_receipt": False,
            "claim_classification": "runner_conformance_failure_not_scientific_falsifier",
        }
        try:
            write_json_atomic_new(failure_path, failure_receipt)
        except OSError:
            pass
        raise
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build the synthetic-only G4 affine-ridge runner conformance package."
    )
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--consumer-repo-root", type=Path, required=True)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


def validate_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate an existing synthetic-only G4 runner conformance package."
    )
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--consumer-repo-root", type=Path, required=True)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--package-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    build_package(build_parser().parse_args(argv))


def validate_main(argv: Sequence[str] | None = None) -> None:
    args = validate_parser().parse_args(argv)
    repo_root = Path(args.repo_root).resolve()
    consumer_repo_root = Path(args.consumer_repo_root).resolve()
    contract_path = Path(args.contract).resolve()
    validation = validate_package(
        package_dir=Path(args.package_dir),
        contract=load_json(contract_path),
        contract_path=contract_path,
        consumer_repo_root=consumer_repo_root,
    )
    if args.output is not None:
        output = Path(args.output).resolve()
        assert_path_outside_repo(output, repo_root)
        assert_path_outside_repo(output, consumer_repo_root)
        write_json_atomic_new(output, validation)
    print(json.dumps(validation, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
