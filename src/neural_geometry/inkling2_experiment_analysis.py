"""Pure-numpy G4/G5 analysis for the Inkling-2-Mini formal-v1 experiment.

This module implements the nominal G4-style affine-ridge shortcut fit and the
G5-style fixed-map localization evaluation on precomputed formal-v1 metric
vectors. It imports no MLX, Torch, or oMLX and reads no model weights.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Mapping, Sequence

import numpy as np

from neural_geometry.inkling2_observer import FORMAL_V1_METRIC_NAMES


PENALTY_GRID = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)
MACRO_ERROR_TOLERANCE = 0.5
MINIMUM_GROUPS_WITHIN_TOLERANCE = 4
CLAIM_BEARING_GROUP_COUNT = 6
STRUCTURED_PRIMARY_GROUP_COUNT = 3
CONTROL_PRIMARY_GROUP_COUNT = 3
SCALE_FLOOR = 1e-6
PERMUTATION_DRAWS = 1000
PERMUTATION_SEED = 73021
PERMUTATION_ALPHA = 0.05
MAX_CONDITION_NUMBER = 1e4
MIN_FEATURE_STD = 1e-9
MAX_ABS_CORRELATION = 0.999999
MIN_PRIMARY_STRUCTURED_FRACTION = 0.5
FLAT_FEATURE_NAMES = ("mean_norm", "std_norm", "eff_rank", "centroid_cos")
ACTIVE_PARAMETER_COUNT = 3_400_000_000
QUERY_COUNT = 60
COST_PROFILE_ID = "inkling2_oq4e_active_parameter_recurring_60_v1"

REQUIRED_CONTROLS = (
    "same_cell_source_persistence",
    "inkling2_training_mean",
    "coupled_family_block_permutation_B1000_seed_73021",
    "flat_feature_ablation",
)


def canonical_json_sha256(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def canonical_text_sha256(text: str) -> str:
    normalized = " ".join(text.strip().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def canonical_prompt_sequence_sha256(
    prompts: Sequence[Mapping[str, Any]], *, index_field: str | None = None
) -> str:
    rows: list[dict[str, Any]] = []
    for item in prompts:
        entry: dict[str, Any] = {"text_sha256": canonical_text_sha256(str(item["text"]))}
        if index_field is not None and index_field in item:
            entry["structure_index"] = item[index_field]
        rows.append(entry)
    return canonical_json_sha256(rows)


def fit_normalizer(
    matrix: np.ndarray, *, scale_floor: float = SCALE_FLOOR
) -> tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(matrix, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2:
        raise ValueError("normalizer requires a 2D matrix with at least two rows")
    if not np.isfinite(arr).all():
        raise ValueError("normalizer matrix contains non-finite values")
    location = np.quantile(arr, 0.5, axis=0, method="linear")
    iqr = np.quantile(arr, 0.75, axis=0, method="linear") - np.quantile(
        arr, 0.25, axis=0, method="linear"
    )
    return location, np.maximum(iqr, float(scale_floor))


def fit_ridge_matrix(
    train_x: np.ndarray, train_y: np.ndarray, penalty: float
) -> np.ndarray:
    """Return a 5x4 coefficient matrix ``[intercept; weights]`` with unpenalized intercept."""
    x = np.asarray(train_x, dtype=np.float64)
    y = np.asarray(train_y, dtype=np.float64)
    if x.ndim != 2 or y.ndim != 2 or x.shape[0] != y.shape[0]:
        raise ValueError("ridge inputs must be aligned 2D matrices")
    n_samples, n_features = x.shape
    design = np.hstack([x, np.ones((n_samples, 1), dtype=np.float64)])
    reg = np.eye(n_features + 1, dtype=np.float64) * float(penalty)
    reg[-1, -1] = 0.0
    weights = np.linalg.solve(design.T @ design + reg, design.T @ y)
    return np.vstack([weights[-1, :][None, :], weights[:-1, :]])


def normalized_prediction(
    values: np.ndarray, *, coefficients: np.ndarray
) -> np.ndarray:
    matrix = np.asarray(values, dtype=np.float64)
    coefficient = np.asarray(coefficients, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] != 4:
        raise ValueError("normalized inputs must be n-by-4")
    if coefficient.shape != (5, 4) or not np.isfinite(coefficient).all():
        raise ValueError("coefficient matrix must be finite 5-by-4")
    return np.column_stack([np.ones(matrix.shape[0]), matrix]) @ coefficient


def group_errors(prediction: np.ndarray, target: np.ndarray) -> dict[str, Any]:
    pred = np.asarray(prediction, dtype=np.float64)
    tgt = np.asarray(target, dtype=np.float64)
    if pred.shape != tgt.shape or pred.ndim != 2 or pred.shape[1] != 4:
        raise ValueError("error inputs must be matching four-component matrices")
    per_group = np.sqrt(np.mean((pred - tgt) ** 2, axis=1))
    return {
        "group_rmse": [float(value) for value in per_group],
        "macro_error": float(np.mean(per_group)),
        "max_group_error": float(np.max(per_group)),
    }


def assert_nondegenerate_matrix(
    matrix: np.ndarray,
    *,
    label: str,
    column_names: Sequence[str] | None = None,
    min_std: float = MIN_FEATURE_STD,
    max_abs_correlation: float = MAX_ABS_CORRELATION,
    max_condition_number: float = MAX_CONDITION_NUMBER,
) -> dict[str, Any]:
    arr = np.asarray(matrix, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 1:
        raise ValueError(f"{label} must be a 2D array with at least 2 rows and 1 column")
    if not np.isfinite(arr).all():
        raise ValueError(f"{label} contains non-finite values")
    names = (
        list(column_names)
        if column_names is not None
        else [f"col_{i}" for i in range(arr.shape[1])]
    )
    if len(names) != arr.shape[1]:
        raise ValueError(f"{label} column_names length mismatch")
    stds = np.std(arr, axis=0, ddof=0)
    constant_cols = [names[i] for i, value in enumerate(stds) if float(value) <= min_std]
    if constant_cols:
        raise ValueError(f"{label} has constant/degenerate columns: {constant_cols}")
    duplicate_pairs: list[tuple[str, str]] = []
    collinear_pairs: list[tuple[str, str, float]] = []
    if arr.shape[1] >= 2:
        standardized = (arr - np.mean(arr, axis=0, keepdims=True)) / stds[None, :]
        corr = (standardized.T @ standardized) / float(arr.shape[0])
        for i in range(arr.shape[1]):
            for j in range(i + 1, arr.shape[1]):
                if np.allclose(arr[:, i], arr[:, j], rtol=1e-12, atol=1e-12):
                    duplicate_pairs.append((names[i], names[j]))
                abs_r = abs(float(corr[i, j]))
                if abs_r >= max_abs_correlation:
                    collinear_pairs.append((names[i], names[j], abs_r))
        if duplicate_pairs:
            raise ValueError(f"{label} has duplicate columns: {duplicate_pairs}")
        if collinear_pairs:
            raise ValueError(f"{label} has near-collinear columns: {collinear_pairs}")
        singular_values = np.linalg.svd(standardized, compute_uv=False)
        cond = float(singular_values[0] / max(singular_values[-1], 1e-15))
        rank = int(np.sum(singular_values > 1e-10 * singular_values[0]))
        if rank < arr.shape[1] or cond > max_condition_number:
            raise ValueError(
                f"{label} is rank-deficient or ill-conditioned (rank={rank}/{arr.shape[1]}, cond={cond:.2e})"
            )
    else:
        cond = 1.0
        rank = 1
    return {
        "label": label,
        "rows": int(arr.shape[0]),
        "columns": int(arr.shape[1]),
        "rank": rank,
        "condition_number": cond,
        "std": [float(value) for value in stds],
    }


def assert_prompt_uniqueness(
    groups: Sequence[Mapping[str, Any]],
    *,
    min_primary_structured_fraction: float = MIN_PRIMARY_STRUCTURED_FRACTION,
) -> dict[str, Any]:
    if not groups:
        raise ValueError("groups must be non-empty")
    seen_sequences: dict[str, str] = {}
    text_hash_to_roles: dict[str, set[str]] = {}
    role_counts: dict[str, int] = {}
    primary_total = 0
    primary_structured = 0
    for item in groups:
        group_id = str(item.get("group_id", "")).strip()
        role = str(item.get("role", "")).strip()
        seq_hash = str(item.get("prompt_sequence_sha256", "")).strip()
        text_hashes = item.get("prompt_text_sha256s")
        is_control = item.get("is_negative_control")
        if (
            not group_id
            or not role
            or not seq_hash
            or not isinstance(text_hashes, Sequence)
            or isinstance(text_hashes, (str, bytes))
            or not text_hashes
        ):
            raise ValueError(f"group {group_id!r} missing prompt uniqueness provenance")
        if not isinstance(is_control, bool):
            raise ValueError(f"group {group_id!r} must declare boolean is_negative_control")
        if seq_hash in seen_sequences:
            raise ValueError(
                f"duplicate prompt sequence detected between {seen_sequences[seq_hash]!r} and {group_id!r}"
            )
        seen_sequences[seq_hash] = group_id
        role_counts[role] = role_counts.get(role, 0) + 1
        if role == "primary_evaluation":
            primary_total += 1
            if not is_control:
                primary_structured += 1
        for value in text_hashes:
            text_hash_to_roles.setdefault(str(value), set()).add(role)
    leaks = {
        value: sorted(roles)
        for value, roles in text_hash_to_roles.items()
        if len(roles) > 1
    }
    if leaks:
        raise ValueError(
            f"cross-split prompt-text leakage detected across {len(leaks)} prompt texts"
        )
    structured_fraction = (
        primary_structured / primary_total if primary_total else 0.0
    )
    if primary_total and structured_fraction < min_primary_structured_fraction:
        raise ValueError(
            f"primary_evaluation structured fraction {structured_fraction:.3f} is below minimum"
        )
    return {
        "valid": True,
        "group_count": len(groups),
        "unique_prompt_text_count": len(text_hash_to_roles),
        "role_counts": role_counts,
        "primary_structured_fraction": structured_fraction,
    }


def select_and_evaluate(
    train_x: np.ndarray,
    train_y: np.ndarray,
    cal_x: np.ndarray,
    cal_y: np.ndarray,
    primary_x: np.ndarray,
    primary_y: np.ndarray,
    *,
    penalties: Sequence[float] = PENALTY_GRID,
) -> dict[str, Any]:
    best_penalty = float(penalties[0])
    best_calibration = math.inf
    best_coefficients: np.ndarray | None = None
    best_calibration_error: dict[str, Any] | None = None
    for penalty in penalties:
        coefficients = fit_ridge_matrix(train_x, train_y, float(penalty))
        calibration = group_errors(
            normalized_prediction(cal_x, coefficients=coefficients), cal_y
        )
        if calibration["macro_error"] < best_calibration:
            best_calibration = float(calibration["macro_error"])
            best_penalty = float(penalty)
            best_coefficients = coefficients
            best_calibration_error = calibration
    assert best_coefficients is not None and best_calibration_error is not None
    evaluation = group_errors(
        normalized_prediction(primary_x, coefficients=best_coefficients), primary_y
    )
    return {
        "selected_penalty": best_penalty,
        "calibration_macro_error": best_calibration,
        "calibration": best_calibration_error,
        "coefficients": [[float(v) for v in row] for row in best_coefficients],
        "evaluation": evaluation,
    }


def permutation_null_distribution(
    train_x: np.ndarray,
    train_y: np.ndarray,
    cal_x: np.ndarray,
    cal_y: np.ndarray,
    primary_x: np.ndarray,
    primary_y: np.ndarray,
    *,
    observed_macro_error: float,
    n_draws: int = PERMUTATION_DRAWS,
    seed: int = PERMUTATION_SEED,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    null_errors = np.empty(n_draws, dtype=np.float64)
    for draw in range(n_draws):
        train_order = rng.permutation(train_y.shape[0])
        cal_order = rng.permutation(cal_y.shape[0])
        result = select_and_evaluate(
            train_x,
            train_y[train_order],
            cal_x,
            cal_y[cal_order],
            primary_x,
            primary_y,
        )
        null_errors[draw] = float(result["evaluation"]["macro_error"])
    p_value = float((np.sum(null_errors <= observed_macro_error) + 1) / (n_draws + 1))
    return {
        "n_draws": int(n_draws),
        "seed": int(seed),
        "mean_macro_error": float(np.mean(null_errors)),
        "std_macro_error": float(np.std(null_errors, ddof=1)),
        "p05_macro_error": float(np.quantile(null_errors, 0.05)),
        "p50_macro_error": float(np.quantile(null_errors, 0.50)),
        "empirical_p_value": p_value,
    }


def _block_order(
    family_ids: Sequence[str], rng: np.random.Generator
) -> list[int]:
    """Return row indices with whole family blocks permuted."""
    blocks: dict[str, list[int]] = {}
    for index, family in enumerate(family_ids):
        blocks.setdefault(str(family), []).append(index)
    ordered = sorted(blocks)
    permutation = rng.permutation(len(ordered))
    return [
        row
        for position in permutation
        for row in blocks[ordered[int(position)]]
    ]


def coupled_family_block_permutation_null(
    train_x: np.ndarray,
    train_y: np.ndarray,
    cal_x: np.ndarray,
    cal_y: np.ndarray,
    primary_x: np.ndarray,
    primary_y: np.ndarray,
    *,
    train_family_ids: Sequence[str],
    cal_family_ids: Sequence[str],
    observed_macro_error: float,
    n_draws: int = PERMUTATION_DRAWS,
    seed: int = PERMUTATION_SEED,
) -> dict[str, Any]:
    if len(train_family_ids) != train_x.shape[0] or len(cal_family_ids) != cal_x.shape[0]:
        raise ValueError("family id lengths must match the split matrices")
    rng = np.random.default_rng(seed)
    null_errors = np.empty(n_draws, dtype=np.float64)
    train_blocks = len(set(str(v) for v in train_family_ids))
    cal_blocks = len(set(str(v) for v in cal_family_ids))
    for draw in range(n_draws):
        # Permute whole family blocks of target rows while holding the input
        # rows fixed, so the x-y coupling within each family is preserved but
        # the family-to-target correspondence is broken.
        train_rows = _block_order(train_family_ids, rng)
        cal_rows = _block_order(cal_family_ids, rng)
        result = select_and_evaluate(
            train_x,
            train_y[train_rows],
            cal_x,
            cal_y[cal_rows],
            primary_x,
            primary_y,
        )
        null_errors[draw] = float(result["evaluation"]["macro_error"])
    p_value = float((np.sum(null_errors <= observed_macro_error) + 1) / (n_draws + 1))
    return {
        "method": "coupled_family_block_permutation",
        "train_family_block_count": train_blocks,
        "calibration_family_block_count": cal_blocks,
        "n_draws": int(n_draws),
        "seed": int(seed),
        "mean_macro_error": float(np.mean(null_errors)),
        "std_macro_error": float(np.std(null_errors, ddof=1)),
        "p05_macro_error": float(np.quantile(null_errors, 0.05)),
        "p50_macro_error": float(np.quantile(null_errors, 0.50)),
        "empirical_p_value": p_value,
    }


def compute_flat_features(unit_states: np.ndarray) -> list[float]:
    """Return ``[mean_norm, std_norm, eff_rank, centroid_cos]`` for unit states."""
    states = np.asarray(unit_states, dtype=np.float64)
    if states.ndim != 2 or states.shape[0] < 2:
        raise ValueError("flat features require at least two unit states")
    if not np.isfinite(states).all():
        raise ValueError("unit states contain non-finite values")
    norms = np.linalg.norm(states, axis=1)
    mean_norm = float(np.mean(norms))
    std_norm = float(np.std(norms, ddof=0))
    centered = states - states.mean(axis=0, keepdims=True)
    singular = np.linalg.svd(centered, compute_uv=False)
    energy = singular**2
    total = float(energy.sum())
    if total <= 0.0:
        eff_rank = 0.0
    else:
        probabilities = energy / total
        probabilities = probabilities[probabilities > 0.0]
        eff_rank = float(np.exp(-np.sum(probabilities * np.log(probabilities))))
    centroid = states.mean(axis=0)
    centroid_norm = float(np.linalg.norm(centroid))
    if centroid_norm <= 0.0:
        centroid_cos = 0.0
    else:
        cosines = (states @ centroid) / (norms * centroid_norm)
        centroid_cos = float(np.mean(cosines[norms > 0.0]))
    return [mean_norm, std_norm, eff_rank, centroid_cos]


def permutation_control_coefficients(
    train_x: np.ndarray,
    train_y: np.ndarray,
    cal_x: np.ndarray,
    cal_y: np.ndarray,
    primary_x: np.ndarray,
    primary_y: np.ndarray,
) -> list[list[float]]:
    rng = np.random.default_rng(PERMUTATION_SEED)
    train_order = rng.permutation(train_y.shape[0])
    cal_order = rng.permutation(cal_y.shape[0])
    result = select_and_evaluate(
        train_x,
        train_y[train_order],
        cal_x,
        cal_y[cal_order],
        primary_x,
        primary_y,
    )
    return result["coefficients"]


def _role_matrix(groups: Sequence[Mapping[str, Any]], role: str, field: str) -> np.ndarray:
    rows = [row for row in groups if row.get("role") == role]
    if not rows:
        raise ValueError(f"missing records for role {role!r}")
    matrix = np.asarray([row[field] for row in rows], dtype=np.float64)
    if matrix.ndim != 2 or not np.isfinite(matrix).all():
        raise ValueError(f"invalid matrix for {role}.{field}")
    return matrix


def analyze_inkling_g4(groups: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Run the G4-style affine-ridge fit on the six-cell Inkling formal-v1 data."""
    if len(groups) != 26:
        raise ValueError("Inkling G4 analysis requires exactly 26 opened groups")
    groups = sorted(groups, key=lambda row: str(row["group_id"]))
    uniqueness = assert_prompt_uniqueness(groups)
    roles = {str(row.get("role")) for row in groups}
    if roles != {"shortcut_training", "shortcut_calibration", "primary_evaluation"}:
        raise ValueError("Inkling G4 analysis requires the opened role set")
    train_x = _role_matrix(groups, "shortcut_training", "input_vector")
    train_y = _role_matrix(groups, "shortcut_training", "target_vector")
    cal_x = _role_matrix(groups, "shortcut_calibration", "input_vector")
    cal_y = _role_matrix(groups, "shortcut_calibration", "target_vector")
    primary_x = _role_matrix(groups, "primary_evaluation", "input_vector")
    primary_y = _role_matrix(groups, "primary_evaluation", "target_vector")
    flat_train = _role_matrix(groups, "shortcut_training", "flat_feature_vector")
    flat_cal = _role_matrix(groups, "shortcut_calibration", "flat_feature_vector")
    flat_primary = _role_matrix(groups, "primary_evaluation", "flat_feature_vector")
    if (
        train_x.shape[0] != 14
        or cal_x.shape[0] != 6
        or primary_x.shape[0] != 6
    ):
        raise ValueError("Inkling G4 role counts drifted from 14/6/6")
    metric_names = list(FORMAL_V1_METRIC_NAMES)
    rank_checks = {
        "train_input": assert_nondegenerate_matrix(
            train_x, label="train_input", column_names=metric_names
        ),
        "train_target": assert_nondegenerate_matrix(
            train_y, label="train_target", column_names=metric_names
        ),
        "flat_train": assert_nondegenerate_matrix(
            flat_train, label="flat_train", column_names=list(FLAT_FEATURE_NAMES)
        ),
        "primary_input": assert_nondegenerate_matrix(
            primary_x, label="primary_input", column_names=metric_names
        ),
    }
    in_loc, in_scale = fit_normalizer(train_x)
    out_loc, out_scale = fit_normalizer(train_y)
    flat_loc, flat_scale = fit_normalizer(flat_train)
    train_xn = (train_x - in_loc) / in_scale
    cal_xn = (cal_x - in_loc) / in_scale
    primary_xn = (primary_x - in_loc) / in_scale
    train_yn = (train_y - out_loc) / out_scale
    cal_yn = (cal_y - out_loc) / out_scale
    primary_yn = (primary_y - out_loc) / out_scale
    flat_train_n = (flat_train - flat_loc) / flat_scale
    flat_cal_n = (flat_cal - flat_loc) / flat_scale
    flat_primary_n = (flat_primary - flat_loc) / flat_scale

    candidate = select_and_evaluate(
        train_xn, train_yn, cal_xn, cal_yn, primary_xn, primary_yn
    )
    candidate_macro = float(candidate["evaluation"]["macro_error"])
    training_mean = group_errors(
        np.repeat(np.mean(train_yn, axis=0, keepdims=True), primary_yn.shape[0], axis=0),
        primary_yn,
    )
    persistence = group_errors(primary_xn, primary_yn)
    flat_ablation = select_and_evaluate(
        flat_train_n, train_yn, flat_cal_n, cal_yn, flat_primary_n, primary_yn
    )
    target_permutation = permutation_null_distribution(
        train_xn,
        train_yn,
        cal_xn,
        cal_yn,
        primary_xn,
        primary_yn,
        observed_macro_error=candidate_macro,
    )
    train_families = [
        str(row.get("family_component_id", row["group_id"]))
        for row in groups
        if row.get("role") == "shortcut_training"
    ]
    cal_families = [
        str(row.get("family_component_id", row["group_id"]))
        for row in groups
        if row.get("role") == "shortcut_calibration"
    ]
    coupled_null = coupled_family_block_permutation_null(
        train_xn,
        train_yn,
        cal_xn,
        cal_yn,
        primary_xn,
        primary_yn,
        train_family_ids=train_families,
        cal_family_ids=cal_families,
        observed_macro_error=candidate_macro,
    )
    permutation_coefficients = permutation_control_coefficients(
        train_xn, train_yn, cal_xn, cal_yn, primary_xn, primary_yn
    )
    within = int(
        sum(
            value <= MACRO_ERROR_TOLERANCE
            for value in candidate["evaluation"]["group_rmse"]
        )
    )
    predictive_pass = bool(
        candidate_macro <= MACRO_ERROR_TOLERANCE
        and candidate_macro < float(training_mean["macro_error"])
        and candidate_macro < float(persistence["macro_error"])
        and candidate_macro < float(flat_ablation["evaluation"]["macro_error"])
        and float(target_permutation["empirical_p_value"]) <= PERMUTATION_ALPHA
    )
    coupled_family_permutation_pass = bool(
        float(coupled_null["empirical_p_value"]) <= PERMUTATION_ALPHA
    )
    within_tolerance_pass = within >= MINIMUM_GROUPS_WITHIN_TOLERANCE
    confirmatory_pass = bool(
        predictive_pass and coupled_family_permutation_pass and within_tolerance_pass
    )
    return {
        "schema_version": "sno.inkling2_g4_nominal_result.v1",
        "evidence_class": "E2_EXACT_ROSTER_CONFIRMATORY_RESULT",
        "prompt_uniqueness": uniqueness,
        "rank_checks": rank_checks,
        "metric_names": metric_names,
        "flat_feature_names": list(FLAT_FEATURE_NAMES),
        "normalization": {
            "input_location": [float(v) for v in in_loc],
            "input_scale": [float(v) for v in in_scale],
            "target_location": [float(v) for v in out_loc],
            "target_scale": [float(v) for v in out_scale],
            "flat_feature_location": [float(v) for v in flat_loc],
            "flat_feature_scale": [float(v) for v in flat_scale],
        },
        "candidate": candidate,
        "permutation_control_coefficients": permutation_coefficients,
        "controls": {
            "same_cell_source_persistence": persistence,
            "inkling2_training_mean": training_mean,
            "flat_feature_ablation": flat_ablation,
            "target_permutation_null": target_permutation,
            "coupled_family_block_permutation_B1000_seed_73021": coupled_null,
        },
        "tolerance": MACRO_ERROR_TOLERANCE,
        "groups_within_tolerance": within,
        "required_groups_within_tolerance": MINIMUM_GROUPS_WITHIN_TOLERANCE,
        "within_tolerance_pass": within_tolerance_pass,
        "predictive_pass": predictive_pass,
        "coupled_family_permutation_pass": coupled_family_permutation_pass,
        "confirmatory_pass": confirmatory_pass,
        "structured_subgroup_macro_error": float(
            np.mean(
                [
                    value
                    for value, row in zip(
                        candidate["evaluation"]["group_rmse"],
                        sorted(
                            (r for r in groups if r.get("role") == "primary_evaluation"),
                            key=lambda r: str(r["group_id"]),
                        ),
                    )
                    if not bool(row.get("is_negative_control"))
                ]
            )
        ),
        "control_subgroup_macro_error": float(
            np.mean(
                [
                    value
                    for value, row in zip(
                        candidate["evaluation"]["group_rmse"],
                        sorted(
                            (r for r in groups if r.get("role") == "primary_evaluation"),
                            key=lambda r: str(r["group_id"]),
                        ),
                    )
                    if bool(row.get("is_negative_control"))
                ]
            )
        ),
    }


def cell_cost_profile(
    *,
    primary_rows: Sequence[Mapping[str, Any]],
    train_cal_active_tokens: int,
    source_visit: int,
    target_visit: int,
    active_parameter_count: int = ACTIVE_PARAMETER_COUNT,
    horizon: int = 24,
    hidden_size: int = 2304,
) -> dict[str, Any]:
    """Deterministic FLOP-style cost profile for one Inkling cell."""
    if len(primary_rows) != 6:
        raise ValueError("each Inkling cell requires six primary groups")
    fraction = float(target_visit - source_visit) / 48.0
    if fraction <= 0.0:
        raise ValueError("target visit must follow source visit")
    baseline_six = 0.0
    shortcut_variable_six = 0.0
    for row in primary_rows:
        active_tokens = int(row["active_token_count"])
        prompt_count = int(row["prompt_count"])
        pair_count = int(row["pair_count"])
        baseline_execution = 2.0 * active_parameter_count * active_tokens * fraction
        baseline_verification = float(pair_count * hidden_size * horizon)
        shortcut_frame = float(prompt_count * hidden_size)
        shortcut_affine = 2.0 * 5 * 4
        baseline_six += baseline_execution + baseline_verification
        shortcut_variable_six += shortcut_frame + shortcut_affine
    fixed = 2.0 * active_parameter_count * float(train_cal_active_tokens)
    baseline_sixty = baseline_six * 10.0
    shortcut_sixty = fixed + shortcut_variable_six * 10.0
    gain = math.log(baseline_sixty / shortcut_sixty)
    return {
        "profile_id": COST_PROFILE_ID,
        "query_count": QUERY_COUNT,
        "active_parameter_count": int(active_parameter_count),
        "baseline_execution_flops_fraction_of_visits": fraction,
        "baseline_flop_estimate": baseline_sixty,
        "shortcut_flop_estimate": shortcut_sixty,
        "shortcut_gain": gain,
        "cost_gate_passed": gain > 0.0,
        "g4_training_overhead_flops": fixed,
        "six_group_baseline_flops": baseline_six,
        "six_group_shortcut_variable_flops": shortcut_variable_six,
        "measured_operational_savings": False,
    }


def evaluate_inkling_g5_cells(
    *,
    g4_result: Mapping[str, Any],
    groups: Sequence[Mapping[str, Any]],
    cells: Sequence[Mapping[str, Any]],
    vectors_by_group: Mapping[str, Mapping[str, Mapping[int, Sequence[float]]]],
    flat_features_by_group: Mapping[str, Mapping[str, Mapping[int, Sequence[float]]]],
    active_token_counts: Mapping[str, int],
) -> dict[str, Any]:
    """Evaluate the frozen Inkling cells against the nominal G4 map."""
    normalization = g4_result["normalization"]
    in_loc = np.asarray(normalization["input_location"], dtype=np.float64)
    in_scale = np.asarray(normalization["input_scale"], dtype=np.float64)
    out_loc = np.asarray(normalization["target_location"], dtype=np.float64)
    out_scale = np.asarray(normalization["target_scale"], dtype=np.float64)
    flat_loc = np.asarray(normalization["flat_feature_location"], dtype=np.float64)
    flat_scale = np.asarray(normalization["flat_feature_scale"], dtype=np.float64)
    candidate_coefficients = np.asarray(
        g4_result["candidate"]["coefficients"], dtype=np.float64
    )
    permutation_coefficients = np.asarray(
        g4_result["permutation_control_coefficients"], dtype=np.float64
    )
    flat_coefficients = np.asarray(
        g4_result["controls"]["flat_feature_ablation"]["coefficients"],
        dtype=np.float64,
    )
    train_targets = _role_matrix(groups, "shortcut_training", "target_vector")
    train_mean_normalized = np.mean((train_targets - out_loc) / out_scale, axis=0)
    primary_groups = sorted(
        (row for row in groups if row.get("role") == "primary_evaluation"),
        key=lambda row: str(row["group_id"]),
    )
    if len(primary_groups) != 6:
        raise ValueError("Inkling G5 evaluation requires six primary groups")
    train_cal_active_tokens = sum(
        int(active_token_counts[str(row["group_id"])])
        for row in groups
        if row.get("role") in {"shortcut_training", "shortcut_calibration"}
    )
    metric_names = list(FORMAL_V1_METRIC_NAMES)
    cell_results: list[dict[str, Any]] = []
    for cell in cells:
        source_visit = int(cell["source_visit"])
        target_visit = int(cell["target_visit"])
        source_mode = (
            "penultimate"
            if str(cell.get("source_token_position")) == "penultimate_token"
            else "final"
        )
        source_vectors = []
        target_vectors = []
        source_flats = []
        for row in primary_groups:
            group_id = str(row["group_id"])
            group_vectors = vectors_by_group[group_id]
            source_vector = group_vectors[source_mode][source_visit]
            target_vector = group_vectors["final"][target_visit]
            source_vectors.append([float(v) for v in source_vector])
            target_vectors.append([float(v) for v in target_vector])
            source_flats.append(
                [float(v) for v in flat_features_by_group[group_id][source_mode][source_visit]]
            )
        src = np.asarray(source_vectors, dtype=np.float64)
        tgt_raw = np.asarray(target_vectors, dtype=np.float64)
        flats = np.asarray(source_flats, dtype=np.float64)
        src_n = (src - in_loc) / in_scale
        tgt_n = (tgt_raw - out_loc) / out_scale
        flat_n = (flats - flat_loc) / flat_scale
        candidate_pred = normalized_prediction(src_n, coefficients=candidate_coefficients)
        candidate_error = group_errors(candidate_pred, tgt_n)
        persistence_error = group_errors(src_n, tgt_n)
        training_mean_error = group_errors(
            np.repeat(train_mean_normalized[None, :], 6, axis=0), tgt_n
        )
        permutation_pred = normalized_prediction(
            src_n, coefficients=permutation_coefficients
        )
        permutation_error = group_errors(permutation_pred, tgt_n)
        flat_pred = normalized_prediction(flat_n, coefficients=flat_coefficients)
        flat_error = group_errors(flat_pred, tgt_n)
        control_errors = {
            "same_cell_source_persistence": persistence_error,
            "inkling2_training_mean": training_mean_error,
            "coupled_family_block_permutation_B1000_seed_73021": permutation_error,
            "flat_feature_ablation": flat_error,
        }
        candidate_macro = float(candidate_error["macro_error"])
        within = int(
            sum(value <= MACRO_ERROR_TOLERANCE for value in candidate_error["group_rmse"])
        )
        better_than_all_controls = all(
            candidate_macro < float(error["macro_error"])
            for error in control_errors.values()
        )
        predictive = bool(
            candidate_macro <= MACRO_ERROR_TOLERANCE
            and within >= MINIMUM_GROUPS_WITHIN_TOLERANCE
            and better_than_all_controls
        )
        cost = cell_cost_profile(
            primary_rows=[
                {
                    "active_token_count": active_token_counts[str(row["group_id"])],
                    "prompt_count": int(row["prompt_count"]),
                    "pair_count": int(row["pair_count"]),
                }
                for row in primary_groups
            ],
            train_cal_active_tokens=train_cal_active_tokens,
            source_visit=source_visit,
            target_visit=target_visit,
            horizon=int(cell.get("horizon", 24)),
        )
        if predictive and cost["cost_gate_passed"]:
            classification = "candidate_fixed_map_neighbor"
        elif predictive:
            classification = "predictive_only_neighbor"
        elif not better_than_all_controls:
            classification = "control_equivalent_neighbor"
        elif within > 0:
            classification = "partial_or_heterogeneous_neighbor"
        else:
            classification = "no_observed_fixed_map_neighbor"
        cell_results.append(
            {
                "cell_id": str(cell["cell_id"]),
                "axis_id": str(cell["axis_id"]),
                "source_visit": source_visit,
                "target_visit": target_visit,
                "source_token_position": source_mode + "_token",
                "target_token_position": "final_token",
                "atlas_scope_expansion_eligible": bool(
                    cell.get("atlas_scope_expansion_eligible", True)
                ),
                "classification": classification,
                "candidate_error": candidate_error,
                "controls": control_errors,
                "groups_within_tolerance": within,
                "required_groups_within_tolerance": MINIMUM_GROUPS_WITHIN_TOLERANCE,
                "tolerance": MACRO_ERROR_TOLERANCE,
                "candidate_better_than_all_controls": better_than_all_controls,
                "predictive_gate_passed": predictive,
                "cost_gate_passed": bool(cost["cost_gate_passed"]),
                "cost": cost,
                "group_results": [
                    {
                        "group_id": str(row["group_id"]),
                        "prompt_set_id": str(row["prompt_set_id"]),
                        "is_negative_control": bool(row["is_negative_control"]),
                        "candidate_rmse": float(candidate_error["group_rmse"][index]),
                        "within_tolerance": bool(
                            candidate_error["group_rmse"][index] <= MACRO_ERROR_TOLERANCE
                        ),
                        "candidate_component_absolute_errors": [
                            float(abs(candidate_pred[index, c] - tgt_n[index, c]))
                            for c in range(4)
                        ],
                    }
                    for index, row in enumerate(primary_groups)
                ],
            }
        )
    from collections import Counter

    classification_counts = dict(
        sorted(Counter(row["classification"] for row in cell_results).items())
    )
    return {
        "schema_version": "sno.inkling2_g5_localization_result.v1",
        "metric_names": metric_names,
        "cell_results": cell_results,
        "classification_counts": classification_counts,
        "cell_count": len(cell_results),
        "every_cell_reported": len(cell_results) == len(cells),
        "candidate_final_token_cell_count": sum(
            1
            for row in cell_results
            if row["classification"] == "candidate_fixed_map_neighbor"
        ),
        "scientific_candidate_found": any(
            row["classification"] == "candidate_fixed_map_neighbor"
            for row in cell_results
        ),
        "replication_opened": False,
        "claim_classification": (
            "exact_opened_roster_inkling2_localization_result_no_fresh_prompt_scaling_"
            "allometry_mechanism_resonance_or_product_claim"
        ),
    }
