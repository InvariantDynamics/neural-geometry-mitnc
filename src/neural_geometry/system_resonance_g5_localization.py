"""Build and validate the synthetic-only G5 localization runner package.

This module implements the generic layer replay, observer-token selection,
fixed-map evaluation, cell-specific cost accounting, and atomic packaging
kernels required by the G5 design.  Its command-line surface is deliberately
limited to deterministic synthetic conformance.  It cannot load a model,
generate neural records, open replication, or execute the G5 scientific gate.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shutil
from types import SimpleNamespace
import tempfile
import time
from typing import Any, Mapping, Sequence
import uuid

import numpy as np
import torch
from transformers.masking_utils import create_causal_mask

from neural_geometry.smoke_gpt2 import (
    aggregate_prompt_vectors,
    assert_path_outside_repo,
    distance_unit_metadata,
    pairwise_distance_matrix,
)
from neural_geometry.system_resonance_g3r import (
    _peak_rss,
    canonical_json_sha256,
    load_json,
    load_jsonl,
    ordered_target_metric_vector,
    sha256_file,
    utc_now,
    write_json,
    write_json_atomic_new,
)
from neural_geometry.system_resonance_g4_conformance import _errors


PROTOCOL_SCHEMA_VERSION = "neural-reducibility-localization-preregistration.v0.2"
PROTOCOL_ID = "pythia410m-g5-fixed-map-localization-preregistration.v0.2"
EXPECTED_PROTOCOL_SHA256 = (
    "a69a71395bc865876f60e3891117d74e739473443b6a836ffafaec4239e898ff"
)
PROTOCOL_SCHEMA_VERSION_V04 = "neural-reducibility-localization-preregistration.v0.4"
PROTOCOL_ID_V04 = "pythia410m-g5-fixed-map-localization-preregistration.v0.4"
EXPECTED_PROTOCOL_SHA256_V04 = (
    "85ccae425408f77875649871c2101e013d668db698a9c89ec6dae508bbc55272"
)
PROTOCOL_SCHEMA_VERSION_V05 = "neural-reducibility-localization-preregistration.v0.5"
PROTOCOL_ID_V05 = "pythia410m-g5-fixed-map-localization-preregistration.v0.5"
EXPECTED_PROTOCOL_SHA256_V05 = (
    "83f8e24f8fc84bae1dfb95c976229e1867187bad0aefd0c612135d55698c886d"
)
PROTOCOL_SCHEMA_VERSION_V06 = "neural-reducibility-localization-preregistration.v0.6"
PROTOCOL_ID_V06 = "pythia410m-g5-fixed-map-localization-preregistration.v0.6"
EXPECTED_PROTOCOL_SHA256_V06 = (
    "b9bbd4cb4550ef049775c021af87b11d9c9e753562d815a352efe6e2094341d3"
)
V05_PROSPECTIVE_RUN_ID = "pythia410m-g5-localization-20261225-v0.5"
V06_PROSPECTIVE_RUN_ID = "pythia410m-g5-localization-20261225-v0.6"
V04_PROSPECTIVE_RUN_ID = "pythia410m-g5-localization-20261224-v0.4"
V04_CONTRACT_STATUS = "source_bound_preflight_blocked_pending_one_shot_authorization"
V05_CONTRACT_STATUS = V04_CONTRACT_STATUS
V06_CONTRACT_STATUS = V04_CONTRACT_STATUS
FORMAL_V1_METRIC_NAMES = (
    "PSE_v1",
    "Spearman_fidelity",
    "LGD_v1",
    "neighbor_edge_recall",
)
FORMAL_V1_LOCAL_RADIUS = 1.0
V04_SCALE_FLOOR = 1e-6
V04_PENALTIES = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)
V04_RETIRED_PREDECESSOR_IDS = frozenset(
    {
        "pythia410m-g5-fixed-map-localization-preregistration.v0.2",
        "pythia410m-g5-fixed-map-localization-execution-preflight.v0.3",
    }
)
V04_REQUIRED_EXCLUDED_PROMPT_SETS = frozenset(
    {
        "compass_octants_fullword_shuffled_labels_v0",
        "compass_octants_fullword_v0",
        "months_line_order_control_v0",
        "weekdays_line_order_control_v0",
        "weekdays_shuffled_labels_v0",
        "weekdays_v0",
    }
)
V04_REQUIRED_CONTROLS = [
    "same_cell_source_persistence",
    "frozen_g4_v04_training_mean",
    "coupled_family_block_permutation_B1000_seed_73021",
    "frozen_g4_v04_flat_feature_ablation",
]
V02_REQUIRED_CONTROLS = [
    "same_cell_source_persistence",
    "frozen_g4_training_mean",
    "deterministic_target_permutation_seed_73021",
    "frozen_g4_flat_feature_ablation",
]
DEFAULT_REQUIRED_STRATA = (
    "base_task_prompt_set",
    "shuffled_label_control",
    "multitemplate_variant",
    "identity_or_line_order_control",
)
PACKAGE_SCHEMA_VERSION = "sno.system_resonance_g5_runner_conformance_package.v0.1"
MANIFEST_SCHEMA_VERSION = "sno.system_resonance_g5_runner_conformance_manifest.v0.1"
FIXTURE_SCHEMA_VERSION = "sno.system_resonance_g5_runner_synthetic_fixture.v0.1"
RESULT_SCHEMA_VERSION = "sno.system_resonance_g5_runner_synthetic_result.v0.1"
COST_SCHEMA_VERSION = "sno.system_resonance_g5_runner_synthetic_cost.v0.1"
CHECKS_SCHEMA_VERSION = "sno.system_resonance_g5_runner_conformance_checks.v0.1"
VALIDATION_SCHEMA_VERSION = "sno.system_resonance_g5_runner_validation.v0.1"
RECORD_SCHEMA_VERSION = "sno.system_resonance_g5_runner_synthetic_record.v0.1"

PACKAGE_PATHS = {
    "fixture": "synthetic/fixture.json",
    "cell_results": "results/cell_results.json",
    "cost_ledger": "cost/cell_cost_ledger.json",
    "checks": "conformance/checks.json",
    "provenance": "provenance/provenance.json",
    "telemetry": "operations/telemetry.json",
}
REQUIRED_CHECK_IDS_V04 = [
    "g5-design-binding",
    "frozen-map-and-normalizers",
    "exact-nine-cell-roster",
    "opened-twentysix-group-roster",
    "replication-remained-sealed",
    "generic-layer-replay-kernel",
    "final-and-penultimate-observer-kernel",
    "cell-specific-cost-accounting",
    "complete-234-record-table",
    "all-controls-and-cell-results-reported",
    "no-raw-neural-payload",
    "exact-atomic-package",
    "synthetic-only-claim-boundary",
]
REQUIRED_CHECK_IDS_V02 = [
    "g5-design-binding",
    "frozen-map-and-normalizers",
    "exact-nine-cell-roster",
    "opened-thirty-group-roster",
    "replication-remained-sealed",
    "generic-layer-replay-kernel",
    "final-and-penultimate-observer-kernel",
    "cell-specific-cost-accounting",
    "complete-270-record-fixture",
    "all-controls-and-cell-results-reported",
    "no-raw-neural-payload",
    "exact-atomic-package",
    "synthetic-only-claim-boundary",
]
REQUIRED_CHECK_IDS = REQUIRED_CHECK_IDS_V04
EXPECTED_ROLE_COUNTS = {
    "shortcut_training": 14,
    "shortcut_calibration": 6,
    "primary_evaluation": 6,
}
EXPECTED_ROLE_COUNTS_V02 = {
    "shortcut_training": 15,
    "shortcut_calibration": 9,
    "primary_evaluation": 6,
}
FORBIDDEN_RECORD_MARKERS = {
    "activation",
    "activations",
    "hidden_state",
    "hidden_states",
    "logit",
    "logits",
    "model_output",
    "model_outputs",
    "prompt_text",
    "prompt_texts",
}
SYNTHETIC_BLOCK_PARAMETER_COUNT = 12_500_000
SYNTHETIC_FINAL_NORM_PARAMETER_COUNT = 2_048
SYNTHETIC_HIDDEN_WIDTH = 1_024
SYNTHETIC_SEED = 20260802

EXPECTED_FINAL_TOKEN_CELLS = [
    ("fixed-gap-12__layer04-to16", "layer_position_fixed_gap_12", 4, 16, 12),
    ("fixed-gap-12__layer06-to18", "layer_position_fixed_gap_12", 6, 18, 12),
    ("fixed-gap-12__layer08-to20", "layer_position_fixed_gap_12", 8, 20, 12),
    ("fixed-gap-12__layer10-to22", "layer_position_fixed_gap_12", 10, 22, 12),
    ("fixed-target-24__layer08-to24", "horizon_fixed_target_layer_24", 8, 24, 16),
    ("fixed-target-24__layer10-to24", "horizon_fixed_target_layer_24", 10, 24, 14),
    ("fixed-target-24__layer14-to24", "horizon_fixed_target_layer_24", 14, 24, 10),
    ("fixed-target-24__layer16-to24", "horizon_fixed_target_layer_24", 16, 24, 8),
]
EXPECTED_OBSERVER_CELL = (
    "observer-ablation__layer12-penultimate-to24-final",
    "observer_frame_ablation",
    12,
    24,
    12,
)


def _require_mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object")
    return value


def _require_sha256(value: Any, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{label} must be a lowercase SHA-256 digest")
    return value


def _inside(root: Path, relative: Any, label: str) -> Path:
    if not isinstance(relative, str) or not relative.strip():
        raise ValueError(f"{label} path must be non-empty text")
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"{label} path must be repository-relative")
    resolved = (root / path).resolve()
    try:
        resolved.relative_to(root.resolve())
    except ValueError as error:
        raise ValueError(f"{label} path escapes repository root") from error
    return resolved


def _verify_local_binding(
    root: Path, binding: Mapping[str, Any], label: str
) -> Path:
    if set(binding) != {"path", "sha256"}:
        raise ValueError(f"{label} binding keys drifted")
    path = _inside(root, binding.get("path"), label)
    expected = _require_sha256(binding.get("sha256"), f"{label} sha256")
    if not path.is_file() or sha256_file(path) != expected:
        raise ValueError(f"{label} binding drifted")
    return path


def _cell_tuple(cell: Mapping[str, Any]) -> tuple[str, str, int, int, int]:
    return (
        str(cell.get("cell_id")),
        str(cell.get("axis_id")),
        int(cell.get("source_layer_index", -1)),
        int(cell.get("target_layer_index", -1)),
        int(cell.get("horizon", -1)),
    )


def _artifact_by_role(readiness: Mapping[str, Any], role: str) -> Mapping[str, Any]:
    sources = _require_mapping(readiness.get("source_bindings"), "readiness sources")
    systems = _require_mapping(sources.get("systems_resonance"), "systems binding")
    artifacts = systems.get("artifacts")
    if not isinstance(artifacts, list):
        raise ValueError("readiness artifact list is invalid")
    matches = [
        item
        for item in artifacts
        if isinstance(item, Mapping) and item.get("role") == role
    ]
    if len(matches) != 1:
        raise ValueError(f"readiness artifact role is missing or duplicated: {role}")
    return matches[0]


def _verify_readiness_artifact(
    consumer_repo_root: Path, readiness: Mapping[str, Any], role: str
) -> Path:
    artifact = _artifact_by_role(readiness, role)
    if set(artifact) != {"role", "path", "sha256"}:
        raise ValueError(f"readiness {role} artifact keys drifted")
    path = _inside(consumer_repo_root, artifact.get("path"), role)
    expected = _require_sha256(artifact.get("sha256"), f"{role} sha256")
    if not path.is_file() or sha256_file(path) != expected:
        raise ValueError(f"readiness artifact binding drifted: {role}")
    return path


def validate_design_protocol(
    protocol: Mapping[str, Any],
    *,
    protocol_path: Path,
    consumer_repo_root: Path,
    required_schema_version: str | None = None,
) -> dict[str, Any]:
    """Dispatch the frozen design-protocol validator on ``schema_version``.

    The v0.2 validator is retained for historical synthetic runner-conformance
    packages.  The v0.5 validator is the only design authority accepted by the
    scientific execution entrypoint; v0.4 remains replayable as a superseded,
    consumed predecessor.
    """
    schema_version = protocol.get("schema_version")
    if required_schema_version is not None and schema_version != required_schema_version:
        raise ValueError(
            f"G5 design protocol schema {schema_version!r} is not the required "
            f"{required_schema_version!r}"
        )
    if schema_version == PROTOCOL_SCHEMA_VERSION_V06:
        return _validate_design_protocol_v06(
            protocol,
            protocol_path=protocol_path,
            consumer_repo_root=consumer_repo_root,
        )
    if schema_version == PROTOCOL_SCHEMA_VERSION_V05:
        return _validate_design_protocol_v05(
            protocol,
            protocol_path=protocol_path,
            consumer_repo_root=consumer_repo_root,
        )
    if schema_version == PROTOCOL_SCHEMA_VERSION_V04:
        return _validate_design_protocol_v04(
            protocol,
            protocol_path=protocol_path,
            consumer_repo_root=consumer_repo_root,
        )
    if schema_version == PROTOCOL_SCHEMA_VERSION:
        return _validate_design_protocol_v02(
            protocol,
            protocol_path=protocol_path,
            consumer_repo_root=consumer_repo_root,
        )
    raise ValueError(f"unsupported G5 design protocol schema: {schema_version!r}")


def _validate_design_protocol_v02(
    protocol: Mapping[str, Any],
    *,
    protocol_path: Path,
    consumer_repo_root: Path,
) -> dict[str, Any]:
    if sha256_file(protocol_path) != EXPECTED_PROTOCOL_SHA256:
        raise ValueError("G5 localization design hash drifted")
    if (
        protocol.get("schema_version") != PROTOCOL_SCHEMA_VERSION
        or protocol.get("protocol_id") != PROTOCOL_ID
        or protocol.get("contract_status")
        != "design_frozen_execution_blocked_pending_producer_and_authorization"
        or protocol.get("evidence_stage") != "E1"
        or protocol.get("evidence_stage_ceiling") != "E2"
    ):
        raise ValueError("G5 localization identity or evidence boundary drifted")

    authorization = _require_mapping(protocol.get("authorization"), "authorization")
    if not authorization or any(value is not False for value in authorization.values()):
        raise ValueError("G5 v0.2 cannot authorize model or scientific execution")

    bindings = _require_mapping(
        protocol.get("prerequisite_bindings"), "prerequisite bindings"
    )
    readiness_path = _verify_local_binding(
        consumer_repo_root,
        _require_mapping(bindings.get("g5_readiness"), "readiness binding"),
        "g5 readiness",
    )
    primary_path = _verify_local_binding(
        consumer_repo_root,
        _require_mapping(bindings.get("g4_primary_result"), "primary binding"),
        "g4 primary result",
    )
    assignment_path = _verify_local_binding(
        consumer_repo_root,
        _require_mapping(bindings.get("g4_assignment_lock"), "assignment binding"),
        "g4 assignment lock",
    )
    readiness = load_json(readiness_path)
    cost_path = _verify_readiness_artifact(
        consumer_repo_root, readiness, "g4_cost_ledger"
    )
    records_path = _verify_readiness_artifact(
        consumer_repo_root, readiness, "g4_group_records"
    )
    primary = load_json(primary_path)
    assignment = load_json(assignment_path)
    cost = load_json(cost_path)
    g4_records = load_jsonl(records_path)

    shortcut = _require_mapping(protocol.get("frozen_shortcut"), "frozen shortcut")
    candidate = _require_mapping(primary.get("candidate"), "G4 candidate")
    if (
        shortcut.get("selected_penalty") != candidate.get("selected_penalty")
        or shortcut.get("coefficient_matrix_sha256")
        != canonical_json_sha256(candidate.get("selected_coefficients"))
        or shortcut.get("normalization_sha256")
        != canonical_json_sha256(primary.get("normalization"))
        or shortcut.get("transfer_mode") != "frozen_g4_map_without_refit"
        or shortcut.get("refit_or_reselection_permitted") is not False
        or shortcut.get("normalizer_refit_permitted") is not False
    ):
        raise ValueError("frozen G4 map or no-refit boundary drifted")

    design = _require_mapping(protocol.get("measurement_design"), "measurement design")
    final_cells = design.get("final_token_neighbor_cells")
    observer_cell = _require_mapping(
        design.get("observer_ablation_cell"), "observer cell"
    )
    if (
        not isinstance(final_cells, list)
        or [_cell_tuple(_require_mapping(cell, "final cell")) for cell in final_cells]
        != EXPECTED_FINAL_TOKEN_CELLS
        or _cell_tuple(observer_cell) != EXPECTED_OBSERVER_CELL
        or design.get("measurement_cell_count") != 9
        or design.get("observation_count") != 270
        or design.get("raw_state_persistence") is not False
        or design.get("new_prompt_generalization_claim") is not False
    ):
        raise ValueError("G5 cell or finite-roster design drifted")

    assignments = assignment.get("assignments")
    if not isinstance(assignments, list):
        raise ValueError("G4 assignment list is invalid")
    opened = [row for row in assignments if row.get("role") != "replication"]
    sealed = [row for row in assignments if row.get("role") == "replication"]
    roster = _require_mapping(design.get("prompt_roster"), "prompt roster")
    if (
        len(opened) != 30
        or dict(Counter(row.get("role") for row in opened)) != EXPECTED_ROLE_COUNTS_V02
        or canonical_json_sha256(opened) != roster.get("opened_assignments_sha256")
        or len(sealed) != 4
        or canonical_json_sha256(sealed)
        != roster.get("sealed_replication_assignments_sha256")
        or roster.get("replication_opened") is not False
    ):
        raise ValueError("opened or sealed G4 roster drifted")

    audit = _require_mapping(
        protocol.get("producer_capability_audit"), "producer capability audit"
    )
    if (
        audit.get("audited_revision")
        != "e37499fc3d490efa1ce3774588645db0bd837679"
        or audit.get("execution_ready") is not False
        or audit.get("producer_change_required") is not True
    ):
        raise ValueError("historical producer capability audit drifted")
    stop = _require_mapping(protocol.get("stop_condition"), "stop condition")
    if (
        stop.get("next_authorized_action")
        != "implement_and_review_a_g5_producer_runner_without_loading_the_model"
        or stop.get("new_execution_protocol_version_required") is not True
        or stop.get("explicit_one_shot_authorization_required") is not True
        or stop.get("replication_remains_unopened") is not True
    ):
        raise ValueError("G5 implementation stop boundary drifted")

    return {
        "valid": True,
        "schema_version": PROTOCOL_SCHEMA_VERSION,
        "protocol": protocol,
        "primary_result": primary,
        "assignment_lock": assignment,
        "g4_cost_ledger": cost,
        "g4_group_records": g4_records,
        "protocol_sha256": EXPECTED_PROTOCOL_SHA256,
        "opened_assignments": opened,
        "sealed_assignments": sealed,
        "opened_assignments_sha256": canonical_json_sha256(opened),
        "sealed_assignments_sha256": canonical_json_sha256(sealed),
        "expected_role_counts": dict(EXPECTED_ROLE_COUNTS_V02),
        "opened_group_count": 30,
        "record_count": 270,
        "measurement_cell_count": 9,
        "model_load_authorized": False,
        "scientific_execution_authorized": False,
    }


def _fit_v04_normalizer(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    location = np.quantile(matrix, 0.5, axis=0, method="linear")
    iqr = np.quantile(matrix, 0.75, axis=0, method="linear") - np.quantile(
        matrix, 0.25, axis=0, method="linear"
    )
    return location, np.maximum(iqr, V04_SCALE_FLOOR)


def _fit_v04_ridge(
    train_x: np.ndarray, train_y: np.ndarray, penalty: float
) -> tuple[np.ndarray, np.ndarray]:
    n_samples, n_features = train_x.shape
    design = np.hstack([train_x, np.ones((n_samples, 1), dtype=np.float64)])
    regularizer = np.eye(n_features + 1, dtype=np.float64) * float(penalty)
    regularizer[-1, -1] = 0.0
    weights = np.linalg.solve(
        design.T @ design + regularizer, design.T @ train_y
    )
    return weights[:-1, :], weights[-1, :]


def _v04_coefficient_matrix(
    weights: np.ndarray, intercept: np.ndarray
) -> list[list[float]]:
    stacked = np.vstack(
        [
            np.asarray(intercept, dtype=np.float64).reshape(1, -1),
            np.asarray(weights, dtype=np.float64),
        ]
    )
    return [[float(value) for value in row] for row in stacked]


def _v04_select_map(
    train_x: np.ndarray,
    train_y: np.ndarray,
    calibration_x: np.ndarray,
    calibration_y: np.ndarray,
) -> dict[str, Any]:
    best_error = math.inf
    best: dict[str, Any] | None = None
    for penalty in V04_PENALTIES:
        weights, intercept = _fit_v04_ridge(train_x, train_y, float(penalty))
        prediction = calibration_x @ weights + intercept
        error = float(
            np.mean(np.sqrt(np.mean((prediction - calibration_y) ** 2, axis=1)))
        )
        if error < best_error:
            best_error = error
            best = {
                "selected_penalty": float(penalty),
                "calibration_macro_error": error,
                "weights": weights,
                "intercept": intercept,
            }
    assert best is not None
    return best


def _prompt_set_control_of(prompt_set_id: str) -> str | None:
    for suffix in ("_shuffled_labels_v0", "_identity_control_v0", "_line_order_control_v0"):
        if prompt_set_id.endswith(suffix):
            return prompt_set_id[: -len(suffix)] + "_v0"
    return None


def _validate_design_protocol_v04(
    protocol: Mapping[str, Any],
    *,
    protocol_path: Path,
    consumer_repo_root: Path,
) -> dict[str, Any]:
    return _validate_design_protocol_v04_family(
        protocol,
        protocol_path=protocol_path,
        consumer_repo_root=consumer_repo_root,
        expected_sha256=EXPECTED_PROTOCOL_SHA256_V04,
        schema_version=PROTOCOL_SCHEMA_VERSION_V04,
        protocol_id=PROTOCOL_ID_V04,
        contract_status=V04_CONTRACT_STATUS,
        expected_run_id=V04_PROSPECTIVE_RUN_ID,
        label="G5 v0.4",
    )


def _validate_design_protocol_v05(
    protocol: Mapping[str, Any],
    *,
    protocol_path: Path,
    consumer_repo_root: Path,
) -> dict[str, Any]:
    return _validate_design_protocol_v04_family(
        protocol,
        protocol_path=protocol_path,
        consumer_repo_root=consumer_repo_root,
        expected_sha256=EXPECTED_PROTOCOL_SHA256_V05,
        schema_version=PROTOCOL_SCHEMA_VERSION_V05,
        protocol_id=PROTOCOL_ID_V05,
        contract_status=V05_CONTRACT_STATUS,
        expected_run_id=V05_PROSPECTIVE_RUN_ID,
        label="G5 v0.5",
    )


def _validate_design_protocol_v06(
    protocol: Mapping[str, Any],
    *,
    protocol_path: Path,
    consumer_repo_root: Path,
) -> dict[str, Any]:
    return _validate_design_protocol_v04_family(
        protocol,
        protocol_path=protocol_path,
        consumer_repo_root=consumer_repo_root,
        expected_sha256=EXPECTED_PROTOCOL_SHA256_V06,
        schema_version=PROTOCOL_SCHEMA_VERSION_V06,
        protocol_id=PROTOCOL_ID_V06,
        contract_status=V06_CONTRACT_STATUS,
        expected_run_id=V06_PROSPECTIVE_RUN_ID,
        label="G5 v0.6",
    )


def _validate_design_protocol_v04_family(
    protocol: Mapping[str, Any],
    *,
    protocol_path: Path,
    consumer_repo_root: Path,
    expected_sha256: str,
    schema_version: str,
    protocol_id: str,
    contract_status: str,
    expected_run_id: str,
    label: str,
) -> dict[str, Any]:
    if sha256_file(protocol_path) != expected_sha256:
        raise ValueError("G5 localization design hash drifted")
    if (
        protocol.get("schema_version") != schema_version
        or protocol.get("protocol_id") != protocol_id
        or protocol.get("contract_status") != contract_status
        or protocol.get("evidence_stage") != "E1"
        or protocol.get("evidence_stage_ceiling") != "E2"
    ):
        raise ValueError("G5 localization identity or evidence boundary drifted")

    authorization = _require_mapping(protocol.get("authorization"), "authorization")
    if not authorization or any(value is not False for value in authorization.values()):
        raise ValueError(f"{label} cannot authorize model or scientific execution")

    retired = protocol.get("retired_predecessors")
    if not isinstance(retired, list):
        raise ValueError(f"{label} must declare retired predecessors")
    retired_ids = {
        str(item.get("protocol_id"))
        for item in retired
        if isinstance(item, Mapping)
        and item.get("status") == "permanently_retired_bound_to_invalidated_g4_v0_3"
    }
    if retired_ids != V04_RETIRED_PREDECESSOR_IDS:
        raise ValueError(f"{label} must permanently retire the v0.2 and v0.3 predecessors")

    bindings = _require_mapping(
        protocol.get("prerequisite_bindings"), "prerequisite bindings"
    )
    if set(bindings) != {
        "g4_v04_receipt",
        "g4_v04_group_records",
        "model_attestation_manifest",
        "producer",
    }:
        raise ValueError(f"{label} prerequisite bindings drifted")
    if any(
        retired_id in json.dumps(bindings, sort_keys=True)
        for retired_id in V04_RETIRED_PREDECESSOR_IDS
    ):
        raise ValueError(f"{label} must never bind retired v0.2/v0.3 predecessors")

    receipt_binding = _require_mapping(
        bindings.get("g4_v04_receipt"), "g4 v0.4 receipt binding"
    )
    if set(receipt_binding) != {"path", "file_sha256", "receipt_body_sha256"}:
        raise ValueError("g4 v0.4 receipt binding keys drifted")
    receipt_path = _inside(
        consumer_repo_root, receipt_binding.get("path"), "g4 v0.4 receipt"
    )
    if not receipt_path.is_file() or sha256_file(receipt_path) != _require_sha256(
        receipt_binding.get("file_sha256"), "g4 v0.4 receipt file sha256"
    ):
        raise ValueError("g4 v0.4 receipt binding drifted")
    receipt = load_json(receipt_path)
    receipt_body = {
        key: value for key, value in receipt.items() if key != "receipt_sha256"
    }
    if canonical_json_sha256(receipt_body) != _require_sha256(
        receipt_binding.get("receipt_body_sha256"), "g4 v0.4 receipt body sha256"
    ):
        raise ValueError("g4 v0.4 receipt body sha256 drifted")

    records_binding = _require_mapping(
        bindings.get("g4_v04_group_records"), "g4 v0.4 group records binding"
    )
    if set(records_binding) != {"path", "file_sha256"}:
        raise ValueError("g4 v0.4 group records binding keys drifted")
    records_path = _inside(
        consumer_repo_root, records_binding.get("path"), "g4 v0.4 group records"
    )
    if not records_path.is_file() or sha256_file(records_path) != _require_sha256(
        records_binding.get("file_sha256"), "g4 v0.4 group records sha256"
    ):
        raise ValueError("g4 v0.4 group records binding drifted")
    group_records = load_jsonl(records_path)

    attestation_binding = _require_mapping(
        bindings.get("model_attestation_manifest"), "model attestation manifest binding"
    )
    if set(attestation_binding) != {"path", "file_sha256"}:
        raise ValueError("model attestation manifest binding keys drifted")
    attestation_path = _inside(
        consumer_repo_root,
        attestation_binding.get("path"),
        "model attestation manifest",
    )
    if not attestation_path.is_file() or sha256_file(
        attestation_path
    ) != _require_sha256(
        attestation_binding.get("file_sha256"), "model attestation manifest sha256"
    ):
        raise ValueError("model attestation manifest binding drifted")

    producer_binding = _require_mapping(
        bindings.get("producer"), "producer binding"
    )
    if (
        producer_binding.get("repository")
        != "git@github.com:InvariantDynamics/neural-geometry.git"
        or producer_binding.get("required_reference") != "origin/main"
        or not _is_commit(producer_binding.get("bound_commit"))
        or not _is_commit(producer_binding.get("minimum_remediation_commit"))
    ):
        raise ValueError(f"{label} producer binding drifted")

    if len(group_records) != 26:
        raise ValueError("G4 v0.4 group records must contain exactly 26 opened groups")
    if any(row.get("role") == "replication" for row in group_records):
        raise ValueError("G4 v0.4 group records must not contain replication groups")
    observed_role_counts = dict(
        Counter(str(row.get("role")) for row in group_records)
    )
    if observed_role_counts != EXPECTED_ROLE_COUNTS:
        raise ValueError("G4 v0.4 group records role counts drifted")
    if len({str(row.get("group_id")) for row in group_records}) != 26:
        raise ValueError("G4 v0.4 group records group IDs must be unique")
    if len({str(row.get("prompt_set_id")) for row in group_records}) != 26:
        raise ValueError("G4 v0.4 group records prompt sets must be unique")

    def role_matrix(role: str, field: str) -> np.ndarray:
        rows = [row for row in group_records if row.get("role") == role]
        matrix = np.asarray([row[field] for row in rows], dtype=np.float64)
        if matrix.ndim != 2 or matrix.shape[1] != 4 or not np.isfinite(matrix).all():
            raise ValueError(f"G4 v0.4 {role}.{field} matrix is invalid")
        return matrix

    train_x = role_matrix("shortcut_training", "input_vector")
    train_y = role_matrix("shortcut_training", "target_vector")
    calibration_x = role_matrix("shortcut_calibration", "input_vector")
    calibration_y = role_matrix("shortcut_calibration", "target_vector")
    primary_x = role_matrix("primary_evaluation", "input_vector")
    primary_y = role_matrix("primary_evaluation", "target_vector")
    flat_train = role_matrix("shortcut_training", "flat_feature_vector")
    flat_calibration = role_matrix("shortcut_calibration", "flat_feature_vector")
    flat_primary = role_matrix("primary_evaluation", "flat_feature_vector")
    if train_x.shape != (14, 4) or calibration_x.shape != (6, 4) or primary_x.shape != (6, 4):
        raise ValueError("G4 v0.4 role matrix shapes drifted")

    input_location, input_scale = _fit_v04_normalizer(train_x)
    target_location, target_scale = _fit_v04_normalizer(train_y)
    flat_location, flat_scale = _fit_v04_normalizer(flat_train)
    train_xn = (train_x - input_location) / input_scale
    calibration_xn = (calibration_x - input_location) / input_scale
    primary_xn = (primary_x - input_location) / input_scale
    train_yn = (train_y - target_location) / target_scale
    calibration_yn = (calibration_y - target_location) / target_scale
    primary_yn = (primary_y - target_location) / target_scale

    shortcut = _require_mapping(protocol.get("frozen_shortcut"), "frozen shortcut")
    if (
        shortcut.get("transfer_mode") != "frozen_g4_v04_map_without_refit"
        or shortcut.get("refit_or_reselection_permitted") is not False
        or shortcut.get("normalizer_refit_permitted") is not False
        or shortcut.get("unpenalized_intercept") is not True
        or shortcut.get("metric_names") != list(FORMAL_V1_METRIC_NAMES)
        or shortcut.get("metric_names") != receipt.get("metric_names")
        or not math.isclose(
            float(shortcut.get("selected_penalty", -1.0)),
            float(receipt["candidate"]["selected_penalty"]),
            abs_tol=1e-12,
        )
    ):
        raise ValueError("frozen G4 v0.4 map or no-refit boundary drifted")
    candidate = _v04_select_map(
        train_xn, train_yn, calibration_xn, calibration_yn
    )
    if not math.isclose(
        candidate["selected_penalty"],
        float(shortcut["selected_penalty"]),
        abs_tol=1e-12,
    ):
        raise ValueError("frozen G4 v0.4 selected penalty drifted")
    weights = candidate["weights"]
    intercept = candidate["intercept"]
    coefficient_sha = canonical_json_sha256(
        {
            "metric_names": receipt["metric_names"],
            "selected_penalty": candidate["selected_penalty"],
            "unpenalized_intercept": True,
            "weights_4x4": [
                [round(float(value), 12) for value in row] for row in weights
            ],
            "intercept_1x4": [round(float(value), 12) for value in intercept],
        }
    )
    normalizer_sha = canonical_json_sha256(
        {
            "metric_names": receipt["metric_names"],
            "x_location": [round(float(value), 12) for value in input_location],
            "x_scale": [round(float(value), 12) for value in input_scale],
            "y_location": [round(float(value), 12) for value in target_location],
            "y_scale": [round(float(value), 12) for value in target_scale],
        }
    )
    if shortcut.get("coefficient_matrix_sha256") != coefficient_sha:
        raise ValueError("frozen G4 v0.4 coefficient_matrix_sha256 mismatch")
    if shortcut.get("normalizer_sha256") != normalizer_sha:
        raise ValueError("frozen G4 v0.4 normalizer_sha256 mismatch")

    candidate_prediction = primary_xn @ weights + intercept
    candidate_macro_error = float(
        np.mean(np.sqrt(np.mean((candidate_prediction - primary_yn) ** 2, axis=1)))
    )
    if not math.isclose(
        candidate_macro_error,
        float(receipt["candidate"]["evaluation"]["macro_error"]),
        rel_tol=1e-12,
        abs_tol=1e-12,
    ):
        raise ValueError("frozen G4 v0.4 candidate replay disagrees with receipt")

    flat_train_n = (flat_train - flat_location) / flat_scale
    flat_calibration_n = (flat_calibration - flat_location) / flat_scale
    flat_primary_n = (flat_primary - flat_location) / flat_scale
    flat_map = _v04_select_map(
        flat_train_n, train_yn, flat_calibration_n, calibration_yn
    )
    flat_prediction = flat_primary_n @ flat_map["weights"] + flat_map["intercept"]
    flat_macro_error = float(
        np.mean(np.sqrt(np.mean((flat_prediction - primary_yn) ** 2, axis=1)))
    )
    receipt_flat = _require_mapping(
        _require_mapping(receipt.get("controls"), "receipt controls").get(
            "flat_feature_ablation"
        ),
        "receipt flat feature ablation",
    )
    if not math.isclose(
        flat_map["selected_penalty"],
        float(receipt_flat["selected_penalty"]),
        abs_tol=1e-12,
    ) or not math.isclose(
        flat_macro_error,
        float(receipt_flat["evaluation"]["macro_error"]),
        rel_tol=1e-12,
        abs_tol=1e-12,
    ):
        raise ValueError("frozen G4 v0.4 flat-feature control replay disagrees with receipt")

    # v0.4 defines a B=1000 coupled-family-block permutation null; the producer
    # retains the deterministic seed-73021 draw as the per-group control map and
    # the full null distribution stays in the G4 v0.4 receipt.
    permutation_rng = np.random.default_rng(73021)
    train_permutation = permutation_rng.permutation(train_y.shape[0])
    calibration_permutation = permutation_rng.permutation(calibration_y.shape[0])
    permutation_map = _v04_select_map(
        train_xn,
        train_yn[train_permutation],
        calibration_xn,
        calibration_yn[calibration_permutation],
    )

    primary_result = {
        "normalization": {
            "fit_role": "shortcut_training",
            "quartile_method": "numpy.quantile_method_linear",
            "scale_floor": V04_SCALE_FLOOR,
            "input_location": [float(value) for value in input_location],
            "input_scale": [float(value) for value in input_scale],
            "target_location": [float(value) for value in target_location],
            "target_scale": [float(value) for value in target_scale],
            "flat_feature_location": [float(value) for value in flat_location],
            "flat_feature_scale": [float(value) for value in flat_scale],
        },
        "candidate": {
            "selected_penalty": candidate["selected_penalty"],
            "selected_coefficients": _v04_coefficient_matrix(
                candidate["weights"], candidate["intercept"]
            ),
        },
        "controls": {
            "target_permutation": {
                "selected_penalty": permutation_map["selected_penalty"],
                "selected_coefficients": _v04_coefficient_matrix(
                    permutation_map["weights"], permutation_map["intercept"]
                ),
            },
            "flat_feature_ablation": {
                "selected_penalty": flat_map["selected_penalty"],
                "selected_coefficients": _v04_coefficient_matrix(
                    flat_map["weights"], flat_map["intercept"]
                ),
            },
        },
    }

    design = _require_mapping(protocol.get("measurement_design"), "measurement design")
    final_cells = design.get("final_token_neighbor_cells")
    observer_cell = _require_mapping(
        design.get("observer_ablation_cell"), "observer cell"
    )
    if (
        not isinstance(final_cells, list)
        or [_cell_tuple(_require_mapping(cell, "final cell")) for cell in final_cells]
        != EXPECTED_FINAL_TOKEN_CELLS
        or _cell_tuple(observer_cell) != EXPECTED_OBSERVER_CELL
        or design.get("measurement_cell_count") != 9
        or design.get("observation_count") != 234
        or design.get("raw_state_persistence_in_git") is not False
        or design.get("new_prompt_generalization_claim") is not False
    ):
        raise ValueError("G5 cell or finite-roster design drifted")

    roster = _require_mapping(design.get("prompt_roster"), "prompt roster")
    expected_assignment_sha = canonical_json_sha256(
        [
            {
                "group_id": row["group_id"],
                "role": row["role"],
                "is_negative_control": row["is_negative_control"],
                "prompt_sequence_sha256": row["prompt_sequence_sha256"],
            }
            for row in sorted(group_records, key=lambda item: item["group_id"])
        ]
    )
    if (
        roster.get("opened_group_count") != 26
        or roster.get("opened_assignments_sha256") != expected_assignment_sha
        or roster.get("inherited_role_counts") != EXPECTED_ROLE_COUNTS
        or roster.get("sealed_replication_group_count") != 4
        or roster.get("sealed_replication_family") != "letters"
        or roster.get("replication_opened") is not False
        or set(roster.get("permanently_excluded_prompt_sets", []))
        != V04_REQUIRED_EXCLUDED_PROMPT_SETS
    ):
        raise ValueError("opened or sealed G4 v0.4 roster drifted")

    policy = _require_mapping(protocol.get("evaluation_policy"), "evaluation policy")
    if (
        policy.get("claim_bearing_role") != "inherited_g4_v04_primary_evaluation"
        or policy.get("claim_bearing_group_count_per_cell") != 6
        or policy.get("structured_primary_group_count_per_cell") != 3
        or policy.get("control_primary_group_count_per_cell") != 3
        or policy.get("macro_error_tolerance") != 0.5
        or policy.get("minimum_groups_within_tolerance") != 4
        or policy.get("require_structured_subgroup_beats_all_controls") is not True
        or policy.get("required_controls") != V04_REQUIRED_CONTROLS
        or not set(
            (
                "overall_primary_macro_nrmse",
                "structured_primary_subgroup_macro_nrmse",
                "control_primary_subgroup_macro_nrmse",
                "per_group_within_0_50_count",
                "raw_per_metric_rmse",
            )
        ).issubset(set(policy.get("mandatory_subgroup_reporting", [])))
    ):
        raise ValueError(f"{label} evaluation policy drifted")

    cost_policy = _require_mapping(protocol.get("cost_policy"), "cost policy")
    if (
        cost_policy.get("primary_unit") != "flop_estimate"
        or cost_policy.get("profile_id") != "cell_specific_fully_burdened_recurring_60_v04"
        or cost_policy.get("query_count") != 60
        or cost_policy.get("extrapolated_from_primary_subset_permitted") is not False
    ):
        raise ValueError(f"{label} cost policy drifted")

    prospective = _require_mapping(
        protocol.get("prospective_execution"), "prospective execution"
    )
    if (
        prospective.get("prospective_one_shot_run_id") != expected_run_id
        or prospective.get("run_id_state") != "reserved_not_authorized"
        or prospective.get("authorized_attempt_count") != 0
        or prospective.get("maximum_future_attempt_count") != 1
        or prospective.get("outside_git_required") is not True
    ):
        raise ValueError(f"{label} prospective execution must remain reserved and unarmed")

    claims = protocol.get("claims_not_supported")
    if not isinstance(claims, list) or not all(
        isinstance(claim, str) and claim for claim in claims
    ):
        raise ValueError(f"{label} unsupported-claim inventory is missing")

    opened_assignments: list[dict[str, Any]] = []
    roster_rows: list[dict[str, Any]] = []
    for row in sorted(group_records, key=lambda item: str(item["group_id"])):
        prompt_set_id = str(row["prompt_set_id"])
        opened_assignments.append(
            {
                "group_id": str(row["group_id"]),
                "prompt_set_id": prompt_set_id,
                "role": str(row["role"]),
                "is_negative_control": bool(row["is_negative_control"]),
                "assignment_sha256": canonical_json_sha256(
                    {
                        "group_id": row["group_id"],
                        "role": row["role"],
                        "prompt_set_id": prompt_set_id,
                        "prompt_sequence_sha256": row["prompt_sequence_sha256"],
                    }
                ),
            }
        )
        control_of = _prompt_set_control_of(prompt_set_id)
        roster_rows.append(
            {
                "prompt_set_id": prompt_set_id,
                "prompt_count": int(row["prompt_count"]),
                "sha256": str(row["prompt_set_sha256"]),
                "path": f"protocols/prompt_sets/{prompt_set_id}.json",
                "evidence_class": (
                    "EXPLORATORY_CONTROL_FIXTURE"
                    if control_of is not None
                    else "EXPLORATORY_FIXTURE"
                ),
                "control_of": control_of,
            }
        )

    return {
        "valid": True,
        "schema_version": schema_version,
        "protocol": protocol,
        "primary_result": primary_result,
        "assignment_lock": {
            "assignments": opened_assignments,
            "roster": roster_rows,
        },
        "g4_cost_ledger": receipt,
        "g4_group_records": group_records,
        "g4_receipt": receipt,
        "protocol_sha256": expected_sha256,
        "opened_assignments": opened_assignments,
        "sealed_assignments": [],
        "opened_assignments_sha256": expected_assignment_sha,
        "sealed_assignments_sha256": None,
        "expected_role_counts": dict(EXPECTED_ROLE_COUNTS),
        "opened_group_count": 26,
        "record_count": 234,
        "measurement_cell_count": 9,
        "model_load_authorized": False,
        "scientific_execution_authorized": False,
    }


def _is_commit(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 40
        and all(character in "0123456789abcdef" for character in value)
    )


def observer_attention_mask(
    attention_mask: torch.Tensor, token_position: str
) -> torch.Tensor:
    if attention_mask.ndim != 2:
        raise ValueError("attention mask must be rank two")
    if not torch.all((attention_mask == 0) | (attention_mask == 1)):
        raise ValueError("attention mask must be binary")
    if torch.any(attention_mask[:, 1:] > attention_mask[:, :-1]):
        raise ValueError("observer selection requires contiguous right padding")
    if token_position == "final_token":
        if torch.any(attention_mask.sum(dim=1) < 1):
            raise ValueError("final-token selection requires one observed token")
        return attention_mask
    if token_position != "penultimate_token":
        raise ValueError(f"unsupported observer token position: {token_position}")
    lengths = attention_mask.sum(dim=1).to(dtype=torch.long)
    if torch.any(lengths < 2):
        raise ValueError("penultimate-token selection requires two observed tokens")
    result = attention_mask.clone()
    batch = torch.arange(result.shape[0], device=result.device)
    result[batch, lengths - 1] = 0
    return result


def select_observer_token(
    hidden_state: torch.Tensor,
    attention_mask: torch.Tensor,
    token_position: str,
) -> torch.Tensor:
    if hidden_state.ndim != 3 or hidden_state.shape[:2] != attention_mask.shape:
        raise ValueError("hidden state and attention mask dimensions disagree")
    selected_mask = observer_attention_mask(attention_mask, token_position)
    indices = selected_mask.sum(dim=1).to(dtype=torch.long) - 1
    batch = torch.arange(hidden_state.shape[0], device=hidden_state.device)
    return hidden_state[batch, indices, :]


def ordered_metric_vector_at_token(
    *,
    full_sequence_state: torch.Tensor,
    attention_mask: torch.Tensor,
    prompt_set: Any,
    metric_protocol: Mapping[str, Any],
    token_position: str,
) -> tuple[list[float], dict[str, Any]]:
    selected_mask = observer_attention_mask(attention_mask, token_position)
    vector, metadata = ordered_target_metric_vector(
        full_sequence_state=full_sequence_state,
        attention_mask=selected_mask,
        prompt_set=prompt_set,
        protocol=metric_protocol,
    )
    return vector, {**metadata, "observer_token_position": token_position}


def expected_structure_distances(prompt_set: Any) -> tuple[list[float], list[bool]]:
    """Return G4 formal-v1 expected graph distances and neighbor mask per pair.

    Pairs are enumerated in ``distance_unit_metadata`` order (upper triangle).
    All frozen G5 prompt sets are cycle structures; line structures are also
    handled.  A missing structure falls back to cyclic adjacency, matching
    ``smoke_gpt2.structure_neighbor_pairs``.
    """
    units = distance_unit_metadata(prompt_set)
    unit_count = len(units.unit_ids)
    structure_indices = units.structure_indices
    if structure_indices is None:
        structure_indices = list(range(unit_count))
    structure_type = prompt_set.structure["type"] if prompt_set.structure else "cycle"
    if structure_type not in {"cycle", "line"}:
        raise ValueError(f"unsupported structure type: {structure_type!r}")
    expected: list[float] = []
    for left in range(unit_count):
        for right in range(left + 1, unit_count):
            delta = abs(
                int(structure_indices[left]) - int(structure_indices[right])
            )
            if structure_type == "cycle":
                delta = min(delta, unit_count - delta)
            expected.append(float(delta))
    neighbor_mask = [value == 1.0 for value in expected]
    if not any(neighbor_mask) or all(neighbor_mask):
        raise ValueError("formal-v1 expected distances require neighbor and non-neighbor pairs")
    return expected, neighbor_mask


def formal_v1_metric_vector_at_token(
    *,
    full_sequence_state: torch.Tensor,
    attention_mask: torch.Tensor,
    prompt_set: Any,
    metric_protocol: Mapping[str, Any],
    token_position: str,
) -> tuple[list[float], dict[str, Any]]:
    """Compute the G4 v0.4 formal-v1 metric vector for one prompt set and state.

    The frozen G4 affine-ridge map and normalizer were fit on
    ``[PSE_v1, Spearman_fidelity, LGD_v1, neighbor_edge_recall]`` computed by
    ``cyclic_sno_metric_bridge.build_full_rank_formal_v1_target_vector`` with
    ``local_radius = 1.0`` and per-prompt-set least-squares
    ``scale_fit = dot(expected, observed) / dot(observed, observed)``.
    """
    from neural_geometry.cyclic_sno_metric_bridge import (
        build_full_rank_formal_v1_target_vector,
    )

    if list(metric_protocol.get("metric_names", [])) != list(FORMAL_V1_METRIC_NAMES):
        raise ValueError("formal-v1 metric vector requires the frozen G4 metric name order")
    local_radius = float(metric_protocol.get("local_radius", FORMAL_V1_LOCAL_RADIUS))
    if local_radius != FORMAL_V1_LOCAL_RADIUS:
        raise ValueError("formal-v1 metric vector requires local_radius == 1.0")
    selected = select_observer_token(
        full_sequence_state, attention_mask, token_position
    ).detach().float().cpu()
    unit_vectors = aggregate_prompt_vectors(selected, prompt_set)
    if unit_vectors.ndim != 2 or unit_vectors.shape[0] < 3:
        raise ValueError("formal-v1 metric vector requires at least three distance units")
    distance_matrix = pairwise_distance_matrix(unit_vectors, "cosine_distance")
    unit_count = int(unit_vectors.shape[0])
    expected, neighbor_mask = expected_structure_distances(prompt_set)
    observed = [
        float(distance_matrix[left, right].item())
        for left in range(unit_count)
        for right in range(left + 1, unit_count)
    ]
    if len(expected) != len(observed):
        raise ValueError("formal-v1 expected and observed distance lengths disagree")
    expected_array = np.asarray(expected, dtype=np.float64)
    observed_array = np.asarray(observed, dtype=np.float64)
    denominator = float(observed_array @ observed_array)
    if not np.isfinite(denominator) or denominator <= 0.0:
        raise ValueError("formal-v1 scale fit requires nonzero observed distances")
    scale_fit = float(expected_array @ observed_array) / denominator
    if not np.isfinite(scale_fit) or scale_fit <= 0.0:
        raise ValueError("formal-v1 scale fit must be finite and positive")
    values = build_full_rank_formal_v1_target_vector(
        expected_distances=expected,
        observed_distances=observed,
        neighbor_mask=neighbor_mask,
        scale_fit=scale_fit,
        local_radius=local_radius,
    )
    if set(values) != set(FORMAL_V1_METRIC_NAMES):
        raise ValueError("formal-v1 metric vector keys drifted")
    vector = [float(values[name]) for name in FORMAL_V1_METRIC_NAMES]
    neighbor_pair_count = sum(1 for flag in neighbor_mask if flag)
    return vector, {
        "local_radius": local_radius,
        "metric_names": list(FORMAL_V1_METRIC_NAMES),
        "metrics": {name: float(values[name]) for name in FORMAL_V1_METRIC_NAMES},
        "neighbor_pair_count": int(neighbor_pair_count),
        "pair_count": len(expected),
        "scale_fit": scale_fit,
        "unit_count": unit_count,
        "observer_token_position": token_position,
        "distance_summary": {
            "pair_count": len(expected),
            "distance_unit_count": unit_count,
            "structure_neighbor_pair_count": int(neighbor_pair_count),
            "non_neighbor_pair_count": len(expected) - int(neighbor_pair_count),
        },
    }


def direct_replay_interval(
    *,
    model: Any,
    source_state: torch.Tensor,
    attention_mask: torch.Tensor,
    position_ids: torch.Tensor,
    source_layer_index: int,
    target_layer_index: int,
    causal_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    layers = model.gpt_neox.layers
    layer_count = len(layers)
    if not 0 <= source_layer_index < target_layer_index <= layer_count:
        raise ValueError("replay interval must satisfy 0 <= source < target <= layers")
    if causal_mask is None:
        causal_mask = create_causal_mask(
            config=model.config,
            inputs_embeds=source_state,
            attention_mask=attention_mask,
            past_key_values=None,
            position_ids=position_ids,
        )
    position_embeddings = model.gpt_neox.rotary_emb(
        source_state, position_ids=position_ids
    )
    replay = source_state
    for layer in layers[source_layer_index:target_layer_index]:
        replay = layer(
            replay,
            attention_mask=causal_mask,
            position_ids=position_ids,
            use_cache=False,
            position_embeddings=position_embeddings,
        )
        if isinstance(replay, tuple):
            replay = replay[0]
    if target_layer_index == layer_count:
        replay = model.gpt_neox.final_layer_norm(replay)
    return replay


def replay_parameter_count(
    model: Any, *, source_layer_index: int, target_layer_index: int
) -> int:
    layers = model.gpt_neox.layers
    layer_count = len(layers)
    if not 0 <= source_layer_index < target_layer_index <= layer_count:
        raise ValueError("parameter interval must satisfy 0 <= source < target <= layers")
    modules = list(layers[source_layer_index:target_layer_index])
    if target_layer_index == layer_count:
        modules.append(model.gpt_neox.final_layer_norm)
    return sum(parameter.numel() for module in modules for parameter in module.parameters())


def cell_cost_entries(
    *,
    group_id: str,
    cell_id: str,
    prompt_count: int,
    active_token_count: int,
    hidden_width: int,
    pair_count: int,
    replay_parameter_count_value: int,
    horizon: int,
) -> dict[str, int]:
    values = {
        "baseline_execution_flops": 2
        * replay_parameter_count_value
        * active_token_count,
        "baseline_verification_flops": pair_count * hidden_width * horizon,
        "shortcut_frame_flops": prompt_count * hidden_width,
        "shortcut_affine_inference_flops": 2 * 5 * 4,
    }
    if any(value < 0 for value in values.values()):
        raise ValueError(f"negative cost for {cell_id}:{group_id}")
    return values


def _normalized_prediction(
    values: np.ndarray,
    *,
    location: Sequence[float],
    scale: Sequence[float],
    coefficients: Sequence[Sequence[float]],
) -> np.ndarray:
    matrix = np.asarray(values, dtype=np.float64)
    center = np.asarray(location, dtype=np.float64)
    spread = np.asarray(scale, dtype=np.float64)
    coefficient = np.asarray(coefficients, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] != 4:
        raise ValueError("fixed-map inputs must be an n-by-four matrix")
    if center.shape != (4,) or spread.shape != (4,) or coefficient.shape != (5, 4):
        raise ValueError("fixed-map normalizer or coefficient dimensions drifted")
    if (
        not np.isfinite(matrix).all()
        or not np.isfinite(center).all()
        or not np.isfinite(spread).all()
        or not np.isfinite(coefficient).all()
        or np.any(spread <= 0.0)
    ):
        raise ValueError("fixed-map values must be finite")
    normalized = (matrix - center) / spread
    return np.column_stack([np.ones(normalized.shape[0]), normalized]) @ coefficient


def _to_raw(
    normalized: np.ndarray, location: Sequence[float], scale: Sequence[float]
) -> np.ndarray:
    return np.asarray(location, dtype=np.float64) + normalized * np.asarray(
        scale, dtype=np.float64
    )


def _prompt_strata(roster_row: Mapping[str, Any]) -> list[str]:
    prompt_set_id = str(roster_row.get("prompt_set_id"))
    tags: list[str] = []
    if roster_row.get("control_of") is None:
        tags.append("base_task_prompt_set")
    if "shuffled_labels" in prompt_set_id:
        tags.append("shuffled_label_control")
    if "multitemplate" in prompt_set_id:
        tags.append("multitemplate_variant")
    if "identity_control" in prompt_set_id or "line_order_control" in prompt_set_id:
        tags.append("identity_or_line_order_control")
    return tags


class _SyntheticBlock(torch.nn.Module):
    def __init__(self, index: int) -> None:
        super().__init__()
        self.index = index
        self.weight = torch.nn.Parameter(torch.ones(index + 1))

    def forward(self, hidden: torch.Tensor, **_: Any) -> torch.Tensor:
        return hidden + float(self.index + 1)


class _SyntheticFinalNorm(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(3))

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return hidden * 2.0


class _SyntheticRotary:
    def __call__(
        self, hidden: torch.Tensor, *, position_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        shape = (*position_ids.shape, hidden.shape[-1])
        zeros = torch.zeros(shape, dtype=hidden.dtype, device=hidden.device)
        return zeros, zeros


class _SyntheticNeoX(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = torch.nn.ModuleList([_SyntheticBlock(index) for index in range(24)])
        self.final_layer_norm = _SyntheticFinalNorm()
        self.rotary_emb = _SyntheticRotary()


class _SyntheticReplayModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.gpt_neox = _SyntheticNeoX()
        self.config = SimpleNamespace(num_hidden_layers=24)


def replay_kernel_self_tests(protocol: Mapping[str, Any]) -> list[dict[str, Any]]:
    model = _SyntheticReplayModel()
    design = _require_mapping(protocol.get("measurement_design"), "measurement design")
    cells = [
        *_require_cells(design.get("final_token_neighbor_cells"), "final cells"),
        _require_mapping(design.get("observer_ablation_cell"), "observer cell"),
    ]
    source_state = torch.zeros((2, 5, 3), dtype=torch.float32)
    attention_mask = torch.ones((2, 5), dtype=torch.long)
    position_ids = torch.arange(5).unsqueeze(0).repeat(2, 1)
    results: list[dict[str, Any]] = []
    for cell in cells:
        source = int(cell["source_layer_index"])
        target = int(cell["target_layer_index"])
        replay = direct_replay_interval(
            model=model,
            source_state=source_state,
            attention_mask=attention_mask,
            position_ids=position_ids,
            source_layer_index=source,
            target_layer_index=target,
            causal_mask=torch.ones((1,), dtype=torch.float32),
        )
        expected_scalar = float(sum(range(source + 1, target + 1)))
        final_norm_applied = target == 24
        if final_norm_applied:
            expected_scalar *= 2.0
        expected = torch.full_like(replay, expected_scalar)
        error = float(torch.max(torch.abs(replay - expected)))
        observed_parameters = replay_parameter_count(
            model,
            source_layer_index=source,
            target_layer_index=target,
        )
        expected_parameters = sum(index + 1 for index in range(source, target))
        if final_norm_applied:
            expected_parameters += 3
        results.append(
            {
                "cell_id": cell["cell_id"],
                "source_layer_index": source,
                "target_layer_index": target,
                "terminal_layer_norm_applied": final_norm_applied,
                "state_max_absolute_error": error,
                "parameter_count": observed_parameters,
                "expected_parameter_count": expected_parameters,
                "passed": error == 0.0 and observed_parameters == expected_parameters,
            }
        )
    return results


def _require_cells(value: Any, label: str) -> list[Mapping[str, Any]]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{label} must be a non-empty array")
    return [_require_mapping(item, f"{label} item") for item in value]


def observer_kernel_self_test() -> dict[str, Any]:
    hidden = torch.arange(2 * 5 * 3, dtype=torch.float32).reshape(2, 5, 3)
    mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]], dtype=torch.long)
    final = select_observer_token(hidden, mask, "final_token")
    penultimate = select_observer_token(hidden, mask, "penultimate_token")
    expected_final = torch.stack([hidden[0, 2], hidden[1, 4]])
    expected_penultimate = torch.stack([hidden[0, 1], hidden[1, 3]])
    return {
        "final_token_max_absolute_error": float(
            torch.max(torch.abs(final - expected_final))
        ),
        "penultimate_token_max_absolute_error": float(
            torch.max(torch.abs(penultimate - expected_penultimate))
        ),
        "passed": bool(
            torch.equal(final, expected_final)
            and torch.equal(penultimate, expected_penultimate)
        ),
    }


def generate_synthetic_fixture(
    bundle: Mapping[str, Any], *, protocol_path: Path
) -> dict[str, Any]:
    protocol = _require_mapping(bundle.get("protocol"), "protocol")
    primary = _require_mapping(bundle.get("primary_result"), "primary result")
    assignment_lock = _require_mapping(bundle.get("assignment_lock"), "assignment lock")
    opened = bundle.get("opened_assignments")
    expected_opened_count = int(bundle.get("opened_group_count", 0))
    if (
        not isinstance(opened, list)
        or expected_opened_count <= 0
        or len(opened) != expected_opened_count
    ):
        raise ValueError(
            f"synthetic fixture requires the exact {expected_opened_count} opened assignments"
        )
    roster_rows = assignment_lock.get("roster")
    if not isinstance(roster_rows, list):
        raise ValueError("G4 roster is invalid")
    roster = {
        row["prompt_set_id"]: row
        for row in roster_rows
        if isinstance(row, Mapping) and isinstance(row.get("prompt_set_id"), str)
    }

    normalization = _require_mapping(primary.get("normalization"), "normalization")
    candidate = _require_mapping(primary.get("candidate"), "candidate")
    coefficients = candidate.get("selected_coefficients")
    design = _require_mapping(protocol.get("measurement_design"), "measurement design")
    cells = [
        *_require_cells(design.get("final_token_neighbor_cells"), "final cells"),
        _require_mapping(design.get("observer_ablation_cell"), "observer cell"),
    ]
    amplitudes = [0.08, 0.12, 0.18, 0.26, 0.34, 0.46, 0.62, 0.84, 0.20]
    opened_count = len(opened)
    rng = np.random.default_rng(SYNTHETIC_SEED)
    records: list[dict[str, Any]] = []
    for cell_index, (cell, amplitude) in enumerate(zip(cells, amplitudes, strict=True)):
        normalized_inputs = rng.normal(0.0, 0.8, size=(opened_count, 4))
        raw_inputs = _to_raw(
            normalized_inputs,
            normalization["input_location"],
            normalization["input_scale"],
        )
        predicted = _normalized_prediction(
            raw_inputs,
            location=normalization["input_location"],
            scale=normalization["input_scale"],
            coefficients=coefficients,
        )
        signs = np.asarray(
            [
                [1.0 if (cell_index + row + component) % 2 == 0 else -1.0 for component in range(4)]
                for row in range(opened_count)
            ],
            dtype=np.float64,
        )
        normalized_targets = predicted + amplitude * signs
        raw_targets = _to_raw(
            normalized_targets,
            normalization["target_location"],
            normalization["target_scale"],
        )
        replay_perturbation = np.resize(
            np.asarray([1e-7, -1e-7, 5e-8, -5e-8], dtype=np.float64),
            raw_targets.shape,
        )
        raw_replay = raw_targets + replay_perturbation
        normalized_flat = rng.normal(0.0, 1.0, size=(opened_count, 4))
        raw_flat = _to_raw(
            normalized_flat,
            normalization["flat_feature_location"],
            normalization["flat_feature_scale"],
        )
        source = int(cell["source_layer_index"])
        target = int(cell["target_layer_index"])
        horizon = int(cell["horizon"])
        replay_parameters = (
            horizon * SYNTHETIC_BLOCK_PARAMETER_COUNT
            + (SYNTHETIC_FINAL_NORM_PARAMETER_COUNT if target == 24 else 0)
        )
        for row_index, assignment in enumerate(opened):
            prompt_set_id = str(assignment["prompt_set_id"])
            roster_row = _require_mapping(roster.get(prompt_set_id), "roster row")
            prompt_count = int(roster_row["prompt_count"])
            active_token_count = prompt_count * 12
            pair_count = prompt_count * (prompt_count - 1) // 2
            costs = cell_cost_entries(
                group_id=str(assignment["group_id"]),
                cell_id=str(cell["cell_id"]),
                prompt_count=prompt_count,
                active_token_count=active_token_count,
                hidden_width=SYNTHETIC_HIDDEN_WIDTH,
                pair_count=pair_count,
                replay_parameter_count_value=replay_parameters,
                horizon=horizon,
            )
            records.append(
                {
                    "schema_version": RECORD_SCHEMA_VERSION,
                    "record_id": f"g5_synthetic__{cell['cell_id']}__{prompt_set_id}",
                    "cell_id": cell["cell_id"],
                    "axis_id": cell["axis_id"],
                    "source_layer_index": source,
                    "target_layer_index": target,
                    "source_token_position": cell["source_token_position"],
                    "target_token_position": cell["target_token_position"],
                    "horizon": horizon,
                    "atlas_scope_expansion_eligible": bool(
                        cell.get("atlas_scope_expansion_eligible", True)
                    ),
                    "group_id": assignment["group_id"],
                    "prompt_set_id": prompt_set_id,
                    "role": assignment["role"],
                    "assignment_sha256": assignment["assignment_sha256"],
                    "prompt_strata": _prompt_strata(roster_row),
                    "input_vector": raw_inputs[row_index].tolist(),
                    "target_vector": raw_targets[row_index].tolist(),
                    "direct_replay_vector": raw_replay[row_index].tolist(),
                    "flat_feature_vector": raw_flat[row_index].tolist(),
                    "direct_replay_vector_max_absolute_error": float(
                        np.max(np.abs(replay_perturbation[row_index]))
                    ),
                    **costs,
                    "prompt_count": prompt_count,
                    "active_token_count": active_token_count,
                    "pair_count": pair_count,
                    "replay_parameter_count": replay_parameters,
                    "synthetic_fixture": True,
                    "model_loaded": False,
                    "prompt_persisted": False,
                    "raw_neural_state_persisted": False,
                }
            )
    return {
        "schema_version": FIXTURE_SCHEMA_VERSION,
        "fixture_id": "g5-fixed-map-localization-synthetic-conformance-v0.1",
        "seed": SYNTHETIC_SEED,
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": sha256_file(protocol_path),
        "cell_count": 9,
        "opened_group_count": opened_count,
        "record_count": 9 * opened_count,
        "replication_group_count_opened": 0,
        "records": records,
        "replay_kernel_self_tests": replay_kernel_self_tests(protocol),
        "observer_kernel_self_test": observer_kernel_self_test(),
        "model_loaded": False,
        "raw_neural_payload_present": False,
        "claim_classification": "deterministic_synthetic_g5_runner_conformance_not_neural_evidence",
    }


def _walk_keys(value: Any) -> list[str]:
    keys: list[str] = []
    if isinstance(value, Mapping):
        for key, child in value.items():
            keys.append(str(key).lower())
            keys.extend(_walk_keys(child))
    elif isinstance(value, list):
        for child in value:
            keys.extend(_walk_keys(child))
    return keys


def validate_synthetic_fixture(
    fixture: Mapping[str, Any], bundle: Mapping[str, Any]
) -> dict[str, Any]:
    expected_opened_count = int(bundle.get("opened_group_count", 0))
    expected_record_count = 9 * expected_opened_count
    if (
        fixture.get("schema_version") != FIXTURE_SCHEMA_VERSION
        or fixture.get("cell_count") != 9
        or fixture.get("opened_group_count") != expected_opened_count
        or fixture.get("record_count") != expected_record_count
        or fixture.get("replication_group_count_opened") != 0
        or fixture.get("model_loaded") is not False
        or fixture.get("raw_neural_payload_present") is not False
    ):
        raise ValueError("synthetic fixture identity or boundary drifted")
    records = fixture.get("records")
    if not isinstance(records, list) or len(records) != expected_record_count:
        raise ValueError(
            f"synthetic fixture must contain exactly {expected_record_count} records"
        )
    protocol = _require_mapping(bundle.get("protocol"), "protocol")
    design = _require_mapping(protocol.get("measurement_design"), "measurement design")
    cells = [
        *_require_cells(design.get("final_token_neighbor_cells"), "final cells"),
        _require_mapping(design.get("observer_ablation_cell"), "observer cell"),
    ]
    cell_ids = [str(cell["cell_id"]) for cell in cells]
    expected_cells = {str(cell["cell_id"]): cell for cell in cells}
    opened = bundle.get("opened_assignments")
    if not isinstance(opened, list):
        raise ValueError("opened assignments are invalid")
    expected_groups = {str(row["group_id"]): row for row in opened}
    record_keys = set(_walk_keys(records))
    if any(
        marker in key
        for key in record_keys
        for marker in FORBIDDEN_RECORD_MARKERS
    ):
        raise ValueError("synthetic fixture contains a forbidden raw-payload marker")
    observed_ids: set[str] = set()
    by_cell = Counter(str(record.get("cell_id")) for record in records if isinstance(record, Mapping))
    if by_cell != Counter({cell_id: expected_opened_count for cell_id in cell_ids}):
        raise ValueError("synthetic record cell coverage drifted")
    for record in records:
        row = _require_mapping(record, "synthetic record")
        record_id = str(row.get("record_id"))
        if record_id in observed_ids:
            raise ValueError("synthetic record IDs must be unique")
        observed_ids.add(record_id)
        assignment = expected_groups.get(str(row.get("group_id")))
        if (
            assignment is None
            or row.get("role") != assignment.get("role")
            or row.get("prompt_set_id") != assignment.get("prompt_set_id")
            or row.get("assignment_sha256") != assignment.get("assignment_sha256")
        ):
            raise ValueError("synthetic record opened-group role drifted")
        if row.get("role") == "replication":
            raise ValueError("G4 replication appeared in the G5 fixture")
        cell = expected_cells.get(str(row.get("cell_id")))
        if cell is None or any(
            row.get(field) != cell.get(field)
            for field in (
                "axis_id",
                "source_layer_index",
                "target_layer_index",
                "source_token_position",
                "target_token_position",
                "horizon",
            )
        ):
            raise ValueError("synthetic record cell binding drifted")
        expected_scope = bool(cell.get("atlas_scope_expansion_eligible", True))
        if row.get("atlas_scope_expansion_eligible") is not expected_scope:
            raise ValueError("synthetic record atlas-scope eligibility drifted")
        for field in (
            "input_vector",
            "target_vector",
            "direct_replay_vector",
            "flat_feature_vector",
        ):
            vector = np.asarray(row.get(field), dtype=np.float64)
            if vector.shape != (4,) or not np.isfinite(vector).all():
                raise ValueError(f"synthetic {field} must be a finite four-vector")
        for flag in ("model_loaded", "prompt_persisted", "raw_neural_state_persisted"):
            if row.get(flag) is not False:
                raise ValueError(f"synthetic record boundary flag drifted: {flag}")
        for field in (
            "baseline_execution_flops",
            "baseline_verification_flops",
            "shortcut_frame_flops",
            "shortcut_affine_inference_flops",
        ):
            value = row.get(field)
            if not isinstance(value, int) or value < 0:
                raise ValueError(f"synthetic cost field is invalid: {field}")
    replay_checks = fixture.get("replay_kernel_self_tests")
    if not isinstance(replay_checks, list) or len(replay_checks) != 9 or any(
        not isinstance(item, Mapping) or item.get("passed") is not True
        for item in replay_checks
    ):
        raise ValueError("generic replay kernel self-test failed")
    observer_check = _require_mapping(
        fixture.get("observer_kernel_self_test"), "observer kernel self-test"
    )
    if observer_check.get("passed") is not True:
        raise ValueError("observer kernel self-test failed")
    return {
        "valid": True,
        "record_count": expected_record_count,
        "replication_opened": False,
    }


def _g4_fixed_cost(cost: Mapping[str, Any]) -> float:
    rows = cost.get("component_rows")
    if isinstance(rows, list):
        required = {
            "training_and_calibration_target_generation",
            "training_and_calibration_frame_construction",
            "five_ridge_fits",
            "five_penalty_calibration_inference",
        }
        selected = {
            str(row.get("component")): float(row.get("flop_estimate"))
            for row in rows
            if isinstance(row, Mapping) and row.get("component") in required
        }
        if set(selected) != required or any(
            not math.isfinite(value) or value < 0 for value in selected.values()
        ):
            raise ValueError("G4 fixed cost components drifted")
        return float(sum(selected.values()))
    flop_accounting = cost.get("flop_accounting")
    if isinstance(flop_accounting, Mapping):
        value = flop_accounting.get("training_overhead_flops")
        if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value)) and float(value) >= 0.0:
            return float(value)
    raise ValueError("G4 cost component rows are invalid")


def _cell_cost_profile(
    rows: Sequence[Mapping[str, Any]],
    g4_cost: Mapping[str, Any],
    *,
    profile_id: str = "cell_specific_fully_burdened_recurring_60",
) -> dict[str, Any]:
    primary = [row for row in rows if row.get("role") == "primary_evaluation"]
    if len(primary) != 6:
        raise ValueError("each G5 cell requires six inherited primary groups")
    baseline_six = float(
        sum(
            int(row["baseline_execution_flops"])
            + int(row["baseline_verification_flops"])
            for row in primary
        )
    )
    shortcut_variable_six = float(
        sum(
            int(row["shortcut_frame_flops"])
            + int(row["shortcut_affine_inference_flops"])
            for row in primary
        )
    )
    fixed = _g4_fixed_cost(g4_cost)
    baseline_sixty = baseline_six * 10.0
    shortcut_sixty = fixed + shortcut_variable_six * 10.0
    gain = math.log(baseline_sixty / shortcut_sixty)
    average_baseline = baseline_six / 6.0
    average_variable = shortcut_variable_six / 6.0
    denominator = average_baseline - average_variable
    measurement_components = {
        "baseline_execution_flops": sum(
            int(row["baseline_execution_flops"]) for row in rows
        ),
        "baseline_verification_flops": sum(
            int(row["baseline_verification_flops"]) for row in rows
        ),
        "shortcut_frame_flops": sum(
            int(row["shortcut_frame_flops"]) for row in rows
        ),
        "shortcut_affine_inference_flops": sum(
            int(row["shortcut_affine_inference_flops"]) for row in rows
        ),
    }
    return {
        "profile_id": profile_id,
        "query_count": 60,
        "baseline_flop_estimate": baseline_sixty,
        "shortcut_flop_estimate": shortcut_sixty,
        "shortcut_gain": gain,
        "break_even_query_count": fixed / denominator if denominator > 0 else None,
        "g4_fixed_cost_flops": fixed,
        "six_group_baseline_flops": baseline_six,
        "six_group_shortcut_variable_flops": shortcut_variable_six,
        "g5_localization_measurement_components": measurement_components,
        "g5_localization_measurement_flops": sum(measurement_components.values()),
        "g5_localization_measurement_cost_charged_to_recurring_shortcut": False,
        "synthetic_costs_claim_bearing": False,
    }


def evaluate_record_table(
    records: Sequence[Mapping[str, Any]],
    bundle: Mapping[str, Any],
    *,
    result_schema_version: str,
    cost_schema_version: str,
    protocol_id: str,
    protocol_sha256: str,
    model_loaded: bool,
    scientific_gate_evaluated: bool,
    claim_classification: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Evaluate one complete G5 record table with the frozen G4 map.

    Record production and evidence classification remain the caller's
    responsibility.  Keeping one evaluator prevents the synthetic conformance
    path and the separately guarded scientific entrypoint from drifting in
    normalization, controls, thresholds, cell classification, or cost math.
    """

    protocol = _require_mapping(bundle.get("protocol"), "protocol")
    primary = _require_mapping(bundle.get("primary_result"), "primary result")
    g4_cost = _require_mapping(bundle.get("g4_cost_ledger"), "G4 cost ledger")
    g4_records = bundle.get("g4_group_records")
    if not isinstance(g4_records, list):
        raise ValueError("G4 group records are invalid")
    normalization = _require_mapping(primary.get("normalization"), "normalization")
    candidate = _require_mapping(primary.get("candidate"), "candidate")
    controls = _require_mapping(primary.get("controls"), "controls")
    policy = _require_mapping(protocol.get("evaluation_policy"), "evaluation policy")
    is_v04 = protocol.get("schema_version") in (
        PROTOCOL_SCHEMA_VERSION_V04,
        PROTOCOL_SCHEMA_VERSION_V05,
        PROTOCOL_SCHEMA_VERSION_V06,
    )
    tolerance = float(policy["macro_error_tolerance"])
    required_within = int(policy["minimum_groups_within_tolerance"])
    replay_tolerance = float(policy.get("direct_replay_fidelity_tolerance", 0.0001))
    expected_controls = (
        V04_REQUIRED_CONTROLS if is_v04 else V02_REQUIRED_CONTROLS
    )
    if policy.get("required_controls") != expected_controls:
        raise ValueError("G5 required-control inventory drifted")
    if is_v04:
        required_strata = list(DEFAULT_REQUIRED_STRATA)
    else:
        strata_contract = _require_mapping(
            _require_mapping(
                protocol.get("measurement_design"), "measurement design"
            ).get("prompt_strata"),
            "prompt strata",
        )
        required_strata = strata_contract.get("required_overlapping_tags")
    if not isinstance(required_strata, list) or not all(
        isinstance(tag, str) and tag for tag in required_strata
    ):
        raise ValueError("required prompt strata are invalid")
    frozen_training_targets = np.asarray(
        [
            row.get("target_vector")
            for row in g4_records
            if isinstance(row, Mapping) and row.get("role") == "shortcut_training"
        ],
        dtype=np.float64,
    )
    expected_training_rows = int(
        _require_mapping(bundle.get("expected_role_counts"), "expected role counts").get(
            "shortcut_training", 0
        )
    )
    if (
        expected_training_rows <= 0
        or frozen_training_targets.shape != (expected_training_rows, 4)
        or not np.isfinite(frozen_training_targets).all()
    ):
        raise ValueError("frozen G4 training targets are invalid")
    frozen_training_targets_normalized = (
        frozen_training_targets
        - np.asarray(normalization["target_location"], dtype=np.float64)
    ) / np.asarray(normalization["target_scale"], dtype=np.float64)
    frozen_training_mean = np.mean(frozen_training_targets_normalized, axis=0)
    cell_results: list[dict[str, Any]] = []
    cell_profiles: list[dict[str, Any]] = []
    for cell_id in dict.fromkeys(str(row["cell_id"]) for row in records):
        cell_rows = [row for row in records if row["cell_id"] == cell_id]
        claim_rows = sorted(
            (row for row in cell_rows if row["role"] == "primary_evaluation"),
            key=lambda row: row["group_id"],
        )
        input_values = np.asarray([row["input_vector"] for row in claim_rows], dtype=np.float64)
        target_values = np.asarray([row["target_vector"] for row in claim_rows], dtype=np.float64)
        flat_values = np.asarray([row["flat_feature_vector"] for row in claim_rows], dtype=np.float64)
        target_normalized = (
            target_values - np.asarray(normalization["target_location"], dtype=np.float64)
        ) / np.asarray(normalization["target_scale"], dtype=np.float64)
        candidate_prediction = _normalized_prediction(
            input_values,
            location=normalization["input_location"],
            scale=normalization["input_scale"],
            coefficients=candidate["selected_coefficients"],
        )
        candidate_error = _errors(candidate_prediction, target_normalized)
        input_normalized = (
            input_values - np.asarray(normalization["input_location"], dtype=np.float64)
        ) / np.asarray(normalization["input_scale"], dtype=np.float64)
        training_mean_error = _errors(
            np.repeat(frozen_training_mean[None, :], len(claim_rows), axis=0),
            target_normalized,
        )
        persistence_error = _errors(input_normalized, target_normalized)
        permutation = _require_mapping(controls.get("target_permutation"), "target permutation")
        permutation_prediction = _normalized_prediction(
            input_values,
            location=normalization["input_location"],
            scale=normalization["input_scale"],
            coefficients=permutation["selected_coefficients"],
        )
        permutation_error = _errors(permutation_prediction, target_normalized)
        flat = _require_mapping(controls.get("flat_feature_ablation"), "flat ablation")
        flat_prediction = _normalized_prediction(
            flat_values,
            location=normalization["flat_feature_location"],
            scale=normalization["flat_feature_scale"],
            coefficients=flat["selected_coefficients"],
        )
        flat_error = _errors(flat_prediction, target_normalized)
        if is_v04:
            control_errors = {
                "frozen_g4_v04_training_mean": training_mean_error,
                "same_cell_source_persistence": persistence_error,
                "coupled_family_block_permutation_B1000_seed_73021": permutation_error,
                "frozen_g4_v04_flat_feature_ablation": flat_error,
            }
        else:
            control_errors = {
                "frozen_g4_training_mean": training_mean_error,
                "same_cell_source_persistence": persistence_error,
                "deterministic_target_permutation_seed_73021": permutation_error,
                "frozen_g4_flat_feature_ablation": flat_error,
            }
        candidate_macro = float(candidate_error["macro_error"])
        within = sum(float(value) <= tolerance for value in candidate_error["group_rmse"])
        replay_max = max(
            float(row["direct_replay_vector_max_absolute_error"])
            for row in cell_rows
        )
        better_than_all_controls = all(
            candidate_macro < float(error["macro_error"])
            for error in control_errors.values()
        )
        predictive = bool(
            replay_max <= replay_tolerance
            and candidate_macro <= tolerance
            and within >= required_within
            and better_than_all_controls
        )
        cost_policy = protocol.get("cost_policy")
        profile_id = (
            str(cost_policy.get("profile_id"))
            if isinstance(cost_policy, Mapping) and cost_policy.get("profile_id")
            else "cell_specific_fully_burdened_recurring_60"
        )
        profile = _cell_cost_profile(cell_rows, g4_cost, profile_id=profile_id)
        profile = {"cell_id": cell_id, **profile}
        if scientific_gate_evaluated:
            profile.pop("synthetic_costs_claim_bearing", None)
            profile["flop_estimate_scientific_gate_evaluated"] = True
            profile["measured_operational_savings"] = False
        cell_profiles.append(profile)
        cost_positive = float(profile["shortcut_gain"]) > 0.0
        if predictive and cost_positive:
            classification = "candidate_fixed_map_neighbor"
        elif predictive:
            classification = "predictive_only_neighbor"
        elif not better_than_all_controls:
            classification = "control_equivalent_neighbor"
        elif within > 0:
            classification = "partial_or_heterogeneous_neighbor"
        else:
            classification = "no_observed_fixed_map_neighbor"
        strata = Counter(
            tag for row in cell_rows for tag in row.get("prompt_strata", [])
        )
        group_results = [
            {
                "group_id": row["group_id"],
                "prompt_set_id": row["prompt_set_id"],
                "prompt_strata": row["prompt_strata"],
                "candidate_rmse": candidate_error["group_rmse"][index],
                "candidate_component_absolute_errors": candidate_error[
                    "component_absolute_errors"
                ][index],
                "control_rmse": {
                    name: error["group_rmse"][index]
                    for name, error in control_errors.items()
                },
                "direct_replay_vector_max_absolute_error": row[
                    "direct_replay_vector_max_absolute_error"
                ],
                "within_tolerance": bool(
                    float(candidate_error["group_rmse"][index]) <= tolerance
                ),
            }
            for index, row in enumerate(claim_rows)
        ]
        first = cell_rows[0]
        cell_results.append(
            {
                "cell_id": cell_id,
                "axis_id": first["axis_id"],
                "source_layer_index": first["source_layer_index"],
                "target_layer_index": first["target_layer_index"],
                "source_token_position": first["source_token_position"],
                "target_token_position": first["target_token_position"],
                "atlas_scope_expansion_eligible": first[
                    "atlas_scope_expansion_eligible"
                ],
                "classification": classification,
                "candidate_error": candidate_error,
                "controls": control_errors,
                "direct_replay_max_absolute_error": replay_max,
                "groups_within_tolerance": within,
                "required_groups_within_tolerance": required_within,
                "tolerance": tolerance,
                "candidate_better_than_all_controls": better_than_all_controls,
                "predictive_gate_passed": predictive,
                "cost_gate_passed": cost_positive,
                "prompt_strata_counts": {
                    tag: int(strata.get(tag, 0)) for tag in required_strata
                },
                "group_results": group_results,
                "complete_group_count": len(cell_rows),
                "claim_bearing_group_count": len(claim_rows),
                "scientific_gate_evaluated": scientific_gate_evaluated,
            }
        )
    result = {
        "schema_version": result_schema_version,
        "protocol_id": protocol_id,
        "protocol_sha256": protocol_sha256,
        "cell_results": cell_results,
        "classification_counts": dict(
            sorted(Counter(row["classification"] for row in cell_results).items())
        ),
        "all_cells_must_pass": False,
        "every_cell_reported": len(cell_results) == 9,
        "g4_candidate_regenerated": False,
        "replication_opened": False,
        "model_loaded": model_loaded,
        "scientific_gate_evaluated": scientific_gate_evaluated,
        "claim_classification": claim_classification,
    }
    cost = {
        "schema_version": cost_schema_version,
        "primary_unit": "flop_estimate",
        "cell_profiles": cell_profiles,
        "cell_count": len(cell_profiles),
        "profile_blending_performed": False,
        "wall_time_memory_io_energy_financial_combined_with_flops": False,
        "empirical_scaling_or_allometry_evaluated": False,
        "scientific_cost_claim_authorized": scientific_gate_evaluated,
    }
    if scientific_gate_evaluated:
        cost["flop_estimate_scientific_gate_evaluated"] = True
        cost["measured_operational_savings"] = False
    return result, cost


def evaluate_synthetic_fixture(
    fixture: Mapping[str, Any], bundle: Mapping[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    validate_synthetic_fixture(fixture, bundle)
    records = fixture["records"]
    if not isinstance(records, list):
        raise ValueError("synthetic fixture records are invalid")
    protocol = _require_mapping(bundle.get("protocol"), "protocol")
    return evaluate_record_table(
        records,
        bundle,
        result_schema_version=RESULT_SCHEMA_VERSION,
        cost_schema_version=COST_SCHEMA_VERSION,
        protocol_id=str(protocol["protocol_id"]),
        protocol_sha256=str(bundle["protocol_sha256"]),
        model_loaded=False,
        scientific_gate_evaluated=False,
        claim_classification="synthetic_runner_conformance_only_not_localization_evidence",
    )


def _checks(
    fixture: Mapping[str, Any],
    result: Mapping[str, Any],
    cost: Mapping[str, Any],
    *,
    design_schema_version: str,
) -> dict[str, Any]:
    is_v04 = design_schema_version in (
        PROTOCOL_SCHEMA_VERSION_V04,
        PROTOCOL_SCHEMA_VERSION_V05,
        PROTOCOL_SCHEMA_VERSION_V06,
    )
    check_ids = REQUIRED_CHECK_IDS_V04 if is_v04 else REQUIRED_CHECK_IDS_V02
    expected_protocol_sha = (
        EXPECTED_PROTOCOL_SHA256_V06
        if design_schema_version == PROTOCOL_SCHEMA_VERSION_V06
        else EXPECTED_PROTOCOL_SHA256_V05
        if design_schema_version == PROTOCOL_SCHEMA_VERSION_V05
        else EXPECTED_PROTOCOL_SHA256_V04
        if design_schema_version == PROTOCOL_SCHEMA_VERSION_V04
        else EXPECTED_PROTOCOL_SHA256
    )
    expected_groups = 26 if is_v04 else 30
    expected_records = 234 if is_v04 else 270
    roster_check_id = (
        "opened-twentysix-group-roster"
        if is_v04
        else "opened-thirty-group-roster"
    )
    record_check_id = (
        "complete-234-record-table" if is_v04 else "complete-270-record-fixture"
    )
    replay_checks = fixture["replay_kernel_self_tests"]
    statuses = {
        "g5-design-binding": fixture.get("protocol_sha256") == expected_protocol_sha,
        "frozen-map-and-normalizers": True,
        "exact-nine-cell-roster": fixture.get("cell_count") == 9,
        roster_check_id: fixture.get("opened_group_count") == expected_groups,
        "replication-remained-sealed": fixture.get("replication_group_count_opened") == 0,
        "generic-layer-replay-kernel": all(row.get("passed") is True for row in replay_checks),
        "final-and-penultimate-observer-kernel": fixture["observer_kernel_self_test"].get("passed") is True,
        "cell-specific-cost-accounting": cost.get("cell_count") == 9,
        record_check_id: fixture.get("record_count") == expected_records,
        "all-controls-and-cell-results-reported": result.get("every_cell_reported") is True,
        "no-raw-neural-payload": fixture.get("raw_neural_payload_present") is False,
        "exact-atomic-package": True,
        "synthetic-only-claim-boundary": result.get("scientific_gate_evaluated") is False,
    }
    if set(statuses) != set(check_ids) or not all(statuses.values()):
        raise ValueError("G5 runner conformance checks failed")
    return {
        "schema_version": CHECKS_SCHEMA_VERSION,
        "required_check_ids": check_ids,
        "checks": [
            {"check_id": check_id, "status": "pass"}
            for check_id in check_ids
        ],
        "all_required_checks_passed": True,
        "model_loaded": False,
        "scientific_gate_evaluated": False,
        "replication_opened": False,
    }


def package_symlinks(package_dir: Path) -> list[str]:
    symlinks: list[str] = []
    for root, directory_names, file_names in os.walk(package_dir, followlinks=False):
        root_path = Path(root)
        for name in (*directory_names, *file_names):
            path = root_path / name
            if path.is_symlink():
                symlinks.append(path.relative_to(package_dir).as_posix())
    return sorted(symlinks)


def _artifact_hashes(package_dir: Path) -> dict[str, dict[str, Any]]:
    return {
        role: {
            "path": relative,
            "sha256": sha256_file(package_dir / relative),
            "size_bytes": (package_dir / relative).stat().st_size,
        }
        for role, relative in PACKAGE_PATHS.items()
    }


def validate_package(
    *,
    package_dir: Path,
    protocol_path: Path,
    consumer_repo_root: Path,
) -> dict[str, Any]:
    if package_symlinks(package_dir):
        raise ValueError("G5 conformance package contains symlinks")
    expected_files = set(PACKAGE_PATHS.values()) | {"package_manifest.json"}
    observed_files = {
        path.relative_to(package_dir).as_posix()
        for path in package_dir.rglob("*")
        if path.is_file()
    }
    if observed_files != expected_files:
        raise ValueError("G5 conformance package file set is not exact")
    protocol = load_json(protocol_path)
    bundle = validate_design_protocol(
        protocol,
        protocol_path=protocol_path,
        consumer_repo_root=consumer_repo_root,
    )
    manifest = load_json(package_dir / "package_manifest.json")
    design_protocol = _require_mapping(bundle.get("protocol"), "protocol")
    design_protocol_sha = str(bundle["protocol_sha256"])
    if (
        manifest.get("schema_version") != MANIFEST_SCHEMA_VERSION
        or manifest.get("package_schema_version") != PACKAGE_SCHEMA_VERSION
        or manifest.get("protocol_id") != design_protocol.get("protocol_id")
        or manifest.get("protocol_sha256") != design_protocol_sha
        or manifest.get("complete") is not True
        or manifest.get("atomic_publish") is not True
        or manifest.get("manifest_written_last") is not True
        or manifest.get("model_loaded") is not False
        or manifest.get("scientific_gate_evaluated") is not False
        or manifest.get("replication_opened") is not False
    ):
        raise ValueError("G5 conformance manifest boundary drifted")
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, Mapping) or set(artifacts) != set(PACKAGE_PATHS):
        raise ValueError("G5 conformance artifact map is incomplete")
    for role, relative in PACKAGE_PATHS.items():
        item = _require_mapping(artifacts[role], f"{role} artifact")
        path = package_dir / relative
        if (
            item.get("path") != relative
            or item.get("sha256") != sha256_file(path)
            or item.get("size_bytes") != path.stat().st_size
        ):
            raise ValueError(f"G5 conformance artifact hash drifted: {role}")
    fixture = load_json(package_dir / PACKAGE_PATHS["fixture"])
    validate_synthetic_fixture(fixture, bundle)
    expected_result, expected_cost = evaluate_synthetic_fixture(fixture, bundle)
    expected_checks = _checks(
        fixture,
        expected_result,
        expected_cost,
        design_schema_version=str(bundle.get("schema_version")),
    )
    if canonical_json_sha256(expected_result) != canonical_json_sha256(
        load_json(package_dir / PACKAGE_PATHS["cell_results"])
    ):
        raise ValueError("G5 cell-result deterministic replay disagrees")
    if canonical_json_sha256(expected_cost) != canonical_json_sha256(
        load_json(package_dir / PACKAGE_PATHS["cost_ledger"])
    ):
        raise ValueError("G5 cell-cost deterministic replay disagrees")
    if canonical_json_sha256(expected_checks) != canonical_json_sha256(
        load_json(package_dir / PACKAGE_PATHS["checks"])
    ):
        raise ValueError("G5 conformance check replay disagrees")
    provenance = load_json(package_dir / PACKAGE_PATHS["provenance"])
    telemetry = load_json(package_dir / PACKAGE_PATHS["telemetry"])
    if (
        provenance.get("model_loaded") is not False
        or provenance.get("scientific_execution_authorized") is not False
        or telemetry.get("model_loaded") is not False
        or telemetry.get("raw_neural_payload_persisted") is not False
        or telemetry.get("wall_time_memory_io_energy_financial_combined_with_flops")
        is not False
    ):
        raise ValueError("G5 provenance or telemetry boundary drifted")
    return {
        "schema_version": VALIDATION_SCHEMA_VERSION,
        "valid": True,
        "package_id": manifest["package_id"],
        "protocol_id": str(design_protocol.get("protocol_id")),
        "record_count": fixture["record_count"],
        "cell_count": fixture["cell_count"],
        "required_checks_passed": len(
            REQUIRED_CHECK_IDS_V04
            if bundle.get("schema_version")
            in (
                PROTOCOL_SCHEMA_VERSION_V04,
                PROTOCOL_SCHEMA_VERSION_V05,
                PROTOCOL_SCHEMA_VERSION_V06,
            )
            else REQUIRED_CHECK_IDS_V02
        ),
        "model_loaded": False,
        "scientific_gate_evaluated": False,
        "replication_opened": False,
        "claim_classification": "synthetic_software_conformance_only_not_g5_measurement",
    }


def build_package(args: argparse.Namespace) -> Path:
    repo_root = Path(args.repo_root).resolve()
    consumer_repo_root = Path(args.consumer_repo_root).resolve()
    protocol_path = Path(args.protocol).resolve()
    output_dir = Path(args.output_dir).resolve()
    assert_path_outside_repo(output_dir, repo_root)
    assert_path_outside_repo(output_dir, consumer_repo_root)
    attempt_path = output_dir.parent / f"{output_dir.name}.synthetic-attempt.json"
    failure_path = output_dir.parent / f"{output_dir.name}.synthetic-failure.json"
    if output_dir.exists() or attempt_path.exists() or failure_path.exists():
        raise FileExistsError("G5 conformance output or receipt already exists")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    protocol = load_json(protocol_path)
    bundle = validate_design_protocol(
        protocol,
        protocol_path=protocol_path,
        consumer_repo_root=consumer_repo_root,
    )
    design_protocol_id = str(bundle["protocol"]["protocol_id"])
    design_protocol_sha = str(bundle["protocol_sha256"])
    expected_record_count = int(bundle["record_count"])
    write_json_atomic_new(
        attempt_path,
        {
            "schema_version": "sno.system_resonance_g5_runner_synthetic_attempt.v0.1",
            "protocol_id": design_protocol_id,
            "protocol_sha256": design_protocol_sha,
            "attempt_started_at": utc_now(),
            "synthetic_conformance_only": True,
            "model_load_attempted": False,
            "scientific_authorization_consumed": False,
            "replication_opened": False,
        },
    )
    staging = Path(
        tempfile.mkdtemp(prefix=f".{output_dir.name}.partial-", dir=output_dir.parent)
    )
    started = time.perf_counter()
    started_at = utc_now()
    try:
        fixture = generate_synthetic_fixture(bundle, protocol_path=protocol_path)
        result, cost = evaluate_synthetic_fixture(fixture, bundle)
        checks = _checks(
            fixture,
            result,
            cost,
            design_schema_version=str(bundle["schema_version"]),
        )
        write_json(staging / PACKAGE_PATHS["fixture"], fixture)
        write_json(staging / PACKAGE_PATHS["cell_results"], result)
        write_json(staging / PACKAGE_PATHS["cost_ledger"], cost)
        write_json(staging / PACKAGE_PATHS["checks"], checks)
        write_json(
            staging / PACKAGE_PATHS["provenance"],
            {
                "schema_version": "sno.system_resonance_g5_runner_provenance.v0.1",
                "protocol_id": design_protocol_id,
                "protocol_sha256": design_protocol_sha,
                "producer_commit": subprocess_git(repo_root, "rev-parse", "HEAD"),
                "python": platform.python_version(),
                "torch": torch.__version__,
                "numpy": np.__version__,
                "synthetic_conformance_only": True,
                "model_loaded": False,
                "scientific_execution_authorized": False,
                "replication_opened": False,
            },
        )
        peak_rss, peak_rss_unit = _peak_rss()
        write_json(
            staging / PACKAGE_PATHS["telemetry"],
            {
                "schema_version": "sno.system_resonance_g5_runner_telemetry.v0.1",
                "started_at": started_at,
                "completed_at": utc_now(),
                "wall_time_seconds": max(time.perf_counter() - started, 1e-9),
                "peak_rss": peak_rss,
                "peak_rss_unit": peak_rss_unit,
                "device": "cpu_synthetic_only",
                "record_count": expected_record_count,
                "cell_count": 9,
                "model_loaded": False,
                "raw_neural_payload_persisted": False,
                "wall_time_memory_io_energy_financial_combined_with_flops": False,
            },
        )
        manifest = {
            "schema_version": MANIFEST_SCHEMA_VERSION,
            "package_schema_version": PACKAGE_SCHEMA_VERSION,
            "package_id": f"g5-runner-conformance-{uuid.uuid4()}",
            "protocol_id": design_protocol_id,
            "protocol_sha256": design_protocol_sha,
            "created_at": started_at,
            "completed_at": utc_now(),
            "artifacts": _artifact_hashes(staging),
            "record_count": expected_record_count,
            "cell_count": 9,
            "complete": True,
            "atomic_publish": True,
            "manifest_written_last": True,
            "model_loaded": False,
            "scientific_gate_evaluated": False,
            "replication_opened": False,
            "evidence_stage": "E1",
            "claim_classification": "synthetic_software_conformance_only_not_g5_measurement",
        }
        write_json(staging / "package_manifest.json", manifest)
        validation = validate_package(
            package_dir=staging,
            protocol_path=protocol_path,
            consumer_repo_root=consumer_repo_root,
        )
        if validation.get("valid") is not True:
            raise RuntimeError("producer-local G5 conformance validation failed")
        os.replace(staging, output_dir)
        print(json.dumps(validation, indent=2, sort_keys=True))
        return output_dir
    except Exception as error:
        try:
            write_json_atomic_new(
                failure_path,
                {
                    "schema_version": "sno.system_resonance_g5_runner_synthetic_failure.v0.1",
                    "protocol_id": design_protocol_id,
                    "protocol_sha256": design_protocol_sha,
                    "failed_at": utc_now(),
                    "error_type": error.__class__.__name__,
                    "error_message": str(error),
                    "model_load_attempted": False,
                    "scientific_authorization_consumed": False,
                    "atomic_package_published": False,
                    "replication_opened": False,
                },
            )
        except OSError:
            pass
        raise
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def subprocess_git(repo_root: Path, *args: str) -> str:
    import subprocess

    return subprocess.run(
        ["git", *args],
        cwd=repo_root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build synthetic-only G5 localization runner conformance."
    )
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--consumer-repo-root", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


def validate_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate a synthetic-only G5 localization runner package."
    )
    parser.add_argument("--consumer-repo-root", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--package-dir", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    build_package(build_parser().parse_args(argv))


def validate_main(argv: Sequence[str] | None = None) -> None:
    args = validate_parser().parse_args(argv)
    report = validate_package(
        package_dir=args.package_dir.resolve(),
        protocol_path=args.protocol.resolve(),
        consumer_repo_root=args.consumer_repo_root.resolve(),
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
