"""Guarded one-shot full-model visit-state capture for Inkling-2-Mini (v2).

The v2 capture is the successor to the consumed and failed v1 capture protocol.
It keeps the authorization-first design: the explicit
``--authorize-inkling2-model-atlas-capture-one-shot-v2`` flag is checked before
path resolution, protocol reads, model-directory access, model load, or output
creation. It captures all 49 visit states (48 layer visits plus the visit-48
final readout) for every group in the frozen v2 prompt roster and writes an
aggregate-only four-file package.

Unlike v1, degenerate visit states (identical structure-unit states after mean
aggregation, or constant/non-positive observed cosine distances) are recorded
as explicit abstentions with no vector and no imputation instead of raising in
the formal-v1 Spearman term. It never persists prompt text, hidden states,
logits, or weights.

oMLX/MLX is imported lazily only when the real model loader is used. Tests
inject a fake model loader, processor, and converters.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import shutil
import tempfile
import time
import uuid
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from neural_geometry import inkling2_observer as observer
from neural_geometry.inkling2_experiment_runner import (
    assert_outside_repo,
    canonical_json_sha256,
    load_json,
    load_omlx_model,
    sha256_file,
    tokenize_prompt,
    utc_now,
    verify_prompt_roster,
    write_json,
    write_json_atomic_new,
    write_jsonl,
)
from neural_geometry.inkling2_model_catalog import (
    CATALOG_CANONICAL_SHA256 as _BUILT_CATALOG_CANONICAL_SHA256,
    CATALOG_ID,
    CATALOG_SCHEMA_VERSION,
    build_inkling2_model_catalog,
)


PROTOCOL_PATH = Path(
    "protocols/measurement_contracts/"
    "neural_geometry_inkling2_model_atlas_capture_protocol_v2.json"
)
PROTOCOL_CANONICAL_SHA256 = (
    "42074efa1369064e54313db5896babb6a313a42c65e2fc6a6c3d424c3e3eb3ba"
)
PROTOCOL_FILE_SHA256 = (
    "6be083a4f4ca0cde89223ca8e2c312114bf54b5332331fabba171abe4230852a"
)
AUTHORIZATION_FLAG = "--authorize-inkling2-model-atlas-capture-one-shot-v2"
RESERVED_RUN_ID = "pythia410m-inkling2-mini-model-atlas-capture-20261227-v2"
ROSTER_PROTOCOL_PATH = Path(
    "protocols/measurement_contracts/"
    "neural_geometry_inkling2_mini_execution_protocol_v2.json"
)
ROSTER_PROTOCOL_CANONICAL_SHA256 = (
    "ed52c58e12aedf31c23abb97ca111acf60d41c38ffe20b50a905d36c09b47954"
)
ROSTER_PROTOCOL_FILE_SHA256 = (
    "55d9e49d88ce74972da21610b50423e1fa3b14234de4d4910400e2bc5d0ba150"
)
ROSTER_PROTOCOL_ID = "neural_geometry_inkling2_mini_execution_protocol_v2"
CATALOG_CANONICAL_SHA256 = (
    "7ec110dcc71c1e069701f574c4febfe0aef9bc081571af149c93d33cf6f71ba4"
)
PROTOCOL_SCHEMA_VERSION = (
    "sno.neural_geometry_inkling2_model_atlas_capture_protocol.v2"
)
PROTOCOL_ID = "neural_geometry_inkling2_model_atlas_capture_protocol_v2"
PACKAGE_ROLES = {
    "plan": "inkling2_model_atlas_capture_plan.json",
    "visit_vectors": "inkling2_model_atlas_capture_visit_vectors.jsonl",
    "summary": "inkling2_model_atlas_capture_summary.json",
    "manifest": "inkling2_model_atlas_capture_manifest.json",
}
ARTIFACT_ROLES = ("plan", "visit_vectors", "summary")
PLAN_SCHEMA_VERSION = "sno.inkling2_model_atlas_capture_plan.v2"
VISIT_VECTORS_SCHEMA_VERSION = "sno.inkling2_model_atlas_capture_visit_vectors.v2"
SUMMARY_SCHEMA_VERSION = "sno.inkling2_model_atlas_capture_summary.v2"
MANIFEST_SCHEMA_VERSION = "sno.inkling2_model_atlas_capture_manifest.v2"
VALIDATION_SCHEMA_VERSION = (
    "sno.inkling2_model_atlas_capture_package_validation.v2"
)
PROTOCOL_VALIDATION_SCHEMA_VERSION = (
    "sno.neural_geometry_inkling2_model_atlas_capture_protocol_validation.v2"
)
ATTEMPT_SCHEMA_VERSION = "sno.inkling2_model_atlas_capture_attempt.v2"
FAILURE_SCHEMA_VERSION = "sno.inkling2_model_atlas_capture_failure.v2"
REFUSAL_SCHEMA_VERSION = "sno.inkling2_model_atlas_capture_refusal.v2"
CAPTURE_VISITS = tuple(range(0, 49))  # 0..47 layer visits + 48 final readout
CAPTURE_LAYER_IDS = tuple(range(0, 48))
FINAL_READOUT_INDEX = 48
VISIT_STATE_COUNT = 49
IDENTICAL_PRELUDE_VISIT_INDICES = (6, 18, 30)
DUPLICATE_LOOP_START_VISITS = (18, 30)
OPENED_GROUP_COUNT = 26
SEALED_REPLICATION_GROUP_COUNT = 4
SEALED_REPLICATION_FAMILY = "letters"
ROLE_COUNTS = {
    "shortcut_training": 14,
    "shortcut_calibration": 6,
    "primary_evaluation": 6,
}
VECTOR_STATUS_MEASURED = "MEASURED_VECTOR"
VECTOR_STATUS_ABSTAIN_IDENTICAL_UNIT_STATES = "ABSTAIN_IDENTICAL_UNIT_STATES"
VECTOR_STATUS_ABSTAIN_CONSTANT_DISTANCE_RANKS = (
    "ABSTAIN_CONSTANT_DISTANCE_RANKS"
)
VECTOR_STATUS_ENUM = (
    VECTOR_STATUS_MEASURED,
    VECTOR_STATUS_ABSTAIN_IDENTICAL_UNIT_STATES,
    VECTOR_STATUS_ABSTAIN_CONSTANT_DISTANCE_RANKS,
)
ABSTAIN_VECTOR_STATUSES = (
    VECTOR_STATUS_ABSTAIN_IDENTICAL_UNIT_STATES,
    VECTOR_STATUS_ABSTAIN_CONSTANT_DISTANCE_RANKS,
)
DEGENERATE_VISIT_POLICY = "EXPLICIT_ABSTENTION_NO_VECTOR_NO_IMPUTATION"
DEGENERACY_DETECTION_RULES = [
    "identical_unit_states_after_mean_aggregation",
    "nonpositive_or_constant_observed_cosine_distances",
]
EXPECTED_AUTHORIZATION = {
    "atlas_admission_authorized": False,
    "execution_authorized": False,
    "model_cache_access_authorized": False,
    "model_load_authorized": False,
    "one_shot_authorization_present": False,
    "record_generation_authorized": False,
    "replication_authorized": False,
    "scientific_claim_authorized": False,
}
EXPECTED_PREDECESSOR_BINDINGS = [
    {
        "package_id": "inkling2-experiment-041b3531-31e3-49d5-b4bc-2ce80da84916",
        "protocol_id": "neural_geometry_inkling2_mini_execution_protocol_v2",
        "reopens_consumed_split": False,
        "one_shot_run_id": "pythia410m-inkling2-mini-localization-20261226-v2",
        "status": "CONSUMED_NO_RETRY",
    },
    {
        "package_id": "inkling2-experiment-a490c9cb-62cb-4030-b93c-234652f97053",
        "protocol_id": "neural_geometry_inkling2_mini_execution_protocol_v1",
        "reopens_consumed_split": False,
        "one_shot_run_id": "pythia410m-inkling2-mini-localization-20261226-v1",
        "status": "CONSUMED_NO_RETRY",
    },
]
EXPECTED_SUPERSEDES_PROTOCOL = {
    "protocol_id": "neural_geometry_inkling2_model_atlas_capture_protocol_v1",
    "path": (
        "protocols/measurement_contracts/"
        "neural_geometry_inkling2_model_atlas_capture_protocol_v1.json"
    ),
    "canonical_sha256": (
        "5a2ca046be11c68a630cd48ca4bbcad2e851f2b18e65d83ff28eabe530bdd100"
    ),
    "file_sha256": (
        "f7bb7ed9d6574dedfb2c8874440a96748470bca352d559ed92e3dc427a921c2c"
    ),
    "consumed_run_id": (
        "pythia410m-inkling2-mini-model-atlas-capture-20261227-v1"
    ),
    "consumed_attempt_receipt_sha256": (
        "bc0daf34779d9c621ee07f95c36769db30728f61961560695dd1abf0a104e44e"
    ),
    "consumed_failure_receipt_sha256": (
        "4793ce5f45a2363bda90a21953dc90ec03ecc9473ad28c5321a9465d04e4b14b"
    ),
    "consumed_run_log_sha256": (
        "900ca08de6190984ec0b39798b2b313e9cef6c651e609e5bfaac566774568b91"
    ),
    "failure_error_type": "ValueError",
    "failure_error_message": (
        "metric fidelity is undefined for constant distance ranks"
    ),
    "consumed_status": "FAILED_NO_PACKAGE_AUTHORIZATION_CONSUMED",
    "reopens_consumed_split": False,
}


def _mlx_float32(state: Any) -> Any:
    import mlx.core as mx

    return state.astype(mx.float32)


def _mlx_array(array: np.ndarray) -> Any:
    import mlx.core as mx

    return mx.array(array)


def _validate_authorization_block(
    protocol: Mapping[str, Any], errors: list[str]
) -> None:
    authorization = protocol.get("authorization")
    if not isinstance(authorization, Mapping):
        errors.append("authorization_block_missing")
        return
    if dict(authorization) != EXPECTED_AUTHORIZATION:
        errors.append("authorization_block_drifted")
    if any(value is not False for value in authorization.values()):
        errors.append("authorization_flag_not_false")
    if protocol.get("authorization_flag") != AUTHORIZATION_FLAG:
        errors.append("authorization_flag_drifted")
    if protocol.get("reserved_run_id") != RESERVED_RUN_ID:
        errors.append("reserved_run_id_drifted")


def _validate_supersedes_protocol(
    protocol: Mapping[str, Any], errors: list[str]
) -> None:
    supersedes = protocol.get("supersedes_protocol")
    if not isinstance(supersedes, Mapping):
        errors.append("supersedes_protocol_missing")
        return
    if dict(supersedes) != EXPECTED_SUPERSEDES_PROTOCOL:
        errors.append("supersedes_protocol_drifted")
    if supersedes.get("reopens_consumed_split") is not False:
        errors.append("supersedes_protocol_reopens_consumed_split")


def _validate_model_binding(
    protocol: Mapping[str, Any], errors: list[str]
) -> None:
    model = protocol.get("model_binding")
    if not isinstance(model, Mapping):
        errors.append("model_binding_missing")
        return
    expected_fields = (
        ("model_id", observer.MODEL_ID),
        ("base_model_id", observer.BASE_MODEL_ID),
        ("architecture", observer.ARCHITECTURE),
        ("model_type", observer.MODEL_TYPE),
        ("text_model_type", observer.TEXT_MODEL_TYPE),
        ("hidden_size", observer.HIDDEN_SIZE),
        ("num_hidden_layers", observer.NUM_HIDDEN_LAYERS),
        ("vocab_size", observer.VOCAB_SIZE),
        ("unpadded_vocab_size", observer.UNPADDED_VOCAB_SIZE),
        ("visit_count", observer.VISIT_COUNT),
        ("final_readout_index", observer.FINAL_READOUT_INDEX),
        ("observer_frame_id", observer.OBSERVER_FRAME_ID),
        ("model_directory_outside_git", observer.MODEL_DIRECTORY_OUTSIDE_GIT),
        ("checkpoint_file_count", len(observer.FROZEN_MODEL_FILES)),
        (
            "checkpoint_total_size_bytes",
            sum(
                int(item["size_bytes"])
                for item in observer.FROZEN_MODEL_FILES.values()
            ),
        ),
        ("host_alias", observer.EXPECTED_RUNTIME["host_alias"]),
        ("host_address", observer.EXPECTED_RUNTIME["address"]),
    )
    for field, expected in expected_fields:
        if model.get(field) != expected:
            errors.append(f"model_binding_mismatch:{field}")
    if model.get("file_digests") != observer.FROZEN_MODEL_FILES:
        errors.append("model_binding_file_digests_drifted")


def _validate_catalog_binding(
    protocol: Mapping[str, Any], errors: list[str]
) -> None:
    binding = protocol.get("catalog_binding")
    if not isinstance(binding, Mapping):
        errors.append("catalog_binding_missing")
        return
    catalog = build_inkling2_model_catalog()
    built_digest = canonical_json_sha256(catalog)
    if built_digest != CATALOG_CANONICAL_SHA256 or (
        built_digest != _BUILT_CATALOG_CANONICAL_SHA256
    ):
        errors.append("catalog_canonical_digest_drifted")
    expected = {
        "catalog_id": CATALOG_ID,
        "catalog_schema_version": CATALOG_SCHEMA_VERSION,
        "catalog_canonical_sha256": CATALOG_CANONICAL_SHA256,
    }
    if catalog.get("catalog_id") != CATALOG_ID:
        errors.append("built_catalog_id_drifted")
    if catalog.get("schema_version") != CATALOG_SCHEMA_VERSION:
        errors.append("built_catalog_schema_version_drifted")
    for field, value in expected.items():
        if binding.get(field) != value:
            errors.append(f"catalog_binding_mismatch:{field}")


def _validate_roster_binding(
    protocol: Mapping[str, Any], *, repo_root: Path, errors: list[str]
) -> None:
    binding = protocol.get("roster_binding")
    if not isinstance(binding, Mapping):
        errors.append("roster_binding_missing")
        return
    expected = {
        "source_protocol_path": str(ROSTER_PROTOCOL_PATH),
        "source_protocol_id": ROSTER_PROTOCOL_ID,
        "source_protocol_canonical_sha256": ROSTER_PROTOCOL_CANONICAL_SHA256,
        "source_protocol_file_sha256": ROSTER_PROTOCOL_FILE_SHA256,
        "opened_group_count": OPENED_GROUP_COUNT,
        "sealed_replication_group_count": SEALED_REPLICATION_GROUP_COUNT,
        "sealed_replication_family": SEALED_REPLICATION_FAMILY,
        "replication_opened": False,
        "prompt_text_persisted": False,
        "role_counts": dict(ROLE_COUNTS),
    }
    for field, value in expected.items():
        if binding.get(field) != value:
            errors.append(f"roster_binding_mismatch:{field}")

    source_path = Path(repo_root) / ROSTER_PROTOCOL_PATH
    if not source_path.is_file():
        errors.append("roster_source_protocol_missing")
        return
    if sha256_file(source_path) != ROSTER_PROTOCOL_FILE_SHA256:
        errors.append("roster_source_protocol_file_digest_drifted")
    try:
        source_protocol = load_json(source_path)
    except (OSError, json.JSONDecodeError):
        errors.append("roster_source_protocol_unreadable")
        return
    if canonical_json_sha256(source_protocol) != ROSTER_PROTOCOL_CANONICAL_SHA256:
        errors.append("roster_source_protocol_canonical_digest_drifted")
    if source_protocol.get("protocol_id") != ROSTER_PROTOCOL_ID:
        errors.append("roster_source_protocol_id_drifted")
    roster = source_protocol.get("prompt_roster")
    if not isinstance(roster, list) or len(roster) != OPENED_GROUP_COUNT:
        errors.append("roster_source_prompt_roster_count_drifted")
        return
    role_counts = {role: 0 for role in ROLE_COUNTS}
    for row in roster:
        if not isinstance(row, Mapping):
            errors.append("roster_source_prompt_roster_row_invalid")
            return
        role = str(row.get("role"))
        if role not in role_counts:
            errors.append("roster_source_prompt_roster_role_unexpected")
            return
        role_counts[role] += 1
    if role_counts != ROLE_COUNTS:
        errors.append("roster_source_prompt_roster_role_counts_drifted")
    summary = source_protocol.get("prompt_roster_summary")
    if not isinstance(summary, Mapping):
        errors.append("roster_source_prompt_roster_summary_missing")
        return
    if (
        summary.get("opened_group_count") != OPENED_GROUP_COUNT
        or summary.get("sealed_replication_group_count")
        != SEALED_REPLICATION_GROUP_COUNT
        or summary.get("sealed_replication_family") != SEALED_REPLICATION_FAMILY
        or summary.get("replication_opened") is not False
        or summary.get("role_counts") != ROLE_COUNTS
    ):
        errors.append("roster_source_prompt_roster_summary_drifted")


def _validate_predecessor_bindings(
    protocol: Mapping[str, Any], errors: list[str]
) -> None:
    bindings = protocol.get("predecessor_bindings")
    if not isinstance(bindings, list) or len(bindings) != len(
        EXPECTED_PREDECESSOR_BINDINGS
    ):
        errors.append("predecessor_bindings_missing_or_count_drifted")
        return
    if [dict(item) for item in bindings] != EXPECTED_PREDECESSOR_BINDINGS:
        errors.append("predecessor_bindings_drifted")
        return
    for item in bindings:
        if item.get("reopens_consumed_split") is not False:
            errors.append("predecessor_binding_reopens_consumed_split")
        if item.get("status") != "CONSUMED_NO_RETRY":
            errors.append("predecessor_binding_status_drifted")


def _validate_capture_protocol_block(
    protocol: Mapping[str, Any], errors: list[str]
) -> None:
    capture = protocol.get("capture_protocol")
    if not isinstance(capture, Mapping):
        errors.append("capture_protocol_block_missing")
        return
    expected = {
        "capture_layer_ids": list(CAPTURE_LAYER_IDS),
        "final_readout_index": FINAL_READOUT_INDEX,
        "capture_visit_state_indices": list(CAPTURE_VISITS),
        "visit_state_count": VISIT_STATE_COUNT,
        "visit_capture_semantics": observer.VISIT_CAPTURE_SEMANTICS,
        "final_readout_semantics": observer.FINAL_READOUT_SEMANTICS,
        "token_position": "final_token",
        "padding": "none",
        "batch_size": 1,
        "input_modality": "text_only_no_image_tokens",
        "loader": observer.OBSERVER_LOADER,
        "forward": observer.OBSERVER_FORWARD,
        "identical_prelude_visit_indices": list(IDENTICAL_PRELUDE_VISIT_INDICES),
        "duplicate_loop_start_visits": list(DUPLICATE_LOOP_START_VISITS),
        "determinism_check_required": True,
        "determinism_check_visit_state_count": VISIT_STATE_COUNT,
        "metric_vector_basis": list(observer.FORMAL_V1_METRIC_NAMES),
        "metric_builder": observer.FORMAL_V1_BUILDER,
        "local_radius": observer.FORMAL_V1_LOCAL_RADIUS,
        "raw_payloads_persisted": False,
        "prompt_text_persisted": False,
        "hidden_states_persisted": False,
        "logits_persisted": False,
        "vector_status_enum": list(VECTOR_STATUS_ENUM),
        "degenerate_visit_policy": DEGENERATE_VISIT_POLICY,
        "degeneracy_detection_rules": list(DEGENERACY_DETECTION_RULES),
        "abstention_is_not_a_failure": True,
        "visit_row_schema_version": VISIT_VECTORS_SCHEMA_VERSION,
    }
    for field, value in expected.items():
        if capture.get(field) != value:
            errors.append(f"capture_protocol_mismatch:{field}")


def _validate_package_contract(
    protocol: Mapping[str, Any], errors: list[str]
) -> None:
    package = protocol.get("package_contract")
    if not isinstance(package, Mapping):
        errors.append("package_contract_missing")
        return
    expected = {
        "exact_files": sorted(PACKAGE_ROLES.values()),
        "complete_file_count": 4,
        "record_count": OPENED_GROUP_COUNT,
        "visit_state_count": VISIT_STATE_COUNT,
        "atomic_publish_required": True,
        "manifest_written_last": True,
        "symlinks_forbidden": True,
        "raw_payloads_persisted": False,
        "prompt_text_persisted": False,
        "hidden_states_persisted": False,
        "logits_persisted": False,
    }
    for field, value in expected.items():
        if package.get(field) != value:
            errors.append(f"package_contract_mismatch:{field}")


def _validate_guard_contract(
    protocol: Mapping[str, Any], errors: list[str]
) -> None:
    guard = protocol.get("guard_contract")
    if not isinstance(guard, Mapping):
        errors.append("guard_contract_missing")
        return
    expected = {
        "authorization_checked_before": [
            "path_resolution",
            "protocol_read",
            "model_directory_access",
            "model_load",
            "output_creation",
        ],
        "refusal_exit_code": 1,
        "attempt_receipt_required": True,
        "failure_receipt_required": True,
        "authorization_consumed_on_attempt": True,
        "retry_after_failure": "forbidden_under_same_protocol",
    }
    for field, value in expected.items():
        if guard.get(field) != value:
            errors.append(f"guard_contract_mismatch:{field}")


def validate_capture_protocol_v2(
    protocol: Mapping[str, Any], *, repo_root: Path
) -> dict[str, Any]:
    """Fail-closed validation of the frozen v2 model-atlas capture protocol."""
    if not isinstance(protocol, Mapping):
        raise ValueError("Inkling2 model-atlas capture protocol must be an object")
    errors: list[str] = []
    repo_root = Path(repo_root).resolve()

    expected_top_level = {
        "schema_version": PROTOCOL_SCHEMA_VERSION,
        "protocol_id": PROTOCOL_ID,
        "status": "CONTRACT_READY_EXECUTION_NOT_AUTHORIZED",
        "evidence_class": (
            "PAYLOAD_FREE_PREEXECUTION_FULL_MODEL_OBSERVER_CAPTURE_PROTOCOL"
        ),
        "claim_classification": (
            "preexecution_capture_protocol_not_model_measurement_or_scientific_evidence"
        ),
        "scientific_claim_ready": False,
        "one_shot_result_recomputed": False,
    }
    for field, value in expected_top_level.items():
        if protocol.get(field) != value:
            errors.append(f"protocol_field_mismatch:{field}")

    if canonical_json_sha256(protocol) != PROTOCOL_CANONICAL_SHA256:
        errors.append("protocol_canonical_digest_drifted")

    _validate_authorization_block(protocol, errors)
    _validate_supersedes_protocol(protocol, errors)
    _validate_model_binding(protocol, errors)
    _validate_catalog_binding(protocol, errors)
    _validate_roster_binding(protocol, repo_root=repo_root, errors=errors)
    _validate_predecessor_bindings(protocol, errors)
    _validate_capture_protocol_block(protocol, errors)
    _validate_package_contract(protocol, errors)
    _validate_guard_contract(protocol, errors)

    claims = protocol.get("claims_not_supported")
    if not isinstance(claims, list) or not claims:
        errors.append("claims_not_supported_missing_or_empty")
    elif not all(isinstance(item, str) and item for item in claims):
        errors.append("claims_not_supported_invalid_entry")

    if errors:
        raise ValueError(
            "Inkling2 model-atlas capture protocol validation failed: "
            + "; ".join(errors)
        )

    return {
        "schema_version": PROTOCOL_VALIDATION_SCHEMA_VERSION,
        "valid": True,
        "errors": [],
        "protocol_id": str(protocol["protocol_id"]),
        "canonical_sha256": PROTOCOL_CANONICAL_SHA256,
        "authorization_flag": AUTHORIZATION_FLAG,
        "reserved_run_id": str(protocol["reserved_run_id"]),
        "visit_state_count": VISIT_STATE_COUNT,
        "opened_group_count": OPENED_GROUP_COUNT,
        "execution_authorized": False,
        "authorization_consumed": False,
    }


def classify_formal_v1_visit(
    prompt_states: np.ndarray, prompt_set: Any
) -> dict[str, Any]:
    """Compute a formal-v1 vector or an explicit abstention for one visit.

    Degenerate visit states are detected before the formal-v1 Spearman term is
    called: identical unit states after mean aggregation, and constant or
    non-positive observed pairwise cosine distances. Degenerate visits return
    ``vector=None`` and ``scale_fit=None``; no value is imputed.
    """
    states = np.asarray(prompt_states, dtype=np.float64)
    if states.ndim != 2:
        raise ValueError("prompt states must have shape [prompts, hidden]")
    if states.shape[0] != len(prompt_set.prompt_ids):
        raise ValueError("prompt state count does not match the prompt set")
    if not np.isfinite(states).all():
        raise ValueError("prompt states contain non-finite values")
    unit_states, _ = observer.aggregate_unit_states(states, prompt_set)
    unit_states = np.asarray(unit_states, dtype=np.float64)
    if unit_states.ndim != 2 or unit_states.shape[0] < observer.MIN_DISTANCE_UNITS:
        raise ValueError(
            "formal-v1 metric vector requires at least three distance units"
        )
    if not np.isfinite(unit_states).all():
        raise ValueError("unit states contain non-finite values")

    unit_count = int(unit_states.shape[0])
    pair_count = unit_count * (unit_count - 1) // 2
    if np.all(unit_states == unit_states[0]):
        return {
            "status": VECTOR_STATUS_ABSTAIN_IDENTICAL_UNIT_STATES,
            "vector": None,
            "scale_fit": None,
            "pair_count": int(pair_count),
            "abstention_reason": "identical_unit_states",
        }

    norms = np.linalg.norm(unit_states, axis=1)
    if np.any(norms <= 0.0) or not np.isfinite(norms).all():
        raise ValueError("unit states must have nonzero finite norms")
    normalized = unit_states / norms[:, None]
    cosine = 1.0 - normalized @ normalized.T
    np.fill_diagonal(cosine, 0.0)
    cosine = np.clip(cosine, 0.0, None)
    observed = [
        float(cosine[left, right])
        for left in range(unit_count)
        for right in range(left + 1, unit_count)
    ]
    if (
        len(observed) == 0
        or min(observed) == max(observed)
        or max(observed) <= 0.0
    ):
        return {
            "status": VECTOR_STATUS_ABSTAIN_CONSTANT_DISTANCE_RANKS,
            "vector": None,
            "scale_fit": None,
            "pair_count": int(len(observed)),
            "abstention_reason": "constant_or_nonpositive_observed_distances",
        }

    vector, metadata = observer.formal_v1_vector_from_prompt_states(
        states, prompt_set
    )
    return {
        "status": VECTOR_STATUS_MEASURED,
        "vector": [float(value) for value in vector],
        "scale_fit": float(metadata["scale_fit"]),
        "pair_count": int(metadata["pair_count"]),
        "abstention_reason": None,
    }


def _determinism_check(
    text_model_call: Callable[..., Any],
    processor: Any,
    prompt_text: str,
    capture_visits: Sequence[int],
    *,
    input_converter: Callable[[np.ndarray], Any],
    state_converter: Callable[[Any], Any],
) -> dict[str, Any]:
    token_ids = tokenize_prompt(processor, prompt_text)
    first = observer.capture_visit_states(
        text_model_call,
        input_converter(token_ids),
        capture_visits,
        state_converter=state_converter,
    )
    second = observer.capture_visit_states(
        text_model_call,
        input_converter(token_ids),
        capture_visits,
        state_converter=state_converter,
    )
    max_difference = 0.0
    for visit in capture_visits:
        difference = float(np.max(np.abs(first[int(visit)] - second[int(visit)])))
        max_difference = max(max_difference, difference)
    return {
        "checked": True,
        "capture_visits": sorted(int(visit) for visit in capture_visits),
        "visit_state_count": len(capture_visits),
        "max_absolute_difference": max_difference,
        "passed": max_difference == 0.0,
    }


def compute_full_model_visit_vectors_v2(
    *,
    model: Any,
    processor: Any,
    roster_rows: Sequence[Mapping[str, Any]],
    input_converter: Callable[[np.ndarray], Any],
    state_converter: Callable[[Any], Any],
    progress: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Capture all 49 visit states for every opened roster group with abstention."""
    text_model_call = getattr(model, "language_model", model)
    visits = list(CAPTURE_VISITS)
    started = time.perf_counter()
    group_rows: list[dict[str, Any]] = []
    active_token_total = 0
    prompt_total = 0
    status_counts: Counter[str] = Counter()
    measured_total = 0
    abstained_total = 0
    for index, row in enumerate(roster_rows):
        prompt_set = row["prompt_set"]
        per_visit_states: dict[str, list[np.ndarray]] = {
            str(visit): [] for visit in visits
        }
        active_tokens = 0
        for prompt_text in prompt_set.prompt_texts:
            token_ids = tokenize_prompt(processor, prompt_text)
            active_tokens += int(token_ids.shape[1])
            states = observer.capture_visit_states(
                text_model_call,
                input_converter(token_ids),
                visits,
                state_converter=state_converter,
            )
            for visit in visits:
                per_visit_states[str(visit)].append(states[visit][0, -1, :])
        active_token_total += active_tokens
        prompt_total += len(prompt_set.prompt_ids)
        vectors: dict[str, list[float] | None] = {}
        vector_status: dict[str, str] = {}
        scale_fit: dict[str, float | None] = {}
        pair_count: int | None = None
        measured_visit_count = 0
        abstained_visit_count = 0
        for visit in visits:
            key = str(visit)
            prompt_states = np.stack(per_visit_states[key], axis=0)
            classified = classify_formal_v1_visit(prompt_states, prompt_set)
            status = str(classified["status"])
            vectors[key] = classified["vector"]
            vector_status[key] = status
            scale_fit[key] = classified["scale_fit"]
            status_counts[status] += 1
            if classified["vector"] is not None:
                measured_visit_count += 1
                measured_total += 1
                if pair_count is None:
                    pair_count = int(classified["pair_count"])
            else:
                abstained_visit_count += 1
                abstained_total += 1
        if pair_count is None:
            pair_count = 0
        group_row = {
            "schema_version": VISIT_VECTORS_SCHEMA_VERSION,
            "group_id": str(row["group_id"]),
            "prompt_set_id": str(row["prompt_set_id"]),
            "role": str(row["role"]),
            "is_negative_control": bool(row["is_negative_control"]),
            "family_component_id": str(row["family_component_id"]),
            "prompt_count": int(row["prompt_count"]),
            "unit_count": int(row["unit_count"]),
            "active_token_count": int(active_tokens),
            "pair_count": int(pair_count),
            "prompt_set_sha256": str(row["prompt_set_sha256"]),
            "prompt_sequence_sha256": str(row["prompt_sequence_sha256"]),
            "observed_visit_indices": list(visits),
            "vectors": vectors,
            "vector_status": vector_status,
            "scale_fit": scale_fit,
            "measured_visit_count": int(measured_visit_count),
            "abstained_visit_count": int(abstained_visit_count),
        }
        group_rows.append(group_row)
        if progress is not None:
            progress(
                {
                    "phase": "group",
                    "index": index + 1,
                    "group_id": row["group_id"],
                    "active_tokens": active_tokens,
                    "measured_visit_count": measured_visit_count,
                    "abstained_visit_count": abstained_visit_count,
                    "visit0_status": vector_status["0"],
                    "visit48_status": vector_status["48"],
                    "visit0_vector": vectors["0"],
                    "visit48_vector": vectors["48"],
                    "elapsed_seconds": round(time.perf_counter() - started, 3),
                }
            )
    vector_status_counts = {
        status: int(status_counts[status])
        for status in VECTOR_STATUS_ENUM
        if status_counts[status] > 0
    }
    return group_rows, {
        "seconds": time.perf_counter() - started,
        "prompt_count": prompt_total,
        "active_token_count": active_token_total,
        "group_count": len(group_rows),
        "visit_state_count": len(visits),
        "measured_vector_count": int(measured_total),
        "abstained_vector_count": int(abstained_total),
        "vector_status_counts": vector_status_counts,
    }


def _artifact_hashes(package_dir: Path) -> dict[str, dict[str, Any]]:
    return {
        role: {
            "path": PACKAGE_ROLES[role],
            "sha256": sha256_file(package_dir / PACKAGE_ROLES[role]),
            "size_bytes": (package_dir / PACKAGE_ROLES[role]).stat().st_size,
        }
        for role in ARTIFACT_ROLES
    }


def _resolve_protocol_path(protocol_path: Path | None, repo_root: Path) -> Path:
    if protocol_path is None:
        return (repo_root / PROTOCOL_PATH).resolve()
    path = Path(protocol_path)
    if not path.is_absolute():
        path = repo_root / path
    return path.resolve()


def _is_finite_number(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(float(value))


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def validate_capture_package_v2(
    *,
    package_dir: Path,
    protocol_path: Path | None = None,
    repo_root: Path,
) -> dict[str, Any]:
    """Validate the exact four-file aggregate-only v2 capture package."""
    repo_root = Path(repo_root).resolve()
    package_dir = Path(package_dir).resolve()
    if not package_dir.is_dir():
        raise ValueError(f"Inkling2 capture package missing: {package_dir}")
    if any(path.is_symlink() for path in package_dir.rglob("*")):
        raise ValueError("Inkling2 capture package contains symlinks")
    observed_files = {
        path.relative_to(package_dir).as_posix()
        for path in package_dir.rglob("*")
        if path.is_file()
    }
    if observed_files != set(PACKAGE_ROLES.values()):
        raise ValueError("Inkling2 capture package file set is not exact")

    resolved_protocol_path = _resolve_protocol_path(protocol_path, repo_root)
    protocol = load_json(resolved_protocol_path)
    validate_capture_protocol_v2(protocol, repo_root=repo_root)

    manifest = load_json(package_dir / PACKAGE_ROLES["manifest"])
    if not isinstance(manifest, Mapping):
        raise ValueError("Inkling2 capture manifest must be an object")
    if (
        manifest.get("schema_version") != MANIFEST_SCHEMA_VERSION
        or not isinstance(manifest.get("package_id"), str)
        or not manifest.get("package_id")
        or manifest.get("one_shot_run_id") != protocol["reserved_run_id"]
        or manifest.get("protocol_id") != protocol["protocol_id"]
        or manifest.get("protocol_canonical_sha256") != PROTOCOL_CANONICAL_SHA256
        or manifest.get("record_count") != OPENED_GROUP_COUNT
        or manifest.get("visit_state_count") != VISIT_STATE_COUNT
        or not _is_int(manifest.get("measured_vector_count"))
        or int(manifest.get("measured_vector_count")) < 0
        or not _is_int(manifest.get("abstained_vector_count"))
        or int(manifest.get("abstained_vector_count")) < 0
        or int(manifest.get("measured_vector_count"))
        + int(manifest.get("abstained_vector_count"))
        != OPENED_GROUP_COUNT * VISIT_STATE_COUNT
        or manifest.get("complete") is not True
        or manifest.get("atomic_publish") is not True
        or manifest.get("manifest_written_last") is not True
        or manifest.get("authorization_consumed") is not True
        or manifest.get("replication_opened") is not False
        or manifest.get("retry_under_same_protocol_authorized") is not False
        or manifest.get("raw_payloads_persisted") is not False
        or manifest.get("claims_not_supported") != protocol["claims_not_supported"]
    ):
        raise ValueError("Inkling2 capture manifest boundary drifted")
    if manifest.get("artifacts") != _artifact_hashes(package_dir):
        raise ValueError("Inkling2 capture artifact binding failed")

    plan = load_json(package_dir / PACKAGE_ROLES["plan"])
    if not isinstance(plan, Mapping):
        raise ValueError("Inkling2 capture plan must be an object")
    plan_timings = plan.get("timings")
    if not isinstance(plan_timings, Mapping):
        plan_timings = {}
    if (
        plan.get("schema_version") != PLAN_SCHEMA_VERSION
        or plan.get("one_shot_run_id") != protocol["reserved_run_id"]
        or plan.get("protocol_id") != protocol["protocol_id"]
        or plan.get("protocol_canonical_sha256") != PROTOCOL_CANONICAL_SHA256
        or plan.get("protocol_file_sha256") != PROTOCOL_FILE_SHA256
        or plan.get("model_id") != observer.MODEL_ID
        or not isinstance(plan.get("model_directory_outside_git"), str)
        or not plan.get("model_directory_outside_git")
        or plan.get("capture_visits") != list(CAPTURE_VISITS)
        or plan.get("visit_state_count") != VISIT_STATE_COUNT
        or plan.get("vector_status_enum") != list(VECTOR_STATUS_ENUM)
        or plan.get("degenerate_visit_policy") != DEGENERATE_VISIT_POLICY
        or plan.get("identical_prelude_visit_indices")
        != list(IDENTICAL_PRELUDE_VISIT_INDICES)
        or not isinstance(plan.get("determinism_check"), Mapping)
        or plan["determinism_check"].get("checked") is not True
        or plan["determinism_check"].get("passed") is not True
        or plan["determinism_check"].get("max_absolute_difference") != 0.0
        or plan_timings.get("measured_vector_count")
        != manifest.get("measured_vector_count")
        or plan_timings.get("abstained_vector_count")
        != manifest.get("abstained_vector_count")
        or plan.get("raw_payloads_persisted") is not False
        or plan.get("prompt_text_persisted") is not False
        or plan.get("hidden_states_persisted") is not False
        or plan.get("logits_persisted") is not False
    ):
        raise ValueError("Inkling2 capture plan boundary drifted")

    summary = load_json(package_dir / PACKAGE_ROLES["summary"])
    if not isinstance(summary, Mapping):
        raise ValueError("Inkling2 capture summary must be an object")
    summary_status_counts = summary.get("vector_status_counts")
    if (
        summary.get("schema_version") != SUMMARY_SCHEMA_VERSION
        or summary.get("package_id") != manifest["package_id"]
        or summary.get("one_shot_run_id") != protocol["reserved_run_id"]
        or summary.get("model_id") != observer.MODEL_ID
        or summary.get("group_count") != OPENED_GROUP_COUNT
        or summary.get("visit_state_count") != VISIT_STATE_COUNT
        or summary.get("observed_visit_indices") != list(CAPTURE_VISITS)
        or not _is_int(summary.get("measured_vector_count"))
        or int(summary.get("measured_vector_count")) < 0
        or not _is_int(summary.get("abstained_vector_count"))
        or int(summary.get("abstained_vector_count")) < 0
        or int(summary.get("measured_vector_count"))
        + int(summary.get("abstained_vector_count"))
        != OPENED_GROUP_COUNT * VISIT_STATE_COUNT
        or not isinstance(summary_status_counts, Mapping)
        or not summary_status_counts
        or not all(
            key in VECTOR_STATUS_ENUM and _is_int(value) and int(value) > 0
            for key, value in summary_status_counts.items()
        )
        or sum(int(value) for value in summary_status_counts.values())
        != OPENED_GROUP_COUNT * VISIT_STATE_COUNT
        or summary.get("capture_complete") is not True
        or summary.get("authorization_consumed") is not True
        or summary.get("replication_opened") is not False
        or summary.get("retry_under_same_protocol_authorized") is not False
        or summary.get("analysis_performed") is not False
        or summary.get("atlas_admission_established") is not False
        or summary.get("scientific_claim_ready") is not False
        or summary.get("evidence_stage") != "E1"
        or summary.get("claim_classification")
        != "full_model_capture_metadata_only_no_scientific_claim"
    ):
        raise ValueError("Inkling2 capture summary boundary drifted")

    visit_lines = [
        line
        for line in (package_dir / PACKAGE_ROLES["visit_vectors"])
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    if len(visit_lines) != OPENED_GROUP_COUNT:
        raise ValueError("Inkling2 capture visit vector roster drifted")
    expected_visit_keys = [str(visit) for visit in CAPTURE_VISITS]
    expected_visit_key_set = set(expected_visit_keys)
    group_ids: set[str] = set()
    role_counts = {role: 0 for role in ROLE_COUNTS}
    recomputed_status_counts: Counter[str] = Counter()
    measured_total = 0
    abstained_total = 0
    for line in visit_lines:
        row = json.loads(line)
        if not isinstance(row, Mapping):
            raise ValueError("Inkling2 capture visit vector row must be an object")
        if row.get("schema_version") != VISIT_VECTORS_SCHEMA_VERSION:
            raise ValueError("Inkling2 capture visit vector schema drifted")
        if "prompt_text_sha256s" in row or "prompt_texts" in row:
            raise ValueError("Inkling2 capture visit vector row persisted prompt text")
        group_id = row.get("group_id")
        if not isinstance(group_id, str) or not group_id or group_id in group_ids:
            raise ValueError(
                "Inkling2 capture visit vector group_id invalid or duplicate"
            )
        group_ids.add(group_id)
        role = row.get("role")
        if role not in role_counts:
            raise ValueError("Inkling2 capture visit vector role unexpected")
        role_counts[str(role)] += 1
        if row.get("observed_visit_indices") != list(CAPTURE_VISITS):
            raise ValueError("Inkling2 capture visit indices drifted")
        vectors = row.get("vectors")
        scale_fit = row.get("scale_fit")
        vector_status = row.get("vector_status")
        if (
            not isinstance(vectors, Mapping)
            or not isinstance(scale_fit, Mapping)
            or not isinstance(vector_status, Mapping)
        ):
            raise ValueError(
                "Inkling2 capture visit vectors, scale_fit, or status missing"
            )
        if set(vectors) != expected_visit_key_set:
            raise ValueError("Inkling2 capture visit vector keys drifted")
        if set(scale_fit) != expected_visit_key_set:
            raise ValueError("Inkling2 capture scale_fit keys drifted")
        if set(vector_status) != expected_visit_key_set:
            raise ValueError("Inkling2 capture vector_status keys drifted")
        if not _is_int(row.get("pair_count")) or int(row.get("pair_count")) < 0:
            raise ValueError("Inkling2 capture pair_count must be a nonnegative int")
        row_measured = 0
        row_abstained = 0
        for key in expected_visit_keys:
            status = vector_status[key]
            if status not in VECTOR_STATUS_ENUM:
                raise ValueError(
                    "Inkling2 capture visit vector status is not allowed"
                )
            vector = vectors[key]
            scale = scale_fit[key]
            if status == VECTOR_STATUS_MEASURED:
                if not isinstance(vector, list) or len(vector) != len(
                    observer.FORMAL_V1_METRIC_NAMES
                ):
                    raise ValueError(
                        "Inkling2 capture visit vector shape drifted"
                    )
                if not all(_is_finite_number(value) for value in vector):
                    raise ValueError(
                        "Inkling2 capture visit vector is non-finite"
                    )
                if not _is_finite_number(scale) or float(scale) <= 0.0:
                    raise ValueError(
                        "Inkling2 capture scale_fit must be finite positive"
                    )
                row_measured += 1
            else:
                if vector is not None:
                    raise ValueError(
                        "Inkling2 capture abstained visit must not carry a vector"
                    )
                if scale is not None:
                    raise ValueError(
                        "Inkling2 capture abstained visit must not carry a scale_fit"
                    )
                row_abstained += 1
            recomputed_status_counts[str(status)] += 1
        if row.get("measured_visit_count") != row_measured:
            raise ValueError(
                "Inkling2 capture measured_visit_count drifted"
            )
        if row.get("abstained_visit_count") != row_abstained:
            raise ValueError(
                "Inkling2 capture abstained_visit_count drifted"
            )
        if row_measured + row_abstained != VISIT_STATE_COUNT:
            raise ValueError(
                "Inkling2 capture measured and abstained visit counts drifted"
            )
        measured_total += row_measured
        abstained_total += row_abstained
    if role_counts != ROLE_COUNTS:
        raise ValueError("Inkling2 capture visit vector role counts drifted")
    observed_status_counts = {
        status: int(recomputed_status_counts[status])
        for status in VECTOR_STATUS_ENUM
        if recomputed_status_counts[status] > 0
    }
    if (
        summary.get("measured_vector_count") != measured_total
        or summary.get("abstained_vector_count") != abstained_total
        or summary.get("vector_status_counts") != observed_status_counts
    ):
        raise ValueError(
            "Inkling2 capture summary visit totals do not match the visit rows"
        )
    if (
        manifest.get("measured_vector_count") != measured_total
        or manifest.get("abstained_vector_count") != abstained_total
    ):
        raise ValueError(
            "Inkling2 capture manifest visit totals do not match the visit rows"
        )

    return {
        "schema_version": VALIDATION_SCHEMA_VERSION,
        "valid": True,
        "package_id": manifest["package_id"],
        "one_shot_run_id": manifest["one_shot_run_id"],
        "protocol_id": protocol["protocol_id"],
        "group_count": OPENED_GROUP_COUNT,
        "visit_state_count": VISIT_STATE_COUNT,
        "measured_vector_count": int(measured_total),
        "abstained_vector_count": int(abstained_total),
        "vector_status_counts": observed_status_counts,
        "authorization_consumed": True,
        "replication_opened": False,
        "scientific_claim_ready": False,
        "capture_complete": True,
    }


def run_capture_v2(
    args: argparse.Namespace,
    *,
    model_loader: Callable[[Path], tuple[Any, Any]] | None = None,
    state_converter: Callable[[Any], Any] | None = None,
    input_converter: Callable[[np.ndarray], Any] | None = None,
    model_directory_validator: Callable[..., dict[str, Any]] | None = None,
    progress: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Run the authorized v2 one-shot full-model visit-state capture."""
    if not bool(
        getattr(args, "authorize_inkling2_model_atlas_capture_one_shot_v2", False)
    ):
        raise RuntimeError(
            "refusing to run the Inkling-2-Mini model-atlas capture without "
            + AUTHORIZATION_FLAG
        )
    repo_root = Path(args.repo_root).resolve()
    protocol_path = _resolve_protocol_path(Path(args.protocol), repo_root)
    model_dir = Path(args.model_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    attempt_path = Path(args.attempt_receipt).expanduser().resolve()
    failure_path = Path(args.failure_receipt).expanduser().resolve()
    for path in (output_dir, attempt_path, failure_path):
        assert_outside_repo(path, repo_root)
    if len({output_dir, attempt_path, failure_path}) != 3:
        raise ValueError("Inkling2 capture output and receipt paths must be distinct")
    if output_dir.exists() or attempt_path.exists() or failure_path.exists():
        raise FileExistsError(
            "Inkling2 capture output, attempt receipt, or failure receipt already exists"
        )

    protocol_file_sha256 = sha256_file(protocol_path)
    if protocol_file_sha256 != PROTOCOL_FILE_SHA256:
        raise ValueError("Inkling2 model-atlas capture protocol file digest drifted")
    protocol = load_json(protocol_path)
    protocol_report = validate_capture_protocol_v2(protocol, repo_root=repo_root)

    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    config_report = observer.validate_model_config(config)
    if not config_report["valid"]:
        raise ValueError(f"Inkling2 model config drifted: {config_report['errors']}")
    if model_directory_validator is None:
        model_directory_validator = observer.validate_model_directory
    directory_report = model_directory_validator(model_dir, verify_digests=True)

    roster_source_path = repo_root / ROSTER_PROTOCOL_PATH
    if sha256_file(roster_source_path) != ROSTER_PROTOCOL_FILE_SHA256:
        raise ValueError("Inkling2 roster source protocol file digest drifted")
    roster_source = load_json(roster_source_path)
    if canonical_json_sha256(roster_source) != ROSTER_PROTOCOL_CANONICAL_SHA256:
        raise ValueError(
            "Inkling2 roster source protocol canonical digest drifted"
        )
    roster_rows = verify_prompt_roster(roster_source, repo_root=repo_root)

    if model_loader is None:
        model_loader = load_omlx_model
    if state_converter is None:
        state_converter = _mlx_float32
    if input_converter is None:
        input_converter = _mlx_array

    for path in (attempt_path, failure_path):
        path.parent.mkdir(parents=True, exist_ok=True)
    started_at = utc_now()
    attempt = {
        "schema_version": ATTEMPT_SCHEMA_VERSION,
        "one_shot_run_id": protocol["reserved_run_id"],
        "protocol_id": protocol["protocol_id"],
        "protocol_canonical_sha256": PROTOCOL_CANONICAL_SHA256,
        "protocol_file_sha256": protocol_file_sha256,
        "attempt_started_at": started_at,
        "authorization_consumed": True,
        "live_session_opened": True,
        "model_load_is_next_guarded_action": True,
        "model_load_authorized_by_one_shot": True,
        "replication_authorized": False,
        "retry_under_same_protocol_authorized": False,
    }
    write_json_atomic_new(attempt_path, attempt)

    staging: Path | None = None
    try:
        load_started = time.perf_counter()
        model, processor = model_loader(model_dir)
        model_load_seconds = time.perf_counter() - load_started

        first_prompt = roster_rows[0]["prompt_set"].prompt_texts[0]
        determinism = _determinism_check(
            getattr(model, "language_model", model),
            processor,
            first_prompt,
            list(CAPTURE_VISITS),
            input_converter=input_converter,
            state_converter=state_converter,
        )
        if not determinism["passed"]:
            raise ValueError(
                "Inkling2 model-atlas capture repeated-forward determinism check failed"
            )

        group_rows, generation = compute_full_model_visit_vectors_v2(
            model=model,
            processor=processor,
            roster_rows=roster_rows,
            input_converter=input_converter,
            state_converter=state_converter,
            progress=progress,
        )
        if len(group_rows) != OPENED_GROUP_COUNT:
            raise ValueError("Inkling2 model-atlas capture group count drifted")
        measured_total = int(generation["measured_vector_count"])
        abstained_total = int(generation["abstained_vector_count"])
        vector_status_counts = dict(generation["vector_status_counts"])
        if measured_total + abstained_total != (
            OPENED_GROUP_COUNT * VISIT_STATE_COUNT
        ):
            raise ValueError("Inkling2 model-atlas capture vector totals drifted")

        completed_at = utc_now()
        package_id = f"inkling2-model-atlas-capture-{uuid.uuid4()}"
        plan = {
            "schema_version": PLAN_SCHEMA_VERSION,
            "one_shot_run_id": protocol["reserved_run_id"],
            "protocol_id": protocol["protocol_id"],
            "protocol_canonical_sha256": PROTOCOL_CANONICAL_SHA256,
            "protocol_file_sha256": protocol_file_sha256,
            "model_id": observer.MODEL_ID,
            "model_directory_outside_git": str(model_dir),
            "model_config_validation": config_report,
            "model_directory_validation": {
                "valid": directory_report["valid"],
                "file_count": directory_report["file_count"],
                "total_size_bytes": directory_report["total_size_bytes"],
                "digests_verified": directory_report["digests_verified"],
            },
            "protocol_validation": protocol_report,
            "host": platform.node(),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "capture_visits": list(CAPTURE_VISITS),
            "visit_state_count": VISIT_STATE_COUNT,
            "vector_status_enum": list(VECTOR_STATUS_ENUM),
            "degenerate_visit_policy": DEGENERATE_VISIT_POLICY,
            "identical_prelude_visit_indices": list(
                IDENTICAL_PRELUDE_VISIT_INDICES
            ),
            "determinism_check": determinism,
            "started_at": started_at,
            "completed_at": completed_at,
            "timings": {
                "model_load_seconds": model_load_seconds,
                "generation_seconds": generation["seconds"],
                "prompt_count": generation["prompt_count"],
                "active_token_count": generation["active_token_count"],
                "measured_vector_count": measured_total,
                "abstained_vector_count": abstained_total,
            },
            "raw_payloads_persisted": False,
            "prompt_text_persisted": False,
            "hidden_states_persisted": False,
            "logits_persisted": False,
        }
        summary = {
            "schema_version": SUMMARY_SCHEMA_VERSION,
            "package_id": package_id,
            "one_shot_run_id": protocol["reserved_run_id"],
            "model_id": observer.MODEL_ID,
            "group_count": OPENED_GROUP_COUNT,
            "visit_state_count": VISIT_STATE_COUNT,
            "observed_visit_indices": list(CAPTURE_VISITS),
            "measured_vector_count": measured_total,
            "abstained_vector_count": abstained_total,
            "vector_status_counts": vector_status_counts,
            "capture_complete": True,
            "authorization_consumed": True,
            "replication_opened": False,
            "retry_under_same_protocol_authorized": False,
            "analysis_performed": False,
            "atlas_admission_established": False,
            "scientific_claim_ready": False,
            "evidence_stage": "E1",
            "claim_classification": (
                "full_model_capture_metadata_only_no_scientific_claim"
            ),
        }
        output_dir.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(
            tempfile.mkdtemp(
                prefix=f".{output_dir.name}.partial-", dir=output_dir.parent
            )
        )
        write_json(staging / PACKAGE_ROLES["plan"], plan)
        write_jsonl(staging / PACKAGE_ROLES["visit_vectors"], group_rows)
        write_json(staging / PACKAGE_ROLES["summary"], summary)
        manifest = {
            "schema_version": MANIFEST_SCHEMA_VERSION,
            "package_id": package_id,
            "one_shot_run_id": protocol["reserved_run_id"],
            "protocol_id": protocol["protocol_id"],
            "protocol_canonical_sha256": PROTOCOL_CANONICAL_SHA256,
            "created_at": started_at,
            "completed_at": completed_at,
            "record_count": OPENED_GROUP_COUNT,
            "visit_state_count": VISIT_STATE_COUNT,
            "measured_vector_count": measured_total,
            "abstained_vector_count": abstained_total,
            "artifacts": _artifact_hashes(staging),
            "complete": True,
            "atomic_publish": True,
            "manifest_written_last": True,
            "authorization_consumed": True,
            "replication_opened": False,
            "retry_under_same_protocol_authorized": False,
            "raw_payloads_persisted": False,
            "claims_not_supported": protocol["claims_not_supported"],
        }
        write_json(staging / PACKAGE_ROLES["manifest"], manifest)
        validation = validate_capture_package_v2(
            package_dir=staging,
            protocol_path=protocol_path,
            repo_root=repo_root,
        )
        os.replace(staging, output_dir)
        staging = None
        return {
            **validation,
            "package_id": package_id,
            "one_shot_run_id": protocol["reserved_run_id"],
            "group_count": OPENED_GROUP_COUNT,
            "visit_state_count": VISIT_STATE_COUNT,
            "replication_opened": False,
            "capture_executed": True,
        }
    except Exception as error:
        try:
            if not failure_path.exists():
                write_json_atomic_new(
                    failure_path,
                    {
                        "schema_version": FAILURE_SCHEMA_VERSION,
                        "one_shot_run_id": protocol["reserved_run_id"],
                        "protocol_canonical_sha256": PROTOCOL_CANONICAL_SHA256,
                        "failed_at": utc_now(),
                        "error_type": error.__class__.__name__,
                        "error_message": str(error),
                        "authorization_consumed": attempt_path.exists(),
                        "atomic_package_published": False,
                        "replication_opened": False,
                        "scientific_falsifier": False,
                    },
                )
        except OSError:
            pass
        raise
    finally:
        if staging is not None and staging.exists():
            shutil.rmtree(staging)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run the guarded one-shot Inkling-2-Mini full-model visit-state "
            "capture (v2, explicit abstention for degenerate visits), or "
            "validate the frozen protocol or an existing package."
        )
    )
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--protocol", type=Path, default=PROTOCOL_PATH)
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path(observer.MODEL_DIRECTORY_OUTSIDE_GIT),
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--attempt-receipt", type=Path, default=None)
    parser.add_argument("--failure-receipt", type=Path, default=None)
    parser.add_argument(
        "--authorize-inkling2-model-atlas-capture-one-shot-v2",
        action="store_true",
        dest="authorize_inkling2_model_atlas_capture_one_shot_v2",
        help=(
            "Explicit one-shot authorization for the Inkling-2-Mini "
            "full-model visit-state capture (v2)."
        ),
    )
    parser.add_argument(
        "--validate-protocol",
        action="store_true",
        help="Validate the frozen v2 capture protocol and exit.",
    )
    parser.add_argument(
        "--validate-package",
        type=Path,
        default=None,
        help="Validate an existing outside-Git v2 capture package and exit.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.validate_protocol:
        repo_root = Path(args.repo_root).resolve()
        protocol_path = _resolve_protocol_path(Path(args.protocol), repo_root)
        protocol = load_json(protocol_path)
        report = validate_capture_protocol_v2(protocol, repo_root=repo_root)
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0
    if args.validate_package is not None:
        repo_root = Path(args.repo_root).resolve()
        validation = validate_capture_package_v2(
            package_dir=args.validate_package,
            protocol_path=Path(args.protocol),
            repo_root=repo_root,
        )
        print(json.dumps(validation, indent=2, sort_keys=True))
        return 0
    if not bool(args.authorize_inkling2_model_atlas_capture_one_shot_v2):
        refusal = {
            "schema_version": REFUSAL_SCHEMA_VERSION,
            "authorized": False,
            "refusal": "missing_authorization_flag",
            "authorization_flag": AUTHORIZATION_FLAG,
            "model_access_performed": False,
            "live_session_opened": False,
            "capture_execution_authorized": False,
            "message": (
                "refusing to run the Inkling-2-Mini model-atlas capture without "
                "--authorize-inkling2-model-atlas-capture-one-shot-v2"
            ),
        }
        print(json.dumps(refusal, sort_keys=True))
        return 1
    if (
        args.output_dir is None
        or args.attempt_receipt is None
        or args.failure_receipt is None
    ):
        raise SystemExit(
            "--output-dir, --attempt-receipt, and --failure-receipt are required"
        )
    validation = run_capture_v2(
        args,
        progress=lambda event: print(json.dumps(event), flush=True),
    )
    print(json.dumps(validation, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
