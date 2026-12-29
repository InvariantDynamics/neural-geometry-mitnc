"""Guarded one-shot module-tap capture for Inkling-2-Mini-oQ4e-mtp.

This module implements the module-level tap observer capture protocol bound by
``protocols/measurement_contracts/neural_geometry_inkling2_module_tap_capture_protocol_v1.json``.
It uses the in-memory, reversible overlay in
``neural_geometry.inkling2_module_tap_runtime`` to observe, per layer visit
``0..47``, the ``visit_entry``, ``post_attention``, and ``post_mlp`` states,
plus the visit-48 final-norm readout under ``visit_entry``.

Every tap/visit vector is classified with
``inkling2_model_atlas_capture_v2.classify_formal_v1_visit`` so degenerate
visit states (identical unit states after mean aggregation, or constant /
non-positive observed cosine distances) are recorded as explicit abstentions
with no vector and no imputation. The capture is authorization-first: the
explicit ``--authorize-inkling2-module-tap-capture-one-shot`` flag is checked
before path resolution, protocol reads, model-directory access, model load, or
output creation.

It never persists prompt text, hidden states, logits, or weights. oMLX/MLX is
imported lazily only when the real model loader is used; tests inject a fake
model loader, processor, and converters.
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

from neural_geometry import inkling2_model_atlas_capture_v2 as capture_v2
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
from neural_geometry.inkling2_module_tap_runtime import (
    InklingModuleTapSession,
)


PROTOCOL_PATH = Path(
    "protocols/measurement_contracts/"
    "neural_geometry_inkling2_module_tap_capture_protocol_v1.json"
)
PROTOCOL_CANONICAL_SHA256 = (
    "e98a7b777cc6ad0a586d1774232630502d4165d10c3ed77bca96b1b11a43c95a"
)
PROTOCOL_FILE_SHA256 = (
    "4ccd70fd845cad1494a28fb4bcd3c9d408938e53cc694e020bb82fa9a667a530"
)
AUTHORIZATION_FLAG = "--authorize-inkling2-module-tap-capture-one-shot"
RESERVED_RUN_ID = "pythia410m-inkling2-mini-module-tap-capture-20261227-v1"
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
PACKAGE_ROLES = {
    "plan": "inkling2_module_tap_capture_plan.json",
    "vectors": "inkling2_module_tap_capture_vectors.jsonl",
    "summary": "inkling2_module_tap_capture_summary.json",
    "manifest": "inkling2_module_tap_capture_manifest.json",
}
ARTIFACT_ROLES = ("plan", "vectors", "summary")
PLAN_SCHEMA_VERSION = "sno.inkling2_module_tap_capture_plan.v1"
VECTORS_SCHEMA_VERSION = "sno.inkling2_module_tap_capture_vectors.v1"
SUMMARY_SCHEMA_VERSION = "sno.inkling2_module_tap_capture_summary.v1"
MANIFEST_SCHEMA_VERSION = "sno.inkling2_module_tap_capture_manifest.v1"
VALIDATION_SCHEMA_VERSION = (
    "sno.inkling2_module_tap_capture_package_validation.v1"
)
PROTOCOL_VALIDATION_SCHEMA_VERSION = (
    "sno.neural_geometry_inkling2_module_tap_capture_protocol_validation.v1"
)
ATTEMPT_SCHEMA_VERSION = "sno.inkling2_module_tap_capture_attempt.v1"
FAILURE_SCHEMA_VERSION = "sno.inkling2_module_tap_capture_failure.v1"
REFUSAL_SCHEMA_VERSION = "sno.inkling2_module_tap_capture_refusal.v1"
INGESTION_SCHEMA_VERSION = "sno.inkling2_module_tap_capture_ingestion.v1"
PROTOCOL_SCHEMA_VERSION = (
    "sno.neural_geometry_inkling2_module_tap_capture_protocol.v1"
)
PROTOCOL_ID = "neural_geometry_inkling2_module_tap_capture_protocol_v1"

TAP_IDS = ("visit_entry", "post_attention", "post_mlp")
VISIT_INDICES_BY_TAP = {
    "visit_entry": tuple(range(0, 49)),
    "post_attention": tuple(range(0, 48)),
    "post_mlp": tuple(range(0, 48)),
}
TAP_VISIT_COUNT_PER_GROUP = 145
VECTOR_STATUS_MEASURED = "MEASURED_VECTOR"
VECTOR_STATUS_ABSTAIN_IDENTICAL_UNIT_STATES = "ABSTAIN_IDENTICAL_UNIT_STATES"
VECTOR_STATUS_ABSTAIN_CONSTANT_DISTANCE_RANKS = (
    "ABSTAIN_CONSTANT_DISTANCE_RANKS"
)
VECTOR_STATUS_NOT_APPLICABLE_FINAL_READOUT = "NOT_APPLICABLE_FINAL_READOUT"
VECTOR_STATUS_ENUM = (
    VECTOR_STATUS_MEASURED,
    VECTOR_STATUS_ABSTAIN_IDENTICAL_UNIT_STATES,
    VECTOR_STATUS_ABSTAIN_CONSTANT_DISTANCE_RANKS,
    VECTOR_STATUS_NOT_APPLICABLE_FINAL_READOUT,
)
ABSTAIN_VECTOR_STATUSES = (
    VECTOR_STATUS_ABSTAIN_IDENTICAL_UNIT_STATES,
    VECTOR_STATUS_ABSTAIN_CONSTANT_DISTANCE_RANKS,
)

FINAL_READOUT_INDEX = 48
VISIT_STATE_COUNT = 49
OPENED_GROUP_COUNT = 26
SEALED_REPLICATION_GROUP_COUNT = 4
SEALED_REPLICATION_FAMILY = "letters"
ROLE_COUNTS = {
    "shortcut_training": 14,
    "shortcut_calibration": 6,
    "primary_evaluation": 6,
}
NOT_APPLICABLE_PER_GROUP = (
    len(TAP_IDS) * VISIT_STATE_COUNT - TAP_VISIT_COUNT_PER_GROUP
)
DEGENERATE_VISIT_POLICY = "EXPLICIT_ABSTENTION_NO_VECTOR_NO_IMPUTATION"
DEGENERACY_DETECTION_RULES = [
    "identical_unit_states_after_mean_aggregation",
    "nonpositive_or_constant_observed_cosine_distances",
]
IDENTICAL_PRELUDE_VISIT_INDICES = (6, 18, 30)
DUPLICATE_LOOP_START_VISITS = (18, 30)

MODULE_TAP_FORWARD = (
    "Model.forward(inputs, cache=None, input_embeddings=None, "
    "return_hidden=True, capture_layer_ids=[])"
)
RUNTIME_OVERLAY_MODULE = "neural_geometry.inkling2_module_tap_runtime"
OVERLAY_TARGETS = [
    "Inkling2Layer.__call__",
    "Inkling2Layer._post",
    "Inkling2Layer._post_compiled",
    "Inkling2Layer._post_exact",
]
TAP_SEMANTICS = {
    "visit_entry": "partial_block_sum_entering_layer_visit",
    "post_attention": (
        "residual_state_after_attention_and_attention_conv_"
        "before_mlp_input_mixing"
    ),
    "post_mlp": (
        "layer_output_after_routed_moe_and_mlp_conv_"
        "returned_as_next_partial_block_sum"
    ),
}
CAPTURE_CLAIM_CLASSIFICATION = (
    "full_model_capture_metadata_only_no_scientific_claim"
)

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
        "kind": "full_model_capture_v2",
        "one_shot_run_id": (
            "pythia410m-inkling2-mini-model-atlas-capture-20261227-v2"
        ),
        "package_id": (
            "inkling2-model-atlas-capture-"
            "e8696a3d-bd6a-4b30-bed4-8b079ad5c998"
        ),
        "protocol_id": (
            "neural_geometry_inkling2_model_atlas_capture_protocol_v2"
        ),
        "reopens_consumed_split": False,
        "status": "CONSUMED_SUCCEEDED_NO_RETRY",
    },
    {
        "kind": "full_model_capture_v1",
        "one_shot_run_id": (
            "pythia410m-inkling2-mini-model-atlas-capture-20261227-v1"
        ),
        "package_id": None,
        "protocol_id": (
            "neural_geometry_inkling2_model_atlas_capture_protocol_v1"
        ),
        "reopens_consumed_split": False,
        "status": "CONSUMED_FAILED_NO_RETRY",
    },
]


def _mlx_float32(state: Any) -> Any:
    import mlx.core as mx

    return state.astype(mx.float32)


def _mlx_array(array: np.ndarray) -> Any:
    import mlx.core as mx

    return mx.array(array)


def _resolve_protocol_path(
    protocol_path: Path | None, repo_root: Path
) -> Path:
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


# ---------------------------------------------------------------------------
# Protocol validation
# ---------------------------------------------------------------------------


def _validate_authorization_block(
    protocol: Mapping[str, Any], errors: list[str]
) -> None:
    authorization = protocol.get("authorization")
    if not isinstance(authorization, Mapping):
        errors.append("authorization_block_missing")
    else:
        if dict(authorization) != EXPECTED_AUTHORIZATION:
            errors.append("authorization_block_drifted")
        if any(value is not False for value in authorization.values()):
            errors.append("authorization_flag_not_false")
    if protocol.get("authorization_flag") != AUTHORIZATION_FLAG:
        errors.append("authorization_flag_drifted")
    if protocol.get("reserved_run_id") != RESERVED_RUN_ID:
        errors.append("reserved_run_id_drifted")


def _validate_predecessor_bindings(
    protocol: Mapping[str, Any], errors: list[str]
) -> None:
    bindings = protocol.get("predecessor_bindings")
    if not isinstance(bindings, list) or len(bindings) != len(
        EXPECTED_PREDECESSOR_BINDINGS
    ):
        errors.append("predecessor_bindings_missing_or_count_drifted")
        return
    if [dict(item) if isinstance(item, Mapping) else item for item in bindings] != (
        EXPECTED_PREDECESSOR_BINDINGS
    ):
        errors.append("predecessor_bindings_drifted")
        return
    for item in bindings:
        if item.get("reopens_consumed_split") is not False:
            errors.append("predecessor_binding_reopens_consumed_split")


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
    if not isinstance(source_protocol, Mapping):
        errors.append("roster_source_protocol_invalid")
        return
    if canonical_json_sha256(source_protocol) != (
        ROSTER_PROTOCOL_CANONICAL_SHA256
    ):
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
        or summary.get("sealed_replication_family")
        != SEALED_REPLICATION_FAMILY
        or summary.get("replication_opened") is not False
        or summary.get("role_counts") != ROLE_COUNTS
    ):
        errors.append("roster_source_prompt_roster_summary_drifted")


def _validate_runtime_overlay(
    tap_protocol: Mapping[str, Any], errors: list[str]
) -> None:
    runtime_overlay = tap_protocol.get("runtime_overlay")
    if not isinstance(runtime_overlay, Mapping):
        errors.append("tap_protocol_runtime_overlay_missing")
        return
    expected = {
        "module": RUNTIME_OVERLAY_MODULE,
        "monkeypatches_in_memory_only": True,
        "omlx_patch_files_modified": False,
        "omlx_patch_file_sha256": observer.FROZEN_OMLX_PATCH_SHA256,
        "overlay_targets": list(OVERLAY_TARGETS),
    }
    for field, value in expected.items():
        if runtime_overlay.get(field) != value:
            errors.append(f"tap_protocol_runtime_overlay_mismatch:{field}")


def _validate_tap_protocol_block(
    protocol: Mapping[str, Any], errors: list[str]
) -> None:
    tap_protocol = protocol.get("tap_protocol")
    if not isinstance(tap_protocol, Mapping):
        errors.append("tap_protocol_block_missing")
        return
    expected = {
        "tap_ids": list(TAP_IDS),
        "visit_indices_by_tap": {
            tap: list(VISIT_INDICES_BY_TAP[tap]) for tap in TAP_IDS
        },
        "tap_visit_count_per_group": TAP_VISIT_COUNT_PER_GROUP,
        "final_readout_index": FINAL_READOUT_INDEX,
        "final_readout_semantics": observer.FINAL_READOUT_SEMANTICS,
        "batch_size": 1,
        "padding": "none",
        "token_position": "final_token",
        "input_modality": "text_only_no_image_tokens",
        "loader": observer.OBSERVER_LOADER,
        "forward": MODULE_TAP_FORWARD,
        "identical_prelude_visit_indices": list(
            IDENTICAL_PRELUDE_VISIT_INDICES
        ),
        "duplicate_loop_start_visits": list(DUPLICATE_LOOP_START_VISITS),
        "determinism_check_required": True,
        "determinism_check_tap_visit_count": TAP_VISIT_COUNT_PER_GROUP,
        "metric_vector_basis": list(observer.FORMAL_V1_METRIC_NAMES),
        "metric_builder": observer.FORMAL_V1_BUILDER,
        "local_radius": observer.FORMAL_V1_LOCAL_RADIUS,
        "vector_status_enum": list(VECTOR_STATUS_ENUM),
        "degenerate_visit_policy": DEGENERATE_VISIT_POLICY,
        "degeneracy_detection_rules": list(DEGENERACY_DETECTION_RULES),
        "abstention_is_not_a_failure": True,
        "row_schema_version": VECTORS_SCHEMA_VERSION,
        "raw_payloads_persisted": False,
        "prompt_text_persisted": False,
        "hidden_states_persisted": False,
        "logits_persisted": False,
        "tap_semantics": dict(TAP_SEMANTICS),
    }
    for field, value in expected.items():
        if tap_protocol.get(field) != value:
            errors.append(f"tap_protocol_mismatch:{field}")
    _validate_runtime_overlay(tap_protocol, errors)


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
        "tap_count": len(TAP_IDS),
        "tap_visit_count_per_group": TAP_VISIT_COUNT_PER_GROUP,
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


def validate_module_tap_protocol(
    protocol: Mapping[str, Any], *, repo_root: Path
) -> dict[str, Any]:
    """Fail-closed validation of the frozen module-tap capture protocol."""
    if not isinstance(protocol, Mapping):
        raise ValueError(
            "Inkling2 module-tap capture protocol validation failed: "
            "protocol_must_be_an_object"
        )
    errors: list[str] = []
    repo_root = Path(repo_root).resolve()

    expected_top_level = {
        "schema_version": PROTOCOL_SCHEMA_VERSION,
        "protocol_id": PROTOCOL_ID,
        "status": "CONTRACT_READY_EXECUTION_NOT_AUTHORIZED",
        "evidence_class": (
            "PAYLOAD_FREE_PREEXECUTION_MODULE_TAP_OBSERVER_PROTOCOL"
        ),
        "claim_classification": (
            "preexecution_module_tap_protocol_not_model_measurement_"
            "or_scientific_evidence"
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
    _validate_predecessor_bindings(protocol, errors)
    _validate_model_binding(protocol, errors)
    _validate_catalog_binding(protocol, errors)
    _validate_roster_binding(protocol, repo_root=repo_root, errors=errors)
    _validate_tap_protocol_block(protocol, errors)
    _validate_package_contract(protocol, errors)
    _validate_guard_contract(protocol, errors)

    claims = protocol.get("claims_not_supported")
    if not isinstance(claims, list) or not claims:
        errors.append("claims_not_supported_missing_or_empty")
    elif not all(isinstance(item, str) and item for item in claims):
        errors.append("claims_not_supported_invalid_entry")

    if errors:
        raise ValueError(
            "Inkling2 module-tap capture protocol validation failed: "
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
        "tap_ids": list(TAP_IDS),
        "visit_state_count": VISIT_STATE_COUNT,
        "tap_visit_count_per_group": TAP_VISIT_COUNT_PER_GROUP,
        "opened_group_count": OPENED_GROUP_COUNT,
        "execution_authorized": False,
        "authorization_consumed": False,
    }


# ---------------------------------------------------------------------------
# Vector computation
# ---------------------------------------------------------------------------


def _final_token_vector(
    state: Any, state_converter: Callable[[Any], Any] | None
) -> np.ndarray:
    """Select the final-token row of one tap state as a float32 vector."""
    last = state[:, -1, :]
    converted = state_converter(last) if state_converter is not None else last
    array = np.asarray(converted, dtype=np.float32)
    if array.ndim == 3:
        array = array[:, -1, :]
    if array.ndim != 2 or array.shape[0] != 1 or array.shape[1] < 1:
        raise ValueError(
            "Inkling2 module-tap state must have shape [1, tokens, hidden]"
        )
    return array[0, :]


def compute_module_tap_vectors(
    *,
    session: InklingModuleTapSession,
    text_model_call: Callable[..., Any],
    processor: Any,
    roster_rows: Sequence[Mapping[str, Any]],
    input_converter: Callable[[np.ndarray], Any],
    state_converter: Callable[[Any], Any] | None = None,
    progress: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Compute formal-v1 vectors for every tap, visit, and roster group."""
    started = time.perf_counter()
    group_rows: list[dict[str, Any]] = []
    prompt_total = 0
    active_token_total = 0
    status_counts: Counter[str] = Counter()
    measured_total = 0
    abstained_total = 0
    not_applicable_total = 0

    for index, row in enumerate(roster_rows):
        prompt_set = row["prompt_set"]
        per_cell: dict[str, dict[int, list[np.ndarray | None]]] = {
            tap: {
                visit: [] for visit in range(0, FINAL_READOUT_INDEX + 1)
            }
            for tap in TAP_IDS
        }
        active_tokens = 0
        for prompt_text in prompt_set.prompt_texts:
            token_ids = tokenize_prompt(processor, prompt_text)
            active_tokens += int(token_ids.shape[1])
            raw = session.run_forward(
                text_model_call, input_converter(token_ids)
            )
            for visit in range(0, FINAL_READOUT_INDEX + 1):
                entry = raw.get(visit)
                if not isinstance(entry, Mapping):
                    raise ValueError(
                        "Inkling2 module-tap forward did not capture visit "
                        + str(visit)
                    )
                for tap in TAP_IDS:
                    state = entry.get(tap)
                    if state is None:
                        per_cell[tap][visit].append(None)
                    else:
                        per_cell[tap][visit].append(
                            _final_token_vector(state, state_converter)
                        )
        active_token_total += active_tokens
        prompt_total += len(prompt_set.prompt_ids)

        unit_count = int(row["unit_count"])
        pair_count: int | None = None
        taps_payload: dict[str, dict[str, Any]] = {}
        for tap in TAP_IDS:
            vectors: dict[str, list[float] | None] = {}
            vector_status: dict[str, str] = {}
            scale_fit: dict[str, float | None] = {}
            measured_count = 0
            abstained_count = 0
            not_applicable_count = 0
            allowed_visits = set(VISIT_INDICES_BY_TAP[tap])
            for visit in range(0, FINAL_READOUT_INDEX + 1):
                key = str(visit)
                if visit not in allowed_visits:
                    vectors[key] = None
                    vector_status[key] = (
                        VECTOR_STATUS_NOT_APPLICABLE_FINAL_READOUT
                    )
                    scale_fit[key] = None
                    not_applicable_count += 1
                    status_counts[
                        VECTOR_STATUS_NOT_APPLICABLE_FINAL_READOUT
                    ] += 1
                    continue
                prompt_states_row = per_cell[tap][visit]
                if any(state is None for state in prompt_states_row):
                    raise ValueError(
                        "Inkling2 module-tap state missing for "
                        f"tap {tap} visit {visit}"
                    )
                prompt_states = np.stack(
                    [
                        state
                        for state in prompt_states_row
                        if state is not None
                    ],
                    axis=0,
                )
                classified = capture_v2.classify_formal_v1_visit(
                    prompt_states, prompt_set
                )
                status = str(classified["status"])
                if status not in VECTOR_STATUS_ENUM:
                    raise ValueError(
                        "Inkling2 module-tap classification returned "
                        "unknown status"
                    )
                if status == VECTOR_STATUS_MEASURED:
                    vector = classified["vector"]
                    scale = classified["scale_fit"]
                    if vector is None or scale is None:
                        raise ValueError(
                            "Inkling2 module-tap measured visit is missing "
                            "a vector"
                        )
                    vectors[key] = [float(value) for value in vector]
                    scale_fit[key] = float(scale)
                    measured_count += 1
                    if pair_count is None:
                        pair_count = int(classified["pair_count"])
                else:
                    vectors[key] = None
                    scale_fit[key] = None
                    abstained_count += 1
                vector_status[key] = status
                status_counts[status] += 1
            taps_payload[tap] = {
                "observed_visit_indices": list(
                    range(0, FINAL_READOUT_INDEX + 1)
                ),
                "vectors": vectors,
                "vector_status": vector_status,
                "scale_fit": scale_fit,
                "measured_count": int(measured_count),
                "abstained_count": int(abstained_count),
                "not_applicable_count": int(not_applicable_count),
            }
        if pair_count is None:
            pair_count = unit_count * (unit_count - 1) // 2
        row_measured = sum(
            int(taps_payload[tap]["measured_count"]) for tap in TAP_IDS
        )
        row_abstained = sum(
            int(taps_payload[tap]["abstained_count"]) for tap in TAP_IDS
        )
        row_not_applicable = sum(
            int(taps_payload[tap]["not_applicable_count"]) for tap in TAP_IDS
        )
        measured_total += row_measured
        abstained_total += row_abstained
        not_applicable_total += row_not_applicable

        group_row = {
            "schema_version": VECTORS_SCHEMA_VERSION,
            "group_id": str(row["group_id"]),
            "prompt_set_id": str(row["prompt_set_id"]),
            "role": str(row["role"]),
            "is_negative_control": bool(row["is_negative_control"]),
            "family_component_id": str(row["family_component_id"]),
            "prompt_count": int(row["prompt_count"]),
            "unit_count": unit_count,
            "active_token_count": int(active_tokens),
            "pair_count": int(pair_count),
            "prompt_set_sha256": str(row["prompt_set_sha256"]),
            "prompt_sequence_sha256": str(row["prompt_sequence_sha256"]),
            "taps": taps_payload,
            "measured_vector_count": int(row_measured),
            "abstained_vector_count": int(row_abstained),
            "not_applicable_count": int(row_not_applicable),
        }
        group_rows.append(group_row)
        if progress is not None:
            progress(
                {
                    "phase": "group",
                    "index": index + 1,
                    "group_id": str(row["group_id"]),
                    "active_tokens": int(active_tokens),
                    "measured_vector_count": int(row_measured),
                    "abstained_vector_count": int(row_abstained),
                    "not_applicable_count": int(row_not_applicable),
                    "visit_entry_visit48_vector": taps_payload["visit_entry"][
                        "vectors"
                    ][str(FINAL_READOUT_INDEX)],
                    "elapsed_seconds": round(
                        time.perf_counter() - started, 3
                    ),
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
        "visit_state_count": VISIT_STATE_COUNT,
        "tap_ids": list(TAP_IDS),
        "tap_visit_count_per_group": TAP_VISIT_COUNT_PER_GROUP,
        "measured_vector_count": int(measured_total),
        "abstained_vector_count": int(abstained_total),
        "not_applicable_count": int(not_applicable_total),
        "vector_status_counts": vector_status_counts,
    }


# ---------------------------------------------------------------------------
# Package helpers and validation
# ---------------------------------------------------------------------------


def _artifact_hashes(package_dir: Path) -> dict[str, dict[str, Any]]:
    return {
        role: {
            "path": PACKAGE_ROLES[role],
            "sha256": sha256_file(package_dir / PACKAGE_ROLES[role]),
            "size_bytes": (
                package_dir / PACKAGE_ROLES[role]
            ).stat().st_size,
        }
        for role in ARTIFACT_ROLES
    }


def _read_vector_rows(path: Path) -> list[Any]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _expected_visit_key_set() -> set[str]:
    return {str(visit) for visit in range(0, FINAL_READOUT_INDEX + 1)}


def validate_module_tap_package(
    *,
    package_dir: Path,
    protocol_path: Path | None = None,
    repo_root: Path,
) -> dict[str, Any]:
    """Validate the exact four-file aggregate-only module-tap package."""
    repo_root = Path(repo_root).resolve()
    package_dir = Path(package_dir).resolve()
    if not package_dir.is_dir():
        raise ValueError(
            f"Inkling2 module-tap capture package missing: {package_dir}"
        )
    if any(path.is_symlink() for path in package_dir.rglob("*")):
        raise ValueError(
            "Inkling2 module-tap capture package contains symlinks"
        )
    observed_files = {
        path.relative_to(package_dir).as_posix()
        for path in package_dir.rglob("*")
        if path.is_file()
    }
    if observed_files != set(PACKAGE_ROLES.values()):
        raise ValueError(
            "Inkling2 module-tap capture package file set is not exact"
        )

    resolved_protocol_path = _resolve_protocol_path(protocol_path, repo_root)
    protocol = load_json(resolved_protocol_path)
    validate_module_tap_protocol(protocol, repo_root=repo_root)

    manifest = load_json(package_dir / PACKAGE_ROLES["manifest"])
    if not isinstance(manifest, Mapping):
        raise ValueError(
            "Inkling2 module-tap capture manifest must be an object"
        )
    if (
        manifest.get("schema_version") != MANIFEST_SCHEMA_VERSION
        or not isinstance(manifest.get("package_id"), str)
        or not manifest.get("package_id")
        or manifest.get("one_shot_run_id") != protocol["reserved_run_id"]
        or manifest.get("protocol_id") != protocol["protocol_id"]
        or manifest.get("protocol_canonical_sha256")
        != PROTOCOL_CANONICAL_SHA256
        or manifest.get("record_count") != OPENED_GROUP_COUNT
        or manifest.get("visit_state_count") != VISIT_STATE_COUNT
        or manifest.get("tap_ids") != list(TAP_IDS)
        or manifest.get("tap_visit_count_per_group")
        != TAP_VISIT_COUNT_PER_GROUP
        or not _is_int(manifest.get("measured_vector_count"))
        or int(manifest.get("measured_vector_count")) < 0
        or not _is_int(manifest.get("abstained_vector_count"))
        or int(manifest.get("abstained_vector_count")) < 0
        or not _is_int(manifest.get("not_applicable_count"))
        or int(manifest.get("not_applicable_count")) < 0
        or int(manifest.get("measured_vector_count"))
        + int(manifest.get("abstained_vector_count"))
        != OPENED_GROUP_COUNT * TAP_VISIT_COUNT_PER_GROUP
        or int(manifest.get("not_applicable_count"))
        != OPENED_GROUP_COUNT * NOT_APPLICABLE_PER_GROUP
        or manifest.get("complete") is not True
        or manifest.get("atomic_publish") is not True
        or manifest.get("manifest_written_last") is not True
        or manifest.get("authorization_consumed") is not True
        or manifest.get("replication_opened") is not False
        or manifest.get("retry_under_same_protocol_authorized") is not False
        or manifest.get("raw_payloads_persisted") is not False
        or manifest.get("claims_not_supported")
        != protocol["claims_not_supported"]
    ):
        raise ValueError(
            "Inkling2 module-tap capture manifest boundary drifted"
        )
    if manifest.get("artifacts") != _artifact_hashes(package_dir):
        raise ValueError(
            "Inkling2 module-tap capture artifact binding failed"
        )

    plan = load_json(package_dir / PACKAGE_ROLES["plan"])
    if not isinstance(plan, Mapping):
        raise ValueError("Inkling2 module-tap capture plan must be an object")
    plan_timings = plan.get("timings")
    if not isinstance(plan_timings, Mapping):
        plan_timings = {}
    plan_determinism = plan.get("determinism_check")
    if (
        plan.get("schema_version") != PLAN_SCHEMA_VERSION
        or plan.get("one_shot_run_id") != protocol["reserved_run_id"]
        or plan.get("protocol_id") != protocol["protocol_id"]
        or plan.get("protocol_canonical_sha256")
        != PROTOCOL_CANONICAL_SHA256
        or plan.get("protocol_file_sha256") != PROTOCOL_FILE_SHA256
        or plan.get("model_id") != observer.MODEL_ID
        or not isinstance(plan.get("model_directory_outside_git"), str)
        or not plan.get("model_directory_outside_git")
        or not isinstance(plan.get("host"), str)
        or not plan.get("host")
        or not isinstance(plan.get("platform"), str)
        or not plan.get("platform")
        or not isinstance(plan.get("python"), str)
        or not plan.get("python")
        or plan.get("tap_ids") != list(TAP_IDS)
        or plan.get("capture_visits")
        != list(range(0, FINAL_READOUT_INDEX + 1))
        or plan.get("visit_state_count") != VISIT_STATE_COUNT
        or plan.get("vector_status_enum") != list(VECTOR_STATUS_ENUM)
        or plan.get("degenerate_visit_policy")
        != DEGENERATE_VISIT_POLICY
        or plan.get("identical_prelude_visit_indices")
        != list(IDENTICAL_PRELUDE_VISIT_INDICES)
        or not isinstance(plan_determinism, Mapping)
        or plan_determinism.get("checked") is not True
        or plan_determinism.get("passed") is not True
        or plan_determinism.get("max_absolute_difference") != 0.0
        or plan_determinism.get("tap_ids") != list(TAP_IDS)
        or plan_determinism.get("tap_visit_count")
        != TAP_VISIT_COUNT_PER_GROUP
        or not _is_int(plan_timings.get("prompt_count"))
        or int(plan_timings.get("prompt_count")) < 0
        or not _is_int(plan_timings.get("active_token_count"))
        or int(plan_timings.get("active_token_count")) < 0
        or plan_timings.get("measured_vector_count")
        != manifest.get("measured_vector_count")
        or plan_timings.get("abstained_vector_count")
        != manifest.get("abstained_vector_count")
        or plan_timings.get("not_applicable_count")
        != manifest.get("not_applicable_count")
        or plan.get("raw_payloads_persisted") is not False
        or plan.get("prompt_text_persisted") is not False
        or plan.get("hidden_states_persisted") is not False
        or plan.get("logits_persisted") is not False
    ):
        raise ValueError(
            "Inkling2 module-tap capture plan boundary drifted"
        )

    summary = load_json(package_dir / PACKAGE_ROLES["summary"])
    if not isinstance(summary, Mapping):
        raise ValueError(
            "Inkling2 module-tap capture summary must be an object"
        )
    summary_status_counts = summary.get("vector_status_counts")
    if (
        summary.get("schema_version") != SUMMARY_SCHEMA_VERSION
        or summary.get("package_id") != manifest["package_id"]
        or summary.get("one_shot_run_id") != protocol["reserved_run_id"]
        or summary.get("model_id") != observer.MODEL_ID
        or summary.get("group_count") != OPENED_GROUP_COUNT
        or summary.get("visit_state_count") != VISIT_STATE_COUNT
        or summary.get("observed_visit_indices")
        != list(range(0, FINAL_READOUT_INDEX + 1))
        or summary.get("tap_ids") != list(TAP_IDS)
        or summary.get("tap_visit_count_per_group")
        != TAP_VISIT_COUNT_PER_GROUP
        or not _is_int(summary.get("measured_vector_count"))
        or int(summary.get("measured_vector_count")) < 0
        or not _is_int(summary.get("abstained_vector_count"))
        or int(summary.get("abstained_vector_count")) < 0
        or not _is_int(summary.get("not_applicable_count"))
        or int(summary.get("not_applicable_count")) < 0
        or int(summary.get("measured_vector_count"))
        + int(summary.get("abstained_vector_count"))
        != OPENED_GROUP_COUNT * TAP_VISIT_COUNT_PER_GROUP
        or int(summary.get("not_applicable_count"))
        != OPENED_GROUP_COUNT * NOT_APPLICABLE_PER_GROUP
        or not isinstance(summary_status_counts, Mapping)
        or not summary_status_counts
        or not all(
            key in VECTOR_STATUS_ENUM
            and _is_int(value)
            and int(value) > 0
            for key, value in summary_status_counts.items()
        )
        or sum(
            int(value) for value in summary_status_counts.values()
        )
        != OPENED_GROUP_COUNT * len(TAP_IDS) * VISIT_STATE_COUNT
        or summary.get("capture_complete") is not True
        or summary.get("authorization_consumed") is not True
        or summary.get("replication_opened") is not False
        or summary.get("retry_under_same_protocol_authorized") is not False
        or summary.get("analysis_performed") is not False
        or summary.get("atlas_admission_established") is not False
        or summary.get("scientific_claim_ready") is not False
        or summary.get("evidence_stage") != "E1"
        or summary.get("claim_classification")
        != CAPTURE_CLAIM_CLASSIFICATION
    ):
        raise ValueError(
            "Inkling2 module-tap capture summary boundary drifted"
        )

    vector_lines = [
        line
        for line in (package_dir / PACKAGE_ROLES["vectors"])
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    if len(vector_lines) != OPENED_GROUP_COUNT:
        raise ValueError(
            "Inkling2 module-tap capture vector roster drifted"
        )
    expected_visit_keys = [
        str(visit) for visit in range(0, FINAL_READOUT_INDEX + 1)
    ]
    expected_visit_key_set = _expected_visit_key_set()
    group_ids: set[str] = set()
    role_counts = {role: 0 for role in ROLE_COUNTS}
    recomputed_status_counts: Counter[str] = Counter()
    measured_total = 0
    abstained_total = 0
    not_applicable_total = 0
    for line in vector_lines:
        row = json.loads(line)
        if not isinstance(row, Mapping):
            raise ValueError(
                "Inkling2 module-tap capture vector row must be an object"
            )
        if row.get("schema_version") != VECTORS_SCHEMA_VERSION:
            raise ValueError(
                "Inkling2 module-tap capture vector schema drifted"
            )
        if "prompt_text_sha256s" in row or "prompt_texts" in row:
            raise ValueError(
                "Inkling2 module-tap capture vector row persisted prompt text"
            )
        group_id = row.get("group_id")
        if (
            not isinstance(group_id, str)
            or not group_id
            or group_id in group_ids
        ):
            raise ValueError(
                "Inkling2 module-tap capture group_id invalid or duplicate"
            )
        group_ids.add(group_id)
        role = row.get("role")
        if role not in role_counts:
            raise ValueError(
                "Inkling2 module-tap capture role unexpected"
            )
        role_counts[str(role)] += 1
        for field in (
            "prompt_set_id",
            "family_component_id",
            "prompt_set_sha256",
            "prompt_sequence_sha256",
        ):
            value = row.get(field)
            if not isinstance(value, str) or not value:
                raise ValueError(
                    f"Inkling2 module-tap capture row {field} invalid"
                )
        if not isinstance(row.get("is_negative_control"), bool):
            raise ValueError(
                "Inkling2 module-tap capture is_negative_control must be bool"
            )
        for field in ("prompt_count", "unit_count", "active_token_count"):
            if not _is_int(row.get(field)) or int(row.get(field)) < 0:
                raise ValueError(
                    f"Inkling2 module-tap capture {field} must be a "
                    "nonnegative int"
                )
        if not _is_int(row.get("pair_count")) or int(row.get("pair_count")) < 0:
            raise ValueError(
                "Inkling2 module-tap capture pair_count must be a "
                "nonnegative int"
            )
        taps = row.get("taps")
        if not isinstance(taps, Mapping) or set(taps) != set(TAP_IDS):
            raise ValueError(
                "Inkling2 module-tap capture taps drifted"
            )
        row_measured = 0
        row_abstained = 0
        row_not_applicable = 0
        for tap_id in TAP_IDS:
            tap = taps[tap_id]
            if not isinstance(tap, Mapping):
                raise ValueError(
                    "Inkling2 module-tap capture tap entry must be an object"
                )
            if tap.get("observed_visit_indices") != list(
                range(0, FINAL_READOUT_INDEX + 1)
            ):
                raise ValueError(
                    "Inkling2 module-tap capture observed visit indices drifted"
                )
            vectors = tap.get("vectors")
            scale_fit = tap.get("scale_fit")
            vector_status = tap.get("vector_status")
            if (
                not isinstance(vectors, Mapping)
                or not isinstance(scale_fit, Mapping)
                or not isinstance(vector_status, Mapping)
            ):
                raise ValueError(
                    "Inkling2 module-tap capture vectors, scale_fit, "
                    "or status missing"
                )
            if set(vectors) != expected_visit_key_set:
                raise ValueError(
                    "Inkling2 module-tap capture vector keys drifted"
                )
            if set(scale_fit) != expected_visit_key_set:
                raise ValueError(
                    "Inkling2 module-tap capture scale_fit keys drifted"
                )
            if set(vector_status) != expected_visit_key_set:
                raise ValueError(
                    "Inkling2 module-tap capture vector_status keys drifted"
                )
            tap_measured = 0
            tap_abstained = 0
            tap_not_applicable = 0
            for key in expected_visit_keys:
                status = vector_status[key]
                if status not in VECTOR_STATUS_ENUM:
                    raise ValueError(
                        "Inkling2 module-tap capture vector status is not "
                        "allowed"
                    )
                vector = vectors[key]
                scale = scale_fit[key]
                if status == VECTOR_STATUS_NOT_APPLICABLE_FINAL_READOUT:
                    if (
                        tap_id == "visit_entry"
                        or key != str(FINAL_READOUT_INDEX)
                    ):
                        raise ValueError(
                            "Inkling2 module-tap capture not-applicable status "
                            "is only allowed for post taps at visit 48"
                        )
                    if vector is not None or scale is not None:
                        raise ValueError(
                            "Inkling2 module-tap capture not-applicable visit "
                            "must not carry a vector or scale_fit"
                        )
                    tap_not_applicable += 1
                elif status == VECTOR_STATUS_MEASURED:
                    if not isinstance(vector, list) or len(vector) != len(
                        observer.FORMAL_V1_METRIC_NAMES
                    ):
                        raise ValueError(
                            "Inkling2 module-tap capture vector shape drifted"
                        )
                    if not all(
                        _is_finite_number(value) for value in vector
                    ):
                        raise ValueError(
                            "Inkling2 module-tap capture vector is non-finite"
                        )
                    if not _is_finite_number(scale) or float(scale) <= 0.0:
                        raise ValueError(
                            "Inkling2 module-tap capture scale_fit must be "
                            "finite positive"
                        )
                    tap_measured += 1
                else:
                    if vector is not None:
                        raise ValueError(
                            "Inkling2 module-tap capture abstained visit must "
                            "not carry a vector"
                        )
                    if scale is not None:
                        raise ValueError(
                            "Inkling2 module-tap capture abstained visit must "
                            "not carry a scale_fit"
                        )
                    tap_abstained += 1
                recomputed_status_counts[str(status)] += 1
            if (
                tap.get("measured_count") != tap_measured
                or tap.get("abstained_count") != tap_abstained
                or tap.get("not_applicable_count") != tap_not_applicable
            ):
                raise ValueError(
                    "Inkling2 module-tap capture tap counts drifted"
                )
            expected_not_applicable = (
                0 if tap_id == "visit_entry" else 1
            )
            if tap_not_applicable != expected_not_applicable:
                raise ValueError(
                    "Inkling2 module-tap capture tap not-applicable count "
                    "drifted"
                )
            if (
                tap_measured + tap_abstained + tap_not_applicable
                != VISIT_STATE_COUNT
            ):
                raise ValueError(
                    "Inkling2 module-tap capture tap visit count drifted"
                )
            row_measured += tap_measured
            row_abstained += tap_abstained
            row_not_applicable += tap_not_applicable
        if (
            row.get("measured_vector_count") != row_measured
            or row.get("abstained_vector_count") != row_abstained
            or row.get("not_applicable_count") != row_not_applicable
        ):
            raise ValueError(
                "Inkling2 module-tap capture row counts drifted"
            )
        if row_measured + row_abstained != TAP_VISIT_COUNT_PER_GROUP:
            raise ValueError(
                "Inkling2 module-tap capture measured and abstained counts "
                "drifted"
            )
        if row_not_applicable != NOT_APPLICABLE_PER_GROUP:
            raise ValueError(
                "Inkling2 module-tap capture not-applicable count drifted"
            )
        measured_total += row_measured
        abstained_total += row_abstained
        not_applicable_total += row_not_applicable
    if role_counts != ROLE_COUNTS:
        raise ValueError(
            "Inkling2 module-tap capture role counts drifted"
        )
    observed_status_counts = {
        status: int(recomputed_status_counts[status])
        for status in VECTOR_STATUS_ENUM
        if recomputed_status_counts[status] > 0
    }
    if (
        summary.get("measured_vector_count") != measured_total
        or summary.get("abstained_vector_count") != abstained_total
        or summary.get("not_applicable_count") != not_applicable_total
        or summary.get("vector_status_counts") != observed_status_counts
    ):
        raise ValueError(
            "Inkling2 module-tap capture summary totals do not match the "
            "vector rows"
        )
    if (
        manifest.get("measured_vector_count") != measured_total
        or manifest.get("abstained_vector_count") != abstained_total
        or manifest.get("not_applicable_count") != not_applicable_total
    ):
        raise ValueError(
            "Inkling2 module-tap capture manifest totals do not match the "
            "vector rows"
        )
    if (
        plan_timings.get("measured_vector_count") != measured_total
        or plan_timings.get("abstained_vector_count") != abstained_total
        or plan_timings.get("not_applicable_count") != not_applicable_total
    ):
        raise ValueError(
            "Inkling2 module-tap capture plan totals do not match the "
            "vector rows"
        )

    return {
        "schema_version": VALIDATION_SCHEMA_VERSION,
        "valid": True,
        "package_id": manifest["package_id"],
        "one_shot_run_id": manifest["one_shot_run_id"],
        "protocol_id": protocol["protocol_id"],
        "group_count": OPENED_GROUP_COUNT,
        "visit_state_count": VISIT_STATE_COUNT,
        "tap_ids": list(TAP_IDS),
        "tap_visit_count_per_group": TAP_VISIT_COUNT_PER_GROUP,
        "measured_vector_count": int(measured_total),
        "abstained_vector_count": int(abstained_total),
        "not_applicable_count": int(not_applicable_total),
        "vector_status_counts": observed_status_counts,
        "authorization_consumed": True,
        "replication_opened": False,
        "scientific_claim_ready": False,
        "capture_complete": True,
    }


def load_inkling2_module_tap_package(
    package_dir: Path,
    *,
    repo_root: Path,
    protocol_path: Path | None = None,
) -> dict[str, Any]:
    """Validate an exact module-tap package and return its ingestion dict."""
    resolved_dir = Path(package_dir).resolve()
    validation = validate_module_tap_package(
        package_dir=resolved_dir,
        protocol_path=protocol_path,
        repo_root=repo_root,
    )
    plan = load_json(resolved_dir / PACKAGE_ROLES["plan"])
    summary = load_json(resolved_dir / PACKAGE_ROLES["summary"])
    manifest = load_json(resolved_dir / PACKAGE_ROLES["manifest"])
    rows = _read_vector_rows(resolved_dir / PACKAGE_ROLES["vectors"])
    payloads = {
        "plan": plan,
        "rows": rows,
        "summary": summary,
        "manifest": manifest,
    }
    files: dict[str, dict[str, Any]] = {}
    for role in ("plan", "vectors", "summary", "manifest"):
        path = resolved_dir / PACKAGE_ROLES[role]
        payload = rows if role == "vectors" else payloads[role]
        files[role] = {
            "path": str(path),
            "file_name": PACKAGE_ROLES[role],
            "sha256": sha256_file(path),
            "size_bytes": path.stat().st_size,
            "canonical_sha256": canonical_json_sha256(payload),
        }
    return {
        "schema_version": INGESTION_SCHEMA_VERSION,
        "valid": True,
        "package_dir": str(resolved_dir),
        "package_id": validation["package_id"],
        "one_shot_run_id": validation["one_shot_run_id"],
        "protocol_id": validation["protocol_id"],
        "protocol_canonical_sha256": PROTOCOL_CANONICAL_SHA256,
        "payloads": payloads,
        "files": files,
        "validation_report": validation,
    }


# ---------------------------------------------------------------------------
# Capture runner
# ---------------------------------------------------------------------------


def _determinism_check(
    session: InklingModuleTapSession,
    text_model_call: Callable[..., Any],
    processor: Any,
    prompt_text: str,
    *,
    input_converter: Callable[[np.ndarray], Any],
    state_converter: Callable[[Any], Any] | None,
) -> dict[str, Any]:
    token_ids = tokenize_prompt(processor, prompt_text)
    first = session.run_forward(text_model_call, input_converter(token_ids))
    second = session.run_forward(text_model_call, input_converter(token_ids))
    max_difference = 0.0
    compared = 0
    for visit in range(0, FINAL_READOUT_INDEX + 1):
        first_entry = first.get(visit)
        second_entry = second.get(visit)
        if not isinstance(first_entry, Mapping) or not isinstance(
            second_entry, Mapping
        ):
            raise ValueError(
                "Inkling2 module-tap determinism check missing visit"
            )
        for tap in TAP_IDS:
            first_state = first_entry.get(tap)
            second_state = second_entry.get(tap)
            if first_state is None and second_state is None:
                continue
            if first_state is None or second_state is None:
                raise ValueError(
                    "Inkling2 module-tap determinism check tap presence "
                    "drifted"
                )
            first_array = np.asarray(
                state_converter(first_state)
                if state_converter is not None
                else first_state,
                dtype=np.float32,
            )
            second_array = np.asarray(
                state_converter(second_state)
                if state_converter is not None
                else second_state,
                dtype=np.float32,
            )
            if first_array.shape != second_array.shape:
                raise ValueError(
                    "Inkling2 module-tap determinism check shape drifted"
                )
            difference = float(
                np.max(np.abs(first_array - second_array))
            )
            if not np.isfinite(difference):
                raise ValueError(
                    "Inkling2 module-tap determinism check produced a "
                    "non-finite difference"
                )
            max_difference = max(max_difference, difference)
            compared += 1
    if compared != TAP_VISIT_COUNT_PER_GROUP:
        raise ValueError(
            "Inkling2 module-tap determinism check tap visit count drifted: "
            f"expected {TAP_VISIT_COUNT_PER_GROUP}, observed {compared}"
        )
    return {
        "checked": True,
        "tap_ids": list(TAP_IDS),
        "tap_visit_count": int(compared),
        "max_absolute_difference": float(max_difference),
        "passed": bool(max_difference == 0.0),
    }


def _is_non_empty_sequence(value: Any) -> bool:
    return (
        isinstance(value, Sequence)
        and not isinstance(value, (str, bytes))
        and len(value) > 0
    )


def run_capture(
    args: argparse.Namespace,
    *,
    model_loader: Callable[[Path], tuple[Any, Any]] | None = None,
    state_converter: Callable[[Any], Any] | None = None,
    input_converter: Callable[[np.ndarray], Any] | None = None,
    model_directory_validator: Callable[..., dict[str, Any]] | None = None,
    progress: Callable[[dict[str, Any]], None] | None = None,
    session_factory: Callable[
        [Sequence[Any]], InklingModuleTapSession
    ]
    | None = None,
) -> dict[str, Any]:
    """Run the authorized one-shot module-tap capture."""
    if not bool(
        getattr(args, "authorize_inkling2_module_tap_capture_one_shot", False)
    ):
        raise RuntimeError(
            "refusing to run the Inkling-2-Mini module-tap capture without "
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
        raise ValueError(
            "Inkling2 module-tap capture output and receipt paths must be "
            "distinct"
        )
    if output_dir.exists() or attempt_path.exists() or failure_path.exists():
        raise FileExistsError(
            "Inkling2 module-tap capture output, attempt receipt, or failure "
            "receipt already exists"
        )

    protocol_file_sha256 = sha256_file(protocol_path)
    if protocol_file_sha256 != PROTOCOL_FILE_SHA256:
        raise ValueError(
            "Inkling2 module-tap capture protocol file digest drifted"
        )
    protocol = load_json(protocol_path)
    protocol_report = validate_module_tap_protocol(
        protocol, repo_root=repo_root
    )

    config = json.loads(
        (model_dir / "config.json").read_text(encoding="utf-8")
    )
    config_report = observer.validate_model_config(config)
    if not config_report["valid"]:
        raise ValueError(
            f"Inkling2 model config drifted: {config_report['errors']}"
        )
    if model_directory_validator is None:
        model_directory_validator = observer.validate_model_directory
    directory_report = model_directory_validator(
        model_dir, verify_digests=True
    )

    roster_source_path = repo_root / ROSTER_PROTOCOL_PATH
    if sha256_file(roster_source_path) != ROSTER_PROTOCOL_FILE_SHA256:
        raise ValueError(
            "Inkling2 roster source protocol file digest drifted"
        )
    roster_source = load_json(roster_source_path)
    if (
        canonical_json_sha256(roster_source)
        != ROSTER_PROTOCOL_CANONICAL_SHA256
    ):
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
    if session_factory is None:
        session_factory = InklingModuleTapSession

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

        layers = getattr(model, "layers", None)
        if not _is_non_empty_sequence(layers):
            raise ValueError("Inkling2 model has no layers")
        text_model_call = getattr(model, "language_model", model)
        session = session_factory(layers)
        with session:
            determinism_started = time.perf_counter()
            first_prompt = roster_rows[0]["prompt_set"].prompt_texts[0]
            determinism = _determinism_check(
                session,
                text_model_call,
                processor,
                first_prompt,
                input_converter=input_converter,
                state_converter=state_converter,
            )
            determinism_seconds = time.perf_counter() - determinism_started
            if not determinism["passed"]:
                raise ValueError(
                    "Inkling2 module-tap capture repeated-forward determinism "
                    "check failed"
                )
            group_rows, generation = compute_module_tap_vectors(
                session=session,
                text_model_call=text_model_call,
                processor=processor,
                roster_rows=roster_rows,
                input_converter=input_converter,
                state_converter=state_converter,
                progress=progress,
            )

        if len(group_rows) != OPENED_GROUP_COUNT:
            raise ValueError(
                "Inkling2 module-tap capture group count drifted"
            )
        measured_total = int(generation["measured_vector_count"])
        abstained_total = int(generation["abstained_vector_count"])
        not_applicable_total = int(generation["not_applicable_count"])
        vector_status_counts = dict(generation["vector_status_counts"])
        if (
            measured_total + abstained_total
            != OPENED_GROUP_COUNT * TAP_VISIT_COUNT_PER_GROUP
        ):
            raise ValueError(
                "Inkling2 module-tap capture vector totals drifted"
            )
        if (
            not_applicable_total
            != OPENED_GROUP_COUNT * NOT_APPLICABLE_PER_GROUP
        ):
            raise ValueError(
                "Inkling2 module-tap capture not-applicable totals drifted"
            )

        completed_at = utc_now()
        package_id = f"inkling2-module-tap-capture-{uuid.uuid4()}"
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
            "tap_ids": list(TAP_IDS),
            "capture_visits": list(range(0, FINAL_READOUT_INDEX + 1)),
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
                "determinism_seconds": determinism_seconds,
                "generation_seconds": generation["seconds"],
                "prompt_count": generation["prompt_count"],
                "active_token_count": generation["active_token_count"],
                "measured_vector_count": measured_total,
                "abstained_vector_count": abstained_total,
                "not_applicable_count": not_applicable_total,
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
            "observed_visit_indices": list(
                range(0, FINAL_READOUT_INDEX + 1)
            ),
            "tap_ids": list(TAP_IDS),
            "tap_visit_count_per_group": TAP_VISIT_COUNT_PER_GROUP,
            "measured_vector_count": measured_total,
            "abstained_vector_count": abstained_total,
            "not_applicable_count": not_applicable_total,
            "vector_status_counts": vector_status_counts,
            "capture_complete": True,
            "authorization_consumed": True,
            "replication_opened": False,
            "retry_under_same_protocol_authorized": False,
            "analysis_performed": False,
            "atlas_admission_established": False,
            "scientific_claim_ready": False,
            "evidence_stage": "E1",
            "claim_classification": CAPTURE_CLAIM_CLASSIFICATION,
        }
        output_dir.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(
            tempfile.mkdtemp(
                prefix=f".{output_dir.name}.partial-", dir=output_dir.parent
            )
        )
        write_json(staging / PACKAGE_ROLES["plan"], plan)
        write_jsonl(staging / PACKAGE_ROLES["vectors"], group_rows)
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
            "tap_ids": list(TAP_IDS),
            "tap_visit_count_per_group": TAP_VISIT_COUNT_PER_GROUP,
            "measured_vector_count": measured_total,
            "abstained_vector_count": abstained_total,
            "not_applicable_count": not_applicable_total,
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
        validation = validate_module_tap_package(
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
            "tap_ids": list(TAP_IDS),
            "tap_visit_count_per_group": TAP_VISIT_COUNT_PER_GROUP,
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


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run the guarded one-shot Inkling-2-Mini module-tap capture "
            "(visit_entry, post_attention, post_mlp), or validate the frozen "
            "protocol or an existing package."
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
        "--authorize-inkling2-module-tap-capture-one-shot",
        action="store_true",
        dest="authorize_inkling2_module_tap_capture_one_shot",
        help=(
            "Explicit one-shot authorization for the Inkling-2-Mini "
            "module-tap capture."
        ),
    )
    parser.add_argument(
        "--validate-protocol",
        action="store_true",
        help="Validate the frozen module-tap capture protocol and exit.",
    )
    parser.add_argument(
        "--validate-package",
        type=Path,
        default=None,
        help="Validate an existing outside-Git module-tap capture package.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.validate_protocol:
        repo_root = Path(args.repo_root).resolve()
        protocol_path = _resolve_protocol_path(
            Path(args.protocol), repo_root
        )
        protocol = load_json(protocol_path)
        report = validate_module_tap_protocol(
            protocol, repo_root=repo_root
        )
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0
    if args.validate_package is not None:
        repo_root = Path(args.repo_root).resolve()
        validation = validate_module_tap_package(
            package_dir=args.validate_package,
            protocol_path=Path(args.protocol),
            repo_root=repo_root,
        )
        print(json.dumps(validation, indent=2, sort_keys=True))
        return 0
    if not bool(args.authorize_inkling2_module_tap_capture_one_shot):
        refusal = {
            "schema_version": REFUSAL_SCHEMA_VERSION,
            "authorized": False,
            "refusal": "missing_authorization_flag",
            "authorization_flag": AUTHORIZATION_FLAG,
            "model_access_performed": False,
            "live_session_opened": False,
            "capture_execution_authorized": False,
            "message": (
                "refusing to run the Inkling-2-Mini module-tap capture "
                "without " + AUTHORIZATION_FLAG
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
            "--output-dir, --attempt-receipt, and --failure-receipt are "
            "required"
        )
    validation = run_capture(
        args,
        progress=lambda event: print(json.dumps(event), flush=True),
    )
    print(json.dumps(validation, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
