"""Guarded one-shot module-tap and MoE-routing capture for Inkling-2-Mini (v2).

This module implements the expanded module-level tap observer capture protocol
bound by
``protocols/measurement_contracts/neural_geometry_inkling2_module_tap_capture_protocol_v2.json``
over the frozen long-context compass-cycle prompt family whose prompts exceed
the 1024-token sliding window. It uses the in-memory, reversible overlay in
``neural_geometry.inkling2_module_tap_runtime_v2`` to observe, per layer visit
``0..47``, the ``visit_entry``, ``post_attention``, and ``post_mlp`` states,
plus the visit-48 final-norm readout under ``visit_entry``, and the
final-token top-8-of-128 MoE routing selection and router weights via the
patched ``Inkling2MoE.route``.

Every state tap/visit vector is classified with
``inkling2_model_atlas_capture_v2.classify_formal_v1_visit`` so degenerate
visit states (identical unit states after mean aggregation, or constant /
non-positive observed cosine distances) are recorded as explicit abstentions
with no vector and no imputation. MoE routing is recorded only as aggregate
per-visit statistics; per-prompt routing rows are never persisted. The capture
is authorization-first: the explicit
``--authorize-inkling2-module-tap-capture-one-shot-v2`` flag is checked before
path resolution, protocol reads, model-directory access, model load, or output
creation.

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
from neural_geometry.inkling2_experiment_analysis import (
    canonical_prompt_sequence_sha256,
)
from neural_geometry.inkling2_experiment_runner import (
    assert_outside_repo,
    canonical_json_sha256,
    load_json,
    load_omlx_model,
    sha256_file,
    tokenize_prompt,
    utc_now,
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
from neural_geometry.inkling2_module_tap_runtime_v2 import (
    InklingModuleTapSessionV2,
)


PROTOCOL_PATH = Path(
    "protocols/measurement_contracts/"
    "neural_geometry_inkling2_module_tap_capture_protocol_v2.json"
)
PROTOCOL_CANONICAL_SHA256 = (
    "6a5d5898097a08be8188ebdff6f9b8de1df1a9da84912ba71ec4debb7285333b"
)
PROTOCOL_FILE_SHA256 = (
    "597fb21ced5c4f954e5f90f89527fbcc0d4ec9aa179282bd46ebe7a9dd973030"
)
AUTHORIZATION_FLAG = "--authorize-inkling2-module-tap-capture-one-shot-v2"
RESERVED_RUN_ID = "pythia410m-inkling2-mini-module-tap-capture-20261227-v2"
CATALOG_CANONICAL_SHA256 = (
    "7ec110dcc71c1e069701f574c4febfe0aef9bc081571af149c93d33cf6f71ba4"
)
FAMILY_CONTRACT_PATH = Path(
    "protocols/measurement_contracts/"
    "neural_geometry_inkling2_long_context_prompt_family_v1.json"
)
FAMILY_CONTRACT_CANONICAL_SHA256 = (
    "6de19c5f0e2674fc1226acd4dbb3434a9f6af28fbd7c951eecd8fec6e6938c2e"
)
FAMILY_CONTRACT_FILE_SHA256 = (
    "4e3724f9f07ce728dc951cc06a14ad2c98aae5cdd84aac0b1fe49a3550dabe47"
)
PACKAGE_ROLES = {
    "plan": "inkling2_module_tap_capture_plan.json",
    "visit_vectors": "inkling2_module_tap_capture_visit_vectors.jsonl",
    "summary": "inkling2_module_tap_capture_summary.json",
    "manifest": "inkling2_module_tap_capture_manifest.json",
}
ARTIFACT_ROLES = ("plan", "visit_vectors", "summary")
PLAN_SCHEMA_VERSION = "sno.inkling2_module_tap_capture_plan.v2"
VISIT_VECTORS_SCHEMA_VERSION = "sno.inkling2_module_tap_capture_vectors.v2"
ROUTING_SCHEMA_VERSION = "sno.inkling2_moe_routing_capture.v1"
SUMMARY_SCHEMA_VERSION = "sno.inkling2_module_tap_capture_summary.v2"
MANIFEST_SCHEMA_VERSION = "sno.inkling2_module_tap_capture_manifest.v2"
VALIDATION_SCHEMA_VERSION = (
    "sno.inkling2_module_tap_capture_package_validation.v2"
)
PROTOCOL_VALIDATION_SCHEMA_VERSION = (
    "sno.neural_geometry_inkling2_module_tap_capture_protocol_validation.v2"
)
ATTEMPT_SCHEMA_VERSION = "sno.inkling2_module_tap_capture_attempt.v2"
FAILURE_SCHEMA_VERSION = "sno.inkling2_module_tap_capture_failure.v2"
REFUSAL_SCHEMA_VERSION = "sno.inkling2_module_tap_capture_refusal.v2"
INGESTION_SCHEMA_VERSION = "sno.inkling2_module_tap_capture_ingestion.v2"
PROTOCOL_SCHEMA_VERSION = (
    "sno.neural_geometry_inkling2_module_tap_capture_protocol.v2"
)
PROTOCOL_ID = "neural_geometry_inkling2_module_tap_capture_protocol_v2"

TAP_IDS = ("visit_entry", "post_attention", "post_mlp", "moe_routing")
STATE_TAP_IDS = ("visit_entry", "post_attention", "post_mlp")
ROUTING_TAP_ID = "moe_routing"
VISIT_INDICES_BY_TAP = {
    "visit_entry": tuple(range(0, 49)),
    "post_attention": tuple(range(0, 48)),
    "post_mlp": tuple(range(0, 48)),
    "moe_routing": tuple(range(0, 48)),
}
TAP_VISIT_COUNT_PER_GROUP = 193
ROUTING_TOP_K = 8
ROUTING_NUM_EXPERTS = 128
OPENED_GROUP_COUNT = 2
PROMPT_COUNT = 16
UNIT_COUNT_PER_SET = 8
SLIDING_WINDOW_SIZE = 1024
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
NOT_APPLICABLE_PER_GROUP = 2
FINAL_READOUT_INDEX = 48
VISIT_STATE_COUNT = 49
STATE_TAP_VISIT_COUNT_PER_GROUP = 145
ROUTING_VISIT_COUNT_PER_GROUP = 48
ROUTING_OBSERVATION_COUNT = (
    OPENED_GROUP_COUNT * UNIT_COUNT_PER_SET * ROUTING_VISIT_COUNT_PER_GROUP
)
DEGENERATE_VISIT_POLICY = "EXPLICIT_ABSTENTION_NO_VECTOR_NO_IMPUTATION"
DEGENERACY_DETECTION_RULES = [
    "identical_unit_states_after_mean_aggregation",
    "nonpositive_or_constant_observed_cosine_distances",
]
IDENTICAL_PRELUDE_VISIT_INDICES = (6, 18, 30)
DUPLICATE_LOOP_START_VISITS = (18, 30)
CAPTURE_CLAIM_CLASSIFICATION = (
    "long_context_module_tap_and_routing_capture_metadata_only_no_scientific_claim"
)

MODULE_TAP_FORWARD = (
    "Model.forward(inputs, cache=None, input_embeddings=None, "
    "return_hidden=True, capture_layer_ids=[])"
)
RUNTIME_OVERLAY_MODULE = "neural_geometry.inkling2_module_tap_runtime_v2"
OVERLAY_TARGETS = [
    "Inkling2Layer.__call__",
    "Inkling2Layer._post",
    "Inkling2Layer._post_compiled",
    "Inkling2Layer._post_exact",
    "Inkling2MoE.route",
]
TAP_SEMANTICS = {
    "moe_routing": (
        "final_token_top_k_expert_selection_and_router_weights_per_layer_visit"
    ),
    "post_attention": (
        "residual_state_after_attention_and_attention_conv_"
        "before_mlp_input_mixing"
    ),
    "post_mlp": (
        "layer_output_after_routed_moe_and_mlp_conv_"
        "returned_as_next_partial_block_sum"
    ),
    "visit_entry": "partial_block_sum_entering_layer_visit",
}
PROMPT_FAMILY_ID = "inkling2_long_context_compass_cycle_v1"
PROMPT_SET_IDS = (
    "long_context_compass_cycle_v0",
    "long_context_compass_cycle_shuffled_labels_v0",
)
PROMPT_SET_ROLES = {
    "long_context_compass_cycle_v0": "long_context_positive",
    "long_context_compass_cycle_shuffled_labels_v0": (
        "long_context_shuffled_labels_control"
    ),
}
PROMPT_SET_CONTROL = {
    "long_context_compass_cycle_v0": False,
    "long_context_compass_cycle_shuffled_labels_v0": True,
}
EXPECTED_PROMPT_FAMILY_BINDING = {
    "all_prompts_exceed_sliding_window": True,
    "family_contract_canonical_sha256": FAMILY_CONTRACT_CANONICAL_SHA256,
    "family_contract_file_sha256": FAMILY_CONTRACT_FILE_SHA256,
    "family_contract_path": str(FAMILY_CONTRACT_PATH),
    "family_id": PROMPT_FAMILY_ID,
    "max_observed_inkling_token_count": 1383,
    "min_observed_inkling_token_count": 1381,
    "prompt_count": PROMPT_COUNT,
    "prompt_set_count": 2,
    "prompt_set_ids": list(PROMPT_SET_IDS),
    "prompt_text_persisted": False,
    "sliding_window_size": SLIDING_WINDOW_SIZE,
    "total_active_token_count": 22112,
    "unit_count_per_set": UNIT_COUNT_PER_SET,
}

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
EXPECTED_SUPERSEDES_PROTOCOL = {
    "canonical_sha256": (
        "e98a7b777cc6ad0a586d1774232630502d4165d10c3ed77bca96b1b11a43c95a"
    ),
    "consumed_package_id": (
        "inkling2-module-tap-capture-2a7d4f41-a562-4dfd-9c05-f28b7a0745a4"
    ),
    "consumed_run_id": "pythia410m-inkling2-mini-module-tap-capture-20261227-v1",
    "consumed_status": "CONSUMED_SUCCEEDED_NO_RETRY",
    "file_sha256": (
        "4ccd70fd845cad1494a28fb4bcd3c9d408938e53cc694e020bb82fa9a667a530"
    ),
    "path": (
        "protocols/measurement_contracts/"
        "neural_geometry_inkling2_module_tap_capture_protocol_v1.json"
    ),
    "protocol_id": "neural_geometry_inkling2_module_tap_capture_protocol_v1",
    "reopens_consumed_split": False,
}
EXPECTED_PREDECESSOR_BINDINGS = [
    {
        "kind": "module_tap_capture_v1",
        "one_shot_run_id": "pythia410m-inkling2-mini-module-tap-capture-20261227-v1",
        "package_id": (
            "inkling2-module-tap-capture-2a7d4f41-a562-4dfd-9c05-f28b7a0745a4"
        ),
        "protocol_id": "neural_geometry_inkling2_module_tap_capture_protocol_v1",
        "reopens_consumed_split": False,
        "status": "CONSUMED_SUCCEEDED_NO_RETRY",
    },
    {
        "kind": "full_model_capture_v2",
        "one_shot_run_id": "pythia410m-inkling2-mini-model-atlas-capture-20261227-v2",
        "package_id": (
            "inkling2-model-atlas-capture-e8696a3d-bd6a-4b30-bed4-8b079ad5c998"
        ),
        "protocol_id": "neural_geometry_inkling2_model_atlas_capture_protocol_v2",
        "reopens_consumed_split": False,
        "status": "CONSUMED_SUCCEEDED_NO_RETRY",
    },
]
PROTOCOL_EXACT_FILES = sorted(PACKAGE_ROLES.values())

_MANIFEST_KEYS = frozenset(
    {
        "schema_version",
        "package_id",
        "one_shot_run_id",
        "protocol_id",
        "protocol_canonical_sha256",
        "created_at",
        "completed_at",
        "record_count",
        "visit_state_count",
        "tap_ids",
        "tap_visit_count_per_group",
        "measured_vector_count",
        "abstained_vector_count",
        "not_applicable_count",
        "artifacts",
        "complete",
        "atomic_publish",
        "manifest_written_last",
        "authorization_consumed",
        "replication_opened",
        "retry_under_same_protocol_authorized",
        "raw_payloads_persisted",
        "claims_not_supported",
    }
)
_PLAN_KEYS = frozenset(
    {
        "schema_version",
        "one_shot_run_id",
        "protocol_id",
        "protocol_canonical_sha256",
        "protocol_file_sha256",
        "model_id",
        "model_directory_outside_git",
        "model_config_validation",
        "model_directory_validation",
        "protocol_validation",
        "prompt_family_binding",
        "host",
        "platform",
        "python",
        "tap_ids",
        "capture_visits",
        "visit_state_count",
        "vector_status_enum",
        "degenerate_visit_policy",
        "identical_prelude_visit_indices",
        "determinism_check",
        "started_at",
        "completed_at",
        "timings",
        "raw_payloads_persisted",
        "prompt_text_persisted",
        "hidden_states_persisted",
        "logits_persisted",
    }
)
_PLAN_TIMINGS_KEYS = frozenset(
    {
        "model_load_seconds",
        "determinism_seconds",
        "generation_seconds",
        "prompt_count",
        "active_token_count",
        "measured_vector_count",
        "abstained_vector_count",
        "not_applicable_count",
        "routing_observation_count",
    }
)
_PLAN_DETERMINISM_KEYS = frozenset(
    {
        "checked",
        "tap_ids",
        "tap_visit_count",
        "max_absolute_difference",
        "routing_identical",
        "passed",
    }
)
_SUMMARY_KEYS = frozenset(
    {
        "schema_version",
        "package_id",
        "one_shot_run_id",
        "model_id",
        "group_count",
        "visit_state_count",
        "prompt_count",
        "active_token_count",
        "min_prompt_token_count",
        "max_prompt_token_count",
        "sliding_window_size",
        "all_prompts_exceed_sliding_window",
        "tap_ids",
        "tap_visit_count_per_group",
        "measured_vector_count",
        "abstained_vector_count",
        "not_applicable_count",
        "vector_status_counts",
        "routing_visit_count_per_group",
        "routing_observation_count",
        "capture_complete",
        "authorization_consumed",
        "replication_opened",
        "retry_under_same_protocol_authorized",
        "analysis_performed",
        "atlas_admission_established",
        "scientific_claim_ready",
        "evidence_stage",
        "claim_classification",
    }
)
_ROW_KEYS = frozenset(
    {
        "schema_version",
        "group_id",
        "prompt_set_id",
        "role",
        "is_negative_control",
        "family_component_id",
        "prompt_count",
        "unit_count",
        "active_token_count",
        "prompt_token_counts",
        "min_prompt_token_count",
        "max_prompt_token_count",
        "pair_count",
        "prompt_set_sha256",
        "prompt_sequence_sha256",
        "taps",
        "moe_routing",
        "measured_vector_count",
        "abstained_vector_count",
        "not_applicable_count",
    }
)
_TAP_KEYS = frozenset(
    {
        "observed_visit_indices",
        "vectors",
        "vector_status",
        "scale_fit",
        "measured_count",
        "abstained_count",
        "not_applicable_count",
    }
)
_ROUTING_KEYS = frozenset(
    {
        "schema_version",
        "observed_visit_indices",
        "top_k",
        "num_experts",
        "per_visit",
    }
)
_ROUTING_VISIT_KEYS = frozenset(
    {
        "visit_index",
        "layer_index",
        "loop_pass",
        "prompt_count",
        "selection_counts",
        "selection_share",
        "mean_router_weight",
        "mean_top8_weight_entropy",
        "unique_expert_count",
        "max_expert_selection_share",
    }
)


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


def _is_non_empty_string(value: Any) -> bool:
    return isinstance(value, str) and bool(value)


def _require_exact_keys(
    payload: Any, expected: frozenset[str], label: str
) -> Mapping[str, Any]:
    if not isinstance(payload, Mapping):
        raise ValueError(
            f"Inkling2 module-tap capture v2 {label} must be an object"
        )
    keys = set(payload.keys())
    if keys != set(expected):
        missing = sorted(set(expected) - keys)
        extra = sorted(keys - set(expected))
        raise ValueError(
            f"Inkling2 module-tap capture v2 {label} keys drifted: "
            f"missing={missing} extra={extra}"
        )
    return payload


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


def _validate_prompt_family_binding(
    protocol: Mapping[str, Any], *, repo_root: Path, errors: list[str]
) -> None:
    binding = protocol.get("prompt_family_binding")
    if not isinstance(binding, Mapping):
        errors.append("prompt_family_binding_missing")
    else:
        for field, value in EXPECTED_PROMPT_FAMILY_BINDING.items():
            if binding.get(field) != value:
                errors.append(f"prompt_family_binding_mismatch:{field}")

    family_path = Path(repo_root) / FAMILY_CONTRACT_PATH
    if not family_path.is_file():
        errors.append("prompt_family_contract_missing")
        return
    if sha256_file(family_path) != FAMILY_CONTRACT_FILE_SHA256:
        errors.append("prompt_family_contract_file_digest_drifted")
        return
    try:
        family = load_json(family_path)
    except (OSError, json.JSONDecodeError):
        errors.append("prompt_family_contract_unreadable")
        return
    if not isinstance(family, Mapping):
        errors.append("prompt_family_contract_invalid")
        return
    if canonical_json_sha256(family) != FAMILY_CONTRACT_CANONICAL_SHA256:
        errors.append("prompt_family_contract_canonical_digest_drifted")

    expected_family_fields = {
        "schema_version": (
            "sno.neural_geometry_inkling2_long_context_prompt_family.v1"
        ),
        "family_id": PROMPT_FAMILY_ID,
        "prompt_set_count": 2,
        "total_prompt_count": PROMPT_COUNT,
        "total_active_token_count": 22112,
        "min_inkling_token_count": 1381,
        "max_inkling_token_count": 1383,
        "sliding_window_size": SLIDING_WINDOW_SIZE,
        "all_prompts_exceed_sliding_window": True,
        "scientific_claim_ready": False,
    }
    for field, value in expected_family_fields.items():
        if family.get(field) != value:
            errors.append(f"prompt_family_contract_mismatch:{field}")

    entries = family.get("prompt_sets")
    if not isinstance(entries, list) or len(entries) != len(PROMPT_SET_IDS):
        errors.append("prompt_family_contract_prompt_set_count_drifted")
        return
    entries_by_id: dict[str, Mapping[str, Any]] = {}
    for entry in entries:
        if not isinstance(entry, Mapping):
            errors.append("prompt_family_contract_prompt_set_invalid")
            continue
        prompt_set_id = entry.get("prompt_set_id")
        if not isinstance(prompt_set_id, str) or not prompt_set_id:
            errors.append("prompt_family_contract_prompt_set_id_invalid")
            continue
        if prompt_set_id in entries_by_id:
            errors.append("prompt_family_contract_prompt_set_duplicate")
            continue
        entries_by_id[prompt_set_id] = entry
    if set(entries_by_id) != set(PROMPT_SET_IDS):
        errors.append("prompt_family_contract_prompt_set_ids_drifted")

    total_tokens = 0
    observed_min: int | None = None
    observed_max: int | None = None
    for prompt_set_id in PROMPT_SET_IDS:
        entry = entries_by_id.get(prompt_set_id)
        if entry is None:
            errors.append(f"prompt_family_contract_prompt_set_missing:{prompt_set_id}")
            continue
        if entry.get("role") != PROMPT_SET_ROLES[prompt_set_id]:
            errors.append(f"prompt_family_contract_role_mismatch:{prompt_set_id}")
        if entry.get("prompt_count") != UNIT_COUNT_PER_SET:
            errors.append(
                f"prompt_family_contract_prompt_count_mismatch:{prompt_set_id}"
            )
        if entry.get("unit_count") != UNIT_COUNT_PER_SET:
            errors.append(
                f"prompt_family_contract_unit_count_mismatch:{prompt_set_id}"
            )
        if entry.get("all_prompts_exceed_sliding_window") is not True:
            errors.append(
                f"prompt_family_contract_window_flag_mismatch:{prompt_set_id}"
            )
        counts = entry.get("inkling_token_counts")
        if (
            not isinstance(counts, list)
            or len(counts) != UNIT_COUNT_PER_SET
            or not all(
                _is_int(count) and int(count) > SLIDING_WINDOW_SIZE
                for count in counts
            )
        ):
            errors.append(
                f"prompt_family_contract_token_counts_invalid:{prompt_set_id}"
            )
            continue
        set_total = sum(int(count) for count in counts)
        if entry.get("total_inkling_token_count") != set_total:
            errors.append(
                f"prompt_family_contract_total_token_count_mismatch:{prompt_set_id}"
            )
        if entry.get("min_inkling_token_count") != min(counts) or entry.get(
            "max_inkling_token_count"
        ) != max(counts):
            errors.append(
                f"prompt_family_contract_min_max_token_count_mismatch:{prompt_set_id}"
            )
        total_tokens += set_total
        set_min = int(min(counts))
        set_max = int(max(counts))
        observed_min = set_min if observed_min is None else min(observed_min, set_min)
        observed_max = set_max if observed_max is None else max(observed_max, set_max)
        prompt_path = (
            Path(repo_root) / "protocols" / "prompt_sets" / f"{prompt_set_id}.json"
        )
        if not prompt_path.is_file():
            errors.append(f"prompt_set_file_missing:{prompt_set_id}")
        elif sha256_file(prompt_path) != entry.get("file_sha256"):
            errors.append(f"prompt_set_file_digest_drifted:{prompt_set_id}")
    if total_tokens != 22112:
        errors.append("prompt_family_contract_total_active_token_count_drifted")
    if observed_min != 1381 or observed_max != 1383:
        errors.append("prompt_family_contract_observed_min_max_drifted")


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
        "state_tap_ids": list(STATE_TAP_IDS),
        "routing_tap_ids": [ROUTING_TAP_ID],
        "tap_ids": list(TAP_IDS),
        "routing_top_k": ROUTING_TOP_K,
        "routing_num_experts": ROUTING_NUM_EXPERTS,
        "tap_semantics": dict(TAP_SEMANTICS),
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
        "row_schema_version": VISIT_VECTORS_SCHEMA_VERSION,
        "routing_row_schema_version": ROUTING_SCHEMA_VERSION,
        "prompt_token_counts_persisted": True,
        "raw_payloads_persisted": False,
        "prompt_text_persisted": False,
        "hidden_states_persisted": False,
        "logits_persisted": False,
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
        "exact_files": list(PROTOCOL_EXACT_FILES),
        "complete_file_count": 4,
        "record_count": OPENED_GROUP_COUNT,
        "visit_state_count": VISIT_STATE_COUNT,
        "state_tap_count": len(STATE_TAP_IDS),
        "routing_tap_count": 1,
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


def validate_capture_protocol_v2(
    protocol: Mapping[str, Any], *, repo_root: Path
) -> dict[str, Any]:
    """Fail-closed validation of the frozen v2 module-tap capture protocol."""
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
            "preexecution_module_tap_protocol_not_model_measurement_or_scientific_evidence"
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
    _validate_prompt_family_binding(
        protocol, repo_root=repo_root, errors=errors
    )
    _validate_predecessor_bindings(protocol, errors)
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
        "reserved_run_id": RESERVED_RUN_ID,
        "tap_ids": list(TAP_IDS),
        "visit_state_count": VISIT_STATE_COUNT,
        "tap_visit_count_per_group": TAP_VISIT_COUNT_PER_GROUP,
        "prompt_count": PROMPT_COUNT,
        "prompt_set_count": 2,
        "sliding_window_size": SLIDING_WINDOW_SIZE,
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


def _validate_routing_observation(
    observation: Any, *, context: str
) -> tuple[list[int], list[float]]:
    if not isinstance(observation, Mapping):
        raise ValueError(
            "Inkling2 module-tap MoE routing observation is missing at "
            + context
        )
    indices = observation.get("expert_indices")
    weights = observation.get("router_weights")
    if not isinstance(indices, (list, tuple)) or len(indices) != ROUTING_TOP_K:
        raise ValueError(
            "Inkling2 module-tap MoE routing must select exactly "
            f"{ROUTING_TOP_K} experts at {context}"
        )
    if not isinstance(weights, (list, tuple)) or len(weights) != ROUTING_TOP_K:
        raise ValueError(
            "Inkling2 module-tap MoE routing must report exactly "
            f"{ROUTING_TOP_K} router weights at {context}"
        )
    clean_indices: list[int] = []
    for value in indices:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(
                "Inkling2 module-tap MoE expert indices must be ints at "
                + context
            )
        if not 0 <= int(value) < ROUTING_NUM_EXPERTS:
            raise ValueError(
                "Inkling2 module-tap MoE expert index out of range at "
                + context
            )
        clean_indices.append(int(value))
    if len(set(clean_indices)) != ROUTING_TOP_K:
        raise ValueError(
            "Inkling2 module-tap MoE routing must select distinct experts at "
            + context
        )
    clean_weights: list[float] = []
    for value in weights:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(
                "Inkling2 module-tap MoE router weights must be numeric at "
                + context
            )
        weight = float(value)
        if not math.isfinite(weight) or weight <= 0.0:
            raise ValueError(
                "Inkling2 module-tap MoE router weights must be finite and "
                "positive at " + context
            )
        clean_weights.append(weight)
    return clean_indices, clean_weights


def _aggregate_routing(
    routing_observations: Mapping[int, list[dict[str, Any]]],
    *,
    prompt_count: int,
    schedule: Sequence[tuple[int, int]],
) -> dict[str, Any]:
    per_visit: dict[str, dict[str, Any]] = {}
    for visit in range(0, FINAL_READOUT_INDEX):
        observations = routing_observations[visit]
        if len(observations) != prompt_count:
            raise ValueError(
                "Inkling2 module-tap MoE routing observation count drifted at "
                f"visit {visit}"
            )
        selection_counts = [0] * ROUTING_NUM_EXPERTS
        weight_sums = [0.0] * ROUTING_NUM_EXPERTS
        entropies: list[float] = []
        for observation in observations:
            indices, weights = _validate_routing_observation(
                observation, context=f"visit {visit}"
            )
            total_weight = float(sum(weights))
            for expert_index, weight in zip(indices, weights):
                selection_counts[expert_index] += 1
                weight_sums[expert_index] += weight
            probabilities = [weight / total_weight for weight in weights]
            entropy = -sum(
                probability * math.log(probability)
                for probability in probabilities
                if probability > 0.0
            )
            entropies.append(float(entropy))
        layer_index, loop_pass = schedule[visit]
        selection_share = [
            float(count) / float(prompt_count)
            for count in selection_counts
        ]
        mean_router_weight = [
            (
                float(weight_sums[expert_index])
                / float(selection_counts[expert_index])
            )
            if selection_counts[expert_index] > 0
            else 0.0
            for expert_index in range(ROUTING_NUM_EXPERTS)
        ]
        unique_expert_count = sum(
            1 for count in selection_counts if count > 0
        )
        per_visit[str(visit)] = {
            "visit_index": int(visit),
            "layer_index": int(layer_index),
            "loop_pass": int(loop_pass),
            "prompt_count": int(prompt_count),
            "selection_counts": selection_counts,
            "selection_share": selection_share,
            "mean_router_weight": mean_router_weight,
            "mean_top8_weight_entropy": float(
                sum(entropies) / float(len(entropies))
            ),
            "unique_expert_count": int(unique_expert_count),
            "max_expert_selection_share": float(max(selection_share)),
        }
    return {
        "schema_version": ROUTING_SCHEMA_VERSION,
        "observed_visit_indices": list(range(0, FINAL_READOUT_INDEX)),
        "top_k": ROUTING_TOP_K,
        "num_experts": ROUTING_NUM_EXPERTS,
        "per_visit": per_visit,
    }


def compute_v2_vectors(
    *,
    session: InklingModuleTapSessionV2,
    text_model_call: Callable[..., Any],
    processor: Any,
    prompt_sets: Sequence[Mapping[str, Any]],
    input_converter: Callable[[np.ndarray], Any],
    state_converter: Callable[[Any], Any] | None = None,
    progress: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Compute formal-v1 state vectors plus aggregate MoE routing per group."""
    started = time.perf_counter()
    schedule = observer.build_visit_schedule()
    group_rows: list[dict[str, Any]] = []
    prompt_total = 0
    active_token_total = 0
    status_counts: Counter[str] = Counter()
    measured_total = 0
    abstained_total = 0
    not_applicable_total = 0
    routing_observation_total = 0

    for index, row in enumerate(prompt_sets):
        prompt_set = row["prompt_set"]
        prompt_texts = list(prompt_set.prompt_texts)
        prompt_count = len(prompt_set.prompt_ids)
        if len(prompt_texts) != prompt_count:
            raise ValueError(
                "Inkling2 module-tap prompt set text count drifted"
            )
        if "prompt_count" in row and int(row["prompt_count"]) != prompt_count:
            raise ValueError(
                "Inkling2 module-tap prompt set prompt_count drifted"
            )
        if "unit_count" in row:
            unit_count = int(row["unit_count"])
        else:
            unit_count = len(prompt_set.structure_unit_ids or [])
        if unit_count < observer.MIN_DISTANCE_UNITS:
            raise ValueError(
                "Inkling2 module-tap prompt set requires at least three units"
            )

        per_cell: dict[str, dict[int, list[np.ndarray | None]]] = {
            tap: {visit: [] for visit in range(0, FINAL_READOUT_INDEX + 1)}
            for tap in STATE_TAP_IDS
        }
        routing_observations: dict[int, list[dict[str, Any]]] = {
            visit: [] for visit in range(0, FINAL_READOUT_INDEX)
        }
        prompt_token_counts: list[int] = []
        active_tokens = 0

        for prompt_text in prompt_texts:
            token_ids = tokenize_prompt(processor, prompt_text)
            token_count = int(token_ids.shape[1])
            prompt_token_counts.append(token_count)
            active_tokens += token_count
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
                for tap in STATE_TAP_IDS:
                    state = entry.get(tap)
                    if state is None:
                        per_cell[tap][visit].append(None)
                    else:
                        per_cell[tap][visit].append(
                            _final_token_vector(state, state_converter)
                        )
                if visit < FINAL_READOUT_INDEX:
                    indices, weights = _validate_routing_observation(
                        entry.get(ROUTING_TAP_ID),
                        context=f"visit {visit}",
                    )
                    routing_observations[visit].append(
                        {
                            "expert_indices": indices,
                            "router_weights": weights,
                        }
                    )
                elif entry.get(ROUTING_TAP_ID) is not None:
                    raise ValueError(
                        "Inkling2 module-tap final readout must not carry "
                        "MoE routing"
                    )

        active_token_total += active_tokens
        prompt_total += prompt_count
        routing_observation_total += prompt_count * len(
            routing_observations
        )

        pair_count: int | None = None
        taps_payload: dict[str, dict[str, Any]] = {}
        for tap in STATE_TAP_IDS:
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

        moe_routing = _aggregate_routing(
            routing_observations,
            prompt_count=prompt_count,
            schedule=schedule,
        )

        row_measured = sum(
            int(taps_payload[tap]["measured_count"]) for tap in STATE_TAP_IDS
        )
        row_abstained = sum(
            int(taps_payload[tap]["abstained_count"]) for tap in STATE_TAP_IDS
        )
        row_not_applicable = sum(
            int(taps_payload[tap]["not_applicable_count"])
            for tap in STATE_TAP_IDS
        )
        measured_total += row_measured
        abstained_total += row_abstained
        not_applicable_total += row_not_applicable

        group_row = {
            "schema_version": VISIT_VECTORS_SCHEMA_VERSION,
            "group_id": str(row["group_id"]),
            "prompt_set_id": str(row["prompt_set_id"]),
            "role": str(row["role"]),
            "is_negative_control": bool(row["is_negative_control"]),
            "family_component_id": str(row["family_component_id"]),
            "prompt_count": int(prompt_count),
            "unit_count": int(unit_count),
            "active_token_count": int(active_tokens),
            "prompt_token_counts": [int(value) for value in prompt_token_counts],
            "min_prompt_token_count": int(min(prompt_token_counts)),
            "max_prompt_token_count": int(max(prompt_token_counts)),
            "pair_count": int(pair_count),
            "prompt_set_sha256": str(row["prompt_set_sha256"]),
            "prompt_sequence_sha256": str(row["prompt_sequence_sha256"]),
            "taps": taps_payload,
            "moe_routing": moe_routing,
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
                    "visit0_status": taps_payload["visit_entry"][
                        "vector_status"
                    ]["0"],
                    "visit48_vector": taps_payload["visit_entry"][
                        "vectors"
                    ][str(FINAL_READOUT_INDEX)],
                    "routing_observations": int(
                        prompt_count * len(routing_observations)
                    ),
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
        "routing_observation_count": int(routing_observation_total),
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


def _validate_tap_payload(
    *,
    tap_id: str,
    tap: Any,
    expected_visit_key_set: set[str],
    expected_visit_keys: list[str],
) -> tuple[int, int, int, Counter[str]]:
    tap = _require_exact_keys(tap, _TAP_KEYS, f"tap {tap_id}")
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
            "Inkling2 module-tap capture vectors, scale_fit, or status missing"
        )
    if set(vectors) != expected_visit_key_set:
        raise ValueError("Inkling2 module-tap capture vector keys drifted")
    if set(scale_fit) != expected_visit_key_set:
        raise ValueError("Inkling2 module-tap capture scale_fit keys drifted")
    if set(vector_status) != expected_visit_key_set:
        raise ValueError("Inkling2 module-tap capture vector_status keys drifted")
    local_status_counts: Counter[str] = Counter()
    tap_measured = 0
    tap_abstained = 0
    tap_not_applicable = 0
    for key in expected_visit_keys:
        status = vector_status[key]
        if not isinstance(status, str) or status not in VECTOR_STATUS_ENUM:
            raise ValueError(
                "Inkling2 module-tap capture vector status is not allowed"
            )
        vector = vectors[key]
        scale = scale_fit[key]
        if status == VECTOR_STATUS_NOT_APPLICABLE_FINAL_READOUT:
            if tap_id == "visit_entry" or key != str(FINAL_READOUT_INDEX):
                raise ValueError(
                    "Inkling2 module-tap capture not-applicable status is "
                    "only allowed for post taps at visit 48"
                )
            if vector is not None or scale is not None:
                raise ValueError(
                    "Inkling2 module-tap capture not-applicable visit must "
                    "not carry a vector or scale_fit"
                )
            tap_not_applicable += 1
        elif status == VECTOR_STATUS_MEASURED:
            if not isinstance(vector, list) or len(vector) != len(
                observer.FORMAL_V1_METRIC_NAMES
            ):
                raise ValueError(
                    "Inkling2 module-tap capture vector shape drifted"
                )
            if not all(_is_finite_number(value) for value in vector):
                raise ValueError(
                    "Inkling2 module-tap capture vector is non-finite"
                )
            if not _is_finite_number(scale) or float(scale) <= 0.0:
                raise ValueError(
                    "Inkling2 module-tap capture scale_fit must be finite "
                    "positive"
                )
            tap_measured += 1
        else:
            if vector is not None:
                raise ValueError(
                    "Inkling2 module-tap capture abstained visit must not "
                    "carry a vector"
                )
            if scale is not None:
                raise ValueError(
                    "Inkling2 module-tap capture abstained visit must not "
                    "carry a scale_fit"
                )
            tap_abstained += 1
        local_status_counts[str(status)] += 1
    if (
        tap.get("measured_count") != tap_measured
        or tap.get("abstained_count") != tap_abstained
        or tap.get("not_applicable_count") != tap_not_applicable
    ):
        raise ValueError("Inkling2 module-tap capture tap counts drifted")
    expected_not_applicable = 0 if tap_id == "visit_entry" else 1
    if tap_not_applicable != expected_not_applicable:
        raise ValueError(
            "Inkling2 module-tap capture tap not-applicable count drifted"
        )
    if tap_measured + tap_abstained + tap_not_applicable != VISIT_STATE_COUNT:
        raise ValueError(
            "Inkling2 module-tap capture tap visit count drifted"
        )
    return (
        tap_measured,
        tap_abstained,
        tap_not_applicable,
        local_status_counts,
    )


def _validate_routing_payload(
    *,
    row: Mapping[str, Any],
    schedule: Sequence[tuple[int, int]],
) -> None:
    routing = _require_exact_keys(
        row.get("moe_routing"), _ROUTING_KEYS, "moe_routing"
    )
    if routing.get("schema_version") != ROUTING_SCHEMA_VERSION:
        raise ValueError("Inkling2 module-tap MoE routing schema drifted")
    if routing.get("observed_visit_indices") != list(
        range(0, FINAL_READOUT_INDEX)
    ):
        raise ValueError(
            "Inkling2 module-tap MoE routing observed visit indices drifted"
        )
    if routing.get("top_k") != ROUTING_TOP_K:
        raise ValueError("Inkling2 module-tap MoE routing top_k drifted")
    if routing.get("num_experts") != ROUTING_NUM_EXPERTS:
        raise ValueError("Inkling2 module-tap MoE routing num_experts drifted")
    per_visit = routing.get("per_visit")
    if not isinstance(per_visit, Mapping):
        raise ValueError("Inkling2 module-tap MoE routing per_visit missing")
    expected_keys = [str(visit) for visit in range(0, FINAL_READOUT_INDEX)]
    if set(per_visit) != set(expected_keys):
        raise ValueError(
            "Inkling2 module-tap MoE routing per_visit keys drifted"
        )
    prompt_count = int(row["prompt_count"])
    for visit in range(0, FINAL_READOUT_INDEX):
        key = str(visit)
        entry = _require_exact_keys(
            per_visit[key], _ROUTING_VISIT_KEYS, f"moe_routing.per_visit.{key}"
        )
        layer_index, loop_pass = schedule[visit]
        if (
            entry.get("visit_index") != visit
            or entry.get("layer_index") != int(layer_index)
            or entry.get("loop_pass") != int(loop_pass)
            or entry.get("prompt_count") != prompt_count
        ):
            raise ValueError(
                "Inkling2 module-tap MoE routing visit metadata drifted"
            )
        selection_counts = entry.get("selection_counts")
        selection_share = entry.get("selection_share")
        mean_router_weight = entry.get("mean_router_weight")
        if (
            not isinstance(selection_counts, list)
            or len(selection_counts) != ROUTING_NUM_EXPERTS
            or not all(
                _is_int(count) and 0 <= int(count) <= prompt_count
                for count in selection_counts
            )
        ):
            raise ValueError(
                "Inkling2 module-tap MoE routing selection_counts drifted"
            )
        if sum(int(count) for count in selection_counts) != (
            prompt_count * ROUTING_TOP_K
        ):
            raise ValueError(
                "Inkling2 module-tap MoE routing selection_counts total "
                "drifted"
            )
        if (
            not isinstance(selection_share, list)
            or len(selection_share) != ROUTING_NUM_EXPERTS
            or not all(_is_finite_number(value) for value in selection_share)
        ):
            raise ValueError(
                "Inkling2 module-tap MoE routing selection_share drifted"
            )
        if (
            not isinstance(mean_router_weight, list)
            or len(mean_router_weight) != ROUTING_NUM_EXPERTS
            or not all(
                _is_finite_number(value) and float(value) >= 0.0
                for value in mean_router_weight
            )
        ):
            raise ValueError(
                "Inkling2 module-tap MoE routing mean_router_weight drifted"
            )
        for expert_index in range(ROUTING_NUM_EXPERTS):
            expected_share = float(selection_counts[expert_index]) / float(
                prompt_count
            )
            if not math.isclose(
                float(selection_share[expert_index]),
                expected_share,
                rel_tol=1e-9,
                abs_tol=1e-12,
            ):
                raise ValueError(
                    "Inkling2 module-tap MoE routing selection_share does "
                    "not match selection_counts"
                )
            if selection_counts[expert_index] == 0 and float(
                mean_router_weight[expert_index]
            ) != 0.0:
                raise ValueError(
                    "Inkling2 module-tap MoE routing mean_router_weight must "
                    "be zero for unselected experts"
                )
        unique_expert_count = sum(
            1 for count in selection_counts if int(count) > 0
        )
        if entry.get("unique_expert_count") != unique_expert_count:
            raise ValueError(
                "Inkling2 module-tap MoE routing unique_expert_count drifted"
            )
        max_share = max(float(value) for value in selection_share)
        if not _is_finite_number(
            entry.get("max_expert_selection_share")
        ) or not math.isclose(
            float(entry["max_expert_selection_share"]),
            max_share,
            rel_tol=1e-9,
            abs_tol=1e-12,
        ):
            raise ValueError(
                "Inkling2 module-tap MoE routing max_expert_selection_share "
                "drifted"
            )
        entropy = entry.get("mean_top8_weight_entropy")
        if not _is_finite_number(entropy) or float(entropy) < 0.0:
            raise ValueError(
                "Inkling2 module-tap MoE routing mean_top8_weight_entropy "
                "must be finite and nonnegative"
            )


def validate_capture_package_v2(
    *,
    package_dir: Path,
    protocol_path: Path | None = None,
    repo_root: Path,
) -> dict[str, Any]:
    """Validate the exact four-file aggregate-only v2 module-tap package."""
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
    validate_capture_protocol_v2(protocol, repo_root=repo_root)

    manifest = load_json(package_dir / PACKAGE_ROLES["manifest"])
    manifest = _require_exact_keys(manifest, _MANIFEST_KEYS, "manifest")
    if (
        manifest.get("schema_version") != MANIFEST_SCHEMA_VERSION
        or not _is_non_empty_string(manifest.get("package_id"))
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
        != OPENED_GROUP_COUNT * STATE_TAP_VISIT_COUNT_PER_GROUP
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
    plan = _require_exact_keys(plan, _PLAN_KEYS, "plan")
    plan_timings = _require_exact_keys(
        plan.get("timings"), _PLAN_TIMINGS_KEYS, "plan.timings"
    )
    plan_determinism = _require_exact_keys(
        plan.get("determinism_check"),
        _PLAN_DETERMINISM_KEYS,
        "plan.determinism_check",
    )
    if (
        plan.get("schema_version") != PLAN_SCHEMA_VERSION
        or plan.get("one_shot_run_id") != protocol["reserved_run_id"]
        or plan.get("protocol_id") != protocol["protocol_id"]
        or plan.get("protocol_canonical_sha256")
        != PROTOCOL_CANONICAL_SHA256
        or plan.get("protocol_file_sha256") != PROTOCOL_FILE_SHA256
        or plan.get("model_id") != observer.MODEL_ID
        or not _is_non_empty_string(
            plan.get("model_directory_outside_git")
        )
        or not _is_non_empty_string(plan.get("host"))
        or not _is_non_empty_string(plan.get("platform"))
        or not _is_non_empty_string(plan.get("python"))
        or plan.get("prompt_family_binding")
        != protocol.get("prompt_family_binding")
        or plan.get("tap_ids") != list(TAP_IDS)
        or plan.get("capture_visits")
        != list(range(0, FINAL_READOUT_INDEX + 1))
        or plan.get("visit_state_count") != VISIT_STATE_COUNT
        or plan.get("vector_status_enum") != list(VECTOR_STATUS_ENUM)
        or plan.get("degenerate_visit_policy")
        != DEGENERATE_VISIT_POLICY
        or plan.get("identical_prelude_visit_indices")
        != list(IDENTICAL_PRELUDE_VISIT_INDICES)
        or plan_determinism.get("checked") is not True
        or plan_determinism.get("tap_ids") != list(TAP_IDS)
        or plan_determinism.get("tap_visit_count")
        != TAP_VISIT_COUNT_PER_GROUP
        or plan_determinism.get("max_absolute_difference") != 0.0
        or plan_determinism.get("routing_identical") is not True
        or plan_determinism.get("passed") is not True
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
        or not _is_int(plan_timings.get("routing_observation_count"))
        or int(plan_timings.get("routing_observation_count")) < 0
        or plan.get("raw_payloads_persisted") is not False
        or plan.get("prompt_text_persisted") is not False
        or plan.get("hidden_states_persisted") is not False
        or plan.get("logits_persisted") is not False
    ):
        raise ValueError("Inkling2 module-tap capture plan boundary drifted")

    summary = load_json(package_dir / PACKAGE_ROLES["summary"])
    summary = _require_exact_keys(summary, _SUMMARY_KEYS, "summary")
    summary_status_counts = summary.get("vector_status_counts")
    if (
        summary.get("schema_version") != SUMMARY_SCHEMA_VERSION
        or summary.get("package_id") != manifest["package_id"]
        or summary.get("one_shot_run_id") != protocol["reserved_run_id"]
        or summary.get("model_id") != observer.MODEL_ID
        or summary.get("group_count") != OPENED_GROUP_COUNT
        or summary.get("visit_state_count") != VISIT_STATE_COUNT
        or summary.get("prompt_count") != PROMPT_COUNT
        or not _is_int(summary.get("active_token_count"))
        or int(summary.get("active_token_count")) <= 0
        or not _is_int(summary.get("min_prompt_token_count"))
        or int(summary.get("min_prompt_token_count"))
        <= SLIDING_WINDOW_SIZE
        or not _is_int(summary.get("max_prompt_token_count"))
        or int(summary.get("max_prompt_token_count"))
        < int(summary.get("min_prompt_token_count"))
        or summary.get("sliding_window_size") != SLIDING_WINDOW_SIZE
        or summary.get("all_prompts_exceed_sliding_window") is not True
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
        != OPENED_GROUP_COUNT * STATE_TAP_VISIT_COUNT_PER_GROUP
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
        or sum(int(value) for value in summary_status_counts.values())
        != OPENED_GROUP_COUNT * len(STATE_TAP_IDS) * VISIT_STATE_COUNT
        or summary.get("routing_visit_count_per_group")
        != ROUTING_VISIT_COUNT_PER_GROUP
        or summary.get("routing_observation_count")
        != ROUTING_OBSERVATION_COUNT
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
        for line in (package_dir / PACKAGE_ROLES["visit_vectors"])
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
    schedule = observer.build_visit_schedule()
    group_ids: set[str] = set()
    recomputed_status_counts: Counter[str] = Counter()
    measured_total = 0
    abstained_total = 0
    not_applicable_total = 0
    prompt_total = 0
    active_token_total = 0
    min_token_count: int | None = None
    max_token_count: int | None = None
    routing_total = 0

    for line in vector_lines:
        row = json.loads(line)
        if not isinstance(row, Mapping):
            raise ValueError(
                "Inkling2 module-tap capture vector row must be an object"
            )
        if "prompt_text_sha256s" in row or "prompt_texts" in row:
            raise ValueError(
                "Inkling2 module-tap capture vector row persisted prompt text"
            )
        row = _require_exact_keys(row, _ROW_KEYS, "row")
        if row.get("schema_version") != VISIT_VECTORS_SCHEMA_VERSION:
            raise ValueError(
                "Inkling2 module-tap capture vector schema drifted"
            )
        group_id = row.get("group_id")
        if (
            not _is_non_empty_string(group_id)
            or group_id in group_ids
        ):
            raise ValueError(
                "Inkling2 module-tap capture group_id invalid or duplicate"
            )
        group_ids.add(str(group_id))
        for field in (
            "prompt_set_id",
            "role",
            "family_component_id",
            "prompt_set_sha256",
            "prompt_sequence_sha256",
        ):
            if not _is_non_empty_string(row.get(field)):
                raise ValueError(
                    f"Inkling2 module-tap capture row {field} invalid"
                )
        if not isinstance(row.get("is_negative_control"), bool):
            raise ValueError(
                "Inkling2 module-tap capture is_negative_control must be bool"
            )
        prompt_count = row.get("prompt_count")
        unit_count = row.get("unit_count")
        if not _is_int(prompt_count) or int(prompt_count) < 1:
            raise ValueError(
                "Inkling2 module-tap capture prompt_count must be a "
                "positive int"
            )
        if not _is_int(unit_count) or int(unit_count) < (
            observer.MIN_DISTANCE_UNITS
        ):
            raise ValueError(
                "Inkling2 module-tap capture unit_count must be a valid int"
            )
        prompt_token_counts = row.get("prompt_token_counts")
        if (
            not isinstance(prompt_token_counts, list)
            or len(prompt_token_counts) != int(prompt_count)
            or not all(
                _is_int(value) and int(value) > SLIDING_WINDOW_SIZE
                for value in prompt_token_counts
            )
        ):
            raise ValueError(
                "Inkling2 module-tap capture prompt_token_counts must have "
                "one value per prompt, each above the sliding window"
            )
        if (
            row.get("active_token_count")
            != sum(int(value) for value in prompt_token_counts)
            or row.get("min_prompt_token_count")
            != min(int(value) for value in prompt_token_counts)
            or row.get("max_prompt_token_count")
            != max(int(value) for value in prompt_token_counts)
        ):
            raise ValueError(
                "Inkling2 module-tap capture prompt token counts drifted"
            )
        if not _is_int(row.get("pair_count")) or int(row.get("pair_count")) < 0:
            raise ValueError(
                "Inkling2 module-tap capture pair_count must be a "
                "nonnegative int"
            )

        taps = row.get("taps")
        if not isinstance(taps, Mapping) or set(taps) != set(STATE_TAP_IDS):
            raise ValueError(
                "Inkling2 module-tap capture state taps drifted"
            )
        row_measured = 0
        row_abstained = 0
        row_not_applicable = 0
        for tap_id in STATE_TAP_IDS:
            (
                tap_measured,
                tap_abstained,
                tap_not_applicable,
                tap_status_counts,
            ) = _validate_tap_payload(
                tap_id=tap_id,
                tap=taps[tap_id],
                expected_visit_key_set=expected_visit_key_set,
                expected_visit_keys=expected_visit_keys,
            )
            row_measured += tap_measured
            row_abstained += tap_abstained
            row_not_applicable += tap_not_applicable
            for status, count in tap_status_counts.items():
                recomputed_status_counts[status] += count
        if (
            row.get("measured_vector_count") != row_measured
            or row.get("abstained_vector_count") != row_abstained
            or row.get("not_applicable_count") != row_not_applicable
        ):
            raise ValueError(
                "Inkling2 module-tap capture row counts drifted"
            )
        if row_measured + row_abstained != STATE_TAP_VISIT_COUNT_PER_GROUP:
            raise ValueError(
                "Inkling2 module-tap capture measured and abstained counts "
                "drifted"
            )
        if row_not_applicable != NOT_APPLICABLE_PER_GROUP:
            raise ValueError(
                "Inkling2 module-tap capture not-applicable count drifted"
            )
        _validate_routing_payload(row=row, schedule=schedule)
        measured_total += row_measured
        abstained_total += row_abstained
        not_applicable_total += row_not_applicable
        prompt_total += int(prompt_count)
        active_token_total += int(row["active_token_count"])
        row_min = int(row["min_prompt_token_count"])
        row_max = int(row["max_prompt_token_count"])
        min_token_count = (
            row_min if min_token_count is None else min(min_token_count, row_min)
        )
        max_token_count = (
            row_max if max_token_count is None else max(max_token_count, row_max)
        )
        routing_total += int(prompt_count) * ROUTING_VISIT_COUNT_PER_GROUP

    observed_status_counts = {
        status: int(recomputed_status_counts[status])
        for status in VECTOR_STATUS_ENUM
        if recomputed_status_counts[status] > 0
    }
    if prompt_total != PROMPT_COUNT:
        raise ValueError(
            "Inkling2 module-tap capture prompt total drifted"
        )
    if (
        summary.get("prompt_count") != prompt_total
        or summary.get("active_token_count") != active_token_total
        or summary.get("min_prompt_token_count") != min_token_count
        or summary.get("max_prompt_token_count") != max_token_count
        or summary.get("measured_vector_count") != measured_total
        or summary.get("abstained_vector_count") != abstained_total
        or summary.get("not_applicable_count") != not_applicable_total
        or summary.get("vector_status_counts") != observed_status_counts
        or summary.get("routing_observation_count") != routing_total
    ):
        raise ValueError(
            "Inkling2 module-tap capture summary totals do not match the "
            "vector rows"
        )
    if routing_total != ROUTING_OBSERVATION_COUNT:
        raise ValueError(
            "Inkling2 module-tap capture routing observation count drifted"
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
        plan_timings.get("prompt_count") != prompt_total
        or plan_timings.get("active_token_count") != active_token_total
        or plan_timings.get("measured_vector_count") != measured_total
        or plan_timings.get("abstained_vector_count") != abstained_total
        or plan_timings.get("not_applicable_count") != not_applicable_total
        or plan_timings.get("routing_observation_count") != routing_total
    ):
        raise ValueError(
            "Inkling2 module-tap capture plan totals do not match the "
            "vector rows"
        )
    if min_token_count is None or max_token_count is None:
        raise ValueError(
            "Inkling2 module-tap capture prompt token counts missing"
        )

    return {
        "schema_version": VALIDATION_SCHEMA_VERSION,
        "valid": True,
        "package_id": manifest["package_id"],
        "one_shot_run_id": manifest["one_shot_run_id"],
        "protocol_id": protocol["protocol_id"],
        "group_count": OPENED_GROUP_COUNT,
        "visit_state_count": VISIT_STATE_COUNT,
        "prompt_count": int(prompt_total),
        "active_token_count": int(active_token_total),
        "min_prompt_token_count": int(min_token_count),
        "max_prompt_token_count": int(max_token_count),
        "sliding_window_size": SLIDING_WINDOW_SIZE,
        "all_prompts_exceed_sliding_window": True,
        "tap_ids": list(TAP_IDS),
        "tap_visit_count_per_group": TAP_VISIT_COUNT_PER_GROUP,
        "measured_vector_count": int(measured_total),
        "abstained_vector_count": int(abstained_total),
        "not_applicable_count": int(not_applicable_total),
        "vector_status_counts": observed_status_counts,
        "routing_visit_count_per_group": ROUTING_VISIT_COUNT_PER_GROUP,
        "routing_observation_count": int(routing_total),
        "authorization_consumed": True,
        "replication_opened": False,
        "scientific_claim_ready": False,
        "capture_complete": True,
    }


def load_inkling2_module_tap_package_v2(
    package_dir: Path,
    *,
    repo_root: Path,
    protocol_path: Path | None = None,
) -> dict[str, Any]:
    """Validate an exact v2 module-tap package and return its ingestion dict."""
    resolved_dir = Path(package_dir).resolve()
    validation = validate_capture_package_v2(
        package_dir=resolved_dir,
        protocol_path=protocol_path,
        repo_root=repo_root,
    )
    plan = load_json(resolved_dir / PACKAGE_ROLES["plan"])
    summary = load_json(resolved_dir / PACKAGE_ROLES["summary"])
    manifest = load_json(resolved_dir / PACKAGE_ROLES["manifest"])
    rows = _read_vector_rows(resolved_dir / PACKAGE_ROLES["visit_vectors"])
    payloads = {
        "plan": plan,
        "rows": rows,
        "summary": summary,
        "manifest": manifest,
    }
    files: dict[str, dict[str, Any]] = {}
    for role in ("plan", "visit_vectors", "summary", "manifest"):
        path = resolved_dir / PACKAGE_ROLES[role]
        payload = rows if role == "visit_vectors" else payloads[role]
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


def _determinism_check_v2(
    session: InklingModuleTapSessionV2,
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
    routing_identical = True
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
        for tap in STATE_TAP_IDS:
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
        first_route = first_entry.get(ROUTING_TAP_ID)
        second_route = second_entry.get(ROUTING_TAP_ID)
        if first_route is None and second_route is None:
            continue
        if first_route is None or second_route is None:
            raise ValueError(
                "Inkling2 module-tap determinism check routing presence "
                "drifted"
            )
        first_indices, first_weights = _validate_routing_observation(
            first_route, context=f"determinism visit {visit}"
        )
        second_indices, second_weights = _validate_routing_observation(
            second_route, context=f"determinism visit {visit}"
        )
        if (
            first_indices != second_indices
            or first_weights != second_weights
        ):
            routing_identical = False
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
        "routing_identical": bool(routing_identical),
        "passed": bool(max_difference == 0.0 and routing_identical),
    }


def _is_non_empty_sequence(value: Any) -> bool:
    return (
        isinstance(value, Sequence)
        and not isinstance(value, (str, bytes))
        and len(value) > 0
    )


def _load_long_context_prompt_sets(
    *, repo_root: Path, protocol: Mapping[str, Any]
) -> list[dict[str, Any]]:
    from neural_geometry.prompt_sets import load_prompt_set

    family_path = repo_root / FAMILY_CONTRACT_PATH
    if not family_path.is_file():
        raise ValueError(
            "Inkling2 long-context prompt family contract is missing"
        )
    if sha256_file(family_path) != FAMILY_CONTRACT_FILE_SHA256:
        raise ValueError(
            "Inkling2 long-context prompt family contract file digest drifted"
        )
    family = load_json(family_path)
    if canonical_json_sha256(family) != FAMILY_CONTRACT_CANONICAL_SHA256:
        raise ValueError(
            "Inkling2 long-context prompt family contract canonical digest "
            "drifted"
        )
    if not isinstance(family, Mapping):
        raise ValueError(
            "Inkling2 long-context prompt family contract must be an object"
        )
    entries = family.get("prompt_sets")
    if not isinstance(entries, list) or len(entries) != len(PROMPT_SET_IDS):
        raise ValueError(
            "Inkling2 long-context prompt family prompt set count drifted"
        )
    entries_by_id = {
        str(entry["prompt_set_id"]): entry
        for entry in entries
        if isinstance(entry, Mapping) and "prompt_set_id" in entry
    }
    binding = protocol.get("prompt_family_binding")
    if not isinstance(binding, Mapping):
        raise ValueError(
            "Inkling2 module-tap protocol prompt family binding missing"
        )
    prompt_set_ids = binding.get("prompt_set_ids")
    if prompt_set_ids != list(PROMPT_SET_IDS):
        raise ValueError(
            "Inkling2 module-tap protocol prompt set ids drifted"
        )
    rows: list[dict[str, Any]] = []
    for prompt_set_id in PROMPT_SET_IDS:
        entry = entries_by_id.get(prompt_set_id)
        if entry is None:
            raise ValueError(
                f"Inkling2 long-context prompt family entry missing: {prompt_set_id}"
            )
        prompt_set = load_prompt_set(repo_root, prompt_set_id)
        file_sha256 = sha256_file(prompt_set.path)
        if (
            file_sha256 != entry.get("file_sha256")
            or file_sha256 != prompt_set.checksum
        ):
            raise ValueError(
                f"Inkling2 long-context prompt set digest drifted: {prompt_set_id}"
            )
        prompt_count = len(prompt_set.prompt_ids)
        unit_count = len(prompt_set.structure_unit_ids or [])
        if (
            prompt_count != entry.get("prompt_count")
            or unit_count != entry.get("unit_count")
            or prompt_count != UNIT_COUNT_PER_SET
            or unit_count != UNIT_COUNT_PER_SET
        ):
            raise ValueError(
                f"Inkling2 long-context prompt set counts drifted: {prompt_set_id}"
            )
        role = str(entry.get("role"))
        if role != PROMPT_SET_ROLES[prompt_set_id]:
            raise ValueError(
                f"Inkling2 long-context prompt set role drifted: {prompt_set_id}"
            )
        sequence_sha256 = canonical_prompt_sequence_sha256(
            prompt_set.prompt_records, index_field="cycle_index"
        )
        rows.append(
            {
                "group_id": prompt_set_id,
                "prompt_set_id": prompt_set_id,
                "role": role,
                "is_negative_control": PROMPT_SET_CONTROL[prompt_set_id],
                "family_component_id": prompt_set_id,
                "prompt_set": prompt_set,
                "prompt_count": int(prompt_count),
                "unit_count": int(unit_count),
                "prompt_set_sha256": str(file_sha256),
                "prompt_sequence_sha256": str(sequence_sha256),
            }
        )
    if sum(
        len(row["prompt_set"].prompt_ids) for row in rows
    ) != int(binding.get("prompt_count", -1)):
        raise ValueError(
            "Inkling2 long-context prompt family prompt count drifted"
        )
    return rows


def run_capture_v2(
    args: argparse.Namespace,
    *,
    model_loader: Callable[[Path], tuple[Any, Any]] | None = None,
    state_converter: Callable[[Any], Any] | None = None,
    input_converter: Callable[[np.ndarray], Any] | None = None,
    model_directory_validator: Callable[..., dict[str, Any]] | None = None,
    progress: Callable[[dict[str, Any]], None] | None = None,
    session_factory: Callable[
        [Sequence[Any]], InklingModuleTapSessionV2
    ]
    | None = None,
) -> dict[str, Any]:
    """Run the authorized v2 one-shot module-tap and routing capture."""
    if not bool(
        getattr(
            args, "authorize_inkling2_module_tap_capture_one_shot_v2", False
        )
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
    protocol_report = validate_capture_protocol_v2(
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

    prompt_set_rows = _load_long_context_prompt_sets(
        repo_root=repo_root, protocol=protocol
    )

    if model_loader is None:
        model_loader = load_omlx_model
    if state_converter is None:
        state_converter = _mlx_float32
    if input_converter is None:
        input_converter = _mlx_array
    if session_factory is None:
        session_factory = InklingModuleTapSessionV2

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
            first_prompt = prompt_set_rows[0]["prompt_set"].prompt_texts[0]
            determinism = _determinism_check_v2(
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
            group_rows, generation = compute_v2_vectors(
                session=session,
                text_model_call=text_model_call,
                processor=processor,
                prompt_sets=prompt_set_rows,
                input_converter=input_converter,
                state_converter=state_converter,
                progress=progress,
            )

        if len(group_rows) != OPENED_GROUP_COUNT:
            raise ValueError(
                "Inkling2 module-tap capture group count drifted"
            )
        if generation["prompt_count"] != PROMPT_COUNT:
            raise ValueError(
                "Inkling2 module-tap capture prompt count drifted"
            )
        measured_total = int(generation["measured_vector_count"])
        abstained_total = int(generation["abstained_vector_count"])
        not_applicable_total = int(generation["not_applicable_count"])
        routing_total = int(generation["routing_observation_count"])
        vector_status_counts = dict(generation["vector_status_counts"])
        if measured_total + abstained_total != (
            OPENED_GROUP_COUNT * STATE_TAP_VISIT_COUNT_PER_GROUP
        ):
            raise ValueError(
                "Inkling2 module-tap capture vector totals drifted"
            )
        if not_applicable_total != (
            OPENED_GROUP_COUNT * NOT_APPLICABLE_PER_GROUP
        ):
            raise ValueError(
                "Inkling2 module-tap capture not-applicable totals drifted"
            )
        if routing_total != ROUTING_OBSERVATION_COUNT:
            raise ValueError(
                "Inkling2 module-tap capture routing observation totals drifted"
            )
        all_counts = [
            int(value)
            for row in group_rows
            for value in row["prompt_token_counts"]
        ]
        min_prompt_token_count = min(all_counts)
        max_prompt_token_count = max(all_counts)
        if min_prompt_token_count <= SLIDING_WINDOW_SIZE:
            raise ValueError(
                "Inkling2 module-tap capture requires every prompt to exceed "
                "the sliding window"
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
            "prompt_family_binding": dict(
                protocol["prompt_family_binding"]
            ),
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
                "routing_observation_count": routing_total,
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
            "prompt_count": int(generation["prompt_count"]),
            "active_token_count": int(generation["active_token_count"]),
            "min_prompt_token_count": int(min_prompt_token_count),
            "max_prompt_token_count": int(max_prompt_token_count),
            "sliding_window_size": SLIDING_WINDOW_SIZE,
            "all_prompts_exceed_sliding_window": True,
            "tap_ids": list(TAP_IDS),
            "tap_visit_count_per_group": TAP_VISIT_COUNT_PER_GROUP,
            "measured_vector_count": measured_total,
            "abstained_vector_count": abstained_total,
            "not_applicable_count": not_applicable_total,
            "vector_status_counts": vector_status_counts,
            "routing_visit_count_per_group": ROUTING_VISIT_COUNT_PER_GROUP,
            "routing_observation_count": routing_total,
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
        write_jsonl(
            staging / PACKAGE_ROLES["visit_vectors"], group_rows
        )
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
            "tap_ids": list(TAP_IDS),
            "tap_visit_count_per_group": TAP_VISIT_COUNT_PER_GROUP,
            "measured_vector_count": measured_total,
            "abstained_vector_count": abstained_total,
            "not_applicable_count": not_applicable_total,
            "routing_observation_count": routing_total,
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
            "(visit_entry, post_attention, post_mlp, moe_routing) over the "
            "long-context prompt family, or validate the frozen v2 protocol "
            "or an existing package."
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
        "--authorize-inkling2-module-tap-capture-one-shot-v2",
        action="store_true",
        dest="authorize_inkling2_module_tap_capture_one_shot_v2",
        help=(
            "Explicit one-shot authorization for the Inkling-2-Mini "
            "module-tap and MoE-routing capture (v2)."
        ),
    )
    parser.add_argument(
        "--validate-protocol",
        action="store_true",
        help="Validate the frozen v2 module-tap capture protocol and exit.",
    )
    parser.add_argument(
        "--validate-package",
        type=Path,
        default=None,
        help="Validate an existing outside-Git v2 module-tap capture package.",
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
        report = validate_capture_protocol_v2(
            protocol, repo_root=repo_root
        )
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
    if not bool(args.authorize_inkling2_module_tap_capture_one_shot_v2):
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
    validation = run_capture_v2(
        args,
        progress=lambda event: print(json.dumps(event), flush=True),
    )
    print(json.dumps(validation, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
