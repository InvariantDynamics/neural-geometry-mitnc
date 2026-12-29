"""
Guarded one-shot position-stratified neuron/head tap capture v4 for Inkling-2-Mini
(aggregate-only; reduces per position inside the in-memory overlay; never persists
prompt text, hidden states, logits, or weights; never imports mlx/omlx at import time).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import shutil
import sys
import tempfile
import time
import uuid
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from neural_geometry import inkling2_model_atlas_capture_v2 as capture_v2
from neural_geometry import inkling2_observer as observer
from neural_geometry import inkling2_module_tap_capture_v2 as tap_v2
from neural_geometry.inkling2_experiment_analysis import canonical_prompt_sequence_sha256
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
    GLOBAL_ATTENTION_LAYER_IDS,
    INTERMEDIATE_SIZE as _CATALOG_INTERMEDIATE_SIZE,
    N_ROUTED_EXPERTS,
    NUM_EXPERTS_PER_TOK,
    build_inkling2_model_catalog,
)
from neural_geometry import inkling2_ofs_event_stream as ofs_stream
from neural_geometry.inkling2_module_tap_capture_v3 import (
    validate_capture_protocol_v3 as _validate_capture_protocol_v3,
)
from neural_geometry.inkling2_module_tap_runtime_v4 import (
    ATTENTION_PROBE_STATES_TAP_ID,
    ATTENTION_ROW_PROBE_STRATA,
    POSITION_BIN_COUNT,
    POSITION_STRATUM_COUNT,
    POSITION_STRATUM_NAMES,
    InklingModuleTapSessionV4,
)

_mlx_float32 = tap_v2._mlx_float32
_mlx_array = tap_v2._mlx_array
_resolve_protocol_path = tap_v2._resolve_protocol_path
_is_finite_number = tap_v2._is_finite_number
_is_int = tap_v2._is_int
_is_non_empty_string = tap_v2._is_non_empty_string
_is_non_empty_sequence = tap_v2._is_non_empty_sequence
_require_exact_keys = tap_v2._require_exact_keys
_validate_model_binding = tap_v2._validate_model_binding
_validate_catalog_binding = tap_v2._validate_catalog_binding
_validate_prompt_family_binding = tap_v2._validate_prompt_family_binding
_validate_guard_contract = tap_v2._validate_guard_contract
_final_token_vector = tap_v2._final_token_vector
_validate_routing_observation = tap_v2._validate_routing_observation
_aggregate_routing = tap_v2._aggregate_routing
_artifact_hashes = tap_v2._artifact_hashes
_read_vector_rows = tap_v2._read_vector_rows
_expected_visit_key_set = tap_v2._expected_visit_key_set
_validate_tap_payload = tap_v2._validate_tap_payload
_validate_routing_payload = tap_v2._validate_routing_payload
_load_long_context_prompt_sets = tap_v2._load_long_context_prompt_sets

VECTOR_STATUS_MEASURED = tap_v2.VECTOR_STATUS_MEASURED
VECTOR_STATUS_ABSTAIN_IDENTICAL_UNIT_STATES = tap_v2.VECTOR_STATUS_ABSTAIN_IDENTICAL_UNIT_STATES
VECTOR_STATUS_ABSTAIN_CONSTANT_DISTANCE_RANKS = tap_v2.VECTOR_STATUS_ABSTAIN_CONSTANT_DISTANCE_RANKS
VECTOR_STATUS_NOT_APPLICABLE_FINAL_READOUT = tap_v2.VECTOR_STATUS_NOT_APPLICABLE_FINAL_READOUT
VECTOR_STATUS_ENUM = tap_v2.VECTOR_STATUS_ENUM
ABSTAIN_VECTOR_STATUSES = tap_v2.ABSTAIN_VECTOR_STATUSES
DEGENERATE_VISIT_POLICY = tap_v2.DEGENERATE_VISIT_POLICY
DEGENERACY_DETECTION_RULES = tap_v2.DEGENERACY_DETECTION_RULES
IDENTICAL_PRELUDE_VISIT_INDICES = tap_v2.IDENTICAL_PRELUDE_VISIT_INDICES
DUPLICATE_LOOP_START_VISITS = tap_v2.DUPLICATE_LOOP_START_VISITS
MODULE_TAP_FORWARD = tap_v2.MODULE_TAP_FORWARD
FAMILY_CONTRACT_PATH = tap_v2.FAMILY_CONTRACT_PATH
FAMILY_CONTRACT_FILE_SHA256 = tap_v2.FAMILY_CONTRACT_FILE_SHA256
FAMILY_CONTRACT_CANONICAL_SHA256 = tap_v2.FAMILY_CONTRACT_CANONICAL_SHA256
PROMPT_FAMILY_ID = tap_v2.PROMPT_FAMILY_ID
PROMPT_SET_IDS = tap_v2.PROMPT_SET_IDS
PROMPT_SET_ROLES = tap_v2.PROMPT_SET_ROLES
PROMPT_SET_CONTROL = tap_v2.PROMPT_SET_CONTROL
EXPECTED_PROMPT_FAMILY_BINDING = tap_v2.EXPECTED_PROMPT_FAMILY_BINDING
EXPECTED_AUTHORIZATION = tap_v2.EXPECTED_AUTHORIZATION
_TAP_KEYS = tap_v2._TAP_KEYS
_ROUTING_KEYS = tap_v2._ROUTING_KEYS
_ROUTING_VISIT_KEYS = tap_v2._ROUTING_VISIT_KEYS

V2_PROTOCOL_PATH = Path("protocols/measurement_contracts/neural_geometry_inkling2_module_tap_capture_protocol_v2.json")
V2_PROTOCOL_FILE_SHA256 = "597fb21ced5c4f954e5f90f89527fbcc0d4ec9aa179282bd46ebe7a9dd973030"
V3_PROTOCOL_PATH = Path("protocols/measurement_contracts/neural_geometry_inkling2_module_tap_capture_protocol_v3.json")
V3_PROTOCOL_FILE_SHA256 = "94505f7bfda4a4971ee66af25f4336981436fce8b7391c4f74661e365a13bf56"
V3_PROTOCOL_CANONICAL_SHA256 = "fecb5f8f9a433442ca16b7393d6e06942f20d7f1ec6b960c773b88624fa5e49f"
V3_PROTOCOL_ID = "neural_geometry_inkling2_module_tap_capture_protocol_v3"
V3_PACKAGE_ID = "inkling2-module-tap-capture-21f3d493-1bb7-4f99-9640-10892fe66053"
V3_RUN_ID = "pythia410m-inkling2-mini-module-tap-capture-20261227-v3"
PROTOCOL_PATH = Path("protocols/measurement_contracts/neural_geometry_inkling2_module_tap_capture_protocol_v4.json")
PROTOCOL_ID = "neural_geometry_inkling2_module_tap_capture_protocol_v4"
PROTOCOL_CANONICAL_SHA256 = "235160c14a7110f4b21748972d10880fc720158cae475ab8e2e5b4bbe4e622fa"
PROTOCOL_FILE_SHA256 = "0ccb4297d8ee4ab934494f1cdd1bcbfd4fbd5c215140dd191c559a93952eb90e"
PROTOCOL_SCHEMA_VERSION = "sno.neural_geometry_inkling2_module_tap_capture_protocol.v4"
AUTHORIZATION_FLAG = "--authorize-inkling2-module-tap-capture-one-shot-v4"
RESERVED_RUN_ID = "pythia410m-inkling2-mini-module-tap-capture-20261228-v4"
PACKAGE_ROLES = {
    "plan": "inkling2_module_tap_capture_plan.json",
    "visit_vectors": "inkling2_module_tap_capture_visit_vectors.jsonl",
    "summary": "inkling2_module_tap_capture_summary.json",
    "manifest": "inkling2_module_tap_capture_manifest.json",
}
ARTIFACT_ROLES = ("plan", "visit_vectors", "summary")
PLAN_SCHEMA_VERSION = "sno.inkling2_module_tap_capture_plan.v4"
VISIT_VECTORS_SCHEMA_VERSION = "sno.inkling2_module_tap_capture_vectors.v4"
ROUTING_SCHEMA_VERSION = "sno.inkling2_moe_routing_capture.v1"
ATTENTION_HEADS_SCHEMA_VERSION = "sno.inkling2_attention_head_summary.v1"
EXPERT_CONTRIBUTION_SCHEMA_VERSION = "sno.inkling2_moe_expert_contribution.v1"
ATTENTION_ROWS_SCHEMA_VERSION = "sno.inkling2_attention_row_summary.v1"
MLP_NEURONS_SCHEMA_VERSION = "sno.inkling2_mlp_neuron_summary.v1"
POSITION_STRATA_SCHEMA_VERSION = "sno.inkling2_position_strata_summary.v1"
SUMMARY_SCHEMA_VERSION = "sno.inkling2_module_tap_capture_summary.v4"
MANIFEST_SCHEMA_VERSION = "sno.inkling2_module_tap_capture_manifest.v4"
VALIDATION_SCHEMA_VERSION = "sno.inkling2_module_tap_capture_package_validation.v4"
PROTOCOL_VALIDATION_SCHEMA_VERSION = "sno.neural_geometry_inkling2_module_tap_capture_protocol_validation.v4"
ATTEMPT_SCHEMA_VERSION = "sno.inkling2_module_tap_capture_attempt.v4"
FAILURE_SCHEMA_VERSION = "sno.inkling2_module_tap_capture_failure.v4"
REFUSAL_SCHEMA_VERSION = "sno.inkling2_module_tap_capture_refusal.v4"
INGESTION_SCHEMA_VERSION = "sno.inkling2_module_tap_capture_ingestion.v4"
STATE_TAP_IDS = ("visit_entry", "post_attention", "post_mlp")
AGGREGATE_TAP_IDS = ("moe_routing", "attention_heads", "expert_contribution", "attention_rows", "mlp_neurons", "position_strata")
TAP_IDS = (*STATE_TAP_IDS, *AGGREGATE_TAP_IDS)
ROUTING_TAP_ID = "moe_routing"
STATE_TAP_VISIT_COUNT_PER_GROUP = 145
AGGREGATE_TAP_VISIT_COUNT_PER_GROUP = 288
TAP_VISIT_COUNT_PER_GROUP = 433
AGGREGATE_OBSERVATION_COUNT_PER_GROUP = 288
DETERMINISM_TAP_VISIT_COUNT = 433
POSITION_STRATUM_ROWS_PER_GROUP = 528
ATTENTION_ROW_PROBE_OBSERVATIONS_PER_GROUP = 144
OBSERVER_FRAME_ID = "inkling2_loop_oq4e_position_stratified_partial_block_sum_v1"
OFS_EVENT_TYPE = "INKLING2_TAP_VISIT_AGGREGATE"
OFS_EVENT_SCHEMA_VERSION = "sno.inkling2_tap_visit_event.v1"
OFS_RECEIPT_SCHEMA_VERSION = "sno.inkling2_ofs_stream_receipt.v1"
OFS_EXPECTED_EVENT_COUNT = 768
OFS_MAX_QUEUE_SIZE = 64
OFS_BACKPRESSURE_TIMEOUT_SECONDS = 5.0
OFS_BACKPRESSURE_POLICY = "ABORT_CAPTURE_FAIL_CLOSED"
OFS_PUBLISH_RETRY_ATTEMPTS = 3
OFS_PUBLISH_RETRY_BACKOFF_SECONDS = (1.0, 2.0, 4.0)
OFS_REQUIRE_JETSTREAM_ACK = True
OFS_MESSAGE_ID_HEADER = "Nats-Msg-Id"
OFS_SUBJECT_PATTERN = "ofs.{environmentId}.{tenantId}.events.{eventType.lower()}"
OFS_STREAM_NAME_PATTERN = "OFS_{ENVIRONMENT}_{TENANT}" 
OPENED_GROUP_COUNT = 2
PROMPT_COUNT = 16
UNIT_COUNT_PER_SET = 8
SLIDING_WINDOW_SIZE = 1024
REL_EXTENT = 1024
ATTENTION_PROJECT_TAP_ID = "attention_pre"
ATTENTION_OUTPUT_TAP_ID = "attention_output"
EXPERT_ROUTE_OUTPUTS_TAP_ID = "expert_route_outputs"
EXPERT_ROUTE_WEIGHTS_TAP_ID = "expert_route_weights"
MLP_ACTIVATION_ROWS_TAP_ID = "mlp_activation_rows"
HEAD_COUNT = 24
KV_HEAD_COUNT = 8
HEAD_DIM = 128
QUERY_HEADS_PER_KV_HEAD = 3
INTERMEDIATE_SIZE = 1152
ROUTING_TOP_K = 8
ROUTING_NUM_EXPERTS = 128
ROUTING_VISIT_COUNT_PER_GROUP = 48
ROUTING_OBSERVATION_COUNT = 768
ATTENTION_ROW_EQUIVALENCE_ATOL = 0.01
ATTENTION_ROW_TOP_K = 5
MLP_GLOBAL_TOP_K = 16
MLP_PER_EXPERT_TOP_K = 5
MLP_ACTIVE_NEURON_THRESHOLD = 0.0
ATTENTION_ROW_STATUS_MEASURED = "MEASURED_ATTENTION_ROW"
ATTENTION_ROW_STATUS_ABSTAIN = "ABSTAIN_ATTENTION_ROW_EQUIVALENCE_FAILED"
ATTENTION_ROW_STATUS_ENUM = (ATTENTION_ROW_STATUS_MEASURED, ATTENTION_ROW_STATUS_ABSTAIN)
FULL_ATTENTION_LAYER_IDS = (5, 11, 17, 23)
FINAL_READOUT_INDEX = 48
VISIT_STATE_COUNT = 49
NOT_APPLICABLE_PER_GROUP = 2
CAPTURE_CLAIM_CLASSIFICATION = "long_context_position_stratified_neuron_head_tap_capture_metadata_only_no_scientific_claim"
RUNTIME_OVERLAY_MODULE = "neural_geometry.inkling2_module_tap_runtime_v4"
OVERLAY_TARGETS = [
    "Inkling2Layer.__call__",
    "Inkling2Layer._pre",
    "Inkling2Layer._pre_compiled",
    "Inkling2Layer._pre_exact",
    "Inkling2Layer._post",
    "Inkling2Layer._post_compiled",
    "Inkling2Layer._post_exact",
    "Inkling2MoE.route",
    "omlx.patches.inkling2.model._softcapped_swiglu",
]
TAP_SEMANTICS = {
    **tap_v2.TAP_SEMANTICS,
    "attention_heads": "per-head final-token pre-gate attention output norm, gated output norm, sigmoid gate mean, sink logit, q/k/v norms, and gated output-norm contribution share per layer visit",
    "expert_contribution": "per-expert final-token selected output norms and effective router weights across all 128 experts (zeros for unselected)",
    "attention_rows": "per-head final-token reference attention-row summaries with weighted-value-sum equivalence check per layer visit",
    "mlp_neurons": "per-expert active-neuron counts, activation entropy, and top-k neuron identities per layer visit",
    "position_strata": "per-position-stratum attention-head, expert-contribution, MLP-neuron, and probe attention-row aggregates over 11 bounded position strata per layer visit",
}
def _load_predecessor_protocol(repo_root):
    v2_path = (Path(repo_root) / V2_PROTOCOL_PATH).resolve()
    if not v2_path.is_file():
        raise ValueError(
            "Inkling2 module-tap capture protocol v4 predecessor v2 protocol is missing"
        )
    if sha256_file(v2_path) != V2_PROTOCOL_FILE_SHA256:
        raise ValueError(
            "Inkling2 module-tap capture protocol v4 predecessor v2 protocol file digest drifted"
        )
    v2_protocol = load_json(v2_path)
    try:
        tap_v2.validate_capture_protocol_v2(v2_protocol, repo_root=Path(repo_root))
    except ValueError as exc:
        raise ValueError(
            "Inkling2 module-tap capture protocol v4 predecessor v2 protocol is invalid: "
            + str(exc)
        )
    return v2_protocol


def _load_v3_predecessor_protocol(repo_root):
    v3_path = (Path(repo_root) / V3_PROTOCOL_PATH).resolve()
    if not v3_path.is_file():
        raise ValueError(
            "Inkling2 module-tap capture protocol v4 predecessor v3 protocol is missing"
        )
    if sha256_file(v3_path) != V3_PROTOCOL_FILE_SHA256:
        raise ValueError(
            "Inkling2 module-tap capture protocol v4 predecessor v3 protocol file digest drifted"
        )
    v3_protocol = load_json(v3_path)
    try:
        _validate_capture_protocol_v3(v3_protocol, repo_root=Path(repo_root))
    except ValueError as exc:
        raise ValueError(
            "Inkling2 module-tap capture protocol v4 predecessor v3 protocol is invalid: "
            + str(exc)
        )
    return v3_protocol


def validate_capture_protocol_v4(protocol, *, repo_root):
    errors = []
    repo_root = Path(repo_root).resolve()
    if not isinstance(protocol, Mapping):
        raise ValueError(
            "Inkling2 module-tap capture protocol validation failed: protocol_must_be_an_object"
        )
    expected_top = {
        "schema_version": PROTOCOL_SCHEMA_VERSION,
        "protocol_id": PROTOCOL_ID,
        "status": "CONTRACT_READY_EXECUTION_NOT_AUTHORIZED",
        "evidence_class": "PAYLOAD_FREE_PREEXECUTION_POSITION_STRATIFIED_TAP_OBSERVER_PROTOCOL",
        "claim_classification": "preexecution_position_stratified_tap_protocol_not_model_measurement_or_scientific_evidence",
        "observer_frame_id": OBSERVER_FRAME_ID,
    }
    for key, value in expected_top.items():
        if protocol.get(key) != value:
            errors.append(f"protocol_field_mismatch:{key}")
    if protocol.get("scientific_claim_ready") is not False:
        errors.append("protocol_field_mismatch:scientific_claim_ready")
    if protocol.get("one_shot_result_recomputed") is not False:
        errors.append("protocol_field_mismatch:one_shot_result_recomputed")
    if protocol.get("authorization_flag") != AUTHORIZATION_FLAG:
        errors.append("protocol_field_mismatch:authorization_flag")
    if protocol.get("reserved_run_id") != RESERVED_RUN_ID:
        errors.append("protocol_field_mismatch:reserved_run_id")
    if protocol.get("authorization") != tap_v2.EXPECTED_AUTHORIZATION:
        errors.append("authorization_block_drifted")
    authorization = protocol.get("authorization")
    if not isinstance(authorization, Mapping) or any(
        value is not False for value in authorization.values()
    ):
        errors.append("authorization_flag_not_false")
    if canonical_json_sha256(protocol) != PROTOCOL_CANONICAL_SHA256:
        errors.append("protocol_canonical_digest_drifted")

    v2_protocol = _load_predecessor_protocol(repo_root)
    v3_protocol = _load_v3_predecessor_protocol(repo_root)
    for key in (
        "authorization",
        "model_binding",
        "catalog_binding",
        "prompt_family_binding",
        "guard_contract",
    ):
        if protocol.get(key) != v2_protocol.get(key):
            errors.append(f"protocol_field_mismatch:{key}")

    expected_supersedes = {
        "canonical_sha256": V3_PROTOCOL_CANONICAL_SHA256,
        "consumed_package_id": V3_PACKAGE_ID,
        "consumed_run_id": V3_RUN_ID,
        "consumed_status": "CONSUMED_SUCCEEDED_NO_RETRY",
        "file_sha256": V3_PROTOCOL_FILE_SHA256,
        "path": str(V3_PROTOCOL_PATH),
        "protocol_id": V3_PROTOCOL_ID,
        "reopens_consumed_split": False,
    }
    if protocol.get("supersedes_protocol") != expected_supersedes:
        errors.append("supersedes_protocol_drifted")

    expected_predecessors = list(v3_protocol.get("predecessor_bindings", [])) + [
        {
            "kind": "module_tap_capture_v3",
            "one_shot_run_id": V3_RUN_ID,
            "package_id": V3_PACKAGE_ID,
            "protocol_id": V3_PROTOCOL_ID,
            "reopens_consumed_split": False,
            "status": "CONSUMED_SUCCEEDED_NO_RETRY",
        }
    ]
    if protocol.get("predecessor_bindings") != expected_predecessors:
        errors.append("predecessor_bindings_drifted")

    tap_protocol = protocol.get("tap_protocol")
    if not isinstance(tap_protocol, Mapping):
        errors.append("tap_protocol_missing_or_invalid")
    else:
        if tap_protocol.get("state_tap_ids") != list(STATE_TAP_IDS):
            errors.append("tap_protocol_state_tap_ids_drifted")
        if tap_protocol.get("aggregate_tap_ids") != list(AGGREGATE_TAP_IDS):
            errors.append("tap_protocol_aggregate_tap_ids_drifted")
        if tap_protocol.get("tap_ids") != list(TAP_IDS):
            errors.append("tap_protocol_tap_ids_drifted")
        if tap_protocol.get("tap_semantics") != TAP_SEMANTICS:
            errors.append("tap_protocol_tap_semantics_drifted")
        expected_visits = {
            k: list(v)
            for k, v in v3_protocol["tap_protocol"]["visit_indices_by_tap"].items()
        }
        expected_visits["position_strata"] = list(range(0, FINAL_READOUT_INDEX))
        if tap_protocol.get("visit_indices_by_tap") != expected_visits:
            errors.append("tap_protocol_visit_indices_by_tap_drifted")
        expected_tap_fields = {
            "state_tap_visit_count_per_group": STATE_TAP_VISIT_COUNT_PER_GROUP,
            "aggregate_tap_visit_count_per_group": AGGREGATE_TAP_VISIT_COUNT_PER_GROUP,
            "tap_visit_count_per_group": TAP_VISIT_COUNT_PER_GROUP,
            "determinism_check_tap_visit_count": DETERMINISM_TAP_VISIT_COUNT,
            "aggregate_observation_count_per_group": AGGREGATE_OBSERVATION_COUNT_PER_GROUP,
            "position_bin_count": POSITION_BIN_COUNT,
            "early_label_prefix_tokens": 32,
            "window_boundary_offsets": [-1, 0, 1],
            "position_stratum_names": list(POSITION_STRATUM_NAMES),
            "position_stratum_count": POSITION_STRATUM_COUNT,
            "position_stratum_rows_per_group": POSITION_STRATUM_ROWS_PER_GROUP,
            "attention_row_probe_strata": list(ATTENTION_ROW_PROBE_STRATA),
            "attention_row_probe_position_count": 3,
            "attention_row_probe_observations_per_group": ATTENTION_ROW_PROBE_OBSERVATIONS_PER_GROUP,
            "position_strata_row_schema_version": POSITION_STRATA_SCHEMA_VERSION,
            "metric_basis_name": "inkling_four_observable_vector_v1",
            "metric_basis_components": [
                "PSE_v1",
                "Spearman_fidelity",
                "LGD_v1",
                "neighbor_edge_recall",
            ],
            "formal_metric_contract_components": ["PSE_v1", "LGD_v1"],
            "experiment_specific_components": [
                "Spearman_fidelity",
                "neighbor_edge_recall",
            ],
            "formal_metric_contract_metrics_not_computed": [
                "PS_v1",
                "SO_v1",
                "LGDisc_v1",
            ],
            "scale_fit_rule": "least_squares_dot_expected_observed_over_dot_observed_observed_per_prompt_set_and_state",
            "primary_question_id": "Q1",
            "sign_flip_exchangeable_units": 8,
            "sign_flip_assignments": 256,
            "primary_metric_family_size": 2112,
            "primary_gate_statistic": "max_abs_paired_mean_difference",
            "primary_gate_alpha": 0.05,
            "global_significance_pass_is_capture_gate_only": True,
        }
        for key, value in expected_tap_fields.items():
            if tap_protocol.get(key) != value:
                errors.append(f"tap_protocol_mismatch:{key}")

        runtime_overlay = tap_protocol.get("runtime_overlay")
        if not isinstance(runtime_overlay, Mapping):
            errors.append("tap_protocol_runtime_overlay_missing")
        else:
            if runtime_overlay.get("module") != RUNTIME_OVERLAY_MODULE:
                errors.append("tap_protocol_runtime_overlay_module_drifted")
            if runtime_overlay.get("monkeypatches_in_memory_only") is not True:
                errors.append("tap_protocol_runtime_overlay_monkeypatches_drifted")
            if runtime_overlay.get("omlx_patch_files_modified") is not False:
                errors.append("tap_protocol_runtime_overlay_omlx_files_modified")
            if (
                runtime_overlay.get("omlx_patch_file_sha256")
                != observer.FROZEN_OMLX_PATCH_SHA256
            ):
                errors.append("tap_protocol_runtime_overlay_omlx_digests_drifted")
            if runtime_overlay.get("overlay_targets") != list(OVERLAY_TARGETS):
                errors.append("tap_protocol_runtime_overlay_targets_drifted")

    expected_stream = {
        "required": True,
        "event_type": OFS_EVENT_TYPE,
        "event_schema_version": OFS_EVENT_SCHEMA_VERSION,
        "receipt_schema_version": OFS_RECEIPT_SCHEMA_VERSION,
        "subject_pattern": OFS_SUBJECT_PATTERN,
        "stream_name_pattern": OFS_STREAM_NAME_PATTERN,
        "stream_subject_pattern": "ofs.{environment}.{tenant}.events.>",
        "max_queue_size": OFS_MAX_QUEUE_SIZE,
        "backpressure_timeout_seconds": OFS_BACKPRESSURE_TIMEOUT_SECONDS,
        "backpressure_policy": OFS_BACKPRESSURE_POLICY,
        "publish_retry_attempts": OFS_PUBLISH_RETRY_ATTEMPTS,
        "publish_retry_backoff_seconds": list(OFS_PUBLISH_RETRY_BACKOFF_SECONDS),
        "require_jetstream_ack": OFS_REQUIRE_JETSTREAM_ACK,
        "expected_event_count": OFS_EXPECTED_EVENT_COUNT,
        "message_id_header": OFS_MESSAGE_ID_HEADER,
    }
    if protocol.get("ofs_stream_binding") != expected_stream:
        errors.append("ofs_stream_binding_drifted")

    package_contract = protocol.get("package_contract")
    if not isinstance(package_contract, Mapping):
        errors.append("package_contract_missing_or_invalid")
    else:
        expected_pc = {
            "state_tap_count": 3,
            "aggregate_tap_count": 6,
            "tap_count": 9,
            "state_tap_visit_count_per_group": STATE_TAP_VISIT_COUNT_PER_GROUP,
            "aggregate_tap_visit_count_per_group": AGGREGATE_TAP_VISIT_COUNT_PER_GROUP,
            "tap_visit_count_per_group": TAP_VISIT_COUNT_PER_GROUP,
            "position_stratum_count": POSITION_STRATUM_COUNT,
            "position_stratum_rows_per_group": POSITION_STRATUM_ROWS_PER_GROUP,
            "attention_row_probe_position_count": 3,
            "attention_row_probe_observations_per_group": ATTENTION_ROW_PROBE_OBSERVATIONS_PER_GROUP,
            "head_count": HEAD_COUNT,
            "kv_head_count": KV_HEAD_COUNT,
            "head_dim": HEAD_DIM,
            "intermediate_size": 1152,
            "routing_top_k": ROUTING_TOP_K,
            "routing_num_experts": ROUTING_NUM_EXPERTS,
        }
        for key, value in expected_pc.items():
            if package_contract.get(key) != value:
                errors.append(f"package_contract_mismatch:{key}")

    claims = protocol.get("claims_not_supported")
    if (
        not isinstance(claims, list)
        or not claims
        or any(not isinstance(item, str) or not item for item in claims)
    ):
        errors.append("claims_not_supported_missing_or_invalid")

    if errors:
        raise ValueError(
            "Inkling2 position-stratified capture protocol validation failed: "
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
        "observer_frame_id": OBSERVER_FRAME_ID,
        "state_tap_ids": list(STATE_TAP_IDS),
        "aggregate_tap_ids": list(AGGREGATE_TAP_IDS),
        "tap_ids": list(TAP_IDS),
        "visit_state_count": VISIT_STATE_COUNT,
        "state_tap_visit_count_per_group": STATE_TAP_VISIT_COUNT_PER_GROUP,
        "aggregate_tap_visit_count_per_group": AGGREGATE_TAP_VISIT_COUNT_PER_GROUP,
        "tap_visit_count_per_group": TAP_VISIT_COUNT_PER_GROUP,
        "position_stratum_count": POSITION_STRATUM_COUNT,
        "position_stratum_rows_per_group": POSITION_STRATUM_ROWS_PER_GROUP,
        "attention_row_probe_observations_per_group": ATTENTION_ROW_PROBE_OBSERVATIONS_PER_GROUP,
        "ofs_expected_event_count": OFS_EXPECTED_EVENT_COUNT,
        "prompt_count": PROMPT_COUNT,
        "prompt_set_count": 2,
        "sliding_window_size": SLIDING_WINDOW_SIZE,
        "head_count": HEAD_COUNT,
        "kv_head_count": KV_HEAD_COUNT,
        "head_dim": HEAD_DIM,
        "intermediate_size": 1152,
        "execution_authorized": False,
        "authorization_consumed": False,
    }


_ROW_KEYS = frozenset(
    tap_v2._ROW_KEYS
    | {
        "attention_heads",
        "expert_contribution",
        "attention_rows",
        "mlp_neurons",
        "aggregate_observation_count",
        "attention_head_observation_count",
        "attention_row_measured_head_observation_count",
        "attention_row_abstained_head_observation_count",
        "expert_contribution_observation_count",
        "mlp_neuron_visit_count",
        "mlp_neuron_expert_observation_count",
        "position_strata",
        "position_stratum_observation_count",
        "attention_row_probe_observation_count",
        "attention_row_probe_measured_head_observation_count",
        "attention_row_probe_abstained_head_observation_count",
    }
)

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
        "state_tap_ids",
        "aggregate_tap_ids",
        "tap_ids",
        "state_tap_visit_count_per_group",
        "aggregate_tap_visit_count_per_group",
        "tap_visit_count_per_group",
        "measured_vector_count",
        "abstained_vector_count",
        "not_applicable_count",
        "routing_visit_count_per_group",
        "routing_observation_count",
        "aggregate_observation_count",
        "attention_head_observation_count",
        "attention_row_measured_head_observation_count",
        "attention_row_abstained_head_observation_count",
        "expert_contribution_observation_count",
        "mlp_neuron_visit_count",
        "mlp_neuron_expert_observation_count",
        "observer_frame_id",
        "position_stratum_observation_count",
        "attention_row_probe_observation_count",
        "attention_row_probe_measured_head_observation_count",
        "attention_row_probe_abstained_head_observation_count",
        "ofs_stream_receipt",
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
        "observer_frame_id",
        "host",
        "platform",
        "python",
        "state_tap_ids",
        "aggregate_tap_ids",
        "tap_ids",
        "capture_visits",
        "visit_state_count",
        "vector_status_enum",
        "degenerate_visit_policy",
        "identical_prelude_visit_indices",
        "attention_row_equivalence_atol",
        "determinism_check",
        "started_at",
        "completed_at",
        "timings",
        "ofs_stream_receipt",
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
        "aggregate_observation_count",
        "attention_head_observation_count",
        "attention_row_measured_head_observation_count",
        "attention_row_abstained_head_observation_count",
        "expert_contribution_observation_count",
        "mlp_neuron_visit_count",
        "mlp_neuron_expert_observation_count",
        "position_stratum_observation_count",
        "attention_row_probe_observation_count",
        "attention_row_probe_measured_head_observation_count",
        "attention_row_probe_abstained_head_observation_count",
    }
)

_PLAN_DETERMINISM_KEYS = frozenset(
    {
        "checked",
        "tap_ids",
        "tap_visit_count",
        "max_absolute_difference",
        "routing_identical",
        "expert_route_weights_identical",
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
        "state_tap_ids",
        "aggregate_tap_ids",
        "tap_ids",
        "state_tap_visit_count_per_group",
        "aggregate_tap_visit_count_per_group",
        "tap_visit_count_per_group",
        "measured_vector_count",
        "abstained_vector_count",
        "not_applicable_count",
        "vector_status_counts",
        "routing_visit_count_per_group",
        "routing_observation_count",
        "aggregate_observation_count",
        "attention_head_observation_count",
        "attention_row_measured_head_observation_count",
        "attention_row_abstained_head_observation_count",
        "expert_contribution_observation_count",
        "mlp_neuron_visit_count",
        "mlp_neuron_expert_observation_count",
        "position_stratum_observation_count",
        "attention_row_probe_observation_count",
        "attention_row_probe_measured_head_observation_count",
        "attention_row_probe_abstained_head_observation_count",
        "attention_row_equivalence_atol",
        "observer_frame_id",
        "ofs_stream_receipt",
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

_ATTENTION_HEADS_KEYS = frozenset(
    {
        "schema_version",
        "observed_visit_indices",
        "head_count",
        "kv_head_count",
        "head_dim",
        "prompt_count",
        "per_visit",
    }
)
_ATTENTION_HEADS_VISIT_KEYS = frozenset(
    {
        "visit_index",
        "layer_index",
        "loop_pass",
        "sliding",
        "prompt_count",
        "heads",
        "head_rank_by_mean_output_norm",
        "head_rank_by_mean_gated_output_norm",
        "head_rank_by_mean_contribution_share",
        "max_contribution_share_mean",
        "min_contribution_share_mean",
    }
)
_ATTENTION_HEADS_HEAD_KEYS = frozenset(
    {
        "head_index",
        "kv_head_index",
        "output_norm_mean",
        "output_norm_max",
        "gated_output_norm_mean",
        "gated_output_norm_max",
        "gate_sigmoid_mean",
        "gate_sigmoid_max",
        "sink_logit_mean",
        "sink_logit_max",
        "q_norm_mean",
        "q_norm_max",
        "k_norm_mean",
        "k_norm_max",
        "v_norm_mean",
        "v_norm_max",
        "contribution_share_mean",
        "contribution_share_max",
    }
)

_EXPERT_CONTRIBUTION_KEYS = frozenset(
    {
        "schema_version",
        "observed_visit_indices",
        "top_k",
        "num_experts",
        "prompt_count",
        "per_visit",
    }
)
_EXPERT_CONTRIBUTION_VISIT_KEYS = frozenset(
    {
        "visit_index",
        "layer_index",
        "loop_pass",
        "prompt_count",
        "total_selections",
        "unique_expert_count",
        "max_selection_share",
        "experts",
    }
)
_EXPERT_CONTRIBUTION_EXPERT_KEYS = frozenset(
    {
        "expert_index",
        "selection_count",
        "selection_share",
        "mean_router_weight",
        "mean_effective_weight",
        "mean_output_norm",
        "mean_weighted_output_norm",
        "max_weighted_output_norm",
    }
)

_ATTENTION_ROWS_KEYS = frozenset(
    {
        "schema_version",
        "observed_visit_indices",
        "head_count",
        "sliding_window_size",
        "equivalence_atol",
        "equivalence_unit",
        "entropy_log_base",
        "top_k",
        "prompt_count",
        "per_visit",
    }
)
_ATTENTION_ROWS_VISIT_KEYS = frozenset(
    {
        "visit_index",
        "layer_index",
        "loop_pass",
        "sliding",
        "window",
        "prompt_count",
        "prompt_equivalence_passed_count",
        "prompt_equivalence_failed_count",
        "equivalence_max_absolute_difference",
        "heads",
    }
)
_ATTENTION_ROWS_HEAD_KEYS = frozenset(
    {
        "head_index",
        "status",
        "measured_prompt_count",
        "failed_equivalence_prompt_count",
        "entropy_nats_mean",
        "entropy_nats_max",
        "sink_probability_mean",
        "sink_probability_max",
        "top1_probability_mean",
        "top1_probability_max",
        "top5_probability_sum_mean",
        "top5_probability_sum_max",
        "attention_mass_beyond_sliding_window_mean",
        "attention_mass_beyond_sliding_window_max",
        "mean_attended_distance_mean",
        "mean_attended_distance_max",
        "max_attended_distance_mean",
        "max_attended_distance_max",
        "equivalence_max_absolute_difference_max",
    }
)

_MLP_NEURONS_KEYS = frozenset(
    {
        "schema_version",
        "observed_visit_indices",
        "top_k",
        "num_experts",
        "intermediate_size",
        "global_top_k",
        "per_expert_top_k",
        "activation_threshold",
        "prompt_count",
        "per_visit",
    }
)
_MLP_NEURONS_VISIT_KEYS = frozenset(
    {
        "visit_index",
        "layer_index",
        "loop_pass",
        "prompt_count",
        "active_neuron_count_mean",
        "active_neuron_count_max",
        "activation_entropy_nats_mean",
        "activation_entropy_nats_max",
        "top_neurons",
        "per_expert",
    }
)
_MLP_NEURONS_GLOBAL_TOP_KEYS = frozenset(
    {
        "expert_index",
        "neuron_index",
        "positive_occurrence_count",
        "activation_mean",
        "activation_max",
    }
)
_MLP_NEURONS_EXPERT_KEYS = frozenset(
    {
        "expert_index",
        "selection_count",
        "mean_active_neuron_count",
        "max_active_neuron_count",
        "mean_activation",
        "top_neurons",
    }
)
_MLP_NEURONS_EXPERT_TOP_KEYS = frozenset(
    {
        "neuron_index",
        "positive_occurrence_count",
        "activation_mean",
        "activation_max",
    }
)

_POSITION_STRATA_KEYS = frozenset(
    {
        "schema_version",
        "observed_visit_indices",
        "stratum_names",
        "stratum_count",
        "position_bin_count",
        "early_label_prefix_tokens",
        "prompt_count",
        "per_visit",
    }
)
_POSITION_STRATUM_VISIT_KEYS = frozenset(
    {"visit_index", "layer_index", "loop_pass", "sliding", "prompt_count", "strata"}
)
_POSITION_STRATUM_KEYS = frozenset(
    {
        "stratum_name",
        "position_count_total",
        "prompt_count",
        "attention_probe",
        "output_norm_mean",
        "output_norm_max",
        "gated_output_norm_mean",
        "gated_output_norm_max",
        "gate_sigmoid_mean",
        "gate_sigmoid_max",
        "sink_logit_mean",
        "sink_logit_max",
        "q_norm_mean",
        "q_norm_max",
        "k_norm_mean",
        "k_norm_max",
        "v_norm_mean",
        "v_norm_max",
        "head_output_norm_means",
        "head_gated_output_norm_means",
        "head_gate_sigmoid_means",
        "head_contribution_shares",
        "top_heads",
        "max_contribution_share_mean",
        "min_contribution_share_mean",
        "selection_counts",
        "total_selections",
        "unique_expert_count",
        "max_selection_share",
        "top_experts",
        "active_neuron_count_mean",
        "active_neuron_count_max",
        "activation_entropy_nats_mean",
        "activation_entropy_nats_max",
        "top_neurons",
        "attention_row_measured_head_count",
        "attention_row_abstained_head_indices",
        "attention_row_measured_prompt_head_count",
        "attention_row_abstained_prompt_head_count",
        "attention_row_equivalence_max_absolute_difference",
    }
)
_POSITION_STRATUM_TOP_HEAD_KEYS = frozenset(
    {
        "head_index",
        "output_norm_mean",
        "gated_output_norm_mean",
        "gate_sigmoid_mean",
        "contribution_share_mean",
    }
)
_POSITION_STRATUM_TOP_EXPERT_KEYS = frozenset(
    {
        "expert_index",
        "selection_count",
        "selection_share",
        "mean_router_weight",
        "mean_effective_weight",
    }
)
_POSITION_STRATUM_TOP_NEURON_KEYS = frozenset(
    {
        "expert_index",
        "neuron_index",
        "positive_occurrence_count",
        "activation_mean",
        "activation_max",
    }
)


_PROHIBITED_KEYS = frozenset(
    {
        "prompt_text",
        "prompt_texts",
        "prompt_text_sha256s",
        "top_tokens",
        "raw_logits",
        "logits",
        "activations",
        "hidden_states",
        "tensors",
        "distance_matrix",
        "distance_matrices",
        "metric_arrays",
        "model_output",
        "model_outputs",
        "model_weights",
        "wandb_payload",
    }
)
def _as_float32_state(value, state_converter):
    if isinstance(value, np.ndarray):
        return np.asarray(value, dtype=np.float32)
    converted = state_converter(value) if state_converter is not None else value
    return np.asarray(converted, dtype=np.float32)


def _to_float32_numpy(value, state_converter):
    if value is None:
        raise ValueError("Inkling2 neuron/head capture v3 tap value is missing")
    return _as_float32_state(value, state_converter)

def _sigmoid_array(values):
    array = np.asarray(values, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-array))

def _l2_norm(vector):
    return float(np.linalg.norm(np.asarray(vector, dtype=np.float64)))

def _softmax_rows(values):
    array = np.asarray(values, dtype=np.float64)
    array = array - np.max(array, axis=1, keepdims=True)
    exponents = np.exp(array)
    return exponents / np.sum(exponents, axis=1, keepdims=True)

def _extract_attention_observation(entry, state_converter):
    project = entry.get("attention_pre")
    if not isinstance(project, Mapping) or set(project) != {"q", "k", "v", "rel", "gate", "sink"}:
        raise ValueError("Inkling2 neuron/head capture v3 attention_pre keys drifted")
    output = entry.get("attention_output")
    if not isinstance(output, Mapping) or set(output) != {"out", "gate"}:
        raise ValueError("Inkling2 neuron/head capture v3 attention_output keys drifted")
    q = _to_float32_numpy(project["q"], state_converter)
    k = _to_float32_numpy(project["k"], state_converter)
    v = _to_float32_numpy(project["v"], state_converter)
    rel = _to_float32_numpy(project["rel"], state_converter)
    gate = _to_float32_numpy(project["gate"], state_converter)
    sink = _to_float32_numpy(project["sink"], state_converter)
    out = _to_float32_numpy(output["out"], state_converter)
    output_gate = _to_float32_numpy(output["gate"], state_converter)
    
    if q.shape != (HEAD_COUNT, HEAD_DIM):
        raise ValueError("Inkling2 neuron/head capture v3 q shape drifted")
    if k.ndim != 3 or k.shape[0] != KV_HEAD_COUNT or k.shape[1] < 1 or k.shape[2] != HEAD_DIM:
        raise ValueError("Inkling2 neuron/head capture v3 k shape drifted")
    if v.ndim != 3 or v.shape[0] != KV_HEAD_COUNT or v.shape[1] != k.shape[1] or v.shape[2] != HEAD_DIM:
        raise ValueError("Inkling2 neuron/head capture v3 v shape drifted")
    if rel.shape != (HEAD_COUNT, REL_EXTENT):
        raise ValueError("Inkling2 neuron/head capture v3 rel shape drifted")
    if gate.shape != (HEAD_COUNT * HEAD_DIM,):
        raise ValueError("Inkling2 neuron/head capture v3 gate shape drifted")
    if sink.shape != (HEAD_COUNT,):
        raise ValueError("Inkling2 neuron/head capture v3 sink shape drifted")
    if out.shape != (HEAD_COUNT, HEAD_DIM):
        raise ValueError("Inkling2 neuron/head capture v3 out shape drifted")
    if output_gate.shape != (HEAD_COUNT * HEAD_DIM,):
        raise ValueError("Inkling2 neuron/head capture v3 output_gate shape drifted")
    
    if not np.isfinite(q).all():
        raise ValueError("Inkling2 neuron/head capture v3 q is non-finite")
    if not np.isfinite(k).all():
        raise ValueError("Inkling2 neuron/head capture v3 k is nonfinite")
    if not np.isfinite(v).all():
        raise ValueError("Inkling2 neuron/head capture v3 v is non-finite")
    if not np.isfinite(rel).all():
        raise ValueError("Inkling2 neuron/head capture v3 rel is non-finite")
    if not np.isfinite(gate).all():
        raise ValueError("Inkling2 neuron/head capture v3 gate is non-finite")
    if not np.isfinite(sink).all():
        raise ValueError("Inkling2 neuron/head capture v3 sink is non-finite")
    if not np.isfinite(out).all():
        raise ValueError("Inkling2 neuron/head capture v3 out is non-finite")
    if not np.isfinite(output_gate).all():
        raise ValueError("Inkling2 neuron/head capture v3 output_gate is non-finite")
    
    return {"q": q, "k": k, "v": v, "rel": rel, "gate": gate, "sink": sink, "out": out, "output_gate": output_gate}

def _compute_head_observations(attention):
    gate_sigmoid = _sigmoid_array(attention["gate"].reshape(HEAD_COUNT, HEAD_DIM))
    out = np.asarray(attention["out"], dtype=np.float64)
    gated = out * gate_sigmoid
    gated_norms = np.linalg.norm(gated, axis=1)
    total = float(np.sum(gated_norms))
    if not total > 0.0:
        raise ValueError("Inkling2 neuron/head capture v3 attention head gated output norms sum to zero")
    results = []
    for h in range(HEAD_COUNT):
        kv = h // QUERY_HEADS_PER_KV_HEAD
        results.append({
            "output_norm": _l2_norm(out[h]),
            "gated_output_norm": float(gated_norms[h]),
            "gate_sigmoid": float(np.mean(gate_sigmoid[h])),
            "sink_logit": float(attention["sink"][h]),
            "q_norm": _l2_norm(attention["q"][h]),
            "k_norm": _l2_norm(attention["k"][kv][-1]),
            "v_norm": _l2_norm(attention["v"][kv][-1]),
            "contribution_share": float(gated_norms[h] / total)
        })
    return results

def _compute_attention_row_observations(attention, *, sliding, query_position=None):
    q = attention["q"]
    k = attention["k"]
    v = attention["v"]
    rel = attention["rel"]
    sink = attention["sink"]
    out = attention["out"]
    
    length = int(k.shape[1])
    scale = 1.0 / math.sqrt(HEAD_DIM)
    query_position = length - 1 if query_position is None else int(query_position)
    if query_position < 0 or query_position >= length:
        raise ValueError(
            "Inkling2 position-stratified capture v4 query_position is out of range"
        )
    dist = query_position - np.arange(length, dtype=np.int64)
    visible = (
        (dist >= 0) & (dist < SLIDING_WINDOW_SIZE)
        if sliding
        else (dist >= 0)
    )
    visible_indices = np.nonzero(visible)[0]
    visible_dist = dist[visible]
    
    results = [None] * HEAD_COUNT
    for kv in range(KV_HEAD_COUNT):
        head_indices = [kv * QUERY_HEADS_PER_KV_HEAD + local for local in range(QUERY_HEADS_PER_KV_HEAD)]
        k_kv = np.asarray(k[kv][visible], dtype=np.float64)
        v_kv = np.asarray(v[kv][visible], dtype=np.float64)
        
        logits = (np.asarray(q[head_indices], dtype=np.float64) @ k_kv.T) * scale
        bias = np.zeros_like(logits)
        near = visible_dist < REL_EXTENT
        for local, h in enumerate(head_indices):
            bias[local, near] = np.asarray(rel[h], dtype=np.float64)[visible_dist[near]]
        logits = logits + bias
        
        combined = np.concatenate([np.asarray(sink[head_indices], dtype=np.float64)[:, None], logits], axis=1)
        probabilities = _softmax_rows(combined)
        
        p_sink = probabilities[:, 0]
        p_keys = probabilities[:, 1:]
        
        reference = p_keys @ v_kv
        for local, h in enumerate(head_indices):
            difference = float(np.max(np.abs(reference[local].astype(np.float32) - np.asarray(out[h], dtype=np.float32))))
            passed = bool(difference <= ATTENTION_ROW_EQUIVALENCE_ATOL)
            stats = None
            if passed:
                p = p_keys[local]
                full = np.concatenate([p_sink[local:local + 1], p])
                entropy = float(-sum(float(value) * math.log(float(value)) for value in full if value > 0.0))
                sink_prob = float(p_sink[local])
                top1 = float(np.sort(p)[::-1][0]) if p.size > 0 else 0.0
                top5 = float(np.sum(np.sort(p)[::-1][:ATTENTION_ROW_TOP_K]))
                beyond = float(np.sum(p[visible_dist >= SLIDING_WINDOW_SIZE]))
                key_total = float(np.sum(p))
                mean_distance = float(np.sum(p * visible_dist) / key_total) if key_total > 0.0 else None
                positive = p >= 1e-12
                max_distance = float(np.max(visible_dist[positive])) if np.any(positive) else None
                stats = {
                    "entropy_nats": entropy,
                    "sink_probability": sink_prob,
                    "top1_probability": top1,
                    "top5_probability_sum": top5,
                    "attention_mass_beyond_sliding_window": beyond,
                    "mean_attended_distance": mean_distance,
                    "max_attended_distance": max_distance
                }
            results[h] = {"passed": passed, "max_absolute_difference": difference, "stats": stats}
    return results

def _extract_route_observation(entry, state_converter):
    routing = entry.get(ROUTING_TAP_ID)
    if not isinstance(routing, Mapping) or not isinstance(routing.get("expert_indices"), list) or not isinstance(routing.get("router_weights"), list):
        raise ValueError("Inkling2 neuron/head capture v3 MoE routing observation drifted")
    expert_indices = [int(value) for value in routing["expert_indices"]]
    if not all(0 <= value < 128 for value in expert_indices):
        raise ValueError("Inkling2 neuron/head capture v3 expert index out of range")
    router_weights = [float(value) for value in routing["router_weights"]]
    if not all(math.isfinite(value) for value in router_weights):
        raise ValueError("Inkling2 neuron/head capture v3 router weight is non-finite")
    effective_weights_raw = entry.get(EXPERT_ROUTE_WEIGHTS_TAP_ID)
    if not isinstance(effective_weights_raw, (list, tuple)) or len(effective_weights_raw) != ROUTING_TOP_K:
        raise ValueError("Inkling2 neuron/head capture v3 effective route weights drifted")
    effective_weights = [float(value) for value in effective_weights_raw]
    if not all(math.isfinite(value) for value in effective_weights):
        raise ValueError("Inkling2 neuron/head capture v3 effective route weights are non-finite")
    route_outputs = _to_float32_numpy(entry.get(EXPERT_ROUTE_OUTPUTS_TAP_ID), state_converter)
    if route_outputs.shape != (ROUTING_TOP_K, observer.HIDDEN_SIZE):
        raise ValueError("Inkling2 neuron/head capture v3 route outputs shape drifted")
    if not np.isfinite(route_outputs).all():
        raise ValueError("Inkling2 neuron/head capture v3 route outputs are non-finite")
    return {"expert_indices": expert_indices, "router_weights": router_weights, "effective_weights": effective_weights, "route_outputs": route_outputs}

def _extract_activation_rows(entry, state_converter):
    rows = _to_float32_numpy(entry.get(MLP_ACTIVATION_ROWS_TAP_ID), state_converter)
    if rows.shape != (ROUTING_TOP_K, INTERMEDIATE_SIZE):
        raise ValueError("Inkling2 neuron/head capture v3 MLP activation shape drifted")
    if not np.isfinite(rows).all():
        raise ValueError("Inkling2 neuron/head capture v3 MLP activation is non-finite")
    return rows
def _aggregate_attention_heads(visits, schedule, prompt_count):
    per_visit = {}
    for visit in range(FINAL_READOUT_INDEX):
        prompt_count_int = int(prompt_count)
        if len(visits[visit]["head"]) != prompt_count_int:
            raise ValueError("Inkling2 neuron/head capture v3 attention head prompt count drifted")
        prompts = visits[visit]["head"]
        heads = []
        for h in range(HEAD_COUNT):
            head = {"head_index": h, "kv_head_index": h // QUERY_HEADS_PER_KV_HEAD}
            for metric in ("output_norm", "gated_output_norm", "gate_sigmoid", "sink_logit", "q_norm", "k_norm", "v_norm", "contribution_share"):
                values = [float(prompts[p][h][metric]) for p in range(prompt_count_int)]
                head[metric + "_mean"] = float(sum(values) / len(values))
                head[metric + "_max"] = float(max(values))
            heads.append(head)
        rank_output = sorted(range(HEAD_COUNT), key=lambda h: (-heads[h]["output_norm_mean"], h))
        rank_gated = sorted(range(HEAD_COUNT), key=lambda h: (-heads[h]["gated_output_norm_mean"], h))
        rank_share = sorted(range(HEAD_COUNT), key=lambda h: (-heads[h]["contribution_share_mean"], h))
        layer_index, loop_pass = schedule[visit]
        per_visit[str(visit)] = {
            "visit_index": int(visit),
            "layer_index": int(layer_index),
            "loop_pass": int(loop_pass),
            "sliding": bool(int(layer_index) not in FULL_ATTENTION_LAYER_IDS),
            "prompt_count": int(prompt_count),
            "heads": heads,
            "head_rank_by_mean_output_norm": rank_output,
            "head_rank_by_mean_gated_output_norm": rank_gated,
            "head_rank_by_mean_contribution_share": rank_share,
            "max_contribution_share_mean": max(head["contribution_share_mean"] for head in heads),
            "min_contribution_share_mean": min(head["contribution_share_mean"] for head in heads),
        }
    return {
        "schema_version": ATTENTION_HEADS_SCHEMA_VERSION,
        "observed_visit_indices": list(range(FINAL_READOUT_INDEX)),
        "head_count": HEAD_COUNT,
        "kv_head_count": KV_HEAD_COUNT,
        "head_dim": HEAD_DIM,
        "prompt_count": int(prompt_count),
        "per_visit": per_visit,
    }

def _aggregate_expert_contributions(visits, schedule, prompt_count):
    per_visit = {}
    for visit in range(FINAL_READOUT_INDEX):
        route_count = int(prompt_count) * ROUTING_TOP_K
        counts = [0] * ROUTING_NUM_EXPERTS
        router_sums = [0.0] * ROUTING_NUM_EXPERTS
        effective_sums = [0.0] * ROUTING_NUM_EXPERTS
        output_sums = [0.0] * ROUTING_NUM_EXPERTS
        weighted_sums = [0.0] * ROUTING_NUM_EXPERTS
        weighted_max = [0.0] * ROUTING_NUM_EXPERTS
        for prompt in range(prompt_count):
            route = visits[visit]["route"][prompt]
            for j in range(ROUTING_TOP_K):
                e = int(route["expert_indices"][j])
                if e < ROUTING_NUM_EXPERTS:
                    counts[e] += 1
                    router_sums[e] += float(route["router_weights"][j])
                    eff = float(route["effective_weights"][j])
                    effective_sums[e] += eff
                    out_norm = _l2_norm(route["route_outputs"][j])
                    weighted_norm = _l2_norm(np.asarray(route["route_outputs"][j], dtype=np.float64) * eff)
                    output_sums[e] += out_norm
                    weighted_sums[e] += weighted_norm
                    weighted_max[e] = max(weighted_max[e], weighted_norm)
        experts = []
        for e in range(ROUTING_NUM_EXPERTS):
            count = counts[e]
            if count == 0:
                expert = {
                    "expert_index": e,
                    "selection_count": 0,
                    "selection_share": 0.0,
                    "mean_router_weight": 0.0,
                    "mean_effective_weight": 0.0,
                    "mean_output_norm": 0.0,
                    "mean_weighted_output_norm": 0.0,
                    "max_weighted_output_norm": 0.0,
                }
            else:
                expert = {
                    "expert_index": e,
                    "selection_count": count,
                    "selection_share": float(count) / float(prompt_count),
                    "mean_router_weight": router_sums[e] / count,
                    "mean_effective_weight": effective_sums[e] / count,
                    "mean_output_norm": output_sums[e] / count,
                    "mean_weighted_output_norm": weighted_sums[e] / count,
                    "max_weighted_output_norm": float(weighted_max[e]),
                }
            experts.append(expert)
        per_visit[str(visit)] = {
            "visit_index": int(visit),
            "layer_index": int(schedule[visit][0]),
            "loop_pass": int(schedule[visit][1]),
            "prompt_count": int(prompt_count),
            "total_selections": route_count,
            "unique_expert_count": int(sum(1 for c in counts if c > 0)),
            "max_selection_share": float(max(counts)) / float(prompt_count),
            "experts": experts,
        }
    return {
        "schema_version": EXPERT_CONTRIBUTION_SCHEMA_VERSION,
        "observed_visit_indices": list(range(FINAL_READOUT_INDEX)),
        "top_k": ROUTING_TOP_K,
        "num_experts": ROUTING_NUM_EXPERTS,
        "prompt_count": int(prompt_count),
        "per_visit": per_visit,
    }
def _aggregate_attention_rows(visits, schedule, prompt_count):
    per_visit = {}
    STAT_NAMES = ("entropy_nats", "sink_probability", "top1_probability", "top5_probability_sum", "attention_mass_beyond_sliding_window", "mean_attended_distance", "max_attended_distance")
    
    for visit in range(FINAL_READOUT_INDEX):
        prompt_row = visits[visit]["row"]
        head_list = []
        
        for h in range(HEAD_COUNT):
            observations = [prompt_row[p][h] for p in range(prompt_count)]
            measured = [o for o in observations if o["passed"]]
            failed = prompt_count - len(measured)
            
            equivalence_max = max(float(o["max_absolute_difference"]) for o in observations)
            
            if measured:
                status = ATTENTION_ROW_STATUS_MEASURED
                measured_count = len(measured)
            else:
                status = ATTENTION_ROW_STATUS_ABSTAIN
                measured_count = 0
            
            head = {
                "head_index": int(h),
                "status": status,
                "measured_prompt_count": int(measured_count),
                "failed_equivalence_prompt_count": int(failed)
            }
            
            for stat in STAT_NAMES:
                values = [float(o["stats"][stat]) for o in measured if o["stats"] is not None and o["stats"].get(stat) is not None]
                if values:
                    head[stat + "_mean"] = float(sum(values)/len(values))
                    head[stat + "_max"] = float(max(values))
                else:
                    head[stat + "_mean"] = None
                    head[stat + "_max"] = None
            
            head["equivalence_max_absolute_difference_max"] = float(equivalence_max)
            head_list.append(head)
        
        prompt_passed = sum(1 for p in range(prompt_count) if all(prompt_row[p][h]["passed"] is True for h in range(HEAD_COUNT)))
        
        layer_index, loop_pass = schedule[visit]
        sliding = int(layer_index) not in FULL_ATTENTION_LAYER_IDS
        
        per_visit[str(visit)] = {
            "visit_index": int(visit),
            "layer_index": int(layer_index),
            "loop_pass": int(loop_pass),
            "sliding": bool(sliding),
            "window": int(SLIDING_WINDOW_SIZE) if sliding else 0,
            "prompt_count": int(prompt_count),
            "prompt_equivalence_passed_count": int(prompt_passed),
            "prompt_equivalence_failed_count": int(prompt_count - prompt_passed),
            "equivalence_max_absolute_difference": max(head["equivalence_max_absolute_difference_max"] for head in head_list),
            "heads": head_list,
        }
    
    return {
        "schema_version": ATTENTION_ROWS_SCHEMA_VERSION,
        "observed_visit_indices": list(range(FINAL_READOUT_INDEX)),
        "head_count": HEAD_COUNT,
        "sliding_window_size": SLIDING_WINDOW_SIZE,
        "equivalence_atol": 0.01,
        "equivalence_unit": "max_absolute_difference_weighted_value_sum",
        "entropy_log_base": "e",
        "top_k": 5,
        "prompt_count": int(prompt_count),
        "per_visit": per_visit
    }
def _aggregate_mlp_neurons(visits, schedule, prompt_count):
    per_visit = {}
    for visit in range(FINAL_READOUT_INDEX):
        prompt_data = visits[visit]["neuron"]
        active_counts = []
        entropies = []
        expert_selections = {e: [] for e in range(ROUTING_NUM_EXPERTS)}
        for prompt in prompt_data:
            rows = np.asarray(prompt["activation_rows"], dtype=np.float64)
            positive = rows[rows > MLP_ACTIVE_NEURON_THRESHOLD]
            active_counts.append(int(positive.size))
            total = float(np.sum(positive))
            if total > 0.0:
                probabilities = positive / total
                entropy = float(-np.sum(probabilities * np.log(probabilities)))
            else:
                entropy = 0.0
            entropies.append(entropy)
            for j, expert in enumerate(prompt["expert_indices"]):
                expert_selections[int(expert)].append(
                    np.asarray(prompt["activation_rows"][j], dtype=np.float64)
                )
        per_expert = []
        global_candidates = []
        for e in range(ROUTING_NUM_EXPERTS):
            selections = expert_selections[e]
            count = len(selections)
            if count == 0:
                per_expert.append(
                    {
                        "expert_index": int(e),
                        "selection_count": 0,
                        "mean_active_neuron_count": 0.0,
                        "max_active_neuron_count": 0,
                        "mean_activation": 0.0,
                        "top_neurons": [],
                    }
                )
                continue
            stacked = np.stack(selections, axis=0)
            active_per = np.sum(
                stacked > MLP_ACTIVE_NEURON_THRESHOLD, axis=1
            )
            neuron_means = np.mean(stacked, axis=0)
            neuron_max = np.max(stacked, axis=0)
            positive_counts = np.sum(
                stacked > MLP_ACTIVE_NEURON_THRESHOLD, axis=0
            )
            order = sorted(
                range(INTERMEDIATE_SIZE),
                key=lambda n: (-float(neuron_max[n]), n),
            )
            per_expert_top = []
            for n in order[:MLP_PER_EXPERT_TOP_K]:
                per_expert_top.append(
                    {
                        "neuron_index": int(n),
                        "positive_occurrence_count": int(positive_counts[n]),
                        "activation_mean": float(neuron_means[n]),
                        "activation_max": float(neuron_max[n]),
                    }
                )
            per_expert.append(
                {
                    "expert_index": int(e),
                    "selection_count": int(count),
                    "mean_active_neuron_count": float(np.mean(active_per)),
                    "max_active_neuron_count": int(np.max(active_per)),
                    "mean_activation": float(np.mean(stacked)),
                    "top_neurons": per_expert_top,
                }
            )
            for n in order[:MLP_GLOBAL_TOP_K]:
                if float(neuron_max[n]) > 0.0:
                    global_candidates.append(
                        {
                            "expert_index": int(e),
                            "neuron_index": int(n),
                            "positive_occurrence_count": int(positive_counts[n]),
                            "activation_mean": float(neuron_means[n]),
                            "activation_max": float(neuron_max[n]),
                        }
                    )
        global_candidates.sort(
            key=lambda item: (
                -item["activation_max"],
                item["expert_index"],
                item["neuron_index"],
            )
        )
        global_top = global_candidates[:MLP_GLOBAL_TOP_K]
        layer_index, loop_pass = schedule[visit]
        per_visit[str(visit)] = {
            "visit_index": int(visit),
            "layer_index": int(layer_index),
            "loop_pass": int(loop_pass),
            "prompt_count": int(prompt_count),
            "active_neuron_count_mean": float(np.mean(active_counts)),
            "active_neuron_count_max": int(np.max(active_counts)),
            "activation_entropy_nats_mean": float(np.mean(entropies)),
            "activation_entropy_nats_max": float(np.max(entropies)),
            "top_neurons": global_top,
            "per_expert": per_expert,
        }
    return {
        "schema_version": MLP_NEURONS_SCHEMA_VERSION,
        "observed_visit_indices": list(range(FINAL_READOUT_INDEX)),
        "top_k": ROUTING_TOP_K,
        "num_experts": ROUTING_NUM_EXPERTS,
        "intermediate_size": INTERMEDIATE_SIZE,
        "global_top_k": MLP_GLOBAL_TOP_K,
        "per_expert_top_k": MLP_PER_EXPERT_TOP_K,
        "activation_threshold": MLP_ACTIVE_NEURON_THRESHOLD,
        "prompt_count": int(prompt_count),
        "per_visit": per_visit,
    }
class _NeuronHeadGroupAccumulator:
    def __init__(self, schedule):
        self._schedule = list(schedule)
        self._visits = [
            {"head": [], "route": [], "neuron": [], "row": []}
            for _ in range(FINAL_READOUT_INDEX)
        ]
        self._prompt_count = 0

    @property
    def prompt_count(self):
        return self._prompt_count

    def add_prompt(self, raw, state_converter):
        for visit in range(FINAL_READOUT_INDEX):
            entry = raw[visit]
            attention = _extract_attention_observation(entry, state_converter)
            layer_index = int(self._schedule[visit][0])
            self._visits[visit]["head"].append(_compute_head_observations(attention))
            self._visits[visit]["row"].append(
                _compute_attention_row_observations(attention, sliding=layer_index not in FULL_ATTENTION_LAYER_IDS)
            )
            route = _extract_route_observation(entry, state_converter)
            self._visits[visit]["route"].append(route)
            self._visits[visit]["neuron"].append({
                "expert_indices": list(route["expert_indices"]),
                "activation_rows": _extract_activation_rows(entry, state_converter)
            })
        self._prompt_count += 1

    def finalize(self):
        if self._prompt_count != UNIT_COUNT_PER_SET:
            raise ValueError("Inkling2 neuron/head capture v3 group requires 8 prompts")
        attention_heads = _aggregate_attention_heads(self._visits, self._schedule, self._prompt_count)
        expert_contribution = _aggregate_expert_contributions(self._visits, self._schedule, self._prompt_count)
        attention_rows = _aggregate_attention_rows(self._visits, self._schedule, self._prompt_count)
        mlp_neurons = _aggregate_mlp_neurons(self._visits, self._schedule, self._prompt_count)
        measured = sum(
            1 for visit_payload in attention_rows["per_visit"].values()
            for head in visit_payload["heads"]
            if head["status"] == ATTENTION_ROW_STATUS_MEASURED
        )
        total_heads = FINAL_READOUT_INDEX * HEAD_COUNT
        return {
            "attention_heads": attention_heads,
            "expert_contribution": expert_contribution,
            "attention_rows": attention_rows,
            "mlp_neurons": mlp_neurons,
            "aggregate_observation_count": AGGREGATE_OBSERVATION_COUNT_PER_GROUP,
            "attention_head_observation_count": int(total_heads),
            "attention_row_measured_head_observation_count": int(measured),
            "attention_row_abstained_head_observation_count": int(total_heads - measured),
 "expert_contribution_observation_count": int(FINAL_READOUT_INDEX * ROUTING_NUM_EXPERTS),
            "mlp_neuron_visit_count": int(FINAL_READOUT_INDEX),
            "mlp_neuron_expert_observation_count": int(FINAL_READOUT_INDEX * ROUTING_NUM_EXPERTS),
        }
class _NeuronHeadRecordingSession:
    def __init__(self, session, state_converter):
        self._session = session
        self._state_converter = state_converter
        self._schedule = observer.build_visit_schedule()
        self._accumulator = _NeuronHeadGroupAccumulator(self._schedule)
        self._completed_groups = []

    def run_forward(self, text_model_call, input_ids, *, expected_visit_count=48):
        raw = self._session.run_forward(text_model_call, input_ids, expected_visit_count=expected_visit_count)
        self._accumulator.add_prompt(raw, self._state_converter)
        if self._accumulator.prompt_count == UNIT_COUNT_PER_SET:
            self._completed_groups.append(self._accumulator.finalize())
            self._accumulator = _NeuronHeadGroupAccumulator(self._schedule)
        return raw


def _compute_v3_base_vectors(*, session, text_model_call, processor, prompt_sets, input_converter, state_converter=None, progress=None):
    recorder = _NeuronHeadRecordingSession(session, state_converter)

    def v2_progress(event):
        if progress is None:
            return
        merged = dict(event)
        group_index = int(merged.get("index", 0)) - 1
        if 0 <= group_index < len(recorder._completed_groups):
            group = recorder._completed_groups[group_index]
            merged["aggregate_observation_count"] = int(group["aggregate_observation_count"])
            merged["attention_row_measured_head_observation_count"] = int(group["attention_row_measured_head_observation_count"])
            merged["attention_row_abstained_head_observation_count"] = int(group["attention_row_abstained_head_observation_count"])
        progress(merged)

    rows, generation = tap_v2.compute_v2_vectors(
        session=recorder,
        text_model_call=text_model_call,
        processor=processor,
        prompt_sets=prompt_sets,
        input_converter=input_converter,
        state_converter=state_converter,
        progress=v2_progress,
    )

    if len(rows) != OPENED_GROUP_COUNT or len(recorder._completed_groups) != OPENED_GROUP_COUNT:
        raise ValueError("Inkling2 neuron/head capture v3 group count drifted")

    measured_total = 0
    abstained_total = 0
    for row, group in zip(rows, recorder._completed_groups):
        row["schema_version"] = VISIT_VECTORS_SCHEMA_VERSION
        row["attention_heads"] = group["attention_heads"]
        row["expert_contribution"] = group["expert_contribution"]
        row["attention_rows"] = group["attention_rows"]
        row["mlp_neurons"] = group["mlp_neurons"]
        row["aggregate_observation_count"] = int(group["aggregate_observation_count"])
        row["attention_head_observation_count"] = int(group["attention_head_observation_count"])
        row["attention_row_measured_head_observation_count"] = int(group["attention_row_measured_head_observation_count"])
        row["attention_row_abstained_head_observation_count"] = int(group["attention_row_abstained_head_observation_count"])
        row["expert_contribution_observation_count"] = int(group["expert_contribution_observation_count"])
        row["mlp_neuron_visit_count"] = int(group["mlp_neuron_visit_count"])
        row["mlp_neuron_expert_observation_count"] = int(group["mlp_neuron_expert_observation_count"])
        measured_total += int(group["attention_row_measured_head_observation_count"])
        abstained_total += int(group["attention_row_abstained_head_observation_count"])

    generation = dict(generation)
    generation["tap_ids"] = list(TAP_IDS)
    generation["tap_visit_count_per_group"] = TAP_VISIT_COUNT_PER_GROUP
    generation["state_tap_visit_count_per_group"] = STATE_TAP_VISIT_COUNT_PER_GROUP
    generation["aggregate_tap_visit_count_per_group"] = AGGREGATE_TAP_VISIT_COUNT_PER_GROUP
    generation["aggregate_observation_count"] = int(OPENED_GROUP_COUNT * AGGREGATE_OBSERVATION_COUNT_PER_GROUP)
    generation["attention_head_observation_count"] = int(OPENED_GROUP_COUNT * FINAL_READOUT_INDEX * HEAD_COUNT)
    generation["attention_row_measured_head_observation_count"] = int(measured_total)
    generation["attention_row_abstained_head_observation_count"] = int(abstained_total)
    generation["expert_contribution_observation_count"] = int(OPENED_GROUP_COUNT * FINAL_READOUT_INDEX * ROUTING_NUM_EXPERTS)
    generation["mlp_neuron_visit_count"] = int(OPENED_GROUP_COUNT * FINAL_READOUT_INDEX)
    generation["mlp_neuron_expert_observation_count"] = int(OPENED_GROUP_COUNT * FINAL_READOUT_INDEX * ROUTING_NUM_EXPERTS)

    return rows, generation
def _nested_max_absolute_difference(first, second, *, label):
    if first is None and second is None:
        return 0.0
    if first is None or second is None:
        raise ValueError(
            "Inkling2 position-stratified capture v4 determinism check presence "
            f"drifted at {label}"
        )
    if isinstance(first, Mapping) and isinstance(second, Mapping):
        if set(first) != set(second):
            raise ValueError(
                "Inkling2 position-stratified capture v4 determinism check keys "
                f"drifted at {label}"
            )
        return max(
            (
                _nested_max_absolute_difference(
                    first[key], second[key], label=f"{label}.{key}"
                )
                for key in first
            ),
            default=0.0,
        )
    if isinstance(first, (list, tuple)) and isinstance(second, (list, tuple)):
        if len(first) != len(second):
            raise ValueError(
                "Inkling2 position-stratified capture v4 determinism check length "
                f"drifted at {label}"
            )
        return max(
            (
                _nested_max_absolute_difference(
                    left, right, label=f"{label}[{index}]"
                )
                for index, (left, right) in enumerate(zip(first, second))
            ),
            default=0.0,
        )
    if isinstance(first, bool) or isinstance(second, bool):
        if first != second:
            raise ValueError(
                "Inkling2 position-stratified capture v4 determinism check boolean "
                f"drifted at {label}"
            )
        return 0.0
    if isinstance(first, (int, float)) and isinstance(second, (int, float)):
        difference = abs(float(first) - float(second))
        if not math.isfinite(difference):
            raise ValueError(
                "Inkling2 position-stratified capture v4 determinism check produced "
                f"a non-finite difference at {label}"
            )
        return difference
    if first != second:
        raise ValueError(
            "Inkling2 position-stratified capture v4 determinism check value "
            f"drifted at {label}"
        )
    return 0.0


def _stream_final_token_heads(entry, state_converter):
    pre = entry.get(ATTENTION_PROJECT_TAP_ID)
    output = entry.get(ATTENTION_OUTPUT_TAP_ID)
    if not isinstance(pre, Mapping) or not isinstance(output, Mapping):
        raise ValueError(
            "Inkling2 position-stratified capture v4 stream event is missing attention data"
        )
    k_full = pre.get("k")
    v_full = pre.get("v")
    if k_full is None or v_full is None:
        raise ValueError(
            "Inkling2 position-stratified capture v4 stream event is missing k/v"
        )
    q = _to_float32_numpy(pre.get("q"), state_converter)
    k = _to_float32_numpy(k_full[:, -1, :], state_converter)
    v = _to_float32_numpy(v_full[:, -1, :], state_converter)
    gate = _to_float32_numpy(output.get("gate"), state_converter)
    sink = _to_float32_numpy(pre.get("sink"), state_converter)
    out = _to_float32_numpy(output.get("out"), state_converter)
    if (
        q.shape != (HEAD_COUNT, HEAD_DIM)
        or k.shape != (KV_HEAD_COUNT, HEAD_DIM)
        or v.shape != (KV_HEAD_COUNT, HEAD_DIM)
        or gate.shape != (HEAD_COUNT * HEAD_DIM,)
        or sink.shape != (HEAD_COUNT,)
        or out.shape != (HEAD_COUNT, HEAD_DIM)
    ):
        raise ValueError(
            "Inkling2 position-stratified capture v4 stream attention shapes drifted"
        )
    gate_sigmoid = (
        1.0
        / (1.0 + np.exp(-gate.reshape(HEAD_COUNT, HEAD_DIM).astype(np.float64)))
    ).astype(np.float32)
    gated = out.astype(np.float64) * gate_sigmoid
    gated_norms = np.linalg.norm(gated, axis=1)
    total = float(gated_norms.sum())
    if not total > 0.0:
        raise ValueError(
            "Inkling2 position-stratified capture v4 stream attention head norms sum to zero"
        )
    heads = []
    for h in range(HEAD_COUNT):
        heads.append(
            {
                "headIndex": int(h),
                "outputNormMean": _l2_norm(out[h]),
                "gatedOutputNormMean": float(gated_norms[h]),
                "gateSigmoidMean": float(np.mean(gate_sigmoid[h])),
                "sinkLogitMean": float(sink[h]),
                "contributionShareMean": float(gated_norms[h] / total),
            }
        )
    ranked = sorted(
        range(HEAD_COUNT),
        key=lambda h: (-float(heads[h]["gatedOutputNormMean"]), h),
    )
    return {
        "topHeads": [heads[h] for h in ranked[:ATTENTION_ROW_TOP_K]],
        "maxContributionShareMean": float(
            max(head["contributionShareMean"] for head in heads)
        ),
        "minContributionShareMean": float(
            min(head["contributionShareMean"] for head in heads)
        ),
    }


def _stream_final_token_experts(entry, state_converter):
    route = entry.get(ROUTING_TAP_ID)
    effective = entry.get(EXPERT_ROUTE_WEIGHTS_TAP_ID)
    if (
        not isinstance(route, Mapping)
        or not isinstance(route.get("expert_indices"), list)
        or not isinstance(route.get("router_weights"), list)
        or not isinstance(effective, (list, tuple))
    ):
        raise ValueError(
            "Inkling2 position-stratified capture v4 stream event is missing routing data"
        )
    indices = [int(value) for value in route["expert_indices"]]
    router = [float(value) for value in route["router_weights"]]
    effective_weights = [float(value) for value in effective]
    if (
        len(indices) != ROUTING_TOP_K
        or len(router) != ROUTING_TOP_K
        or len(effective_weights) != ROUTING_TOP_K
    ):
        raise ValueError(
            "Inkling2 position-stratified capture v4 stream routing width drifted"
        )
    route_outputs = _to_float32_numpy(
        entry.get(EXPERT_ROUTE_OUTPUTS_TAP_ID), state_converter
    )
    if route_outputs.shape != (ROUTING_TOP_K, observer.HIDDEN_SIZE):
        raise ValueError(
            "Inkling2 position-stratified capture v4 stream route outputs shape drifted"
        )
    details = []
    for j in range(ROUTING_TOP_K):
        output_norm = _l2_norm(route_outputs[j])
        weighted = float(effective_weights[j]) * np.asarray(
            route_outputs[j], dtype=np.float64
        )
        details.append(
            {
                "expertIndex": indices[j],
                "routerWeight": router[j],
                "effectiveWeight": effective_weights[j],
                "outputNorm": output_norm,
                "weightedOutputNorm": _l2_norm(weighted),
            }
        )
    counts = Counter(indices)
    return {
        "selectedExperts": details,
        "uniqueExpertCount": len(counts),
        "maxSelectionShare": float(max(counts.values())),
    }


def _stream_final_token_mlp(entry, state_converter):
    route = entry.get(ROUTING_TAP_ID)
    if not isinstance(route, Mapping) or not isinstance(
        route.get("expert_indices"), list
    ):
        raise ValueError(
            "Inkling2 position-stratified capture v4 stream event is missing route indices"
        )
    indices = [int(value) for value in route["expert_indices"]]
    rows = _to_float32_numpy(
        entry.get(MLP_ACTIVATION_ROWS_TAP_ID), state_converter
    )
    if rows.shape != (ROUTING_TOP_K, INTERMEDIATE_SIZE):
        raise ValueError(
            "Inkling2 position-stratified capture v4 stream MLP activation shape drifted"
        )
    active = int((rows > MLP_ACTIVE_NEURON_THRESHOLD).sum())
    positive = rows[rows > MLP_ACTIVE_NEURON_THRESHOLD].astype(np.float64)
    total = float(positive.sum())
    if total > 0.0:
        probabilities = positive / total
        entropy = float(-np.sum(probabilities * np.log(probabilities)))
    else:
        entropy = 0.0
    flat = rows.reshape(-1)
    order = np.argsort(-flat, kind="stable")[:ATTENTION_ROW_TOP_K]
    top_neurons = []
    for index in order:
        value = float(flat[index])
        if not value > 0.0:
            continue
        route_index = int(index) // INTERMEDIATE_SIZE
        top_neurons.append(
            {
                "expertIndex": indices[route_index],
                "neuronIndex": int(index) % INTERMEDIATE_SIZE,
                "activationMax": value,
            }
        )
    return {
        "activeNeuronCount": active,
        "activationEntropyNats": entropy,
        "topNeurons": top_neurons,
    }


def _stream_attention_rows(probe_observations):
    measured = sum(1 for item in probe_observations if bool(item.get("passed")))
    abstained = [
        index
        for index, item in enumerate(probe_observations)
        if not bool(item.get("passed"))
    ]
    max_difference = (
        max(float(item.get("max_absolute_difference", 0.0)) for item in probe_observations)
        if probe_observations
        else 0.0
    )
    return {
        "measuredHeadCount": int(measured),
        "abstainedHeadIndices": abstained,
        "equivalenceMaxAbsoluteDifference": float(max_difference),
    }


def _stream_position_strata(entry):
    strata = entry.get("position_strata")
    if not isinstance(strata, Mapping):
        raise ValueError(
            "Inkling2 position-stratified capture v4 stream event is missing position_strata"
        )
    rows = []
    for name in POSITION_STRATUM_NAMES:
        item = strata.get(name)
        if not isinstance(item, Mapping):
            raise ValueError(
                f"Inkling2 position-stratified capture v4 stream event is missing stratum {name}"
            )
        gated = item.get("head_gated_output_norm_means")
        if not isinstance(gated, list) or len(gated) != HEAD_COUNT:
            raise ValueError(
                "Inkling2 position-stratified capture v4 stream head means drifted"
            )
        top_head = sorted(
            range(HEAD_COUNT), key=lambda h: (-float(gated[h]), h)
        )[0]
        rows.append(
            {
                "stratumName": name,
                "positionCount": int(item["position_count"]),
                "topHeadIndex": int(top_head),
                "maxContributionShareMean": float(
                    item["max_contribution_share_mean"]
                ),
                "expertUniqueCount": int(item["unique_expert_count"]),
                "activeNeuronCountMean": float(item["active_neuron_count_mean"]),
                "activationEntropyNatsMean": float(
                    item["activation_entropy_nats_mean"]
                ),
            }
        )
    return {"stratumCount": POSITION_STRATUM_COUNT, "visits": rows}


def _build_stream_payload(entry, final_probe_observations, state_converter):
    return {
        "kind": OFS_EVENT_TYPE,
        "attentionHeads": _stream_final_token_heads(entry, state_converter),
        "expertContribution": _stream_final_token_experts(entry, state_converter),
        "attentionRows": _stream_attention_rows(final_probe_observations),
        "mlpNeurons": _stream_final_token_mlp(entry, state_converter),
        "positionStrata": _stream_position_strata(entry),
    }


class _PositionStratumGroupAccumulator:
    def __init__(self, schedule):
        self._schedule = list(schedule)
        self._visits = [
            {"strata": [], "probes": []}
            for _ in range(FINAL_READOUT_INDEX)
        ]
        self._prompt_count = 0
        self._last_probe_observations = {}

    @property
    def prompt_count(self):
        return self._prompt_count

    @property
    def last_probe_observations(self):
        return self._last_probe_observations

    def add_prompt(self, raw, state_converter):
        self._last_probe_observations = {}
        for visit in range(FINAL_READOUT_INDEX):
            entry = raw[visit]
            strata = entry.get("position_strata")
            probes = entry.get(ATTENTION_PROBE_STATES_TAP_ID)
            if not isinstance(strata, Mapping):
                raise ValueError(
                    "Inkling2 position-stratified capture v4 missing position_strata at visit "
                    + str(visit)
                )
            if set(strata) != set(POSITION_STRATUM_NAMES):
                raise ValueError(
                    "Inkling2 position-stratified capture v4 position_strata keys drifted"
                )
            if not isinstance(probes, Mapping):
                raise ValueError(
                    "Inkling2 position-stratified capture v4 missing attention_probe_states at visit "
                    + str(visit)
                )
            self._visits[visit]["strata"].append(strata)
            layer_index, _loop_pass = self._schedule[visit]
            sliding = int(layer_index) not in FULL_ATTENTION_LAYER_IDS
            probe_observations = {}
            for probe_name in ATTENTION_ROW_PROBE_STRATA:
                state = probes.get(probe_name)
                if not isinstance(state, Mapping):
                    raise ValueError(
                        "Inkling2 position-stratified capture v4 missing probe "
                        + probe_name
                    )
                attention = {
                    "q": _to_float32_numpy(state.get("q"), state_converter),
                    "k": _to_float32_numpy(
                        entry[ATTENTION_PROJECT_TAP_ID].get("k"), state_converter
                    ),
                    "v": _to_float32_numpy(
                        entry[ATTENTION_PROJECT_TAP_ID].get("v"), state_converter
                    ),
                    "rel": _to_float32_numpy(state.get("rel"), state_converter),
                    "sink": _to_float32_numpy(state.get("sink"), state_converter),
                    "out": _to_float32_numpy(state.get("out"), state_converter),
                }
                if (
                    attention["q"].shape != (HEAD_COUNT, HEAD_DIM)
                    or attention["rel"].shape != (HEAD_COUNT, REL_EXTENT)
                    or attention["sink"].shape != (HEAD_COUNT,)
                    or attention["out"].shape != (HEAD_COUNT, HEAD_DIM)
                    or attention["k"].ndim != 3
                    or attention["k"].shape[0] != KV_HEAD_COUNT
                    or attention["k"].shape[2] != HEAD_DIM
                    or attention["v"].shape != attention["k"].shape
                ):
                    raise ValueError(
                        "Inkling2 position-stratified capture v4 probe shapes drifted"
                    )
                position_value = state.get("position")
                if not isinstance(position_value, int) or isinstance(position_value, bool):
                    raise ValueError(
                        "Inkling2 position-stratified capture v4 probe position is missing"
                    )
                probe_observations[probe_name] = (
                    _compute_attention_row_observations(
                        attention,
                        sliding=sliding,
                        query_position=int(position_value),
                    )
                )
            self._visits[visit]["probes"].append(probe_observations)
            self._last_probe_observations[visit] = probe_observations
        self._prompt_count += 1

    def finalize(self):
        if self._prompt_count != UNIT_COUNT_PER_SET:
            raise ValueError(
                "Inkling2 position-stratified capture v4 group requires 8 prompts"
            )
        per_visit = {}
        total_measured_heads = 0
        total_abstained_heads = 0
        for visit in range(FINAL_READOUT_INDEX):
            layer_index, loop_pass = self._schedule[visit]
            sliding = int(layer_index) not in FULL_ATTENTION_LAYER_IDS
            strata_list = self._visits[visit]["strata"]
            strata_out = {}
            for name in POSITION_STRATUM_NAMES:
                strata_out[name] = self._aggregate_stratum(
                    name=name,
                    prompt_strata=[item[name] for item in strata_list],
                )
            probe_results = self._aggregate_probes(
                [item for item in self._visits[visit]["probes"]]
            )
            for name in ATTENTION_ROW_PROBE_STRATA:
                result = probe_results[name]
                strata_out[name].update(result)
                total_measured_heads += int(result["attention_row_measured_head_count"])
                total_abstained_heads += int(
                    len(result["attention_row_abstained_head_indices"])
                )
            per_visit[str(visit)] = {
                "visit_index": int(visit),
                "layer_index": int(layer_index),
                "loop_pass": int(loop_pass),
                "sliding": bool(sliding),
                "prompt_count": UNIT_COUNT_PER_SET,
                "strata": strata_out,
            }
        payload = {
            "schema_version": POSITION_STRATA_SCHEMA_VERSION,
            "observed_visit_indices": list(range(FINAL_READOUT_INDEX)),
            "stratum_names": list(POSITION_STRATUM_NAMES),
            "stratum_count": POSITION_STRATUM_COUNT,
            "position_bin_count": POSITION_BIN_COUNT,
            "early_label_prefix_tokens": 32,
            "prompt_count": UNIT_COUNT_PER_SET,
            "per_visit": per_visit,
        }
        return {
            "position_strata": payload,
            "position_stratum_observation_count": FINAL_READOUT_INDEX
            * POSITION_STRATUM_COUNT,
            "attention_row_probe_observation_count": FINAL_READOUT_INDEX
            * len(ATTENTION_ROW_PROBE_STRATA),
            "attention_row_probe_measured_head_observation_count": int(total_measured_heads),
            "attention_row_probe_abstained_head_observation_count": int(total_abstained_heads),
        }

    def _aggregate_stratum(self, *, name, prompt_strata):
        prompt_count = len(prompt_strata)
        position_count_total = sum(
            int(item["position_count"]) for item in prompt_strata
        )

        def mean_of(key):
            return float(
                sum(float(item[key]) for item in prompt_strata) / prompt_count
            )

        def max_of(key):
            return float(max(float(item[key]) for item in prompt_strata))

        head_out = np.mean(
            np.stack(
                [
                    np.asarray(item["head_output_norm_means"], dtype=np.float64)
                    for item in prompt_strata
                ],
                axis=0,
            ),
            axis=0,
        )
        head_gated = np.mean(
            np.stack(
                [
                    np.asarray(
                        item["head_gated_output_norm_means"], dtype=np.float64
                    )
                    for item in prompt_strata
                ],
                axis=0,
            ),
            axis=0,
        )
        head_gate = np.mean(
            np.stack(
                [np.asarray(item["head_gate_sigmoid_means"], dtype=np.float64) for item in prompt_strata],
                axis=0,
            ),
            axis=0,
        )
        head_shares = np.mean(
            np.stack(
                [np.asarray(item["head_contribution_shares"], dtype=np.float64) for item in prompt_strata],
                axis=0,
            ),
            axis=0,
        )
        top_head_order = sorted(
            range(HEAD_COUNT), key=lambda h: (-float(head_gated[h]), h)
        )[:ATTENTION_ROW_TOP_K]
        top_heads = [
            {
                "head_index": int(h),
                "output_norm_mean": float(head_out[h]),
                "gated_output_norm_mean": float(head_gated[h]),
                "gate_sigmoid_mean": float(head_gate[h]),
                "contribution_share_mean": float(head_shares[h]),
            }
            for h in top_head_order
        ]
        selection_counts = np.sum(
            np.stack(
                [np.asarray(item["selection_counts"], dtype=np.int64) for item in prompt_strata],
                axis=0,
            ),
            axis=0,
        )
        router_sums = np.sum(
            np.stack(
                [np.asarray(item["router_weight_sums"], dtype=np.float64) for item in prompt_strata],
                axis=0,
            ),
            axis=0,
        )
        effective_sums = np.sum(
            np.stack(
                [np.asarray(item["effective_weight_sums"], dtype=np.float64) for item in prompt_strata],
                axis=0,
            ),
            axis=0,
        )
        selection_counts = selection_counts.astype(np.int64)
        unique_expert_count = int((selection_counts > 0).sum())
        max_selection_share = (
            float(selection_counts.max() / float(position_count_total))
            if position_count_total > 0
            else 0.0
        )
        top_expert_order = sorted(
            (int(e) for e in np.flatnonzero(selection_counts > 0)),
            key=lambda e: (-int(selection_counts[e]), e),
        )[:ATTENTION_ROW_TOP_K]
        top_experts = [
            {
                "expert_index": int(e),
                "selection_count": int(selection_counts[e]),
                "selection_share": float(selection_counts[e])
                / float(position_count_total),
                "mean_router_weight": float(router_sums[e] / selection_counts[e]),
                "mean_effective_weight": float(effective_sums[e] / selection_counts[e]),
            }
            for e in top_expert_order
        ]
        neuron_map = {}
        for item in prompt_strata:
            for neuron in item["top_neurons"]:
                key = (int(neuron["expert_index"]), int(neuron["neuron_index"]))
                record = neuron_map.setdefault(
                    key,
                    {
                        "positive_occurrence_count": 0,
                        "activation_mean_sum": 0.0,
                        "activation_mean_count": 0,
                        "activation_max": 0.0,
                    },
                )
                record["positive_occurrence_count"] += int(
                    neuron["positive_occurrence_count"]
                )
                record["activation_mean_sum"] += float(neuron["activation_mean"])
                record["activation_mean_count"] += 1
                record["activation_max"] = max(
                    record["activation_max"], float(neuron["activation_max"])
                )
        neuron_rows = [
            {
                "expert_index": e,
                "neuron_index": n,
                "positive_occurrence_count": int(record["positive_occurrence_count"]),
                "activation_mean": float(
                    record["activation_mean_sum"]
                    / max(1, record["activation_mean_count"])
                ),
                "activation_max": float(record["activation_max"]),
            }
            for (e, n), record in neuron_map.items()
        ]
        neuron_rows.sort(
            key=lambda item: (
                -item["activation_max"],
                item["expert_index"],
                item["neuron_index"],
            )
        )
        return {
            "stratum_name": name,
            "position_count_total": int(position_count_total),
            "prompt_count": prompt_count,
            "attention_probe": name in ATTENTION_ROW_PROBE_STRATA,
            "output_norm_mean": mean_of("output_norm_mean"),
            "output_norm_max": max_of("output_norm_max"),
            "gated_output_norm_mean": mean_of("gated_output_norm_mean"),
            "gated_output_norm_max": max_of("gated_output_norm_max"),
            "gate_sigmoid_mean": mean_of("gate_sigmoid_mean"),
            "gate_sigmoid_max": max_of("gate_sigmoid_max"),
            "sink_logit_mean": mean_of("sink_logit_mean"),
            "sink_logit_max": max_of("sink_logit_max"),
            "q_norm_mean": mean_of("q_norm_mean"),
            "q_norm_max": max_of("q_norm_max"),
            "k_norm_mean": mean_of("k_norm_mean"),
            "k_norm_max": max_of("k_norm_max"),
            "v_norm_mean": mean_of("v_norm_mean"),
            "v_norm_max": max_of("v_norm_max"),
            "head_output_norm_means": [float(value) for value in head_out],
            "head_gated_output_norm_means": [float(value) for value in head_gated],
            "head_gate_sigmoid_means": [float(value) for value in head_gate],
            "head_contribution_shares": [float(value) for value in head_shares],
            "top_heads": top_heads,
            "max_contribution_share_mean": float(head_shares.max()),
            "min_contribution_share_mean": float(head_shares.min()),
            "selection_counts": [int(value) for value in selection_counts],
            "total_selections": int(selection_counts.sum()),
            "unique_expert_count": unique_expert_count,
            "max_selection_share": max_selection_share,
            "top_experts": top_experts,
            "active_neuron_count_mean": mean_of("active_neuron_count_mean"),
            "active_neuron_count_max": max_of("active_neuron_count_max"),
            "activation_entropy_nats_mean": mean_of("activation_entropy_nats_mean"),
            "activation_entropy_nats_max": max_of("activation_entropy_nats_max"),
            "top_neurons": neuron_rows[:ATTENTION_ROW_TOP_K],
            "attention_row_measured_head_count": 0,
            "attention_row_abstained_head_indices": [],
            "attention_row_measured_prompt_head_count": 0,
            "attention_row_abstained_prompt_head_count": 0,
            "attention_row_equivalence_max_absolute_difference": None,
        }

    def _aggregate_probes(self, prompt_probes):
        results = {}
        for name in ATTENTION_ROW_PROBE_STRATA:
            measured_prompt_counts = [0] * HEAD_COUNT
            total_prompts = len(prompt_probes)
            passed_total = 0
            equivalence_max = 0.0
            for probes in prompt_probes:
                observations = probes[name]
                for h in range(HEAD_COUNT):
                    item = observations[h]
                    equivalence_max = max(
                        equivalence_max, float(item["max_absolute_difference"])
                    )
                    if item["passed"]:
                        passed_total += 1
                        measured_prompt_counts[h] += 1
            measured_head_count = sum(
                1 for count in measured_prompt_counts if count > 0
            )
            abstained_head_indices = [
                h for h in range(HEAD_COUNT) if measured_prompt_counts[h] == 0
            ]
            total_prompt_heads = total_prompts * HEAD_COUNT
            results[name] = {
                "attention_row_measured_head_count": int(measured_head_count),
                "attention_row_abstained_head_indices": abstained_head_indices,
                "attention_row_measured_prompt_head_count": int(passed_total),
                "attention_row_abstained_prompt_head_count": int(
                    total_prompt_heads - passed_total
                ),
                "attention_row_equivalence_max_absolute_difference": float(
                    equivalence_max
                ),
            }
        return results


class _V4RecordingSession:
    def __init__(
        self,
        session,
        prompt_sets,
        state_converter,
        stream_publisher,
        stream_producer,
    ):
        self._session = session
        self._prompt_sets = list(prompt_sets)
        self._state_converter = state_converter
        self._stream_publisher = stream_publisher
        self._stream_producer = stream_producer
        self._schedule = observer.build_visit_schedule()
        self._position_accumulator = _PositionStratumGroupAccumulator(self._schedule)
        self._completed_groups = []
        self._prompt_counter = 0

    def run_forward(self, text_model_call, input_ids, *, expected_visit_count=48):
        raw = self._session.run_forward(
            text_model_call,
            input_ids,
            expected_visit_count=expected_visit_count,
        )
        self._position_accumulator.add_prompt(raw, self._state_converter)
        if self._stream_publisher is not None:
            group_index = self._prompt_counter // UNIT_COUNT_PER_SET
            prompt_index = self._prompt_counter % UNIT_COUNT_PER_SET
            group = self._prompt_sets[group_index]
            for visit in range(FINAL_READOUT_INDEX):
                layer_index, loop_pass = self._schedule[visit]
                payload = _build_stream_payload(
                    raw[visit],
                    self._position_accumulator.last_probe_observations[visit][
                        "final_token"
                    ],
                    self._state_converter,
                )
                self._stream_publisher.publish_visit_aggregate(
                    producer=self._stream_producer,
                    group_id=str(group["group_id"]),
                    role=str(group["role"]),
                    prompt_index=int(prompt_index),
                    visit_index=int(visit),
                    layer_index=int(layer_index),
                    loop_pass=int(loop_pass),
                    sliding_window=bool(
                        int(layer_index) not in FULL_ATTENTION_LAYER_IDS
                    ),
                    payload=payload,
                )
        self._prompt_counter += 1
        if self._position_accumulator.prompt_count == UNIT_COUNT_PER_SET:
            self._completed_groups.append(self._position_accumulator.finalize())
            self._position_accumulator = _PositionStratumGroupAccumulator(
                self._schedule
            )
        return raw

    @property
    def completed_groups(self):
        return self._completed_groups


def compute_v4_vectors(
    *,
    session,
    text_model_call,
    processor,
    prompt_sets,
    input_converter,
    state_converter=None,
    progress=None,
    stream_publisher=None,
    stream_producer=None,
):
    proxy = _V4RecordingSession(
        session,
        prompt_sets,
        state_converter,
        stream_publisher,
        stream_producer,
    )
    rows, generation = _compute_v3_base_vectors(
        session=proxy,
        text_model_call=text_model_call,
        processor=processor,
        prompt_sets=prompt_sets,
        input_converter=input_converter,
        state_converter=state_converter,
        progress=progress,
    )
    if len(rows) != OPENED_GROUP_COUNT or len(proxy.completed_groups) != OPENED_GROUP_COUNT:
        raise ValueError(
            "Inkling2 position-stratified capture v4 group count drifted"
        )
    measured_total = 0
    abstained_total = 0
    for row, group in zip(rows, proxy.completed_groups):
        row["schema_version"] = VISIT_VECTORS_SCHEMA_VERSION
        row["position_strata"] = group["position_strata"]
        row["position_stratum_observation_count"] = int(
            group["position_stratum_observation_count"]
        )
        row["attention_row_probe_observation_count"] = int(
            group["attention_row_probe_observation_count"]
        )
        row["attention_row_probe_measured_head_observation_count"] = int(
            group["attention_row_probe_measured_head_observation_count"]
        )
        row["attention_row_probe_abstained_head_observation_count"] = int(
            group["attention_row_probe_abstained_head_observation_count"]
        )
        measured_total += int(
            group["attention_row_probe_measured_head_observation_count"]
        )
        abstained_total += int(
            group["attention_row_probe_abstained_head_observation_count"]
        )
    generation = dict(generation)
    generation["tap_ids"] = list(TAP_IDS)
    generation["tap_visit_count_per_group"] = TAP_VISIT_COUNT_PER_GROUP
    generation["state_tap_visit_count_per_group"] = STATE_TAP_VISIT_COUNT_PER_GROUP
    generation["aggregate_tap_visit_count_per_group"] = (
        AGGREGATE_TAP_VISIT_COUNT_PER_GROUP
    )
    generation["position_stratum_observation_count"] = int(
        OPENED_GROUP_COUNT * POSITION_STRATUM_ROWS_PER_GROUP
    )
    generation["attention_row_probe_observation_count"] = int(
        OPENED_GROUP_COUNT * ATTENTION_ROW_PROBE_OBSERVATIONS_PER_GROUP
    )
    generation["attention_row_probe_measured_head_observation_count"] = int(
        measured_total
    )
    generation["attention_row_probe_abstained_head_observation_count"] = int(
        abstained_total
    )
    return rows, generation


_ATTENTION_STAT_NAMES = (
    "entropy_nats",
    "sink_probability",
    "top1_probability",
    "top5_probability_sum",
    "attention_mass_beyond_sliding_window",
    "mean_attended_distance",
    "max_attended_distance",
)


def _validate_attention_heads_payload(payload, *, row, schedule):
    payload = _require_exact_keys(
        payload, _ATTENTION_HEADS_KEYS, "attention_heads"
    )
    prompt_count = int(row["prompt_count"])
    if payload.get("schema_version") != ATTENTION_HEADS_SCHEMA_VERSION:
        raise ValueError("Inkling2 neuron/head capture v3 attention_heads schema drifted")
    if payload.get("observed_visit_indices") != list(range(FINAL_READOUT_INDEX)):
        raise ValueError("Inkling2 neuron/head capture v3 attention_heads visit indices drifted")
    if (
        payload.get("head_count") != HEAD_COUNT
        or payload.get("kv_head_count") != KV_HEAD_COUNT
        or payload.get("head_dim") != HEAD_DIM
        or payload.get("prompt_count") != prompt_count
    ):
        raise ValueError("Inkling2 neuron/head capture v3 attention_heads metadata drifted")
    per_visit = payload.get("per_visit")
    if not isinstance(per_visit, Mapping) or set(per_visit) != {
        str(visit) for visit in range(FINAL_READOUT_INDEX)
    }:
        raise ValueError("Inkling2 neuron/head capture v3 attention_heads per_visit keys drifted")
    metrics = (
        "output_norm",
        "gated_output_norm",
        "gate_sigmoid",
        "sink_logit",
        "q_norm",
        "k_norm",
        "v_norm",
        "contribution_share",
    )
    for visit in range(FINAL_READOUT_INDEX):
        entry = _require_exact_keys(
            per_visit[str(visit)],
            _ATTENTION_HEADS_VISIT_KEYS,
            f"attention_heads.per_visit.{visit}",
        )
        layer_index, loop_pass = schedule[visit]
        if (
            entry.get("visit_index") != visit
            or entry.get("layer_index") != int(layer_index)
            or entry.get("loop_pass") != int(loop_pass)
            or entry.get("sliding") is not (int(layer_index) not in FULL_ATTENTION_LAYER_IDS)
            or entry.get("prompt_count") != prompt_count
        ):
            raise ValueError(
                f"Inkling2 neuron/head capture v3 attention_heads visit {visit} metadata drifted"
            )
        heads = entry.get("heads")
        if not isinstance(heads, list) or len(heads) != HEAD_COUNT:
            raise ValueError("Inkling2 neuron/head capture v3 attention_heads head list drifted")
        for h in range(HEAD_COUNT):
            head = _require_exact_keys(
                heads[h],
                _ATTENTION_HEADS_HEAD_KEYS,
                f"attention_heads.per_visit.{visit}.heads.{h}",
            )
            if head.get("head_index") != h or head.get("kv_head_index") != h // QUERY_HEADS_PER_KV_HEAD:
                raise ValueError("Inkling2 neuron/head capture v3 attention_heads head identity drifted")
            for metric in metrics:
                mean_value = head.get(metric + "_mean")
                max_value = head.get(metric + "_max")
                if not _is_finite_number(mean_value) or not _is_finite_number(max_value):
                    raise ValueError(
                        f"Inkling2 neuron/head capture v3 attention_heads {metric} is not finite"
                    )
                if float(mean_value) > float(max_value) + 1e-12:
                    raise ValueError(
                        f"Inkling2 neuron/head capture v3 attention_heads {metric} mean exceeds max"
                    )
        for metric in ("output_norm", "gated_output_norm", "contribution_share"):
            expected_rank = sorted(
                range(HEAD_COUNT),
                key=lambda h: (-float(heads[h][metric + "_mean"]), h),
            )
            if entry.get("head_rank_by_mean_" + metric) != expected_rank:
                raise ValueError(
                    f"Inkling2 neuron/head capture v3 attention_heads rank {metric} drifted"
                )
        max_share_mean = max(float(head["contribution_share_mean"]) for head in heads)
        min_share_mean = min(float(head["contribution_share_mean"]) for head in heads)
        if not math.isclose(
            float(entry["max_contribution_share_mean"]),
            max_share_mean,
            rel_tol=0.0,
            abs_tol=1e-12,
        ) or not math.isclose(
            float(entry["min_contribution_share_mean"]),
            min_share_mean,
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise ValueError("Inkling2 neuron/head capture v3 attention_heads share bounds drifted")


def _validate_expert_contribution_payload(payload, *, row, schedule):
    payload = _require_exact_keys(
        payload, _EXPERT_CONTRIBUTION_KEYS, "expert_contribution"
    )
    prompt_count = int(row["prompt_count"])
    if payload.get("schema_version") != EXPERT_CONTRIBUTION_SCHEMA_VERSION:
        raise ValueError("Inkling2 neuron/head capture v3 expert_contribution schema drifted")
    if payload.get("observed_visit_indices") != list(range(FINAL_READOUT_INDEX)):
        raise ValueError("Inkling2 neuron/head capture v3 expert_contribution visit indices drifted")
    if (
        payload.get("top_k") != ROUTING_TOP_K
        or payload.get("num_experts") != ROUTING_NUM_EXPERTS
        or payload.get("prompt_count") != prompt_count
    ):
        raise ValueError("Inkling2 neuron/head capture v3 expert_contribution metadata drifted")
    per_visit = payload.get("per_visit")
    if not isinstance(per_visit, Mapping) or set(per_visit) != {
        str(visit) for visit in range(FINAL_READOUT_INDEX)
    }:
        raise ValueError("Inkling2 neuron/head capture v3 expert_contribution per_visit keys drifted")
    for visit in range(FINAL_READOUT_INDEX):
        entry = _require_exact_keys(
            per_visit[str(visit)],
            _EXPERT_CONTRIBUTION_VISIT_KEYS,
            f"expert_contribution.per_visit.{visit}",
        )
        layer_index, loop_pass = schedule[visit]
        if (
            entry.get("visit_index") != visit
            or entry.get("layer_index") != int(layer_index)
            or entry.get("loop_pass") != int(loop_pass)
            or entry.get("prompt_count") != prompt_count
            or entry.get("total_selections") != prompt_count * ROUTING_TOP_K
        ):
            raise ValueError(
                f"Inkling2 neuron/head capture v3 expert_contribution visit {visit} metadata drifted"
            )
        experts = entry.get("experts")
        if not isinstance(experts, list) or len(experts) != ROUTING_NUM_EXPERTS:
            raise ValueError("Inkling2 neuron/head capture v3 expert_contribution experts drifted")
        routing = row["moe_routing"]["per_visit"][str(visit)]
        for e in range(ROUTING_NUM_EXPERTS):
            expert = _require_exact_keys(
                experts[e],
                _EXPERT_CONTRIBUTION_EXPERT_KEYS,
                f"expert_contribution.per_visit.{visit}.experts.{e}",
            )
            count = expert.get("selection_count")
            if expert.get("expert_index") != e or not _is_int(count) or not (
                0 <= int(count) <= prompt_count
            ):
                raise ValueError(
                    f"Inkling2 neuron/head capture v3 expert_contribution expert {e} identity/count drifted"
                )
            share = expert.get("selection_share")
            if not _is_finite_number(share) or not math.isclose(
                float(share),
                float(int(count)) / float(prompt_count),
                rel_tol=0.0,
                abs_tol=1e-12,
            ):
                raise ValueError(
                    f"Inkling2 neuron/head capture v3 expert_contribution expert {e} share drifted"
                )
            for field in (
                "mean_router_weight",
                "mean_effective_weight",
                "mean_output_norm",
                "mean_weighted_output_norm",
                "max_weighted_output_norm",
            ):
                if not _is_finite_number(expert.get(field)):
                    raise ValueError(
                        f"Inkling2 neuron/head capture v3 expert_contribution {field} is not finite"
                    )
            if int(count) == 0:
                for field in (
                    "mean_router_weight",
                    "mean_effective_weight",
                    "mean_output_norm",
                    "mean_weighted_output_norm",
                    "max_weighted_output_norm",
                ):
                    if float(expert[field]) != 0.0:
                        raise ValueError(
                            "Inkling2 neuron/head capture v3 unselected expert must have zero aggregates"
                        )
            if int(expert["selection_count"]) != int(routing["selection_counts"][e]):
                raise ValueError(
                    "Inkling2 neuron/head capture v3 expert_contribution selection_count disagrees with moe_routing"
                )
            if not math.isclose(
                float(expert["mean_router_weight"]),
                float(routing["mean_router_weight"][e]),
                rel_tol=0.0,
                abs_tol=1e-9,
            ):
                raise ValueError(
                    "Inkling2 neuron/head capture v3 expert_contribution mean_router_weight disagrees with moe_routing"
                )
        unique_expert_count = sum(1 for expert in experts if int(expert["selection_count"]) > 0)
        if entry.get("unique_expert_count") != unique_expert_count:
            raise ValueError("Inkling2 neuron/head capture v3 expert_contribution unique count drifted")
        max_selection_share = max(float(expert["selection_share"]) for expert in experts)
        if not math.isclose(
            float(entry["max_selection_share"]),
            max_selection_share,
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise ValueError("Inkling2 neuron/head capture v3 expert_contribution max share drifted")


def _validate_attention_rows_payload(payload, *, row, schedule):
    payload = _require_exact_keys(
        payload, _ATTENTION_ROWS_KEYS, "attention_rows"
    )
    prompt_count = int(row["prompt_count"])
    if payload.get("schema_version") != ATTENTION_ROWS_SCHEMA_VERSION:
        raise ValueError("Inkling2 neuron/head capture v3 attention_rows schema drifted")
    if payload.get("observed_visit_indices") != list(range(FINAL_READOUT_INDEX)):
        raise ValueError("Inkling2 neuron/head capture v3 attention_rows visit indices drifted")
    if (
        payload.get("head_count") != HEAD_COUNT
        or payload.get("sliding_window_size") != SLIDING_WINDOW_SIZE
        or payload.get("equivalence_atol") != ATTENTION_ROW_EQUIVALENCE_ATOL
        or payload.get("equivalence_unit") != "max_absolute_difference_weighted_value_sum"
        or payload.get("entropy_log_base") != "e"
        or payload.get("top_k") != 5
        or payload.get("prompt_count") != prompt_count
    ):
        raise ValueError("Inkling2 neuron/head capture v3 attention_rows metadata drifted")
    per_visit = payload.get("per_visit")
    if not isinstance(per_visit, Mapping) or set(per_visit) != {
        str(visit) for visit in range(FINAL_READOUT_INDEX)
    }:
        raise ValueError("Inkling2 neuron/head capture v3 attention_rows per_visit keys drifted")
    for visit in range(FINAL_READOUT_INDEX):
        entry = _require_exact_keys(
            per_visit[str(visit)],
            _ATTENTION_ROWS_VISIT_KEYS,
            f"attention_rows.per_visit.{visit}",
        )
        layer_index, loop_pass = schedule[visit]
        sliding = int(layer_index) not in FULL_ATTENTION_LAYER_IDS
        if (
            entry.get("visit_index") != visit
            or entry.get("layer_index") != int(layer_index)
            or entry.get("loop_pass") != int(loop_pass)
            or entry.get("sliding") is not sliding
            or entry.get("window") != (SLIDING_WINDOW_SIZE if sliding else 0)
            or entry.get("prompt_count") != prompt_count
        ):
            raise ValueError(
                f"Inkling2 neuron/head capture v3 attention_rows visit {visit} metadata drifted"
            )
        passed = entry.get("prompt_equivalence_passed_count")
        failed = entry.get("prompt_equivalence_failed_count")
        if (
            not _is_int(passed)
            or not _is_int(failed)
            or int(passed) < 0
            or int(failed) < 0
            or int(passed) + int(failed) != prompt_count
        ):
            raise ValueError(
                f"Inkling2 neuron/head capture v3 attention_rows visit {visit} prompt equivalence counts drifted"
            )
        equivalence_max = entry.get("equivalence_max_absolute_difference")
        if not _is_finite_number(equivalence_max) or float(equivalence_max) < 0.0:
            raise ValueError("Inkling2 neuron/head capture v3 attention_rows equivalence max drifted")
        heads = entry.get("heads")
        if not isinstance(heads, list) or len(heads) != HEAD_COUNT:
            raise ValueError("Inkling2 neuron/head capture v3 attention_rows head list drifted")
        recomputed_equivalence_max = 0.0
        for h in range(HEAD_COUNT):
            head = _require_exact_keys(
                heads[h],
                _ATTENTION_ROWS_HEAD_KEYS,
                f"attention_rows.per_visit.{visit}.heads.{h}",
            )
            if head.get("head_index") != h or head.get("status") not in ATTENTION_ROW_STATUS_ENUM:
                raise ValueError("Inkling2 neuron/head capture v3 attention_rows head identity drifted")
            measured = head.get("measured_prompt_count")
            failed_count = head.get("failed_equivalence_prompt_count")
            if (
                not _is_int(measured)
                or not _is_int(failed_count)
                or int(measured) < 0
                or int(failed_count) < 0
                or int(measured) + int(failed_count) != prompt_count
            ):
                raise ValueError("Inkling2 neuron/head capture v3 attention_rows head counts drifted")
            if head["status"] == ATTENTION_ROW_STATUS_ABSTAIN:
                if int(measured) != 0:
                    raise ValueError("Inkling2 neuron/head capture v3 abstained head must have zero measured prompts")
                for stat in _ATTENTION_STAT_NAMES:
                    if head.get(stat + "_mean") is not None or head.get(stat + "_max") is not None:
                        raise ValueError("Inkling2 neuron/head capture v3 abstained head must have null stats")
            else:
                if int(measured) < 1:
                    raise ValueError("Inkling2 neuron/head capture v3 measured head must have measured prompts")
                for stat in _ATTENTION_STAT_NAMES:
                    mean_value = head.get(stat + "_mean")
                    max_value = head.get(stat + "_max")
                    if mean_value is None or max_value is None:
                        if stat in ("mean_attended_distance", "max_attended_distance"):
                            continue
                        raise ValueError("Inkling2 neuron/head capture v3 measured head stat is missing")
                    if not _is_finite_number(mean_value) or not _is_finite_number(max_value):
                        raise ValueError("Inkling2 neuron/head capture v3 measured head stat is not finite")
                    if float(mean_value) > float(max_value) + 1e-12:
                        raise ValueError("Inkling2 neuron/head capture v3 measured head mean exceeds max")
                if sliding:
                    beyond = head.get("attention_mass_beyond_sliding_window_max")
                    if beyond is not None and float(beyond) > 1e-9:
                        raise ValueError("Inkling2 neuron/head capture v3 sliding head must not attend beyond the window")
            eq_max = head.get("equivalence_max_absolute_difference_max")
            if not _is_finite_number(eq_max) or float(eq_max) < 0.0:
                raise ValueError("Inkling2 neuron/head capture v3 head equivalence max drifted")
            recomputed_equivalence_max = max(recomputed_equivalence_max, float(eq_max))
        if not math.isclose(
            float(equivalence_max),
            recomputed_equivalence_max,
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise ValueError("Inkling2 neuron/head capture v3 attention_rows equivalence max disagrees with heads")


def _validate_mlp_neurons_payload(payload, *, row, schedule):
    payload = _require_exact_keys(
        payload, _MLP_NEURONS_KEYS, "mlp_neurons"
    )
    prompt_count = int(row["prompt_count"])
    if payload.get("schema_version") != MLP_NEURONS_SCHEMA_VERSION:
        raise ValueError("Inkling2 neuron/head capture v3 mlp_neurons schema drifted")
    if payload.get("observed_visit_indices") != list(range(FINAL_READOUT_INDEX)):
        raise ValueError("Inkling2 neuron/head capture v3 mlp_neurons visit indices drifted")
    if (
        payload.get("top_k") != ROUTING_TOP_K
        or payload.get("num_experts") != ROUTING_NUM_EXPERTS
        or payload.get("intermediate_size") != INTERMEDIATE_SIZE
        or payload.get("global_top_k") != MLP_GLOBAL_TOP_K
        or payload.get("per_expert_top_k") != MLP_PER_EXPERT_TOP_K
        or payload.get("activation_threshold") != 0.0
        or payload.get("prompt_count") != prompt_count
    ):
        raise ValueError("Inkling2 neuron/head capture v3 mlp_neurons metadata drifted")
    per_visit = payload.get("per_visit")
    if not isinstance(per_visit, Mapping) or set(per_visit) != {
        str(visit) for visit in range(FINAL_READOUT_INDEX)
    }:
        raise ValueError("Inkling2 neuron/head capture v3 mlp_neurons per_visit keys drifted")
    for visit in range(FINAL_READOUT_INDEX):
        entry = _require_exact_keys(
            per_visit[str(visit)],
            _MLP_NEURONS_VISIT_KEYS,
            f"mlp_neurons.per_visit.{visit}",
        )
        layer_index, loop_pass = schedule[visit]
        if (
            entry.get("visit_index") != visit
            or entry.get("layer_index") != int(layer_index)
            or entry.get("loop_pass") != int(loop_pass)
            or entry.get("prompt_count") != prompt_count
        ):
            raise ValueError(
                f"Inkling2 neuron/head capture v3 mlp_neurons visit {visit} metadata drifted"
            )
        active_mean = entry.get("active_neuron_count_mean")
        active_max = entry.get("active_neuron_count_max")
        if (
            not _is_finite_number(active_mean)
            or not _is_int(active_max)
            or float(active_mean) < 0.0
            or int(active_max) < 0
            or float(active_mean) > float(active_max) + 1e-12
        ):
            raise ValueError("Inkling2 neuron/head capture v3 mlp_neurons active count drifted")
        entropy_mean = entry.get("activation_entropy_nats_mean")
        entropy_max = entry.get("activation_entropy_nats_max")
        if (
            not _is_finite_number(entropy_mean)
            or not _is_finite_number(entropy_max)
            or float(entropy_mean) < 0.0
            or float(entropy_max) < 0.0
            or float(entropy_mean) > float(entropy_max) + 1e-12
        ):
            raise ValueError("Inkling2 neuron/head capture v3 mlp_neurons entropy drifted")
        top_neurons = entry.get("top_neurons")
        if not isinstance(top_neurons, list) or len(top_neurons) > MLP_GLOBAL_TOP_K:
            raise ValueError("Inkling2 neuron/head capture v3 mlp_neurons top_neurons drifted")
        seen_pairs = set()
        previous_key = None
        for neuron in top_neurons:
            neuron = _require_exact_keys(
                neuron,
                _MLP_NEURONS_GLOBAL_TOP_KEYS,
                f"mlp_neurons.per_visit.{visit}.top_neurons",
            )
            expert_index = neuron.get("expert_index")
            neuron_index = neuron.get("neuron_index")
            if (
                not _is_int(expert_index)
                or not _is_int(neuron_index)
                or not (0 <= int(expert_index) < ROUTING_NUM_EXPERTS)
                or not (0 <= int(neuron_index) < INTERMEDIATE_SIZE)
            ):
                raise ValueError("Inkling2 neuron/head capture v3 mlp_neurons top neuron index drifted")
            if not _is_int(neuron.get("positive_occurrence_count")) or int(
                neuron["positive_occurrence_count"]
            ) < 1:
                raise ValueError("Inkling2 neuron/head capture v3 mlp_neurons positive count drifted")
            if not _is_finite_number(neuron.get("activation_mean")) or not _is_finite_number(
                neuron.get("activation_max")
            ) or float(neuron["activation_max"]) <= 0.0:
                raise ValueError("Inkling2 neuron/head capture v3 mlp_neurons activation drifted")
            pair = (int(expert_index), int(neuron_index))
            if pair in seen_pairs:
                raise ValueError("Inkling2 neuron/head capture v3 mlp_neurons top neuron duplicated")
            seen_pairs.add(pair)
            sort_key = (-float(neuron["activation_max"]), int(expert_index), int(neuron_index))
            if previous_key is not None and sort_key < previous_key:
                raise ValueError("Inkling2 neuron/head capture v3 mlp_neurons top neurons are not sorted")
            previous_key = sort_key
        per_expert = entry.get("per_expert")
        if not isinstance(per_expert, list) or len(per_expert) != ROUTING_NUM_EXPERTS:
            raise ValueError("Inkling2 neuron/head capture v3 mlp_neurons per_expert drifted")
        routing = row["moe_routing"]["per_visit"][str(visit)]
        for e in range(ROUTING_NUM_EXPERTS):
            expert = _require_exact_keys(
                per_expert[e],
                _MLP_NEURONS_EXPERT_KEYS,
                f"mlp_neurons.per_visit.{visit}.per_expert.{e}",
            )
            expected_count = int(routing["selection_counts"][e])
            count = expert.get("selection_count")
            if expert.get("expert_index") != e or not _is_int(count) or int(count) != expected_count:
                raise ValueError("Inkling2 neuron/head capture v3 mlp_neurons expert selection drifted")
            if expected_count == 0:
                if (
                    float(expert.get("mean_active_neuron_count")) != 0.0
                    or int(expert.get("max_active_neuron_count")) != 0
                    or float(expert.get("mean_activation")) != 0.0
                    or expert.get("top_neurons") != []
                ):
                    raise ValueError("Inkling2 neuron/head capture v3 unselected expert aggregates must be zero")
                continue
            mean_active = expert.get("mean_active_neuron_count")
            max_active = expert.get("max_active_neuron_count")
            if (
                not _is_finite_number(mean_active)
                or not _is_int(max_active)
                or float(mean_active) < 0.0
                or int(max_active) < 0
                or float(mean_active) > float(max_active) + 1e-12
                or int(max_active) > expected_count * INTERMEDIATE_SIZE
                or not _is_finite_number(expert.get("mean_activation"))
            ):
                raise ValueError("Inkling2 neuron/head capture v3 mlp_neurons expert aggregates drifted")
            expert_top = expert.get("top_neurons")
            if not isinstance(expert_top, list) or len(expert_top) > MLP_PER_EXPERT_TOP_K:
                raise ValueError("Inkling2 neuron/head capture v3 mlp_neurons expert top list drifted")
            seen_neurons = set()
            previous_top_key = None
            for neuron in expert_top:
                neuron = _require_exact_keys(
                    neuron,
                    _MLP_NEURONS_EXPERT_TOP_KEYS,
                    f"mlp_neurons.per_visit.{visit}.per_expert.{e}.top_neurons",
                )
                neuron_index = neuron.get("neuron_index")
                if not _is_int(neuron_index) or not (0 <= int(neuron_index) < INTERMEDIATE_SIZE):
                    raise ValueError("Inkling2 neuron/head capture v3 mlp_neurons expert top neuron index drifted")
                if int(neuron_index) in seen_neurons:
                    raise ValueError("Inkling2 neuron/head capture v3 mlp_neurons expert top neuron duplicated")
                seen_neurons.add(int(neuron_index))
                if not _is_int(neuron.get("positive_occurrence_count")) or int(
                    neuron["positive_occurrence_count"]
                ) < 0:
                    raise ValueError("Inkling2 neuron/head capture v3 mlp_neurons expert positive count drifted")
                if not _is_finite_number(neuron.get("activation_mean")) or not _is_finite_number(
                    neuron.get("activation_max")
                ):
                    raise ValueError("Inkling2 neuron/head capture v3 mlp_neurons expert activation drifted")
                top_key = (-float(neuron["activation_max"]), int(neuron_index))
                if previous_top_key is not None and top_key < previous_top_key:
                    raise ValueError("Inkling2 neuron/head capture v3 mlp_neurons expert top neurons are not sorted")
                previous_top_key = top_key
def _validate_prohibited_keys(value, path="package"):
    if isinstance(value, Mapping):
        for key, child in value.items():
            if key in _PROHIBITED_KEYS:
                raise ValueError(
                    "Inkling2 neuron/head capture v3 package contains prohibited "
                    f"key {key!r} at {path}"
                )
            _validate_prohibited_keys(child, f"{path}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _validate_prohibited_keys(child, f"{path}[{index}]")


def _is_valid_ofs_stream_receipt(receipt):
    if not isinstance(receipt, Mapping):
        return False
    chain = receipt.get("event_chain_sha256")
    environment_id = receipt.get("environment_id")
    tenant_id = receipt.get("tenant_id")
    if not isinstance(environment_id, str) or not environment_id:
        return False
    if not isinstance(tenant_id, str) or not tenant_id:
        return False
    return (
        receipt.get("schema_version") == OFS_RECEIPT_SCHEMA_VERSION
        and receipt.get("enabled") is True
        and receipt.get("event_type") == OFS_EVENT_TYPE
        and receipt.get("subject")
        == f"ofs.{environment_id}.{tenant_id}.events.{OFS_EVENT_TYPE.lower()}"
        and isinstance(receipt.get("stream_name"), str)
        and receipt["stream_name"].startswith("OFS_")
        and receipt.get("max_queue_size") == OFS_MAX_QUEUE_SIZE
        and receipt.get("backpressure_timeout_seconds")
        == OFS_BACKPRESSURE_TIMEOUT_SECONDS
        and receipt.get("backpressure_policy") == OFS_BACKPRESSURE_POLICY
        and receipt.get("publish_retry_attempts") == OFS_PUBLISH_RETRY_ATTEMPTS
        and receipt.get("require_jetstream_ack") is True
        and receipt.get("expected_event_count") == OFS_EXPECTED_EVENT_COUNT
        and receipt.get("issued_count") == OFS_EXPECTED_EVENT_COUNT
        and receipt.get("published_count") == OFS_EXPECTED_EVENT_COUNT
        and receipt.get("acked_count") == OFS_EXPECTED_EVENT_COUNT
        and receipt.get("failed_count") == 0
        and receipt.get("complete") is True
        and receipt.get("error") is None
        and isinstance(chain, str)
        and len(chain) == 64
        and all(ch in "0123456789abcdef" for ch in chain)
        and isinstance(receipt.get("first_event_id"), str)
        and bool(receipt["first_event_id"])
        and isinstance(receipt.get("last_event_id"), str)
        and bool(receipt["last_event_id"])
    )


def _validate_position_strata_payload(payload, *, row, schedule):
    payload = _require_exact_keys(
        payload, _POSITION_STRATA_KEYS, "position_strata"
    )
    prompt_count = int(row["prompt_count"])
    if payload.get("schema_version") != POSITION_STRATA_SCHEMA_VERSION:
        raise ValueError(
            "Inkling2 position-stratified capture v4 position_strata schema drifted"
        )
    if payload.get("observed_visit_indices") != list(range(FINAL_READOUT_INDEX)):
        raise ValueError(
            "Inkling2 position-stratified capture v4 position_strata visit indices drifted"
        )
    if (
        payload.get("stratum_names") != list(POSITION_STRATUM_NAMES)
        or payload.get("stratum_count") != POSITION_STRATUM_COUNT
        or payload.get("position_bin_count") != POSITION_BIN_COUNT
        or payload.get("early_label_prefix_tokens") != 32
        or payload.get("prompt_count") != prompt_count
    ):
        raise ValueError(
            "Inkling2 position-stratified capture v4 position_strata metadata drifted"
        )
    per_visit = payload.get("per_visit")
    if not isinstance(per_visit, Mapping) or set(per_visit) != {
        str(visit) for visit in range(FINAL_READOUT_INDEX)
    }:
        raise ValueError(
            "Inkling2 position-stratified capture v4 position_strata per_visit keys drifted"
        )
    scalar_pairs = (
        "output_norm",
        "gated_output_norm",
        "gate_sigmoid",
        "sink_logit",
        "q_norm",
        "k_norm",
        "v_norm",
        "active_neuron_count",
        "activation_entropy_nats",
    )
    for visit in range(FINAL_READOUT_INDEX):
        entry = _require_exact_keys(
            per_visit[str(visit)],
            _POSITION_STRATUM_VISIT_KEYS,
            f"position_strata.per_visit.{visit}",
        )
        layer_index, loop_pass = schedule[visit]
        sliding = int(layer_index) not in FULL_ATTENTION_LAYER_IDS
        if (
            entry.get("visit_index") != visit
            or entry.get("layer_index") != int(layer_index)
            or entry.get("loop_pass") != int(loop_pass)
            or entry.get("sliding") is not sliding
            or entry.get("prompt_count") != prompt_count
        ):
            raise ValueError(
                f"Inkling2 position-stratified capture v4 position_strata visit {visit} metadata drifted"
            )
        strata = entry.get("strata")
        if not isinstance(strata, Mapping) or set(strata) != set(POSITION_STRATUM_NAMES):
            raise ValueError(
                "Inkling2 position-stratified capture v4 position_strata strata keys drifted"
            )
        for name in POSITION_STRATUM_NAMES:
            stratum = _require_exact_keys(
                strata[name],
                _POSITION_STRATUM_KEYS,
                f"position_strata.per_visit.{visit}.strata.{name}",
            )
            if (
                stratum.get("stratum_name") != name
                or not _is_int(stratum.get("position_count_total"))
                or int(stratum["position_count_total"]) < 1
                or stratum.get("prompt_count") != prompt_count
                or stratum.get("attention_probe")
                is not (name in ATTENTION_ROW_PROBE_STRATA)
            ):
                raise ValueError(
                    f"Inkling2 position-stratified capture v4 stratum {name} metadata drifted"
                )
            for key in scalar_pairs:
                mean_value = stratum.get(key + "_mean")
                max_value = stratum.get(key + "_max")
                if (
                    not _is_finite_number(mean_value)
                    or not _is_finite_number(max_value)
                    or float(mean_value) > float(max_value) + 1e-9
                ):
                    raise ValueError(
                        f"Inkling2 position-stratified capture v4 stratum {name} {key} bounds drifted"
                    )
                if key != "sink_logit" and (
                    float(mean_value) < 0.0 or float(max_value) < 0.0
                ):
                    raise ValueError(
                        f"Inkling2 position-stratified capture v4 stratum {name} {key} must be non-negative"
                    )
                if key == "gate_sigmoid" and float(max_value) > 1.0 + 1e-9:
                    raise ValueError(
                        f"Inkling2 position-stratified capture v4 stratum {name} gate_sigmoid must be at most one"
                    )
            for key in (
                "head_output_norm_means",
                "head_gated_output_norm_means",
                "head_gate_sigmoid_means",
                "head_contribution_shares",
            ):
                values = stratum.get(key)
                if (
                    not isinstance(values, list)
                    or len(values) != HEAD_COUNT
                    or not all(
                        _is_finite_number(item) and float(item) >= 0.0
                        for item in values
                    )
                ):
                    raise ValueError(
                        f"Inkling2 position-stratified capture v4 stratum {name} {key} drifted"
                    )
            if abs(
                sum(float(item) for item in stratum["head_contribution_shares"])
                - 1.0
            ) > 1e-6:
                raise ValueError(
                    f"Inkling2 position-stratified capture v4 stratum {name} head shares do not sum to one"
                )
            top_heads = stratum.get("top_heads")
            if (
                not isinstance(top_heads, list)
                or len(top_heads) != ATTENTION_ROW_TOP_K
            ):
                raise ValueError(
                    f"Inkling2 position-stratified capture v4 stratum {name} top_heads drifted"
                )
            ranked_heads = sorted(
                range(HEAD_COUNT),
                key=lambda h: (
                    -float(stratum["head_gated_output_norm_means"][h]),
                    h,
                ),
            )[:ATTENTION_ROW_TOP_K]
            for position, item in enumerate(top_heads):
                item = _require_exact_keys(
                    item,
                    _POSITION_STRATUM_TOP_HEAD_KEYS,
                    f"position_strata.{visit}.{name}.top_heads.{position}",
                )
                h = item.get("head_index")
                if not _is_int(h) or not (0 <= int(h) < HEAD_COUNT):
                    raise ValueError(
                        "Inkling2 position-stratified capture v4 top head index drifted"
                    )
                if int(h) != ranked_heads[position]:
                    raise ValueError(
                        "Inkling2 position-stratified capture v4 top head rank drifted"
                    )
                for field, source in (
                    ("output_norm_mean", "head_output_norm_means"),
                    ("gated_output_norm_mean", "head_gated_output_norm_means"),
                    ("gate_sigmoid_mean", "head_gate_sigmoid_means"),
                    ("contribution_share_mean", "head_contribution_shares"),
                ):
                    if not math.isclose(
                        float(item[field]),
                        float(stratum[source][int(h)]),
                        rel_tol=0.0,
                        abs_tol=1e-9,
                    ):
                        raise ValueError(
                            f"Inkling2 position-stratified capture v4 top head {field} drifted"
                        )
            counts = stratum.get("selection_counts")
            if (
                not isinstance(counts, list)
                or len(counts) != ROUTING_NUM_EXPERTS
                or not all(_is_int(item) and int(item) >= 0 for item in counts)
                or sum(int(item) for item in counts)
                != ROUTING_TOP_K * int(stratum["position_count_total"])
                or stratum.get("total_selections") != sum(int(item) for item in counts)
            ):
                raise ValueError(
                    f"Inkling2 position-stratified capture v4 stratum {name} selection_counts drifted"
                )
            unique_count = sum(1 for item in counts if int(item) > 0)
            if stratum.get("unique_expert_count") != unique_count:
                raise ValueError(
                    f"Inkling2 position-stratified capture v4 stratum {name} unique_expert_count drifted"
                )
            expected_max_share = float(max(int(item) for item in counts)) / float(
                int(stratum["position_count_total"])
            )
            if not math.isclose(
                float(stratum.get("max_selection_share", -1.0)),
                expected_max_share,
                rel_tol=0.0,
                abs_tol=1e-9,
            ):
                raise ValueError(
                    f"Inkling2 position-stratified capture v4 stratum {name} max_selection_share drifted"
                )
            top_experts = stratum.get("top_experts")
            if not isinstance(top_experts, list) or len(top_experts) != min(
                ATTENTION_ROW_TOP_K, unique_count
            ):
                raise ValueError(
                    f"Inkling2 position-stratified capture v4 stratum {name} top_experts drifted"
                )
            ranked_experts = sorted(
                (e for e in range(ROUTING_NUM_EXPERTS) if int(counts[e]) > 0),
                key=lambda e: (-int(counts[e]), e),
            )[:ATTENTION_ROW_TOP_K]
            for position, item in enumerate(top_experts):
                item = _require_exact_keys(
                    item,
                    _POSITION_STRATUM_TOP_EXPERT_KEYS,
                    f"position_strata.{visit}.{name}.top_experts.{position}",
                )
                if item.get("expert_index") != ranked_experts[position]:
                    raise ValueError(
                        "Inkling2 position-stratified capture v4 top expert rank drifted"
                    )
                if int(item.get("selection_count", -1)) != int(
                    counts[ranked_experts[position]]
                ):
                    raise ValueError(
                        "Inkling2 position-stratified capture v4 top expert count drifted"
                    )
                if not math.isclose(
                    float(item.get("selection_share", -1.0)),
                    float(counts[ranked_experts[position]])
                    / float(int(stratum["position_count_total"])),
                    rel_tol=0.0,
                    abs_tol=1e-9,
                ):
                    raise ValueError(
                        "Inkling2 position-stratified capture v4 top expert share drifted"
                    )
                if not _is_finite_number(item.get("mean_router_weight")) or not _is_finite_number(
                    item.get("mean_effective_weight")
                ):
                    raise ValueError(
                        "Inkling2 position-stratified capture v4 top expert weights are not finite"
                    )
            top_neurons = stratum.get("top_neurons")
            if not isinstance(top_neurons, list) or len(top_neurons) > ATTENTION_ROW_TOP_K:
                raise ValueError(
                    f"Inkling2 position-stratified capture v4 stratum {name} top_neurons drifted"
                )
            previous_neuron_key = None
            seen_neurons = set()
            for item in top_neurons:
                item = _require_exact_keys(
                    item,
                    _POSITION_STRATUM_TOP_NEURON_KEYS,
                    f"position_strata.{visit}.{name}.top_neurons",
                )
                pair = (int(item.get("expert_index", -1)), int(item.get("neuron_index", -1)))
                if (
                    not (0 <= pair[0] < ROUTING_NUM_EXPERTS)
                    or not (0 <= pair[1] < INTERMEDIATE_SIZE)
                    or pair in seen_neurons
                    or not _is_finite_number(item.get("activation_mean"))
                    or not _is_finite_number(item.get("activation_max"))
                    or float(item["activation_max"]) < 0.0
                    or not _is_int(item.get("positive_occurrence_count"))
                    or int(item["positive_occurrence_count"]) < 0
                ):
                    raise ValueError(
                        "Inkling2 position-stratified capture v4 top neuron is invalid"
                    )
                seen_neurons.add(pair)
                neuron_key = (-float(item["activation_max"]), pair[0], pair[1])
                if previous_neuron_key is not None and neuron_key < previous_neuron_key:
                    raise ValueError(
                        "Inkling2 position-stratified capture v4 top neurons are not sorted"
                    )
                previous_neuron_key = neuron_key
            if name in ATTENTION_ROW_PROBE_STRATA:
                measured_heads = stratum.get("attention_row_measured_head_count")
                abstained = stratum.get("attention_row_abstained_head_indices")
                passed = stratum.get("attention_row_measured_prompt_head_count")
                failed = stratum.get("attention_row_abstained_prompt_head_count")
                max_difference = stratum.get(
                    "attention_row_equivalence_max_absolute_difference"
                )
                if (
                    not _is_int(measured_heads)
                    or not (0 <= int(measured_heads) <= HEAD_COUNT)
                    or not isinstance(abstained, list)
                    or len(abstained) != HEAD_COUNT - int(measured_heads)
                    or sorted(abstained) != list(abstained)
                    or len(set(abstained)) != len(abstained)
                    or any(
                        not _is_int(item) or not (0 <= int(item) < HEAD_COUNT)
                        for item in abstained
                    )
                    or not _is_int(passed)
                    or not _is_int(failed)
                    or int(passed) < 0
                    or int(failed) < 0
                    or int(passed) + int(failed) != prompt_count * HEAD_COUNT
                    or not _is_finite_number(max_difference)
                    or float(max_difference) < 0.0
                ):
                    raise ValueError(
                        f"Inkling2 position-stratified capture v4 probe stratum {name} attention row summary drifted"
                    )
            else:
                if (
                    stratum.get("attention_row_measured_head_count") != 0
                    or stratum.get("attention_row_abstained_head_indices") != []
                    or stratum.get("attention_row_measured_prompt_head_count") != 0
                    or stratum.get("attention_row_abstained_prompt_head_count") != 0
                    or stratum.get("attention_row_equivalence_max_absolute_difference")
                    is not None
                ):
                    raise ValueError(
                        f"Inkling2 position-stratified capture v4 bin stratum {name} must not carry attention-row stats"
                    )


def validate_capture_package_v4(
    *,
    package_dir: Path,
    protocol_path: Path | None = None,
    repo_root: Path,
) -> dict[str, Any]:
    """Validate the exact four-file aggregate-only v3 neuron/head package."""
    repo_root = Path(repo_root).resolve()
    package_dir = Path(package_dir).resolve()
    if not package_dir.is_dir():
        raise ValueError(
            f"Inkling2 neuron/head capture v3 package missing: {package_dir}"
        )
    if any(path.is_symlink() for path in package_dir.rglob("*")):
        raise ValueError("Inkling2 neuron/head capture v3 package contains symlinks")
    observed_files = {
        path.relative_to(package_dir).as_posix()
        for path in package_dir.rglob("*")
        if path.is_file()
    }
    if observed_files != set(PACKAGE_ROLES.values()):
        raise ValueError(
            "Inkling2 neuron/head capture v3 package file set is not exact"
        )

    resolved_protocol_path = _resolve_protocol_path(protocol_path, repo_root)
    protocol = load_json(resolved_protocol_path)
    validate_capture_protocol_v4(protocol, repo_root=repo_root)

    manifest = load_json(package_dir / PACKAGE_ROLES["manifest"])
    manifest = _require_exact_keys(manifest, _MANIFEST_KEYS, "manifest")
    expected_measured_plus_abstained = (
        OPENED_GROUP_COUNT * STATE_TAP_VISIT_COUNT_PER_GROUP
    )
    expected_not_applicable = OPENED_GROUP_COUNT * NOT_APPLICABLE_PER_GROUP
    expected_attention_head_observations = (
        OPENED_GROUP_COUNT * FINAL_READOUT_INDEX * HEAD_COUNT
    )
    expected_expert_contribution_observations = (
        OPENED_GROUP_COUNT * FINAL_READOUT_INDEX * ROUTING_NUM_EXPERTS
    )
    expected_mlp_neuron_visits = OPENED_GROUP_COUNT * FINAL_READOUT_INDEX
    expected_aggregate_observations = (
        OPENED_GROUP_COUNT * AGGREGATE_OBSERVATION_COUNT_PER_GROUP
    )
    expected_routing_observations = PROMPT_COUNT * ROUTING_VISIT_COUNT_PER_GROUP
    if (
        manifest.get("schema_version") != MANIFEST_SCHEMA_VERSION
        or not _is_non_empty_string(manifest.get("package_id"))
        or manifest.get("one_shot_run_id") != protocol["reserved_run_id"]
        or manifest.get("protocol_id") != protocol["protocol_id"]
        or manifest.get("protocol_canonical_sha256") != PROTOCOL_CANONICAL_SHA256
        or manifest.get("record_count") != OPENED_GROUP_COUNT
        or manifest.get("visit_state_count") != VISIT_STATE_COUNT
        or manifest.get("state_tap_ids") != list(STATE_TAP_IDS)
        or manifest.get("aggregate_tap_ids") != list(AGGREGATE_TAP_IDS)
        or manifest.get("tap_ids") != list(TAP_IDS)
        or manifest.get("state_tap_visit_count_per_group")
        != STATE_TAP_VISIT_COUNT_PER_GROUP
        or manifest.get("aggregate_tap_visit_count_per_group")
        != AGGREGATE_TAP_VISIT_COUNT_PER_GROUP
        or manifest.get("tap_visit_count_per_group") != TAP_VISIT_COUNT_PER_GROUP
        or not _is_int(manifest.get("measured_vector_count"))
        or int(manifest.get("measured_vector_count")) < 0
        or not _is_int(manifest.get("abstained_vector_count"))
        or int(manifest.get("abstained_vector_count")) < 0
        or int(manifest.get("measured_vector_count"))
        + int(manifest.get("abstained_vector_count"))
        != expected_measured_plus_abstained
        or not _is_int(manifest.get("not_applicable_count"))
        or int(manifest.get("not_applicable_count")) != expected_not_applicable
        or manifest.get("routing_visit_count_per_group")
        != ROUTING_VISIT_COUNT_PER_GROUP
        or manifest.get("routing_observation_count")
        != expected_routing_observations
        or manifest.get("aggregate_observation_count")
        != expected_aggregate_observations
        or manifest.get("attention_head_observation_count")
        != expected_attention_head_observations
        or not _is_int(
            manifest.get("attention_row_measured_head_observation_count")
        )
        or int(manifest.get("attention_row_measured_head_observation_count")) < 0
        or not _is_int(
            manifest.get("attention_row_abstained_head_observation_count")
        )
        or int(manifest.get("attention_row_abstained_head_observation_count"))
        < 0
        or int(manifest.get("attention_row_measured_head_observation_count"))
        + int(manifest.get("attention_row_abstained_head_observation_count"))
        != expected_attention_head_observations
        or manifest.get("expert_contribution_observation_count")
        != expected_expert_contribution_observations
        or manifest.get("mlp_neuron_visit_count") != expected_mlp_neuron_visits
        or manifest.get("mlp_neuron_expert_observation_count")
        != expected_expert_contribution_observations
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
            "Inkling2 neuron/head capture v3 manifest boundary drifted"
        )
    _expected_position_rows = OPENED_GROUP_COUNT * POSITION_STRATUM_ROWS_PER_GROUP
    _expected_probe_rows = OPENED_GROUP_COUNT * ATTENTION_ROW_PROBE_OBSERVATIONS_PER_GROUP
    _expected_probe_head_slots = (
        OPENED_GROUP_COUNT
        * FINAL_READOUT_INDEX
        * len(ATTENTION_ROW_PROBE_STRATA)
        * HEAD_COUNT
    )
    if (
        manifest.get("observer_frame_id") != OBSERVER_FRAME_ID
        or manifest.get("position_stratum_observation_count") != _expected_position_rows
        or manifest.get("attention_row_probe_observation_count") != _expected_probe_rows
        or not _is_int(manifest.get("attention_row_probe_measured_head_observation_count"))
        or not _is_int(manifest.get("attention_row_probe_abstained_head_observation_count"))
        or int(manifest.get("attention_row_probe_measured_head_observation_count")) < 0
        or int(manifest.get("attention_row_probe_abstained_head_observation_count")) < 0
        or int(manifest.get("attention_row_probe_measured_head_observation_count"))
        + int(manifest.get("attention_row_probe_abstained_head_observation_count"))
        != _expected_probe_head_slots
        or not _is_valid_ofs_stream_receipt(manifest.get("ofs_stream_receipt"))
    ):
        raise ValueError(
            "Inkling2 position-stratified capture v4 manifest extension drifted"
        )
    if manifest.get("artifacts") != _artifact_hashes(package_dir):
        raise ValueError(
            "Inkling2 neuron/head capture v3 artifact binding failed"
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
        or plan.get("protocol_canonical_sha256") != PROTOCOL_CANONICAL_SHA256
        or plan.get("protocol_file_sha256") != PROTOCOL_FILE_SHA256
        or plan.get("model_id") != observer.MODEL_ID
        or not _is_non_empty_string(plan.get("model_directory_outside_git"))
        or not _is_non_empty_string(plan.get("host"))
        or not _is_non_empty_string(plan.get("platform"))
        or not _is_non_empty_string(plan.get("python"))
        or plan.get("prompt_family_binding")
        != protocol.get("prompt_family_binding")
        or plan.get("state_tap_ids") != list(STATE_TAP_IDS)
        or plan.get("aggregate_tap_ids") != list(AGGREGATE_TAP_IDS)
        or plan.get("tap_ids") != list(TAP_IDS)
        or plan.get("capture_visits")
        != list(range(0, FINAL_READOUT_INDEX + 1))
        or plan.get("visit_state_count") != VISIT_STATE_COUNT
        or plan.get("vector_status_enum") != list(VECTOR_STATUS_ENUM)
        or plan.get("degenerate_visit_policy") != DEGENERATE_VISIT_POLICY
        or plan.get("identical_prelude_visit_indices")
        != list(IDENTICAL_PRELUDE_VISIT_INDICES)
        or plan.get("attention_row_equivalence_atol")
        != ATTENTION_ROW_EQUIVALENCE_ATOL
        or plan_determinism.get("checked") is not True
        or plan_determinism.get("tap_ids") != list(TAP_IDS)
        or plan_determinism.get("tap_visit_count")
        != DETERMINISM_TAP_VISIT_COUNT
        or plan_determinism.get("max_absolute_difference") != 0.0
        or plan_determinism.get("routing_identical") is not True
        or plan_determinism.get("expert_route_weights_identical") is not True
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
        or plan_timings.get("routing_observation_count")
        != manifest.get("routing_observation_count")
        or plan_timings.get("aggregate_observation_count")
        != manifest.get("aggregate_observation_count")
        or plan_timings.get("attention_head_observation_count")
        != manifest.get("attention_head_observation_count")
        or plan_timings.get("attention_row_measured_head_observation_count")
        != manifest.get("attention_row_measured_head_observation_count")
        or plan_timings.get("attention_row_abstained_head_observation_count")
        != manifest.get("attention_row_abstained_head_observation_count")
        or plan_timings.get("expert_contribution_observation_count")
        != manifest.get("expert_contribution_observation_count")
        or plan_timings.get("mlp_neuron_visit_count")
        != manifest.get("mlp_neuron_visit_count")
        or plan_timings.get("mlp_neuron_expert_observation_count")
        != manifest.get("mlp_neuron_expert_observation_count")
        or plan.get("raw_payloads_persisted") is not False
        or plan.get("prompt_text_persisted") is not False
        or plan.get("hidden_states_persisted") is not False
        or plan.get("logits_persisted") is not False
    ):
        raise ValueError("Inkling2 neuron/head capture v3 plan boundary drifted")
    if (
        plan.get("observer_frame_id") != OBSERVER_FRAME_ID
        or plan.get("ofs_stream_receipt") != manifest.get("ofs_stream_receipt")
        or not _is_valid_ofs_stream_receipt(plan.get("ofs_stream_receipt"))
    ):
        raise ValueError(
            "Inkling2 position-stratified capture v4 plan extension drifted"
        )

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
        or int(summary.get("min_prompt_token_count")) <= SLIDING_WINDOW_SIZE
        or not _is_int(summary.get("max_prompt_token_count"))
        or int(summary.get("max_prompt_token_count"))
        < int(summary.get("min_prompt_token_count"))
        or summary.get("sliding_window_size") != SLIDING_WINDOW_SIZE
        or summary.get("all_prompts_exceed_sliding_window") is not True
        or summary.get("state_tap_ids") != list(STATE_TAP_IDS)
        or summary.get("aggregate_tap_ids") != list(AGGREGATE_TAP_IDS)
        or summary.get("tap_ids") != list(TAP_IDS)
        or summary.get("state_tap_visit_count_per_group")
        != STATE_TAP_VISIT_COUNT_PER_GROUP
        or summary.get("aggregate_tap_visit_count_per_group")
        != AGGREGATE_TAP_VISIT_COUNT_PER_GROUP
        or summary.get("tap_visit_count_per_group") != TAP_VISIT_COUNT_PER_GROUP
        or not _is_int(summary.get("measured_vector_count"))
        or int(summary.get("measured_vector_count")) < 0
        or not _is_int(summary.get("abstained_vector_count"))
        or int(summary.get("abstained_vector_count")) < 0
        or not _is_int(summary.get("not_applicable_count"))
        or int(summary.get("not_applicable_count")) < 0
        or int(summary.get("measured_vector_count"))
        + int(summary.get("abstained_vector_count"))
        != expected_measured_plus_abstained
        or int(summary.get("not_applicable_count"))
        != expected_not_applicable
        or not isinstance(summary_status_counts, Mapping)
        or not summary_status_counts
        or not all(
            key in VECTOR_STATUS_ENUM and _is_int(value) and int(value) > 0
            for key, value in summary_status_counts.items()
        )
        or sum(int(value) for value in summary_status_counts.values())
        != OPENED_GROUP_COUNT * len(STATE_TAP_IDS) * VISIT_STATE_COUNT
        or summary.get("routing_visit_count_per_group")
        != ROUTING_VISIT_COUNT_PER_GROUP
        or summary.get("routing_observation_count")
        != expected_routing_observations
        or summary.get("aggregate_observation_count")
        != expected_aggregate_observations
        or summary.get("attention_head_observation_count")
        != expected_attention_head_observations
        or summary.get("attention_row_measured_head_observation_count")
        != manifest.get("attention_row_measured_head_observation_count")
        or summary.get("attention_row_abstained_head_observation_count")
        != manifest.get("attention_row_abstained_head_observation_count")
        or summary.get("expert_contribution_observation_count")
        != expected_expert_contribution_observations
        or summary.get("mlp_neuron_visit_count") != expected_mlp_neuron_visits
        or summary.get("mlp_neuron_expert_observation_count")
        != expected_expert_contribution_observations
        or summary.get("attention_row_equivalence_atol")
        != ATTENTION_ROW_EQUIVALENCE_ATOL
        or summary.get("capture_complete") is not True
        or summary.get("authorization_consumed") is not True
        or summary.get("replication_opened") is not False
        or summary.get("retry_under_same_protocol_authorized") is not False
        or summary.get("analysis_performed") is not False
        or summary.get("atlas_admission_established") is not False
        or summary.get("scientific_claim_ready") is not False
        or summary.get("evidence_stage") != "E1"
        or summary.get("claim_classification") != CAPTURE_CLAIM_CLASSIFICATION
    ):
        raise ValueError("Inkling2 neuron/head capture v3 summary boundary drifted")
    if (
        summary.get("observer_frame_id") != OBSERVER_FRAME_ID
        or summary.get("position_stratum_observation_count")
        != manifest.get("position_stratum_observation_count")
        or summary.get("attention_row_probe_observation_count")
        != manifest.get("attention_row_probe_observation_count")
        or summary.get("attention_row_probe_measured_head_observation_count")
        != manifest.get("attention_row_probe_measured_head_observation_count")
        or summary.get("attention_row_probe_abstained_head_observation_count")
        != manifest.get("attention_row_probe_abstained_head_observation_count")
        or summary.get("ofs_stream_receipt") != manifest.get("ofs_stream_receipt")
    ):
        raise ValueError(
            "Inkling2 position-stratified capture v4 summary extension drifted"
        )

    vector_lines = [
        line
        for line in (package_dir / PACKAGE_ROLES["visit_vectors"])
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    if len(vector_lines) != OPENED_GROUP_COUNT:
        raise ValueError("Inkling2 neuron/head capture v3 vector roster drifted")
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
    aggregate_observation_total = 0
    attention_head_observation_total = 0
    attention_row_measured_total = 0
    attention_row_abstained_total = 0
    expert_contribution_observation_total = 0
    mlp_neuron_visit_total = 0
    mlp_neuron_expert_observation_total = 0
    position_stratum_observation_total = 0
    attention_row_probe_observation_total = 0
    attention_row_probe_measured_total = 0
    attention_row_probe_abstained_total = 0

    for line in vector_lines:
        row = json.loads(line)
        if not isinstance(row, Mapping):
            raise ValueError(
                "Inkling2 neuron/head capture v3 vector row must be an object"
            )
        _validate_prohibited_keys(row, path="row")
        row = _require_exact_keys(row, _ROW_KEYS, "row")
        if row.get("schema_version") != VISIT_VECTORS_SCHEMA_VERSION:
            raise ValueError(
                "Inkling2 neuron/head capture v3 vector schema drifted"
            )
        group_id = row.get("group_id")
        if not _is_non_empty_string(group_id) or group_id in group_ids:
            raise ValueError(
                "Inkling2 neuron/head capture v3 group_id invalid or duplicate"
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
                    f"Inkling2 neuron/head capture v3 row {field} invalid"
                )
        if not isinstance(row.get("is_negative_control"), bool):
            raise ValueError(
                "Inkling2 neuron/head capture v3 is_negative_control must be bool"
            )
        prompt_count = row.get("prompt_count")
        unit_count = row.get("unit_count")
        if not _is_int(prompt_count) or int(prompt_count) < 1:
            raise ValueError(
                "Inkling2 neuron/head capture v3 prompt_count must be a positive int"
            )
        if not _is_int(unit_count) or int(unit_count) < observer.MIN_DISTANCE_UNITS:
            raise ValueError(
                "Inkling2 neuron/head capture v3 unit_count must be a valid int"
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
                "Inkling2 neuron/head capture v3 prompt_token_counts must have one value per prompt, each above the sliding window"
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
                "Inkling2 neuron/head capture v3 prompt token counts drifted"
            )
        if not _is_int(row.get("pair_count")) or int(row.get("pair_count")) < 0:
            raise ValueError(
                "Inkling2 neuron/head capture v3 pair_count must be a nonnegative int"
            )

        taps = row.get("taps")
        if not isinstance(taps, Mapping) or set(taps) != set(STATE_TAP_IDS):
            raise ValueError(
                "Inkling2 neuron/head capture v3 state taps drifted"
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
                "Inkling2 neuron/head capture v3 row counts drifted"
            )
        if row_measured + row_abstained != STATE_TAP_VISIT_COUNT_PER_GROUP:
            raise ValueError(
                "Inkling2 neuron/head capture v3 measured and abstained counts drifted"
            )
        if row_not_applicable != NOT_APPLICABLE_PER_GROUP:
            raise ValueError(
                "Inkling2 neuron/head capture v3 not-applicable count drifted"
            )
        _validate_routing_payload(row=row, schedule=schedule)
        _validate_attention_heads_payload(
            row.get("attention_heads"), row=row, schedule=schedule
        )
        _validate_expert_contribution_payload(
            row.get("expert_contribution"), row=row, schedule=schedule
        )
        _validate_attention_rows_payload(
            row.get("attention_rows"), row=row, schedule=schedule
        )
        _validate_mlp_neurons_payload(
            row.get("mlp_neurons"), row=row, schedule=schedule
        )
        if (
            row.get("aggregate_observation_count")
            != AGGREGATE_OBSERVATION_COUNT_PER_GROUP
            or row.get("attention_head_observation_count")
            != FINAL_READOUT_INDEX * HEAD_COUNT
            or not _is_int(
                row.get("attention_row_measured_head_observation_count")
            )
            or not _is_int(
                row.get("attention_row_abstained_head_observation_count")
            )
            or int(row.get("attention_row_measured_head_observation_count")) < 0
            or int(row.get("attention_row_abstained_head_observation_count"))
            < 0
            or int(row.get("attention_row_measured_head_observation_count"))
            + int(row.get("attention_row_abstained_head_observation_count"))
            != FINAL_READOUT_INDEX * HEAD_COUNT
            or row.get("expert_contribution_observation_count")
            != FINAL_READOUT_INDEX * ROUTING_NUM_EXPERTS
            or row.get("mlp_neuron_visit_count") != FINAL_READOUT_INDEX
            or row.get("mlp_neuron_expert_observation_count")
            != FINAL_READOUT_INDEX * ROUTING_NUM_EXPERTS
        ):
            raise ValueError(
                "Inkling2 neuron/head capture v3 row aggregate counts drifted"
            )
        _validate_position_strata_payload(
            row.get("position_strata"), row=row, schedule=schedule
        )
        if (
            row.get("position_stratum_observation_count")
            != POSITION_STRATUM_ROWS_PER_GROUP
            or row.get("attention_row_probe_observation_count")
            != ATTENTION_ROW_PROBE_OBSERVATIONS_PER_GROUP
            or not _is_int(row.get("attention_row_probe_measured_head_observation_count"))
            or not _is_int(row.get("attention_row_probe_abstained_head_observation_count"))
            or int(row.get("attention_row_probe_measured_head_observation_count")) < 0
            or int(row.get("attention_row_probe_abstained_head_observation_count")) < 0
            or int(row.get("attention_row_probe_measured_head_observation_count"))
            + int(row.get("attention_row_probe_abstained_head_observation_count"))
            != FINAL_READOUT_INDEX
            * len(ATTENTION_ROW_PROBE_STRATA)
            * HEAD_COUNT
        ):
            raise ValueError(
                "Inkling2 position-stratified capture v4 row position counts drifted"
            )
        position_stratum_observation_total += int(
            row["position_stratum_observation_count"]
        )
        attention_row_probe_observation_total += int(
            row["attention_row_probe_observation_count"]
        )
        attention_row_probe_measured_total += int(
            row["attention_row_probe_measured_head_observation_count"]
        )
        attention_row_probe_abstained_total += int(
            row["attention_row_probe_abstained_head_observation_count"]
        )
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
        aggregate_observation_total += int(row["aggregate_observation_count"])
        attention_head_observation_total += int(
            row["attention_head_observation_count"]
        )
        attention_row_measured_total += int(
            row["attention_row_measured_head_observation_count"]
        )
        attention_row_abstained_total += int(
            row["attention_row_abstained_head_observation_count"]
        )
        expert_contribution_observation_total += int(
            row["expert_contribution_observation_count"]
        )
        mlp_neuron_visit_total += int(row["mlp_neuron_visit_count"])
        mlp_neuron_expert_observation_total += int(
            row["mlp_neuron_expert_observation_count"]
        )

    observed_status_counts = {
        status: int(recomputed_status_counts[status])
        for status in VECTOR_STATUS_ENUM
        if recomputed_status_counts[status] > 0
    }
    if prompt_total != PROMPT_COUNT:
        raise ValueError(
            "Inkling2 neuron/head capture v3 prompt total drifted"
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
        or summary.get("aggregate_observation_count")
        != aggregate_observation_total
        or summary.get("attention_head_observation_count")
        != attention_head_observation_total
        or summary.get("attention_row_measured_head_observation_count")
        != attention_row_measured_total
        or summary.get("attention_row_abstained_head_observation_count")
        != attention_row_abstained_total
        or summary.get("expert_contribution_observation_count")
        != expert_contribution_observation_total
        or summary.get("mlp_neuron_visit_count") != mlp_neuron_visit_total
        or summary.get("mlp_neuron_expert_observation_count")
        != mlp_neuron_expert_observation_total
    ):
        raise ValueError(
            "Inkling2 neuron/head capture v3 summary totals do not match the vector rows"
        )
    if (
        manifest.get("measured_vector_count") != measured_total
        or manifest.get("abstained_vector_count") != abstained_total
        or manifest.get("not_applicable_count") != not_applicable_total
        or manifest.get("routing_observation_count") != routing_total
        or manifest.get("aggregate_observation_count")
        != aggregate_observation_total
        or manifest.get("attention_head_observation_count")
        != attention_head_observation_total
        or manifest.get("attention_row_measured_head_observation_count")
        != attention_row_measured_total
        or manifest.get("attention_row_abstained_head_observation_count")
        != attention_row_abstained_total
        or manifest.get("expert_contribution_observation_count")
        != expert_contribution_observation_total
        or manifest.get("mlp_neuron_visit_count") != mlp_neuron_visit_total
        or manifest.get("mlp_neuron_expert_observation_count")
        != mlp_neuron_expert_observation_total
    ):
        raise ValueError(
            "Inkling2 neuron/head capture v3 manifest totals do not match the vector rows"
        )
    if (
        plan_timings.get("prompt_count") != prompt_total
        or plan_timings.get("active_token_count") != active_token_total
        or plan_timings.get("measured_vector_count") != measured_total
        or plan_timings.get("abstained_vector_count") != abstained_total
        or plan_timings.get("not_applicable_count") != not_applicable_total
        or plan_timings.get("routing_observation_count") != routing_total
        or plan_timings.get("aggregate_observation_count")
        != aggregate_observation_total
        or plan_timings.get("attention_head_observation_count")
        != attention_head_observation_total
        or plan_timings.get("attention_row_measured_head_observation_count")
        != attention_row_measured_total
        or plan_timings.get("attention_row_abstained_head_observation_count")
        != attention_row_abstained_total
        or plan_timings.get("expert_contribution_observation_count")
        != expert_contribution_observation_total
        or plan_timings.get("mlp_neuron_visit_count") != mlp_neuron_visit_total
        or plan_timings.get("mlp_neuron_expert_observation_count")
        != mlp_neuron_expert_observation_total
    ):
        raise ValueError(
            "Inkling2 neuron/head capture v3 plan totals do not match the vector rows"
        )
    if (
        position_stratum_observation_total
        != summary.get("position_stratum_observation_count")
        or attention_row_probe_observation_total
        != summary.get("attention_row_probe_observation_count")
        or attention_row_probe_measured_total
        != summary.get("attention_row_probe_measured_head_observation_count")
        or attention_row_probe_abstained_total
        != summary.get("attention_row_probe_abstained_head_observation_count")
    ):
        raise ValueError(
            "Inkling2 position-stratified capture v4 position totals do not match the vector rows"
        )
    if min_token_count is None or max_token_count is None:
        raise ValueError(
            "Inkling2 neuron/head capture v3 prompt token counts missing"
        )
    _validate_prohibited_keys(plan, path="plan")
    _validate_prohibited_keys(summary, path="summary")
    _validate_prohibited_keys(manifest, path="manifest")

    return {
        "schema_version": VALIDATION_SCHEMA_VERSION,
        "valid": True,
        "errors": [],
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
        "state_tap_ids": list(STATE_TAP_IDS),
        "aggregate_tap_ids": list(AGGREGATE_TAP_IDS),
        "tap_ids": list(TAP_IDS),
        "state_tap_visit_count_per_group": STATE_TAP_VISIT_COUNT_PER_GROUP,
        "aggregate_tap_visit_count_per_group": AGGREGATE_TAP_VISIT_COUNT_PER_GROUP,
        "tap_visit_count_per_group": TAP_VISIT_COUNT_PER_GROUP,
        "measured_vector_count": int(measured_total),
        "abstained_vector_count": int(abstained_total),
        "not_applicable_count": int(not_applicable_total),
        "vector_status_counts": observed_status_counts,
        "routing_visit_count_per_group": ROUTING_VISIT_COUNT_PER_GROUP,
        "routing_observation_count": int(routing_total),
        "aggregate_observation_count": int(aggregate_observation_total),
        "attention_head_observation_count": int(
            attention_head_observation_total
        ),
        "attention_row_measured_head_observation_count": int(
            attention_row_measured_total
        ),
        "attention_row_abstained_head_observation_count": int(
            attention_row_abstained_total
        ),
        "expert_contribution_observation_count": int(
            expert_contribution_observation_total
        ),
        "mlp_neuron_visit_count": int(mlp_neuron_visit_total),
        "mlp_neuron_expert_observation_count": int(
            mlp_neuron_expert_observation_total
        ),
        "attention_row_equivalence_atol": ATTENTION_ROW_EQUIVALENCE_ATOL,
        "observer_frame_id": OBSERVER_FRAME_ID,
        "position_stratum_observation_count": int(position_stratum_observation_total),
        "attention_row_probe_observation_count": int(attention_row_probe_observation_total),
        "attention_row_probe_measured_head_observation_count": int(attention_row_probe_measured_total),
        "attention_row_probe_abstained_head_observation_count": int(attention_row_probe_abstained_total),
        "ofs_stream_expected_event_count": OFS_EXPECTED_EVENT_COUNT,
        "ofs_stream_acked_count": int(manifest["ofs_stream_receipt"]["acked_count"]),
        "ofs_stream_event_chain_sha256": str(manifest["ofs_stream_receipt"]["event_chain_sha256"]),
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


def load_inkling2_module_tap_package_v4(
    package_dir: Path,
    *,
    repo_root: Path,
    protocol_path: Path | None = None,
) -> dict[str, Any]:
    """Validate an exact v3 neuron/head package and return its ingestion dict."""
    resolved_dir = Path(package_dir).resolve()
    validation = validate_capture_package_v4(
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
def _max_abs_difference(first, second, state_converter, label):
    first_array = _as_float32_state(first, state_converter)
    second_array = _as_float32_state(second, state_converter)
    if first_array.shape != second_array.shape:
        raise ValueError(
            "Inkling2 neuron/head capture v3 determinism check shape drifted at "
            + label
        )
    difference = float(np.max(np.abs(first_array - second_array)))
    if not np.isfinite(difference):
        raise ValueError(
            "Inkling2 neuron/head capture v3 determinism check produced a "
            f"non-finite difference at {label}"
        )
    return difference


def _determinism_check_v4(
    session,
    text_model_call,
    processor,
    prompt_text,
    *,
    input_converter,
    state_converter,
):
    token_ids = tokenize_prompt(processor, prompt_text)
    first = session.run_forward(text_model_call, input_converter(token_ids))
    second = session.run_forward(text_model_call, input_converter(token_ids))
    max_difference = 0.0
    routing_identical = True
    expert_route_weights_identical = True
    compared = 0
    for visit in range(0, FINAL_READOUT_INDEX + 1):
        first_entry = first.get(visit)
        second_entry = second.get(visit)
        if not isinstance(first_entry, Mapping) or not isinstance(
            second_entry, Mapping
        ):
            raise ValueError(
                "Inkling2 neuron/head capture v3 determinism check missing visit "
                + str(visit)
            )
        for tap in STATE_TAP_IDS:
            first_state = first_entry.get(tap)
            second_state = second_entry.get(tap)
            if first_state is None and second_state is None:
                continue
            if first_state is None or second_state is None:
                raise ValueError(
                    "Inkling2 neuron/head capture v3 determinism check tap "
                    "presence drifted"
                )
            difference = _max_abs_difference(
                first_state,
                second_state,
                state_converter,
                f"visit {visit} tap {tap}",
            )
            max_difference = max(max_difference, difference)
            compared += 1
        first_route = first_entry.get(ROUTING_TAP_ID)
        second_route = second_entry.get(ROUTING_TAP_ID)
        if first_route is None and second_route is None:
            if visit < FINAL_READOUT_INDEX:
                raise ValueError(
                    "Inkling2 neuron/head capture v3 determinism check missing "
                    "MoE routing at visit " + str(visit)
                )
            continue
        if first_route is None or second_route is None:
            raise ValueError(
                "Inkling2 neuron/head capture v3 determinism check routing "
                "presence drifted"
            )
        first_indices, first_weights = _validate_routing_observation(
            first_route, context=f"determinism visit {visit}"
        )
        second_indices, second_weights = _validate_routing_observation(
            second_route, context=f"determinism visit {visit}"
        )
        if first_indices != second_indices or first_weights != second_weights:
            routing_identical = False
        compared += 1

        first_pre = first_entry.get(ATTENTION_PROJECT_TAP_ID)
        second_pre = second_entry.get(ATTENTION_PROJECT_TAP_ID)
        first_out = first_entry.get(ATTENTION_OUTPUT_TAP_ID)
        second_out = second_entry.get(ATTENTION_OUTPUT_TAP_ID)
        if not all(
            isinstance(item, Mapping)
            for item in (first_pre, second_pre, first_out, second_out)
        ):
            raise ValueError(
                "Inkling2 neuron/head capture v3 determinism check attention "
                "observation missing at visit " + str(visit)
            )
        for key in ("q", "k", "v", "rel", "gate", "sink"):
            difference = _max_abs_difference(
                first_pre.get(key),
                second_pre.get(key),
                state_converter,
                f"visit {visit} attention_pre.{key}",
            )
            max_difference = max(max_difference, difference)
        for key in ("out", "gate"):
            difference = _max_abs_difference(
                first_out.get(key),
                second_out.get(key),
                state_converter,
                f"visit {visit} attention_output.{key}",
            )
            max_difference = max(max_difference, difference)
        compared += 1  # attention_heads
        compared += 1  # attention_rows (deterministic function of the attention tensors above)

        difference = _max_abs_difference(
            first_entry.get(EXPERT_ROUTE_OUTPUTS_TAP_ID),
            second_entry.get(EXPERT_ROUTE_OUTPUTS_TAP_ID),
            state_converter,
            f"visit {visit} expert_route_outputs",
        )
        max_difference = max(max_difference, difference)
        first_effective = first_entry.get(EXPERT_ROUTE_WEIGHTS_TAP_ID)
        second_effective = second_entry.get(EXPERT_ROUTE_WEIGHTS_TAP_ID)
        if first_effective != second_effective:
            expert_route_weights_identical = False
        compared += 1  # expert_contribution

        difference = _max_abs_difference(
            first_entry.get(MLP_ACTIVATION_ROWS_TAP_ID),
            second_entry.get(MLP_ACTIVATION_ROWS_TAP_ID),
            state_converter,
            f"visit {visit} mlp_activation_rows",
        )
        max_difference = max(max_difference, difference)
        compared += 1  # mlp_neurons

        difference = _nested_max_absolute_difference(
            first_entry.get("position_strata"),
            second_entry.get("position_strata"),
            label=f"visit {visit} position_strata",
        )
        max_difference = max(max_difference, difference)
        first_probes = first_entry.get(ATTENTION_PROBE_STATES_TAP_ID)
        second_probes = second_entry.get(ATTENTION_PROBE_STATES_TAP_ID)
        if not isinstance(first_probes, Mapping) or not isinstance(second_probes, Mapping):
            raise ValueError(
                "Inkling2 position-stratified capture v4 determinism check missing "
                "attention_probe_states at visit " + str(visit)
            )
        for probe_name in ATTENTION_ROW_PROBE_STRATA:
            first_probe = first_probes.get(probe_name)
            second_probe = second_probes.get(probe_name)
            if not isinstance(first_probe, Mapping) or not isinstance(second_probe, Mapping):
                raise ValueError(
                    f"Inkling2 position-stratified capture v4 determinism check missing probe {probe_name}"
                )
            for key in ("q", "rel", "sink", "out"):
                difference = _max_abs_difference(
                    first_probe.get(key),
                    second_probe.get(key),
                    state_converter,
                    f"visit {visit} probe {probe_name}.{key}",
                )
                max_difference = max(max_difference, difference)
        compared += 1  # position_strata

    if compared != DETERMINISM_TAP_VISIT_COUNT:
        raise ValueError(
            "Inkling2 neuron/head capture v3 determinism check tap visit count "
            f"drifted: expected {DETERMINISM_TAP_VISIT_COUNT}, observed {compared}"
        )
    return {
        "checked": True,
        "tap_ids": list(TAP_IDS),
        "tap_visit_count": int(compared),
        "max_absolute_difference": float(max_difference),
        "routing_identical": bool(routing_identical),
        "expert_route_weights_identical": bool(expert_route_weights_identical),
        "passed": bool(
            max_difference == 0.0
            and routing_identical
            and expert_route_weights_identical
        ),
    }


def run_capture_v4(
    args: argparse.Namespace,
    *,
    model_loader: Callable[[Path], tuple[Any, Any]] | None = None,
    state_converter: Callable[[Any], Any] | None = None,
    input_converter: Callable[[np.ndarray], Any] | None = None,
    model_directory_validator: Callable[..., dict[str, Any]] | None = None,
    progress: Callable[[dict[str, Any]], None] | None = None,
    session_factory: Callable[[Sequence[Any]], Any] | None = None,
    event_publisher: Any | None = None,
) -> dict[str, Any]:
    """Run the authorized v4 one-shot position-stratified neuron/head capture."""
    if not bool(
        getattr(
            args, "authorize_inkling2_module_tap_capture_one_shot_v4", False
        )
    ):
        raise RuntimeError(
            "refusing to run the Inkling-2-Mini position-stratified capture without "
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
            "Inkling2 neuron/head capture output and receipt paths must be distinct"
        )
    if output_dir.exists() or attempt_path.exists() or failure_path.exists():
        raise FileExistsError(
            "Inkling2 neuron/head capture output, attempt receipt, or failure "
            "receipt already exists"
        )

    protocol_file_sha256 = sha256_file(protocol_path)
    if protocol_file_sha256 != PROTOCOL_FILE_SHA256:
        raise ValueError(
            "Inkling2 neuron/head capture protocol file digest drifted"
        )
    protocol = load_json(protocol_path)
    protocol_report = validate_capture_protocol_v4(
        protocol, repo_root=repo_root
    )

    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    config_report = observer.validate_model_config(config)
    if not config_report["valid"]:
        raise ValueError(
            f"Inkling2 model config drifted: {config_report['errors']}"
        )
    if model_directory_validator is None:
        model_directory_validator = observer.validate_model_directory
    directory_report = model_directory_validator(model_dir, verify_digests=True)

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
        session_factory = lambda current_layers: InklingModuleTapSessionV4(
            current_layers, state_converter=state_converter
        )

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
    stream_publisher: Any | None = None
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
            determinism = _determinism_check_v4(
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
                    "Inkling2 neuron/head capture repeated-forward determinism "
                    "check failed"
                )
            stream_publisher = event_publisher
            if stream_publisher is None:
                stream_publisher = ofs_stream.OfsJetStreamTapPublisher(
                    environment_id=str(
                        getattr(args, "ofs_environment_id", "local")
                    ),
                    tenant_id=str(getattr(args, "ofs_tenant_id", "default")),
                    expected_event_count=OFS_EXPECTED_EVENT_COUNT,
                    nats_url=getattr(args, "nats_url", None),
                    max_queue_size=OFS_MAX_QUEUE_SIZE,
                    backpressure_timeout_seconds=OFS_BACKPRESSURE_TIMEOUT_SECONDS,
                    retry_attempts=OFS_PUBLISH_RETRY_ATTEMPTS,
                    retry_backoff_seconds=OFS_PUBLISH_RETRY_BACKOFF_SECONDS,
                )
            stream_producer = {
                "system": "neural-geometry",
                "protocolId": PROTOCOL_ID,
                "protocolCanonicalSha256": PROTOCOL_CANONICAL_SHA256,
                "oneShotRunId": RESERVED_RUN_ID,
                "packageAttemptId": str(uuid.uuid4()),
            }
            group_rows, generation = compute_v4_vectors(
                session=session,
                text_model_call=text_model_call,
                processor=processor,
                prompt_sets=prompt_set_rows,
                input_converter=input_converter,
                state_converter=state_converter,
                progress=progress,
                stream_publisher=stream_publisher,
                stream_producer=stream_producer,
            )
            stream_receipt = stream_publisher.close(timeout=60.0)
            if not _is_valid_ofs_stream_receipt(stream_receipt):
                raise ValueError(
                    "Inkling2 position-stratified capture v4 OFS stream receipt is invalid"
                )

        if len(group_rows) != OPENED_GROUP_COUNT:
            raise ValueError("Inkling2 neuron/head capture group count drifted")
        if generation["prompt_count"] != PROMPT_COUNT:
            raise ValueError("Inkling2 neuron/head capture prompt count drifted")
        measured_total = int(generation["measured_vector_count"])
        abstained_total = int(generation["abstained_vector_count"])
        not_applicable_total = int(generation["not_applicable_count"])
        routing_total = int(generation["routing_observation_count"])
        vector_status_counts = dict(generation["vector_status_counts"])
        if measured_total + abstained_total != (
            OPENED_GROUP_COUNT * STATE_TAP_VISIT_COUNT_PER_GROUP
        ):
            raise ValueError(
                "Inkling2 neuron/head capture state vector totals drifted"
            )
        if not_applicable_total != (
            OPENED_GROUP_COUNT * NOT_APPLICABLE_PER_GROUP
        ):
            raise ValueError(
                "Inkling2 neuron/head capture not-applicable totals drifted"
            )
        if routing_total != ROUTING_OBSERVATION_COUNT:
            raise ValueError(
                "Inkling2 neuron/head capture routing observation totals drifted"
            )
        aggregate_observation_total = int(generation["aggregate_observation_count"])
        attention_head_observation_total = int(
            generation["attention_head_observation_count"]
        )
        attention_row_measured_total = int(
            generation["attention_row_measured_head_observation_count"]
        )
        attention_row_abstained_total = int(
            generation["attention_row_abstained_head_observation_count"]
        )
        expert_contribution_observation_total = int(
            generation["expert_contribution_observation_count"]
        )
        mlp_neuron_visit_total = int(generation["mlp_neuron_visit_count"])
        mlp_neuron_expert_observation_total = int(
            generation["mlp_neuron_expert_observation_count"]
        )
        position_stratum_observation_total = int(
            generation["position_stratum_observation_count"]
        )
        attention_row_probe_observation_total = int(
            generation["attention_row_probe_observation_count"]
        )
        attention_row_probe_measured_total = int(
            generation["attention_row_probe_measured_head_observation_count"]
        )
        attention_row_probe_abstained_total = int(
            generation["attention_row_probe_abstained_head_observation_count"]
        )
        if (
            aggregate_observation_total
            != OPENED_GROUP_COUNT * AGGREGATE_OBSERVATION_COUNT_PER_GROUP
            or attention_head_observation_total
            != OPENED_GROUP_COUNT * FINAL_READOUT_INDEX * HEAD_COUNT
            or attention_row_measured_total + attention_row_abstained_total
            != attention_head_observation_total
            or expert_contribution_observation_total
            != OPENED_GROUP_COUNT * FINAL_READOUT_INDEX * ROUTING_NUM_EXPERTS
            or mlp_neuron_visit_total != OPENED_GROUP_COUNT * FINAL_READOUT_INDEX
            or mlp_neuron_expert_observation_total
            != OPENED_GROUP_COUNT * FINAL_READOUT_INDEX * ROUTING_NUM_EXPERTS
            or position_stratum_observation_total
            != OPENED_GROUP_COUNT * POSITION_STRATUM_ROWS_PER_GROUP
            or attention_row_probe_observation_total
            != OPENED_GROUP_COUNT * ATTENTION_ROW_PROBE_OBSERVATIONS_PER_GROUP
            or attention_row_probe_measured_total
            + attention_row_probe_abstained_total
            != OPENED_GROUP_COUNT
            * FINAL_READOUT_INDEX
            * len(ATTENTION_ROW_PROBE_STRATA)
            * HEAD_COUNT
        ):
            raise ValueError(
                "Inkling2 neuron/head capture aggregate totals drifted"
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
                "Inkling2 neuron/head capture requires every prompt to exceed "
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
            "prompt_family_binding": dict(protocol["prompt_family_binding"]),
            "observer_frame_id": OBSERVER_FRAME_ID,
            "host": platform.node(),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "state_tap_ids": list(STATE_TAP_IDS),
            "aggregate_tap_ids": list(AGGREGATE_TAP_IDS),
            "tap_ids": list(TAP_IDS),
            "capture_visits": list(range(0, FINAL_READOUT_INDEX + 1)),
            "visit_state_count": VISIT_STATE_COUNT,
            "vector_status_enum": list(VECTOR_STATUS_ENUM),
            "degenerate_visit_policy": DEGENERATE_VISIT_POLICY,
            "identical_prelude_visit_indices": list(
                IDENTICAL_PRELUDE_VISIT_INDICES
            ),
            "attention_row_equivalence_atol": ATTENTION_ROW_EQUIVALENCE_ATOL,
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
                "aggregate_observation_count": aggregate_observation_total,
                "attention_head_observation_count": attention_head_observation_total,
                "attention_row_measured_head_observation_count": attention_row_measured_total,
                "attention_row_abstained_head_observation_count": attention_row_abstained_total,
                "expert_contribution_observation_count": expert_contribution_observation_total,
                "mlp_neuron_visit_count": mlp_neuron_visit_total,
                "mlp_neuron_expert_observation_count": mlp_neuron_expert_observation_total,
                "position_stratum_observation_count": position_stratum_observation_total,
                "attention_row_probe_observation_count": attention_row_probe_observation_total,
                "attention_row_probe_measured_head_observation_count": attention_row_probe_measured_total,
                "attention_row_probe_abstained_head_observation_count": attention_row_probe_abstained_total,
            },
            "ofs_stream_receipt": stream_receipt,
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
            "state_tap_ids": list(STATE_TAP_IDS),
            "aggregate_tap_ids": list(AGGREGATE_TAP_IDS),
            "tap_ids": list(TAP_IDS),
            "state_tap_visit_count_per_group": STATE_TAP_VISIT_COUNT_PER_GROUP,
            "aggregate_tap_visit_count_per_group": AGGREGATE_TAP_VISIT_COUNT_PER_GROUP,
            "tap_visit_count_per_group": TAP_VISIT_COUNT_PER_GROUP,
            "measured_vector_count": measured_total,
            "abstained_vector_count": abstained_total,
            "not_applicable_count": not_applicable_total,
            "vector_status_counts": vector_status_counts,
            "routing_visit_count_per_group": ROUTING_VISIT_COUNT_PER_GROUP,
            "routing_observation_count": routing_total,
            "aggregate_observation_count": aggregate_observation_total,
            "attention_head_observation_count": attention_head_observation_total,
            "attention_row_measured_head_observation_count": attention_row_measured_total,
            "attention_row_abstained_head_observation_count": attention_row_abstained_total,
            "expert_contribution_observation_count": expert_contribution_observation_total,
            "mlp_neuron_visit_count": mlp_neuron_visit_total,
            "mlp_neuron_expert_observation_count": mlp_neuron_expert_observation_total,
            "position_stratum_observation_count": position_stratum_observation_total,
            "attention_row_probe_observation_count": attention_row_probe_observation_total,
            "attention_row_probe_measured_head_observation_count": attention_row_probe_measured_total,
            "attention_row_probe_abstained_head_observation_count": attention_row_probe_abstained_total,
            "attention_row_equivalence_atol": ATTENTION_ROW_EQUIVALENCE_ATOL,
            "observer_frame_id": OBSERVER_FRAME_ID,
            "ofs_stream_receipt": stream_receipt,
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
            tempfile.mkdtemp(prefix=f".{output_dir.name}.partial-", dir=output_dir.parent)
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
            "state_tap_ids": list(STATE_TAP_IDS),
            "aggregate_tap_ids": list(AGGREGATE_TAP_IDS),
            "tap_ids": list(TAP_IDS),
            "state_tap_visit_count_per_group": STATE_TAP_VISIT_COUNT_PER_GROUP,
            "aggregate_tap_visit_count_per_group": AGGREGATE_TAP_VISIT_COUNT_PER_GROUP,
            "tap_visit_count_per_group": TAP_VISIT_COUNT_PER_GROUP,
            "measured_vector_count": measured_total,
            "abstained_vector_count": abstained_total,
            "not_applicable_count": not_applicable_total,
            "routing_visit_count_per_group": ROUTING_VISIT_COUNT_PER_GROUP,
            "routing_observation_count": routing_total,
            "aggregate_observation_count": aggregate_observation_total,
            "attention_head_observation_count": attention_head_observation_total,
            "attention_row_measured_head_observation_count": attention_row_measured_total,
            "attention_row_abstained_head_observation_count": attention_row_abstained_total,
            "expert_contribution_observation_count": expert_contribution_observation_total,
            "mlp_neuron_visit_count": mlp_neuron_visit_total,
            "mlp_neuron_expert_observation_count": mlp_neuron_expert_observation_total,
            "position_stratum_observation_count": position_stratum_observation_total,
            "attention_row_probe_observation_count": attention_row_probe_observation_total,
            "attention_row_probe_measured_head_observation_count": attention_row_probe_measured_total,
            "attention_row_probe_abstained_head_observation_count": attention_row_probe_abstained_total,
            "observer_frame_id": OBSERVER_FRAME_ID,
            "ofs_stream_receipt": stream_receipt,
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
        validation = validate_capture_package_v4(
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
            "position_stratum_observation_count": position_stratum_observation_total,
            "attention_row_probe_observation_count": attention_row_probe_observation_total,
            "attention_row_probe_measured_head_observation_count": attention_row_probe_measured_total,
            "attention_row_probe_abstained_head_observation_count": attention_row_probe_abstained_total,
            "ofs_stream_acked_count": int(stream_receipt["acked_count"]),
            "ofs_stream_event_chain_sha256": str(stream_receipt["event_chain_sha256"]),
            "replication_opened": False,
            "capture_executed": True,
        }
    except Exception as error:
        if stream_publisher is not None:
            try:
                stream_publisher.close(timeout=5.0)
            except Exception:
                pass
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
            "Run the guarded one-shot Inkling-2-Mini neuron/head tap capture "
            "(attention heads, expert contributions, attention rows, MLP "
            "neurons) over the long-context prompt family, or validate the "
            "frozen v3 protocol or an existing package."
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
        "--ofs-environment-id",
        default=os.environ.get("OFS_ENVIRONMENT_ID", "local"),
    )
    parser.add_argument(
        "--ofs-tenant-id",
        default=os.environ.get("OFS_TENANT_ID", "default"),
    )
    parser.add_argument("--nats-url", default=os.environ.get("NATS_URL"))
    parser.add_argument(
        "--authorize-inkling2-module-tap-capture-one-shot-v4",
        action="store_true",
        dest="authorize_inkling2_module_tap_capture_one_shot_v4",
        help=(
            "Explicit one-shot authorization for the Inkling-2-Mini "
            "position-stratified neuron/head tap capture (v4)."
        ),
    )
    parser.add_argument(
        "--validate-protocol",
        action="store_true",
        help="Validate the frozen v4 position-stratified tap capture protocol and exit.",
    )
    parser.add_argument(
        "--validate-package",
        type=Path,
        default=None,
        help="Validate an existing outside-Git v4 position-stratified tap capture package.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.validate_protocol:
        repo_root = Path(args.repo_root).resolve()
        protocol_path = _resolve_protocol_path(Path(args.protocol), repo_root)
        protocol = load_json(protocol_path)
        report = validate_capture_protocol_v4(protocol, repo_root=repo_root)
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0
    if args.validate_package is not None:
        repo_root = Path(args.repo_root).resolve()
        validation = validate_capture_package_v4(
            package_dir=args.validate_package,
            protocol_path=Path(args.protocol),
            repo_root=repo_root,
        )
        print(json.dumps(validation, indent=2, sort_keys=True))
        return 0
    if not bool(args.authorize_inkling2_module_tap_capture_one_shot_v4):
        refusal = {
            "schema_version": REFUSAL_SCHEMA_VERSION,
            "authorized": False,
            "refusal": "missing_authorization_flag",
            "authorization_flag": AUTHORIZATION_FLAG,
            "model_access_performed": False,
            "live_session_opened": False,
            "capture_execution_authorized": False,
            "message": (
                "refusing to run the Inkling-2-Mini position-stratified capture "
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
            "--output-dir, --attempt-receipt, and --failure-receipt are required"
        )
    validation = run_capture_v3(
        args,
        progress=lambda event: print(json.dumps(event), flush=True),
    )
    print(json.dumps(validation, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
