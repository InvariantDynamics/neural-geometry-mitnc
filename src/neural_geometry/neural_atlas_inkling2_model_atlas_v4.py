"""Metadata-only Neural Atlas surface for the Inkling-2-Mini model catalog (v4).

The v4 surface extends the v3 Inkling Model Atlas by ingesting the executed,
aggregate-only long-context module-tap/routing capture v2 package (all 49 visit
states, two long-context prompt groups of 16 prompts whose lengths exceed the
1024-token sliding window) and by rendering declared, purely descriptive
diagnostics v2 alongside the preserved v2 aggregate-only experiment package,
the aggregate-only 49-visit full-model capture package, the aggregate-only
module-tap capture v1 package, and the frozen Inkling-2-Mini architecture
catalog.

It never imports ``mlx`` or ``omlx``, never loads model weights, never opens a
live model session, never recomputes a research metric, never recomputes
routing, and never retries any consumed split. Runtime output is written only
outside the Git repo.
"""

from __future__ import annotations

import argparse
import html
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from neural_geometry import inkling2_module_tap_capture as module_tap_capture
from neural_geometry import (
    inkling2_module_tap_capture_v2 as module_tap_capture_v2,
)
from neural_geometry import (
    inkling2_module_tap_diagnostics as module_tap_diagnostics_module,
)
from neural_geometry import (
    inkling2_module_tap_diagnostics_v2 as module_tap_diagnostics_v2,
)
from neural_geometry import inkling2_observer as observer
from neural_geometry import neural_atlas_inkling2_model_atlas as v1
from neural_geometry import neural_atlas_inkling2_model_atlas_v2 as v2
from neural_geometry import neural_atlas_inkling2_model_atlas_v3 as v3
from neural_geometry.artifact_io import (
    assert_path_outside_repo,
    canonical_json_sha256,
    load_json_object,
    write_json_object,
)
from neural_geometry.cli_validation import emit_validation_result
from neural_geometry.inkling2_model_catalog import (
    ATTENTION_RES_BLOCKS,
    CATALOG_CANONICAL_SHA256,
    CATALOG_ID,
    CATALOG_SCHEMA_VERSION,
    CONFIG_JSON_SHA256,
    GLOBAL_ATTENTION_LAYER_IDS,
    MODULE_FAMILY_IDS,
    SLIDING_WINDOW_LAYER_IDS,
    WEIGHT_INDEX_SHA256,
    build_inkling2_model_catalog,
    validate_inkling2_model_catalog,
)


# ---------------------------------------------------------------------------
# Frozen constants
# ---------------------------------------------------------------------------


CONTRACT_SCHEMA_VERSION = "sno.neural_atlas_inkling2_model_atlas_contract.v4"
CONTRACT_ID = "neural_atlas_inkling2_model_atlas_v4"
CONTRACT_PATH = Path(
    "protocols/product_contracts/neural_atlas_inkling2_model_atlas_v4.json"
)
CONTRACT_CANONICAL_SHA256 = (
    "0658d840313b112f3565a38edf5f639a4b90255f20f894b48ffb182b79ce52ba"
)
READ_MODEL_SCHEMA_VERSION = "sno.neural_atlas_inkling2_model_atlas.v4"
READ_MODEL_ID = "neural_atlas_inkling2_model_atlas_v4"
READ_MODEL_EVIDENCE_CLASS = "NEURAL_ATLAS_METADATA_ONLY_INKLING2_MODEL_ATLAS"
READ_MODEL_CLAIM_CLASSIFICATION = (
    "inkling2_model_atlas_not_measurement_model_or_scientific_evidence"
)
MANIFEST_SCHEMA_VERSION = "sno.neural_atlas_inkling2_model_atlas_manifest.v4"
VALIDATION_SCHEMA_VERSION = "sno.neural_atlas_inkling2_model_atlas_validation.v4"
HTML_VALIDATION_SCHEMA_VERSION = (
    "sno.neural_atlas_inkling2_model_atlas_html_validation.v4"
)
CONTRACT_VALIDATION_SCHEMA_VERSION = (
    "sno.neural_atlas_inkling2_model_atlas_contract_validation.v4"
)
PACKAGE_FILE_SET = (
    "index.html",
    "inkling2_model_atlas_read_model.json",
    "manifest.json",
    "validation.json",
)
READ_MODEL_FILE_NAME = "inkling2_model_atlas_read_model.json"
PACKAGE_ID = "neural_atlas_inkling2_model_atlas_v4_package"

LONG_CONTEXT_TAP_PROTOCOL_ID = (
    "neural_geometry_inkling2_module_tap_capture_protocol_v2"
)
LONG_CONTEXT_TAP_PROTOCOL_PATH = Path(
    "protocols/measurement_contracts/"
    "neural_geometry_inkling2_module_tap_capture_protocol_v2.json"
)
LONG_CONTEXT_TAP_PROTOCOL_CANONICAL_SHA256 = (
    "6a5d5898097a08be8188ebdff6f9b8de1df1a9da84912ba71ec4debb7285333b"
)
LONG_CONTEXT_TAP_PROTOCOL_FILE_SHA256 = (
    "597fb21ced5c4f954e5f90f89527fbcc0d4ec9aa179282bd46ebe7a9dd973030"
)
LONG_CONTEXT_TAP_PACKAGE_ID = (
    "inkling2-module-tap-capture-fee7a937-72f8-4c4e-991d-c7af4b81a530"
)
LONG_CONTEXT_TAP_ONE_SHOT_RUN_ID = (
    "pythia410m-inkling2-mini-module-tap-capture-20261227-v2"
)
LONG_CONTEXT_TAP_AUTHORIZATION_FLAG = (
    "--authorize-inkling2-module-tap-capture-one-shot-v2"
)
LONG_CONTEXT_TAP_PROMPT_FAMILY_ID = (
    "inkling2_long_context_compass_cycle_v1"
)
LONG_CONTEXT_TAP_PACKAGE_ROLE_FILE_NAMES = {
    "plan": "inkling2_module_tap_capture_plan.json",
    "visit_vectors": "inkling2_module_tap_capture_visit_vectors.jsonl",
    "summary": "inkling2_module_tap_capture_summary.json",
    "manifest": "inkling2_module_tap_capture_manifest.json",
}

LONG_CONTEXT_TAP_SCHEMA_VERSION = (
    "sno.neural_geometry_inkling2_module_tap_capture_protocol.v2"
)
LONG_CONTEXT_TAP_PROTOCOL_EVIDENCE_CLASS = (
    "PAYLOAD_FREE_PREEXECUTION_FULL_MODEL_OBSERVER_CAPTURE_PROTOCOL"
)
LONG_CONTEXT_TAP_PROTOCOL_CLAIM_CLASSIFICATION = (
    "preexecution_capture_protocol_not_model_measurement_or_scientific_evidence"
)
LONG_CONTEXT_TAP_PACKAGE_SCHEMA_VERSION = (
    "sno.inkling2_module_tap_capture_manifest.v2"
)
LONG_CONTEXT_TAP_DIAGNOSTICS_SCHEMA_VERSION = (
    "sno.inkling2_module_tap_diagnostics.v2"
)
LONG_CONTEXT_TAP_DIAGNOSTICS_ARTIFACT_ID = (
    "inkling2_module_tap_diagnostics_v2"
)
LONG_CONTEXT_TAP_PACKAGE_EVIDENCE_CLASS = (
    "INKLING2_LONG_CONTEXT_MODULE_TAP_ROUTING_CAPTURE"
)
LONG_CONTEXT_TAP_DIAGNOSTICS_EVIDENCE_CLASS = (
    "INKLING2_LONG_CONTEXT_MODULE_TAP_ROUTING_DIAGNOSTICS"
)
LONG_CONTEXT_TAP_DIAGNOSTICS_CLAIM_CLASSIFICATION = (
    "module_tap_diagnostics_descriptive_only_no_scientific_claim"
)
LONG_CONTEXT_TAP_TAP_IDS = (
    "visit_entry",
    "post_attention",
    "post_mlp",
    "moe_routing",
)
LONG_CONTEXT_TAP_STATE_TAP_IDS = ("visit_entry", "post_attention", "post_mlp")
LONG_CONTEXT_TAP_ROUTING_TAP_ID = "moe_routing"
LONG_CONTEXT_TAP_PACKAGE_PLAN_ARTIFACT_ID = (
    "inkling2_long_context_module_tap_plan"
)
LONG_CONTEXT_TAP_PACKAGE_VECTORS_ARTIFACT_ID = (
    "inkling2_long_context_module_tap_vectors"
)
LONG_CONTEXT_TAP_PACKAGE_SUMMARY_ARTIFACT_ID = (
    "inkling2_long_context_module_tap_summary"
)
LONG_CONTEXT_TAP_PACKAGE_MANIFEST_ARTIFACT_ID = (
    "inkling2_long_context_module_tap_manifest"
)
LONG_CONTEXT_TAP_PACKAGE_BINDING_ID = (
    "binding_long_context_module_tap_package"
)
LONG_CONTEXT_TAP_DIAGNOSTICS_BINDING_ID = (
    "binding_long_context_module_tap_diagnostics"
)

EXPECTED_LONG_CONTEXT_TAP_GROUP_COUNT = 2
EXPECTED_LONG_CONTEXT_TAP_PROMPT_COUNT = 16
EXPECTED_LONG_CONTEXT_TAP_VISIT_STATE_COUNT = 49
EXPECTED_LONG_CONTEXT_TAP_ACTIVE_TOKEN_COUNT = 22112
EXPECTED_LONG_CONTEXT_TAP_MIN_PROMPT_TOKEN_COUNT = 1381
EXPECTED_LONG_CONTEXT_TAP_MAX_PROMPT_TOKEN_COUNT = 1383
EXPECTED_LONG_CONTEXT_TAP_SLIDING_WINDOW_SIZE = 1024
EXPECTED_LONG_CONTEXT_TAP_TAP_VISIT_COUNT_PER_GROUP = 193
EXPECTED_LONG_CONTEXT_TAP_MEASURED_VECTOR_COUNT = 285
EXPECTED_LONG_CONTEXT_TAP_ABSTAINED_VECTOR_COUNT = 5
EXPECTED_LONG_CONTEXT_TAP_NOT_APPLICABLE_COUNT = 4
LONG_CONTEXT_TAP_ACTIVE_TOKEN_COUNT = (
    EXPECTED_LONG_CONTEXT_TAP_ACTIVE_TOKEN_COUNT
)
LONG_CONTEXT_TAP_MEASURED_VECTOR_COUNT = (
    EXPECTED_LONG_CONTEXT_TAP_MEASURED_VECTOR_COUNT
)
LONG_CONTEXT_TAP_ABSTAINED_VECTOR_COUNT = (
    EXPECTED_LONG_CONTEXT_TAP_ABSTAINED_VECTOR_COUNT
)
LONG_CONTEXT_TAP_NOT_APPLICABLE_COUNT = (
    EXPECTED_LONG_CONTEXT_TAP_NOT_APPLICABLE_COUNT
)
EXPECTED_LONG_CONTEXT_TAP_VECTOR_STATUS_COUNTS = {
    "MEASURED_VECTOR": EXPECTED_LONG_CONTEXT_TAP_MEASURED_VECTOR_COUNT,
    "ABSTAIN_IDENTICAL_UNIT_STATES": (
        EXPECTED_LONG_CONTEXT_TAP_ABSTAINED_VECTOR_COUNT
    ),
    "NOT_APPLICABLE_FINAL_READOUT": (
        EXPECTED_LONG_CONTEXT_TAP_NOT_APPLICABLE_COUNT
    ),
}
EXPECTED_LONG_CONTEXT_TAP_ROUTING_OBSERVATION_COUNT = 768
EXPECTED_LONG_CONTEXT_TAP_CLAIM_CLASSIFICATION = (
    "long_context_module_tap_and_routing_capture_metadata_only_no_scientific_claim"
)
EXPECTED_LONG_CONTEXT_TAP_EVIDENCE_STAGE = "E1"
EXPECTED_LONG_CONTEXT_ROUTING_VISIT_COUNT = 48
EXPECTED_LONG_CONTEXT_ROUTING_TOP_K = 8
EXPECTED_LONG_CONTEXT_ROUTING_NUM_EXPERTS = 128
EXPECTED_LONG_CONTEXT_SUBBLOCK_VISIT_COUNT = 48
EXPECTED_LONG_CONTEXT_SUBBLOCK_TRANSITION_COUNT = 144
EXPECTED_LONG_CONTEXT_LOOP_PASS_LAYER_COUNT = 12
EXPECTED_LONG_CONTEXT_IDENTICAL_PRELUDE_VISITS = (6, 18, 30)
EXPECTED_LONG_CONTEXT_CROSS_TAP_EXCLUDED_VISITS = (17, 29, 47)
EXPECTED_LONG_CONTEXT_CROSS_TAP_COMPARED_VISIT_COUNT = 45
EXPECTED_LONG_CONTEXT_ATTENTION_KIND_VISIT_COUNTS = {
    "sliding_window": 40,
    "full_attention": 8,
}
EXPECTED_LONG_CONTEXT_ATTENTION_KIND_FULL_COVERAGE_VISIT_COUNTS = {
    "sliding_window": 38,
    "full_attention": 8,
}
EXPECTED_LONG_CONTEXT_LENGTH_SUMMARY = {
    "prompt_count": EXPECTED_LONG_CONTEXT_TAP_PROMPT_COUNT,
    "min_prompt_token_count": EXPECTED_LONG_CONTEXT_TAP_MIN_PROMPT_TOKEN_COUNT,
    "max_prompt_token_count": EXPECTED_LONG_CONTEXT_TAP_MAX_PROMPT_TOKEN_COUNT,
    "total_active_token_count": EXPECTED_LONG_CONTEXT_TAP_ACTIVE_TOKEN_COUNT,
    "sliding_window_size": EXPECTED_LONG_CONTEXT_TAP_SLIDING_WINDOW_SIZE,
    "sliding_window_exceeded_prompt_count": (
        EXPECTED_LONG_CONTEXT_TAP_PROMPT_COUNT
    ),
    "all_prompts_exceed_sliding_window": True,
}
EXPECTED_LONG_CONTEXT_TAP_PACKAGE_FILE_BINDINGS = {
    "plan": {
        "path": LONG_CONTEXT_TAP_PACKAGE_ROLE_FILE_NAMES["plan"],
        "sha256": (
            "697ae08bcbe11efb18c367221fa56788003596785b121517464ac42ecb78ccea"
        ),
        "size_bytes": 6542,
    },
    "visit_vectors": {
        "path": LONG_CONTEXT_TAP_PACKAGE_ROLE_FILE_NAMES["visit_vectors"],
        "sha256": (
            "8b51bd15c96ec20efa3e6a43601c9aa49b71a0fe241ee5340998d39f169506a2"
        ),
        "size_bytes": 237066,
    },
    "summary": {
        "path": LONG_CONTEXT_TAP_PACKAGE_ROLE_FILE_NAMES["summary"],
        "sha256": (
            "79d9912ffeb7962b04247d1efed31ee477208200e7d62611d6f544b126d95022"
        ),
        "size_bytes": 1336,
    },
    "manifest": {
        "path": LONG_CONTEXT_TAP_PACKAGE_ROLE_FILE_NAMES["manifest"],
        "sha256": (
            "a0b858234d77c47104ea76d2ffb618476dc2732c6e104f76c3adbc975fe63026"
        ),
        "size_bytes": 2729,
    },
}
EXPECTED_LONG_CONTEXT_TAP_DIAGNOSTICS_BINDING = {
    "schema_version": LONG_CONTEXT_TAP_DIAGNOSTICS_SCHEMA_VERSION,
    "diagnostic_only": True,
    "claim_upgrade": False,
    "gate_effect": "none",
    "source_binding_id": LONG_CONTEXT_TAP_DIAGNOSTICS_BINDING_ID,
    "group_count": EXPECTED_LONG_CONTEXT_TAP_GROUP_COUNT,
    "prompt_count": EXPECTED_LONG_CONTEXT_TAP_PROMPT_COUNT,
    "state_tap_ids": list(LONG_CONTEXT_TAP_STATE_TAP_IDS),
    "routing_tap_id": LONG_CONTEXT_TAP_ROUTING_TAP_ID,
    "routing_visit_count": EXPECTED_LONG_CONTEXT_ROUTING_VISIT_COUNT,
    "routing_top_k": EXPECTED_LONG_CONTEXT_ROUTING_TOP_K,
    "routing_num_experts": EXPECTED_LONG_CONTEXT_ROUTING_NUM_EXPERTS,
    "subblock_visit_count": EXPECTED_LONG_CONTEXT_SUBBLOCK_VISIT_COUNT,
    "subblock_transition_count": (
        EXPECTED_LONG_CONTEXT_SUBBLOCK_TRANSITION_COUNT
    ),
    "loop_pass_layer_count": EXPECTED_LONG_CONTEXT_LOOP_PASS_LAYER_COUNT,
    "identical_prelude_visit_indices": list(
        EXPECTED_LONG_CONTEXT_IDENTICAL_PRELUDE_VISITS
    ),
    "cross_tap_identity_compared_visit_count": (
        EXPECTED_LONG_CONTEXT_CROSS_TAP_COMPARED_VISIT_COUNT
    ),
    "cross_tap_identity_excluded_visits": list(
        EXPECTED_LONG_CONTEXT_CROSS_TAP_EXCLUDED_VISITS
    ),
    "attention_kind_visit_counts": dict(
        EXPECTED_LONG_CONTEXT_ATTENTION_KIND_VISIT_COUNTS
    ),
    "attention_kind_full_coverage_visit_counts": dict(
        EXPECTED_LONG_CONTEXT_ATTENTION_KIND_FULL_COVERAGE_VISIT_COUNTS
    ),
    "context_length_summary": dict(EXPECTED_LONG_CONTEXT_LENGTH_SUMMARY),
}

# Reused v3 constants (shared module-tap v1, capture, catalog, and loop identity).
CAPTURE_AUTHORIZATION_FLAG = v3.CAPTURE_AUTHORIZATION_FLAG
CAPTURE_INTERFACE_STATE = v3.CAPTURE_INTERFACE_STATE
CAPTURE_PROTOCOL_ID = v3.CAPTURE_PROTOCOL_ID
CAPTURE_PROTOCOL_PATH = v3.CAPTURE_PROTOCOL_PATH
CAPTURE_PROTOCOL_CANONICAL_SHA256 = v3.CAPTURE_PROTOCOL_CANONICAL_SHA256
CAPTURE_PROTOCOL_FILE_SHA256 = v3.CAPTURE_PROTOCOL_FILE_SHA256
CAPTURE_RESERVED_RUN_ID = v3.CAPTURE_RESERVED_RUN_ID
CAPTURE_EVIDENCE_CLASS = v3.CAPTURE_EVIDENCE_CLASS
LOOP_DYNAMICS_EVIDENCE_CLASS = v3.LOOP_DYNAMICS_EVIDENCE_CLASS
CAPTURE_CLAIM_CLASSIFICATION = v3.CAPTURE_CLAIM_CLASSIFICATION
CAPTURE_PROTOCOL_SCHEMA_VERSION = v3.CAPTURE_PROTOCOL_SCHEMA_VERSION
CAPTURE_PROTOCOL_EVIDENCE_CLASS = v3.CAPTURE_PROTOCOL_EVIDENCE_CLASS
CAPTURE_PROTOCOL_CLAIM_CLASSIFICATION = (
    v3.CAPTURE_PROTOCOL_CLAIM_CLASSIFICATION
)
CAPTURE_PACKAGE_SCHEMA_VERSION = v3.CAPTURE_PACKAGE_SCHEMA_VERSION
CAPTURE_PACKAGE_MANIFEST_ARTIFACT_ID = (
    v3.CAPTURE_PACKAGE_MANIFEST_ARTIFACT_ID
)
VECTOR_STATUS_MEASURED = v3.VECTOR_STATUS_MEASURED
VECTOR_STATUS_ABSTAIN_IDENTICAL_UNIT_STATES = (
    v3.VECTOR_STATUS_ABSTAIN_IDENTICAL_UNIT_STATES
)
VECTOR_STATUS_ABSTAIN_CONSTANT_DISTANCE_RANKS = (
    v3.VECTOR_STATUS_ABSTAIN_CONSTANT_DISTANCE_RANKS
)
VECTOR_STATUS_ENUM = v3.VECTOR_STATUS_ENUM
ABSTAIN_VECTOR_STATUSES = v3.ABSTAIN_VECTOR_STATUSES
VISIT_EVIDENCE_MEASURED = v3.VISIT_EVIDENCE_MEASURED
VISIT_EVIDENCE_ABSTAIN_IDENTICAL = v3.VISIT_EVIDENCE_ABSTAIN_IDENTICAL
VISIT_EVIDENCE_ABSTAIN_CONSTANT = v3.VISIT_EVIDENCE_ABSTAIN_CONSTANT
VISIT_EVIDENCE_NOT_MEASURED = v3.VISIT_EVIDENCE_NOT_MEASURED
VISIT_EVIDENCE_STATES = v3.VISIT_EVIDENCE_STATES
ABSTAIN_VISIT_EVIDENCE_STATES = v3.ABSTAIN_VISIT_EVIDENCE_STATES
LOOP_TRANSITION_STATUS_MEASURED = v3.LOOP_TRANSITION_STATUS_MEASURED
LOOP_TRANSITION_STATUS_ABSTAIN = v3.LOOP_TRANSITION_STATUS_ABSTAIN
EXPECTED_VISIT_LEVEL_EVIDENCE_STATE_POLICY = (
    v3.EXPECTED_VISIT_LEVEL_EVIDENCE_STATE_POLICY
)
EXPECTED_OPENED_GROUP_COUNT = v3.EXPECTED_OPENED_GROUP_COUNT
EXPECTED_SEALED_REPLICATION_GROUP_COUNT = (
    v3.EXPECTED_SEALED_REPLICATION_GROUP_COUNT
)
EXPECTED_SEALED_REPLICATION_FAMILY = (
    v3.EXPECTED_SEALED_REPLICATION_FAMILY
)
V2_EXPERIMENT_CAPTURE_VISIT_INDICES = (
    v3.V2_EXPERIMENT_CAPTURE_VISIT_INDICES
)
CAPTURE_VISIT_INDICES = v3.CAPTURE_VISIT_INDICES
LOOP_CORE_LAYERS = v3.LOOP_CORE_LAYERS
LOOP_TRANSITION_PAIRS = v3.LOOP_TRANSITION_PAIRS
IDENTICAL_PRELUDE_VISIT_INDICES = v3.IDENTICAL_PRELUDE_VISIT_INDICES
DUPLICATE_LOOP_START_VISITS = v3.DUPLICATE_LOOP_START_VISITS
LOOP_VECTOR_DISTANCE = v3.LOOP_VECTOR_DISTANCE
LOOP_DYNAMICS_COMPUTED_FROM = v3.LOOP_DYNAMICS_COMPUTED_FROM
LOOP_DYNAMICS_NOTE = v3.LOOP_DYNAMICS_NOTE
EXPECTED_CAPTURED_VISIT_COUNT = v3.EXPECTED_CAPTURED_VISIT_COUNT
EXPECTED_NOT_MEASURED_VISIT_COUNT = v3.EXPECTED_NOT_MEASURED_VISIT_COUNT
EXPECTED_TOTAL_VISIT_STATE_COUNT = v3.EXPECTED_TOTAL_VISIT_STATE_COUNT
EXPECTED_V2_EXPERIMENT_OVERLAP_VISIT_COUNT = (
    v3.EXPECTED_V2_EXPERIMENT_OVERLAP_VISIT_COUNT
)
EXPECTED_VISIT_BLOCK_RANGES = v3.EXPECTED_VISIT_BLOCK_RANGES
EXPECTED_PACKAGE_ROLES = v3.EXPECTED_PACKAGE_ROLES
EXPECTED_G5_CLASSIFICATIONS = v3.EXPECTED_G5_CLASSIFICATIONS
EXPECTED_GATE_OUTCOMES = v3.EXPECTED_GATE_OUTCOMES
EXPECTED_G4_CONTROL_KEYS = v3.EXPECTED_G4_CONTROL_KEYS
EXPECTED_G5_CONTROL_KEYS = v3.EXPECTED_G5_CONTROL_KEYS
EXPECTED_PROHIBITED_CLAIMS = v3.EXPECTED_PROHIBITED_CLAIMS
EXPECTED_RENDERER_ALLOWED = v3.EXPECTED_RENDERER_ALLOWED
EXPECTED_RENDERER_FORBIDDEN = tuple(
    sorted(set(v3.EXPECTED_RENDERER_FORBIDDEN) | {"routing_recomputation"})
)
EXPECTED_OBSERVER_FRAME_FIELDS = v3.EXPECTED_OBSERVER_FRAME_FIELDS
EXPECTED_SOURCE_BINDING_FIELDS = v3.EXPECTED_SOURCE_BINDING_FIELDS
EXPECTED_LAYER_FIELDS = v3.EXPECTED_LAYER_FIELDS
EXPECTED_TOP_LEVEL_FIELDS = tuple(v3.EXPECTED_TOP_LEVEL_FIELDS) + (
    "long_context_module_tap_routing",
)
EXPECTED_VISIT_FIELDS = v3.EXPECTED_VISIT_FIELDS
EXPECTED_LOOP_LAYER_FIELDS = v3.EXPECTED_LOOP_LAYER_FIELDS
EXPECTED_PASS_TRANSITION_FIELDS = v3.EXPECTED_PASS_TRANSITION_FIELDS
EXPECTED_IDENTICAL_PRELUDE_FIELDS = v3.EXPECTED_IDENTICAL_PRELUDE_FIELDS
EXPECTED_CAPTURE_PACKAGE_CONTRACT_FILE_SET = (
    v3.EXPECTED_CAPTURE_PACKAGE_CONTRACT_FILE_SET
)
EXPECTED_DERIVED_DIAGNOSTICS_ALLOWED = (
    v3.EXPECTED_DERIVED_DIAGNOSTICS_ALLOWED
)
RUNTIME_EVIDENCE_CLASS_EXPERIMENT_SCHEDULE = (
    v3.RUNTIME_EVIDENCE_CLASS_EXPERIMENT_SCHEDULE
)
RUNTIME_EVIDENCE_CLASS_PACKAGE = v3.RUNTIME_EVIDENCE_CLASS_PACKAGE

MODULE_TAP_PROTOCOL_ID = v3.MODULE_TAP_PROTOCOL_ID
MODULE_TAP_PROTOCOL_PATH = v3.MODULE_TAP_PROTOCOL_PATH
MODULE_TAP_PROTOCOL_CANONICAL_SHA256 = v3.MODULE_TAP_PROTOCOL_CANONICAL_SHA256
MODULE_TAP_PROTOCOL_FILE_SHA256 = v3.MODULE_TAP_PROTOCOL_FILE_SHA256
MODULE_TAP_PACKAGE_ID = v3.MODULE_TAP_PACKAGE_ID
MODULE_TAP_ONE_SHOT_RUN_ID = v3.MODULE_TAP_ONE_SHOT_RUN_ID
MODULE_TAP_AUTHORIZATION_FLAG = v3.MODULE_TAP_AUTHORIZATION_FLAG
MODULE_TAP_PACKAGE_ROLE_FILE_NAMES = v3.MODULE_TAP_PACKAGE_ROLE_FILE_NAMES
MODULE_TAP_SCHEMA_VERSION = v3.MODULE_TAP_SCHEMA_VERSION
MODULE_TAP_PROTOCOL_EVIDENCE_CLASS = v3.MODULE_TAP_PROTOCOL_EVIDENCE_CLASS
MODULE_TAP_PROTOCOL_CLAIM_CLASSIFICATION = (
    v3.MODULE_TAP_PROTOCOL_CLAIM_CLASSIFICATION
)
MODULE_TAP_PACKAGE_SCHEMA_VERSION = v3.MODULE_TAP_PACKAGE_SCHEMA_VERSION
MODULE_TAP_DIAGNOSTICS_SCHEMA_VERSION = (
    v3.MODULE_TAP_DIAGNOSTICS_SCHEMA_VERSION
)
MODULE_TAP_DIAGNOSTICS_ARTIFACT_ID = v3.MODULE_TAP_DIAGNOSTICS_ARTIFACT_ID
MODULE_TAP_AGGREGATE_CAPTURE_EVIDENCE_CLASS = (
    v3.MODULE_TAP_AGGREGATE_CAPTURE_EVIDENCE_CLASS
)
MODULE_TAP_DIAGNOSTIC_EVIDENCE_CLASS = v3.MODULE_TAP_DIAGNOSTIC_EVIDENCE_CLASS
MODULE_TAP_DIAGNOSTICS_CLAIM_CLASSIFICATION = (
    v3.MODULE_TAP_DIAGNOSTICS_CLAIM_CLASSIFICATION
)
MODULE_TAP_TAP_IDS = v3.MODULE_TAP_TAP_IDS
MODULE_TAP_PACKAGE_MANIFEST_ARTIFACT_ID = (
    v3.MODULE_TAP_PACKAGE_MANIFEST_ARTIFACT_ID
)
MODULE_TAP_PACKAGE_VECTORS_ARTIFACT_ID = (
    v3.MODULE_TAP_PACKAGE_VECTORS_ARTIFACT_ID
)
MODULE_TAP_PACKAGE_BINDING_ID = v3.MODULE_TAP_PACKAGE_BINDING_ID
MODULE_TAP_DIAGNOSTICS_BINDING_ID = v3.MODULE_TAP_DIAGNOSTICS_BINDING_ID
EXPECTED_MODULE_TAP_PACKAGE_FILE_BINDINGS = (
    v3.EXPECTED_MODULE_TAP_PACKAGE_FILE_BINDINGS
)
EXPECTED_MODULE_TAP_DIAGNOSTICS_BINDING = (
    v3.EXPECTED_MODULE_TAP_DIAGNOSTICS_BINDING
)
EXPECTED_MODULE_TAP_GROUP_COUNT = v3.EXPECTED_MODULE_TAP_GROUP_COUNT
MODULE_TAP_MEASURED_VECTOR_COUNT = v3.MODULE_TAP_MEASURED_VECTOR_COUNT
MODULE_TAP_ABSTAINED_VECTOR_COUNT = v3.MODULE_TAP_ABSTAINED_VECTOR_COUNT
MODULE_TAP_NOT_APPLICABLE_COUNT = v3.MODULE_TAP_NOT_APPLICABLE_COUNT

PROHIBITED_FIELD_NAMES = v1.PROHIBITED_KEYS
DIGEST_RE = v2.DIGEST_RE

REQUIRED_HTML_TEXT = tuple(v3.REQUIRED_HTML_TEXT) + (
    "Long-context module taps",
    "MoE routing",
    "Sliding window",
    "sliding_window",
    "full_attention",
    "Near-degenerate",
)
PROHIBITED_HTML_SUBSTRINGS = v3.PROHIBITED_HTML_SUBSTRINGS

LONG_CONTEXT_CAVEAT_TEXT = (
    "Diagnostic only; no claim upgrade. Not a convergence theorem. "
    "Sliding window (1024 tokens) is active on this family; early visit-0/1 "
    "cells can be near-degenerate (huge scale fits)."
)

LONG_CONTEXT_TAP_IDENTITY_FIELDS = (
    "package_id",
    "one_shot_run_id",
    "protocol_id",
    "protocol_canonical_sha256",
    "protocol_file_sha256",
    "prompt_family_id",
    "prompt_count",
    "group_count",
    "visit_state_count",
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
    "routing_observation_count",
    "authorization_consumed",
    "retry_under_same_protocol_authorized",
    "replication_opened",
    "evidence_stage",
    "claim_classification",
    "source_package_path_outside_git",
    "source_binding_id",
)

# Reused v2 low-level helpers.
_dict_list = v2._dict_list
_string_list = v2._string_list
_missing_fields = v2._missing_fields
_duplicates = v2._duplicates
_file_sha256 = v2._file_sha256
_is_number = v2._is_number
_is_int = v2._is_int
_require_dict = v2._require_dict
_prohibited_key_paths = v2._prohibited_key_paths
_check_fixed = v2._check_fixed
_escape = v2._escape
_join_values = v2._join_values
_kv_table = v2._kv_table


# ---------------------------------------------------------------------------
# 1. Contract validation
# ---------------------------------------------------------------------------


def _expected_long_context_tap_package_binding() -> dict[str, Any]:
    return {
        "protocol_id": LONG_CONTEXT_TAP_PROTOCOL_ID,
        "protocol_path": str(LONG_CONTEXT_TAP_PROTOCOL_PATH),
        "protocol_canonical_sha256": (
            LONG_CONTEXT_TAP_PROTOCOL_CANONICAL_SHA256
        ),
        "protocol_file_sha256": LONG_CONTEXT_TAP_PROTOCOL_FILE_SHA256,
        "authorization_flag": LONG_CONTEXT_TAP_AUTHORIZATION_FLAG,
        "reserved_run_id": LONG_CONTEXT_TAP_ONE_SHOT_RUN_ID,
        "package_id": LONG_CONTEXT_TAP_PACKAGE_ID,
        "prompt_family_id": LONG_CONTEXT_TAP_PROMPT_FAMILY_ID,
        "prompt_count": EXPECTED_LONG_CONTEXT_TAP_PROMPT_COUNT,
        "group_count": EXPECTED_LONG_CONTEXT_TAP_GROUP_COUNT,
        "visit_state_count": EXPECTED_LONG_CONTEXT_TAP_VISIT_STATE_COUNT,
        "active_token_count": EXPECTED_LONG_CONTEXT_TAP_ACTIVE_TOKEN_COUNT,
        "min_prompt_token_count": (
            EXPECTED_LONG_CONTEXT_TAP_MIN_PROMPT_TOKEN_COUNT
        ),
        "max_prompt_token_count": (
            EXPECTED_LONG_CONTEXT_TAP_MAX_PROMPT_TOKEN_COUNT
        ),
        "sliding_window_size": (
            EXPECTED_LONG_CONTEXT_TAP_SLIDING_WINDOW_SIZE
        ),
        "all_prompts_exceed_sliding_window": True,
        "tap_ids": list(LONG_CONTEXT_TAP_TAP_IDS),
        "tap_visit_count_per_group": (
            EXPECTED_LONG_CONTEXT_TAP_TAP_VISIT_COUNT_PER_GROUP
        ),
        "measured_vector_count": (
            EXPECTED_LONG_CONTEXT_TAP_MEASURED_VECTOR_COUNT
        ),
        "abstained_vector_count": (
            EXPECTED_LONG_CONTEXT_TAP_ABSTAINED_VECTOR_COUNT
        ),
        "not_applicable_count": (
            EXPECTED_LONG_CONTEXT_TAP_NOT_APPLICABLE_COUNT
        ),
        "vector_status_counts": dict(
            EXPECTED_LONG_CONTEXT_TAP_VECTOR_STATUS_COUNTS
        ),
        "routing_observation_count": (
            EXPECTED_LONG_CONTEXT_TAP_ROUTING_OBSERVATION_COUNT
        ),
        "authorization_consumed": True,
        "retry_under_same_protocol_authorized": False,
        "replication_opened": False,
        "evidence_stage": EXPECTED_LONG_CONTEXT_TAP_EVIDENCE_STAGE,
        "claim_classification": (
            EXPECTED_LONG_CONTEXT_TAP_CLAIM_CLASSIFICATION
        ),
        "package_file_bindings": {
            role: dict(entry)
            for role, entry in (
                EXPECTED_LONG_CONTEXT_TAP_PACKAGE_FILE_BINDINGS.items()
            )
        },
    }


def validate_inkling2_model_atlas_v4_contract(
    contract: dict[str, Any],
) -> dict[str, Any]:
    """Fail-closed validation of the frozen Inkling2 model-atlas v4 contract."""
    if not isinstance(contract, dict):
        return {
            "schema_version": CONTRACT_VALIDATION_SCHEMA_VERSION,
            "valid": False,
            "errors": ["contract_not_object"],
            "contract_id": None,
            "canonical_sha256": None,
        }
    errors: list[str] = []

    fixed = {
        "schema_version": CONTRACT_SCHEMA_VERSION,
        "contract_id": CONTRACT_ID,
        "read_model_schema_version": READ_MODEL_SCHEMA_VERSION,
        "read_model_id": READ_MODEL_ID,
        "read_model_evidence_class": READ_MODEL_EVIDENCE_CLASS,
        "read_model_claim_classification": READ_MODEL_CLAIM_CLASSIFICATION,
        "manifest_schema_version": MANIFEST_SCHEMA_VERSION,
        "validation_schema_version": VALIDATION_SCHEMA_VERSION,
        "catalog_id": CATALOG_ID,
        "catalog_schema_version": CATALOG_SCHEMA_VERSION,
        "catalog_canonical_sha256": CATALOG_CANONICAL_SHA256,
        "authority_state": "VIEW_ONLY",
        "scientific_claim_ready": False,
        "raw_payloads_included": False,
        "research_recomputation_allowed": False,
        "derived_diagnostics_allowed": list(
            EXPECTED_DERIVED_DIAGNOSTICS_ALLOWED
        ),
        "live_model_connection_authorized": False,
        "model_load_authorized": False,
        "expected_total_visit_state_count": EXPECTED_TOTAL_VISIT_STATE_COUNT,
        "expected_not_measured_visit_count": EXPECTED_NOT_MEASURED_VISIT_COUNT,
        "visit_level_evidence_state_policy": (
            EXPECTED_VISIT_LEVEL_EVIDENCE_STATE_POLICY
        ),
        "expected_v2_experiment_overlap_visit_count": (
            EXPECTED_V2_EXPERIMENT_OVERLAP_VISIT_COUNT
        ),
        "identical_prelude_visit_indices": list(
            IDENTICAL_PRELUDE_VISIT_INDICES
        ),
        "duplicate_loop_start_visits": list(DUPLICATE_LOOP_START_VISITS),
        "global_attention_layer_ids": list(GLOBAL_ATTENTION_LAYER_IDS),
        "sliding_window_layer_ids": list(SLIDING_WINDOW_LAYER_IDS),
        "attention_res_blocks": [list(block) for block in ATTENTION_RES_BLOCKS],
        "visit_block_ranges": dict(EXPECTED_VISIT_BLOCK_RANGES),
        "capture_authorization_flag": CAPTURE_AUTHORIZATION_FLAG,
        "capture_protocol_id": CAPTURE_PROTOCOL_ID,
        "capture_protocol_path": str(CAPTURE_PROTOCOL_PATH),
    }
    for field, expected in fixed.items():
        _check_fixed(contract, field, expected, errors)

    # Catalog digest must equal the deterministically rebuilt catalog digest.
    catalog = build_inkling2_model_catalog()
    computed_catalog_digest = canonical_json_sha256(catalog)
    if contract.get("catalog_canonical_sha256") != computed_catalog_digest:
        errors.append("catalog_canonical_digest_mismatch")

    # Model binding.
    model_binding = contract.get("model_binding")
    if not isinstance(model_binding, dict):
        errors.append("missing_contract_field:model_binding")
    else:
        expected_model_binding = {
            "model_id": observer.MODEL_ID,
            "base_model_id": observer.BASE_MODEL_ID,
            "architecture": observer.ARCHITECTURE,
            "model_type": observer.MODEL_TYPE,
            "text_model_type": observer.TEXT_MODEL_TYPE,
            "observer_frame_id": observer.OBSERVER_FRAME_ID,
            "hidden_size": observer.HIDDEN_SIZE,
            "num_hidden_layers": observer.NUM_HIDDEN_LAYERS,
            "visit_count": observer.VISIT_COUNT,
            "visit_state_count": observer.VISIT_COUNT + 1,
            "final_readout_index": observer.FINAL_READOUT_INDEX,
            "config_json_sha256": CONFIG_JSON_SHA256,
            "weight_index_sha256": WEIGHT_INDEX_SHA256,
            "checkpoint_file_count": len(observer.FROZEN_MODEL_FILES),
            "checkpoint_total_size_bytes": sum(
                int(item["size_bytes"])
                for item in observer.FROZEN_MODEL_FILES.values()
            ),
            "host_alias": observer.EXPECTED_RUNTIME["host_alias"],
            "host_address": observer.EXPECTED_RUNTIME["address"],
        }
        for field, expected in expected_model_binding.items():
            if model_binding.get(field) != expected:
                errors.append(f"invalid_contract_field:model_binding.{field}")

    # Loop core.
    loop_core = contract.get("loop_core")
    expected_loop_core = {
        "core_end": observer.LOOP_CORE_END,
        "core_start": observer.LOOP_CORE_START,
        "is_varloop": False,
        "num_passes": observer.LOOP_NUM_PASSES,
    }
    if loop_core != expected_loop_core:
        errors.append("invalid_contract_field:loop_core")

    # Aggregate (v2 experiment) package binding.
    aggregate_binding = contract.get("aggregate_package_binding")
    if not isinstance(aggregate_binding, dict):
        errors.append("missing_contract_field:aggregate_package_binding")
    else:
        expected_aggregate_binding = {
            "package_id": v1.EXPECTED_PACKAGE_ID,
            "one_shot_run_id": v1.EXPECTED_ONE_SHOT_RUN_ID,
            "protocol_id": v1.EXPECTED_PROTOCOL_ID,
            "protocol_canonical_sha256": v1.EXPECTED_PROTOCOL_CANONICAL_SHA256,
            "protocol_file_sha256": v1.EXPECTED_PROTOCOL_FILE_SHA256,
            "experiment_set_contract_id": (
                v1.EXPECTED_EXPERIMENT_SET_CONTRACT_ID
            ),
            "experiment_set_contract_canonical_sha256": (
                v1.EXPECTED_EXPERIMENT_SET_CONTRACT_CANONICAL_SHA256
            ),
            "role_counts": dict(v1.ROLE_COUNTS),
            "capture_visit_indices": list(
                V2_EXPERIMENT_CAPTURE_VISIT_INDICES
            ),
            "authorization_consumed": True,
            "replication_opened": False,
            "retry_under_same_protocol_authorized": False,
            "evidence_stage": "E2",
            "evidence_maturity": "EXPLORATORY_MODEL",
            "opened_group_count": EXPECTED_OPENED_GROUP_COUNT,
            "sealed_replication_group_count": (
                EXPECTED_SEALED_REPLICATION_GROUP_COUNT
            ),
            "sealed_replication_family": EXPECTED_SEALED_REPLICATION_FAMILY,
        }
        for field, expected in expected_aggregate_binding.items():
            _check_fixed(
                aggregate_binding,
                field,
                expected,
                errors,
                prefix="aggregate_package_binding.",
            )
        file_bindings = aggregate_binding.get("package_file_bindings")
        if not isinstance(file_bindings, dict) or set(file_bindings) != set(
            v1.AGGREGATE_PACKAGE_ROLES
        ):
            errors.append("invalid_aggregate_package_file_bindings")
        else:
            for role, name in v1.AGGREGATE_PACKAGE_ROLES.items():
                entry = file_bindings.get(role)
                if (
                    not isinstance(entry, dict)
                    or entry.get("path") != name
                    or not isinstance(entry.get("sha256"), str)
                    or not DIGEST_RE.fullmatch(str(entry.get("sha256")))
                    or not _is_int(entry.get("size_bytes"))
                    or int(entry.get("size_bytes", 0)) <= 0
                ):
                    errors.append(
                        f"invalid_aggregate_package_file_binding:{role}"
                    )

    # Full-model capture package binding.
    capture_binding = contract.get("capture_package_binding")
    if not isinstance(capture_binding, dict):
        errors.append("missing_contract_field:capture_package_binding")
    else:
        expected_capture_binding = {
            "protocol_id": CAPTURE_PROTOCOL_ID,
            "protocol_path": str(CAPTURE_PROTOCOL_PATH),
            "protocol_canonical_sha256": CAPTURE_PROTOCOL_CANONICAL_SHA256,
            "protocol_file_sha256": CAPTURE_PROTOCOL_FILE_SHA256,
            "authorization_flag": CAPTURE_AUTHORIZATION_FLAG,
            "reserved_run_id": CAPTURE_RESERVED_RUN_ID,
            "opened_group_count": EXPECTED_OPENED_GROUP_COUNT,
            "sealed_replication_group_count": (
                EXPECTED_SEALED_REPLICATION_GROUP_COUNT
            ),
            "sealed_replication_family": EXPECTED_SEALED_REPLICATION_FAMILY,
            "replication_opened": False,
            "capture_visit_indices": list(CAPTURE_VISIT_INDICES),
            "visit_state_count": EXPECTED_TOTAL_VISIT_STATE_COUNT,
            "authorization_consumed": True,
            "retry_under_same_protocol_authorized": False,
            "analysis_performed": False,
            "atlas_admission_established": False,
            "evidence_stage": "E1",
            "claim_classification": CAPTURE_CLAIM_CLASSIFICATION,
            "package_contract_file_set": list(
                EXPECTED_CAPTURE_PACKAGE_CONTRACT_FILE_SET
            ),
            "supersedes_consumed_run_id": (
                v2.capture_module.EXPECTED_SUPERSEDES_PROTOCOL[
                    "consumed_run_id"
                ]
            ),
            "supersedes_protocol_id": (
                v2.capture_module.EXPECTED_SUPERSEDES_PROTOCOL[
                    "protocol_id"
                ]
            ),
            "supersedes_protocol_canonical_sha256": (
                v2.capture_module.EXPECTED_SUPERSEDES_PROTOCOL[
                    "canonical_sha256"
                ]
            ),
            "degenerate_visit_policy": (
                v2.capture_module.DEGENERATE_VISIT_POLICY
            ),
            "vector_status_enum": list(VECTOR_STATUS_ENUM),
            "visit_row_schema_version": (
                v2.capture_module.VISIT_VECTORS_SCHEMA_VERSION
            ),
        }
        for field, expected in expected_capture_binding.items():
            _check_fixed(
                capture_binding,
                field,
                expected,
                errors,
                prefix="capture_package_binding.",
            )

    # Module-tap capture package binding (v1).
    module_tap_binding = contract.get("module_tap_package_binding")
    if not isinstance(module_tap_binding, dict):
        errors.append("missing_contract_field:module_tap_package_binding")
    else:
        expected_module_tap_binding = {
            "protocol_id": MODULE_TAP_PROTOCOL_ID,
            "protocol_path": str(MODULE_TAP_PROTOCOL_PATH),
            "protocol_canonical_sha256": (
                MODULE_TAP_PROTOCOL_CANONICAL_SHA256
            ),
            "protocol_file_sha256": MODULE_TAP_PROTOCOL_FILE_SHA256,
            "authorization_flag": MODULE_TAP_AUTHORIZATION_FLAG,
            "reserved_run_id": MODULE_TAP_ONE_SHOT_RUN_ID,
            "package_id": MODULE_TAP_PACKAGE_ID,
            "tap_ids": list(MODULE_TAP_TAP_IDS),
            "tap_visit_count_per_group": (
                v3.EXPECTED_MODULE_TAP_TAP_VISIT_COUNT_PER_GROUP
            ),
            "group_count": EXPECTED_MODULE_TAP_GROUP_COUNT,
            "visit_state_count": v3.EXPECTED_MODULE_TAP_VISIT_STATE_COUNT,
            "measured_vector_count": (
                v3.EXPECTED_MODULE_TAP_MEASURED_VECTOR_COUNT
            ),
            "abstained_vector_count": (
                v3.EXPECTED_MODULE_TAP_ABSTAINED_VECTOR_COUNT
            ),
            "not_applicable_count": (
                v3.EXPECTED_MODULE_TAP_NOT_APPLICABLE_COUNT
            ),
            "vector_status_counts": dict(
                v3.EXPECTED_MODULE_TAP_VECTOR_STATUS_COUNTS
            ),
            "authorization_consumed": True,
            "retry_under_same_protocol_authorized": False,
            "replication_opened": False,
            "evidence_stage": v3.EXPECTED_MODULE_TAP_EVIDENCE_STAGE,
            "claim_classification": (
                v3.EXPECTED_MODULE_TAP_CLAIM_CLASSIFICATION
            ),
        }
        for field, expected in expected_module_tap_binding.items():
            _check_fixed(
                module_tap_binding,
                field,
                expected,
                errors,
                prefix="module_tap_package_binding.",
            )
        file_bindings = module_tap_binding.get("package_file_bindings")
        if not isinstance(file_bindings, dict) or set(file_bindings) != set(
            EXPECTED_MODULE_TAP_PACKAGE_FILE_BINDINGS
        ):
            errors.append(
                "invalid_contract_field:"
                "module_tap_package_binding.package_file_bindings"
            )
        else:
            for role, expected_entry in (
                EXPECTED_MODULE_TAP_PACKAGE_FILE_BINDINGS.items()
            ):
                if file_bindings.get(role) != expected_entry:
                    errors.append(
                        f"invalid_module_tap_package_file_binding:{role}"
                    )

    # Module-tap diagnostics binding (v1).
    diagnostics_binding = contract.get("module_tap_diagnostics_binding")
    if not isinstance(diagnostics_binding, dict):
        errors.append("missing_contract_field:module_tap_diagnostics_binding")
    else:
        for field, expected in (
            EXPECTED_MODULE_TAP_DIAGNOSTICS_BINDING.items()
        ):
            _check_fixed(
                diagnostics_binding,
                field,
                expected,
                errors,
                prefix="module_tap_diagnostics_binding.",
            )

    # Long-context module-tap/routing capture v2 package binding.
    long_context_binding = contract.get(
        "long_context_module_tap_routing_binding"
    )
    if not isinstance(long_context_binding, dict):
        errors.append(
            "missing_contract_field:long_context_module_tap_routing_binding"
        )
    else:
        for field, expected in (
            _expected_long_context_tap_package_binding().items()
        ):
            _check_fixed(
                long_context_binding,
                field,
                expected,
                errors,
                prefix="long_context_module_tap_routing_binding.",
            )

    # Long-context module-tap/routing diagnostics v2 binding.
    long_context_diagnostics_binding = contract.get(
        "long_context_module_tap_diagnostics_binding"
    )
    if not isinstance(long_context_diagnostics_binding, dict):
        errors.append(
            "missing_contract_field:"
            "long_context_module_tap_diagnostics_binding"
        )
    else:
        for field, expected in (
            EXPECTED_LONG_CONTEXT_TAP_DIAGNOSTICS_BINDING.items()
        ):
            _check_fixed(
                long_context_diagnostics_binding,
                field,
                expected,
                errors,
                prefix="long_context_module_tap_diagnostics_binding.",
            )

    # Loop dynamics binding.
    loop_binding = contract.get("loop_dynamics_binding")
    if not isinstance(loop_binding, dict):
        errors.append("missing_contract_field:loop_dynamics_binding")
    else:
        expected_loop_binding = {
            "schema_version": v2.LOOP_DYNAMICS_SCHEMA_VERSION,
            "metric_names": list(observer.FORMAL_V1_METRIC_NAMES),
            "loop_core_layer_ids": list(LOOP_CORE_LAYERS),
            "pass_indices": [0, 1, 2],
            "transition_pairs": [list(pair) for pair in LOOP_TRANSITION_PAIRS],
            "identical_prelude_visit_indices": list(
                IDENTICAL_PRELUDE_VISIT_INDICES
            ),
            "vector_distance": LOOP_VECTOR_DISTANCE,
            "diagnostic_only": True,
            "claim_upgrade": False,
            "gate_effect": "none",
            "group_count": EXPECTED_OPENED_GROUP_COUNT,
        }
        for field, expected in expected_loop_binding.items():
            _check_fixed(
                loop_binding,
                field,
                expected,
                errors,
                prefix="loop_dynamics_binding.",
            )

    # Allow-lists and enumerations.
    allowed_checks = {
        "allowed_capture_interface_states": [CAPTURE_INTERFACE_STATE],
        "allowed_g5_classifications": list(EXPECTED_G5_CLASSIFICATIONS),
        "allowed_gate_outcomes": list(EXPECTED_GATE_OUTCOMES),
        "allowed_module_family_ids": list(MODULE_FAMILY_IDS),
        "allowed_visit_evidence_states": list(VISIT_EVIDENCE_STATES),
    }
    for field, expected in allowed_checks.items():
        if contract.get(field) != expected:
            errors.append(f"invalid_contract_field:{field}")

    # Package file set and roles.
    if contract.get("package_file_set") != list(PACKAGE_FILE_SET):
        errors.append("invalid_contract_field:package_file_set")
    if contract.get("package_roles") != dict(EXPECTED_PACKAGE_ROLES):
        errors.append("invalid_contract_field:package_roles")
    if contract.get("aggregate_package_file_names") != list(
        v1.AGGREGATE_PACKAGE_ROLES.values()
    ):
        errors.append("invalid_contract_field:aggregate_package_file_names")
    if contract.get("aggregate_package_roles") != dict(
        v1.AGGREGATE_PACKAGE_ROLES
    ):
        errors.append("invalid_contract_field:aggregate_package_roles")

    # Required field lists.
    required_lists = {
        "required_layer_fields": list(EXPECTED_LAYER_FIELDS),
        "required_visit_fields": list(EXPECTED_VISIT_FIELDS),
        "required_observer_frame_fields": list(EXPECTED_OBSERVER_FRAME_FIELDS),
        "required_source_binding_fields": list(
            EXPECTED_SOURCE_BINDING_FIELDS
        ),
        "required_top_level_fields": list(EXPECTED_TOP_LEVEL_FIELDS),
        "required_loop_layer_fields": list(EXPECTED_LOOP_LAYER_FIELDS),
        "required_pass_transition_fields": list(
            EXPECTED_PASS_TRANSITION_FIELDS
        ),
        "required_identical_prelude_fields": list(
            EXPECTED_IDENTICAL_PRELUDE_FIELDS
        ),
    }
    for field, expected in required_lists.items():
        values = contract.get(field)
        if (
            not isinstance(values, list)
            or len(values) != len(set(map(str, values)))
            or set(expected) - set(map(str, values))
        ):
            errors.append(f"invalid_contract_field:{field}")

    # Prohibited keys / claims.
    prohibited_keys = contract.get("prohibited_keys")
    if (
        not isinstance(prohibited_keys, list)
        or not all(isinstance(item, str) and item for item in prohibited_keys)
        or len(prohibited_keys) != len(set(prohibited_keys))
        or not set(PROHIBITED_FIELD_NAMES) <= set(prohibited_keys)
    ):
        errors.append("invalid_contract_field:prohibited_keys")
    prohibited_claims = contract.get("prohibited_claims")
    if (
        not isinstance(prohibited_claims, list)
        or not all(
            isinstance(item, str) and item for item in prohibited_claims
        )
        or len(prohibited_claims) != len(set(prohibited_claims))
        or not set(EXPECTED_PROHIBITED_CLAIMS) <= set(prohibited_claims)
    ):
        errors.append("invalid_contract_field:prohibited_claims")
    claims_not_supported = contract.get("claims_not_supported")
    if (
        not isinstance(claims_not_supported, list)
        or not claims_not_supported
        or not all(
            isinstance(item, str) and item for item in claims_not_supported
        )
    ):
        errors.append("invalid_contract_field:claims_not_supported")

    # Renderer permissions.
    permissions = contract.get("renderer_permissions")
    if not isinstance(permissions, dict):
        errors.append("missing_contract_field:renderer_permissions")
    else:
        allowed_permissions = permissions.get("allowed")
        forbidden_permissions = permissions.get("forbidden")
        if (
            not isinstance(allowed_permissions, list)
            or not all(
                isinstance(item, str) and item for item in allowed_permissions
            )
            or not set(EXPECTED_RENDERER_ALLOWED) <= set(allowed_permissions)
        ):
            errors.append("invalid_contract_field:renderer_permissions.allowed")
        if (
            not isinstance(forbidden_permissions, list)
            or not all(
                isinstance(item, str) and item
                for item in forbidden_permissions
            )
            or not set(EXPECTED_RENDERER_FORBIDDEN)
            <= set(forbidden_permissions)
        ):
            errors.append(
                "invalid_contract_field:renderer_permissions.forbidden"
            )

    claim_boundary = contract.get("claim_boundary")
    if not isinstance(claim_boundary, str) or not claim_boundary.strip():
        errors.append("invalid_contract_field:claim_boundary")

    observed_digest = canonical_json_sha256(contract)
    if observed_digest != CONTRACT_CANONICAL_SHA256:
        errors.append("contract_canonical_digest_mismatch")

    return {
        "schema_version": CONTRACT_VALIDATION_SCHEMA_VERSION,
        "valid": not errors,
        "errors": sorted(set(errors)),
        "contract_id": contract.get("contract_id"),
        "canonical_sha256": observed_digest,
    }


# ---------------------------------------------------------------------------
# 2. Long-context module-tap/routing package helpers
# ---------------------------------------------------------------------------


def _long_context_tap_files(
    long_context_module_tap_package: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    files = long_context_module_tap_package.get("files")
    if not isinstance(files, dict):
        raise ValueError(
            "Inkling2 long-context module-tap package files are missing"
        )
    resolved: dict[str, dict[str, Any]] = {}
    for role in ("plan", "visit_vectors", "summary", "manifest"):
        entry = files.get(role)
        if not isinstance(entry, dict):
            raise ValueError(
                "Inkling2 long-context module-tap package file is missing: "
                f"{role}"
            )
        resolved[role] = entry
    return resolved


def _long_context_tap_payloads(
    long_context_module_tap_package: dict[str, Any],
) -> tuple[
    dict[str, Any],
    list[dict[str, Any]],
    dict[str, Any],
    dict[str, Any],
]:
    payloads = long_context_module_tap_package.get("payloads")
    if not isinstance(payloads, dict):
        raise ValueError(
            "Inkling2 long-context module-tap package payloads are missing"
        )
    plan = _require_dict(
        payloads.get("plan"), "long_context_module_tap.payloads.plan"
    )
    rows = _dict_list(payloads.get("rows"))
    summary = _require_dict(
        payloads.get("summary"), "long_context_module_tap.payloads.summary"
    )
    manifest = _require_dict(
        payloads.get("manifest"), "long_context_module_tap.payloads.manifest"
    )
    if len(rows) != EXPECTED_LONG_CONTEXT_TAP_GROUP_COUNT:
        raise ValueError(
            "Inkling2 long-context module-tap package row count drifted: "
            f"expected {EXPECTED_LONG_CONTEXT_TAP_GROUP_COUNT}, "
            f"observed {len(rows)}"
        )
    return plan, rows, summary, manifest


def _validate_long_context_against_contract(
    *,
    long_context_module_tap_package: dict[str, Any],
    plan: dict[str, Any],
    summary: dict[str, Any],
    manifest: dict[str, Any],
    contract: dict[str, Any],
) -> dict[str, Any]:
    binding = contract.get("long_context_module_tap_routing_binding")
    if not isinstance(binding, dict):
        raise ValueError(
            "Inkling2 long-context module-tap contract binding is missing"
        )
    prompt_family_binding = plan.get("prompt_family_binding")
    prompt_family_id = (
        prompt_family_binding.get("family_id")
        if isinstance(prompt_family_binding, dict)
        else None
    )
    observed: dict[str, Any] = {
        "package_id": manifest.get("package_id"),
        "one_shot_run_id": manifest.get("one_shot_run_id"),
        "protocol_id": manifest.get("protocol_id"),
        "protocol_canonical_sha256": manifest.get(
            "protocol_canonical_sha256"
        ),
        "protocol_file_sha256": plan.get("protocol_file_sha256"),
        "prompt_family_id": prompt_family_id,
        "prompt_count": summary.get("prompt_count"),
        "group_count": summary.get("group_count"),
        "visit_state_count": summary.get("visit_state_count"),
        "active_token_count": summary.get("active_token_count"),
        "min_prompt_token_count": summary.get("min_prompt_token_count"),
        "max_prompt_token_count": summary.get("max_prompt_token_count"),
        "sliding_window_size": summary.get("sliding_window_size"),
        "all_prompts_exceed_sliding_window": summary.get(
            "all_prompts_exceed_sliding_window"
        ),
        "tap_ids": summary.get("tap_ids"),
        "tap_visit_count_per_group": summary.get(
            "tap_visit_count_per_group"
        ),
        "measured_vector_count": summary.get("measured_vector_count"),
        "abstained_vector_count": summary.get("abstained_vector_count"),
        "not_applicable_count": summary.get("not_applicable_count"),
        "vector_status_counts": summary.get("vector_status_counts"),
        "routing_observation_count": summary.get(
            "routing_observation_count"
        ),
        "authorization_consumed": summary.get("authorization_consumed"),
        "retry_under_same_protocol_authorized": summary.get(
            "retry_under_same_protocol_authorized"
        ),
        "replication_opened": summary.get("replication_opened"),
        "evidence_stage": summary.get("evidence_stage"),
        "claim_classification": EXPECTED_LONG_CONTEXT_TAP_CLAIM_CLASSIFICATION,
    }
    if summary.get("claim_classification") != (
        module_tap_capture_v2.CAPTURE_CLAIM_CLASSIFICATION
    ):
        raise ValueError(
            "Inkling2 long-context module-tap summary claim_classification "
            "drifted"
        )
    for field, value in observed.items():
        contract_field = (
            "reserved_run_id" if field == "one_shot_run_id" else field
        )
        if binding.get(contract_field) != value:
            raise ValueError(
                "Inkling2 long-context module-tap package drifted from "
                f"contract: {field}"
            )
    if observed["prompt_family_id"] != LONG_CONTEXT_TAP_PROMPT_FAMILY_ID:
        raise ValueError(
            "Inkling2 long-context module-tap package prompt_family_id drifted"
        )
    if observed["authorization_consumed"] is not True:
        raise ValueError(
            "Inkling2 long-context module-tap package authorization_consumed "
            "must be True"
        )
    if observed["retry_under_same_protocol_authorized"] is not False:
        raise ValueError(
            "Inkling2 long-context module-tap package retry must not be "
            "authorized"
        )
    if observed["replication_opened"] is not False:
        raise ValueError(
            "Inkling2 long-context module-tap package replication_opened drift"
        )
    if (
        not isinstance(observed["tap_ids"], list)
        or observed["tap_ids"] != list(LONG_CONTEXT_TAP_TAP_IDS)
    ):
        raise ValueError(
            "Inkling2 long-context module-tap package tap_ids drifted"
        )
    for field in (
        "package_id",
        "one_shot_run_id",
        "protocol_id",
        "protocol_canonical_sha256",
    ):
        if long_context_module_tap_package.get(field) != observed[field]:
            raise ValueError(
                f"Inkling2 long-context module-tap ingestion drifted: {field}"
            )
    files = _long_context_tap_files(long_context_module_tap_package)
    file_bindings = binding.get("package_file_bindings")
    if not isinstance(file_bindings, dict):
        raise ValueError(
            "Inkling2 long-context module-tap contract package file bindings "
            "are missing"
        )
    for role in ("plan", "visit_vectors", "summary", "manifest"):
        expected = file_bindings.get(role)
        actual = files.get(role, {})
        if (
            not isinstance(expected, dict)
            or actual.get("file_name") != expected.get("path")
            or actual.get("sha256") != expected.get("sha256")
            or not _is_int(actual.get("size_bytes"))
            or int(actual.get("size_bytes", -1))
            != int(expected.get("size_bytes", -2))
        ):
            raise ValueError(
                "Inkling2 long-context module-tap package file binding "
                f"drifted: {role}"
            )
    return observed


def _long_context_package_section(
    *,
    long_context_module_tap_package: dict[str, Any],
    observed: dict[str, Any],
) -> dict[str, Any]:
    return {
        "package_id": observed["package_id"],
        "one_shot_run_id": observed["one_shot_run_id"],
        "protocol_id": observed["protocol_id"],
        "protocol_canonical_sha256": observed["protocol_canonical_sha256"],
        "protocol_file_sha256": observed["protocol_file_sha256"],
        "prompt_family_id": observed["prompt_family_id"],
        "prompt_count": int(observed["prompt_count"]),
        "group_count": int(observed["group_count"]),
        "visit_state_count": int(observed["visit_state_count"]),
        "active_token_count": int(observed["active_token_count"]),
        "min_prompt_token_count": int(observed["min_prompt_token_count"]),
        "max_prompt_token_count": int(observed["max_prompt_token_count"]),
        "sliding_window_size": int(observed["sliding_window_size"]),
        "all_prompts_exceed_sliding_window": bool(
            observed["all_prompts_exceed_sliding_window"]
        ),
        "tap_ids": list(observed["tap_ids"]),
        "tap_visit_count_per_group": int(
            observed["tap_visit_count_per_group"]
        ),
        "measured_vector_count": int(observed["measured_vector_count"]),
        "abstained_vector_count": int(observed["abstained_vector_count"]),
        "not_applicable_count": int(observed["not_applicable_count"]),
        "vector_status_counts": {
            str(key): int(value)
            for key, value in dict(observed["vector_status_counts"]).items()
        },
        "routing_observation_count": int(
            observed["routing_observation_count"]
        ),
        "authorization_consumed": True,
        "retry_under_same_protocol_authorized": False,
        "replication_opened": False,
        "evidence_stage": observed["evidence_stage"],
        "claim_classification": observed["claim_classification"],
        "source_package_path_outside_git": str(
            long_context_module_tap_package.get("package_dir")
        ),
        "source_binding_id": LONG_CONTEXT_TAP_PACKAGE_BINDING_ID,
    }


def _validate_long_context_diagnostics_against_contract(
    diagnostics: dict[str, Any],
    contract: dict[str, Any],
) -> None:
    if not isinstance(contract, dict):
        raise ValueError("Inkling2 model atlas v4 contract is missing")
    binding = contract.get("long_context_module_tap_diagnostics_binding")
    if not isinstance(binding, dict):
        raise ValueError(
            "Inkling2 long-context diagnostics contract binding is missing"
        )
    counts = (
        diagnostics.get("counts")
        if isinstance(diagnostics.get("counts"), dict)
        else {}
    )
    routing = (
        diagnostics.get("routing_summary")
        if isinstance(diagnostics.get("routing_summary"), dict)
        else {}
    )
    cross = (
        diagnostics.get("cross_tap_identity_check")
        if isinstance(diagnostics.get("cross_tap_identity_check"), dict)
        else {}
    )
    prelude = (
        diagnostics.get("identical_prelude_check")
        if isinstance(diagnostics.get("identical_prelude_check"), dict)
        else {}
    )
    attention_entries = _dict_list(
        diagnostics.get("attention_kind_summary")
    )
    visit_entry_prelude = (
        prelude.get("visit_entry")
        if isinstance(prelude.get("visit_entry"), dict)
        else {}
    )
    attention_kind_visit_counts = {
        str(entry.get("attention_kind")): int(entry.get("visit_count", 0))
        for entry in attention_entries
    }
    attention_kind_full_coverage_visit_counts = {
        str(entry.get("attention_kind")): int(
            entry.get("full_coverage_visit_count", 0)
        )
        for entry in attention_entries
    }
    observed = {
        "schema_version": diagnostics.get("schema_version"),
        "diagnostic_only": diagnostics.get("diagnostic_only"),
        "claim_upgrade": diagnostics.get("claim_upgrade"),
        "gate_effect": diagnostics.get("gate_effect"),
        "group_count": diagnostics.get("group_count"),
        "prompt_count": counts.get("prompt_count"),
        "state_tap_ids": diagnostics.get("state_tap_ids"),
        "routing_tap_id": diagnostics.get("routing_tap_id"),
        "routing_visit_count": routing.get("visit_count"),
        "routing_top_k": routing.get("top_k"),
        "routing_num_experts": routing.get("num_experts"),
        "subblock_visit_count": counts.get("subblock_visit_count"),
        "subblock_transition_count": counts.get("subblock_transition_count"),
        "loop_pass_layer_count": counts.get("loop_pass_layer_count"),
        "identical_prelude_visit_indices": visit_entry_prelude.get(
            "visit_indices"
        ),
        "cross_tap_identity_compared_visit_count": cross.get(
            "compared_visit_count"
        ),
        "cross_tap_identity_excluded_visits": cross.get(
            "excluded_visit_indices"
        ),
        "attention_kind_visit_counts": attention_kind_visit_counts,
        "attention_kind_full_coverage_visit_counts": (
            attention_kind_full_coverage_visit_counts
        ),
    }
    for field, value in observed.items():
        if binding.get(field) != value:
            raise ValueError(
                "Inkling2 long-context module-tap diagnostics drifted from "
                f"contract: {field}"
            )
    context = (
        diagnostics.get("context_length_summary")
        if isinstance(diagnostics.get("context_length_summary"), dict)
        else {}
    )
    expected_context = binding.get("context_length_summary")
    if not isinstance(expected_context, dict):
        raise ValueError(
            "Inkling2 long-context diagnostics context_length_summary binding "
            "is missing"
        )
    for field, expected in expected_context.items():
        if context.get(field) != expected:
            raise ValueError(
                "Inkling2 long-context module-tap diagnostics drifted from "
                f"contract: context_length_summary.{field}"
            )
    if binding.get("source_binding_id") != (
        LONG_CONTEXT_TAP_DIAGNOSTICS_BINDING_ID
    ):
        raise ValueError(
            "Inkling2 long-context diagnostics source_binding_id drifted"
        )
    if diagnostics.get("source_binding_id") != (
        module_tap_diagnostics_v2.SOURCE_BINDING_ID
    ):
        raise ValueError(
            "Inkling2 long-context diagnostics internal source_binding_id "
            "drifted"
        )


# ---------------------------------------------------------------------------
# 3. Read model builder
# ---------------------------------------------------------------------------


def _load_v3_base_contract() -> dict[str, Any]:
    path = Path(__file__).resolve().parents[2] / v3.CONTRACT_PATH
    contract = load_json_object(path)
    validation = v3.validate_inkling2_model_atlas_v3_contract(contract)
    if not validation["valid"]:
        raise ValueError(
            "invalid Inkling2 model atlas v3 base contract: "
            f"{validation['errors']}"
        )
    return contract


def _make_source_binding(
    *,
    binding_id: str,
    artifact_id: str,
    digest: str,
    pointer: str,
    frame_id: str,
    evidence_class: str,
    claim_classification: str,
    rendered_fields: list[str],
) -> dict[str, Any]:
    return {
        "source_binding_id": binding_id,
        "artifact_id": artifact_id,
        "canonical_sha256": digest,
        "json_pointer": pointer,
        "observer_frame_id": frame_id,
        "split_role": "NOT_APPLICABLE",
        "evidence_class": evidence_class,
        "claim_classification": claim_classification,
        "rendered_fields": rendered_fields,
    }


def build_inkling2_model_atlas_v4_read_model(
    *,
    catalog: dict[str, Any],
    aggregate_package: dict[str, Any],
    capture_package: dict[str, Any],
    module_tap_package: dict[str, Any],
    long_context_module_tap_package: dict[str, Any],
    contract: dict[str, Any],
    created_at: str,
) -> dict[str, Any]:
    """Build the metadata-only Inkling2 Model Atlas v4 read model."""
    catalog_validation = validate_inkling2_model_catalog(catalog)
    if not catalog_validation["valid"]:
        raise ValueError(
            f"invalid Inkling2 model catalog: {catalog_validation['errors']}"
        )
    contract_validation = validate_inkling2_model_atlas_v4_contract(contract)
    if not contract_validation["valid"]:
        raise ValueError(
            "invalid Inkling2 model atlas v4 contract: "
            f"{contract_validation['errors']}"
        )
    if not isinstance(aggregate_package, dict) or aggregate_package.get(
        "valid"
    ) is not True:
        raise ValueError("Inkling2 aggregate package is not valid")
    if not isinstance(capture_package, dict) or capture_package.get(
        "valid"
    ) is not True:
        raise ValueError("Inkling2 capture package is not valid")
    if not isinstance(module_tap_package, dict) or module_tap_package.get(
        "valid"
    ) is not True:
        raise ValueError("Inkling2 module-tap package is not valid")
    if not isinstance(
        long_context_module_tap_package, dict
    ) or long_context_module_tap_package.get("valid") is not True:
        raise ValueError(
            "Inkling2 long-context module-tap package is not valid"
        )
    if not isinstance(created_at, str) or not created_at:
        raise ValueError("created_at must be a nonempty string")

    v3_contract = _load_v3_base_contract()
    read_model = v3.build_inkling2_model_atlas_v3_read_model(
        catalog=catalog,
        aggregate_package=aggregate_package,
        capture_package=capture_package,
        module_tap_package=module_tap_package,
        contract=v3_contract,
        created_at=created_at,
    )

    (
        long_context_plan,
        _long_context_rows,
        long_context_summary,
        long_context_manifest,
    ) = _long_context_tap_payloads(long_context_module_tap_package)
    long_context_files = _long_context_tap_files(
        long_context_module_tap_package
    )
    long_context_observed = _validate_long_context_against_contract(
        long_context_module_tap_package=long_context_module_tap_package,
        plan=long_context_plan,
        summary=long_context_summary,
        manifest=long_context_manifest,
        contract=contract,
    )
    long_context_section = _long_context_package_section(
        long_context_module_tap_package=long_context_module_tap_package,
        observed=long_context_observed,
    )
    long_context_diagnostics = (
        module_tap_diagnostics_v2.build_module_tap_diagnostics_v2(
            tap_package=long_context_module_tap_package,
            catalog=catalog,
        )
    )
    _validate_long_context_diagnostics_against_contract(
        long_context_diagnostics, contract
    )
    for field in (
        "measured_vector_count",
        "abstained_vector_count",
        "not_applicable_count",
        "routing_observation_count",
    ):
        if int(long_context_diagnostics["counts"][field]) != int(
            long_context_section[field]
        ):
            raise ValueError(
                "Inkling2 long-context module-tap diagnostics count drifted: "
                f"{field}"
            )

    contract_digest = canonical_json_sha256(contract)
    read_model["schema_version"] = READ_MODEL_SCHEMA_VERSION
    read_model["read_model_id"] = READ_MODEL_ID
    read_model["contract_ref"] = {
        "contract_id": CONTRACT_ID,
        "path": str(CONTRACT_PATH),
        "canonical_sha256": contract_digest,
    }

    lineage_nodes = list(read_model["lineage_nodes"])
    lineage_nodes.extend(
        [
            {
                "artifact_id": LONG_CONTEXT_TAP_PROTOCOL_ID,
                "artifact_kind": "EXECUTION_PROTOCOL",
                "label": (
                    "Frozen Inkling-2-Mini long-context module-tap/routing "
                    "capture protocol"
                ),
                "schema_version": LONG_CONTEXT_TAP_SCHEMA_VERSION,
                "canonical_sha256": (
                    LONG_CONTEXT_TAP_PROTOCOL_CANONICAL_SHA256
                ),
                "artifact_validity": "VALID",
                "gate_outcome": "NOT_RUN",
                "evidence_maturity": "CONTRACT",
                "authority_state": "VIEW_ONLY",
                "evidence_class": (
                    LONG_CONTEXT_TAP_PROTOCOL_EVIDENCE_CLASS
                ),
                "claim_classification": (
                    LONG_CONTEXT_TAP_PROTOCOL_CLAIM_CLASSIFICATION
                ),
            },
            {
                "artifact_id": long_context_observed["package_id"],
                "artifact_kind": (
                    "LONG_CONTEXT_MODULE_TAP_ROUTING_CAPTURE_PACKAGE"
                ),
                "label": (
                    "Executed Inkling-2-Mini long-context module-tap/routing "
                    "aggregate-only capture"
                ),
                "schema_version": (
                    LONG_CONTEXT_TAP_PACKAGE_SCHEMA_VERSION
                ),
                "canonical_sha256": canonical_json_sha256(
                    long_context_manifest
                ),
                "artifact_validity": "VALID",
                "gate_outcome": "PASS",
                "evidence_maturity": "EXPLORATORY_MODEL",
                "authority_state": "VIEW_ONLY",
                "evidence_class": (
                    LONG_CONTEXT_TAP_PACKAGE_EVIDENCE_CLASS
                ),
                "claim_classification": str(
                    long_context_summary["claim_classification"]
                ),
            },
            {
                "artifact_id": (
                    LONG_CONTEXT_TAP_DIAGNOSTICS_ARTIFACT_ID
                ),
                "artifact_kind": "MODULE_TAP_ROUTING_DIAGNOSTICS",
                "label": (
                    "Descriptive long-context module-tap and MoE routing "
                    "diagnostics"
                ),
                "schema_version": (
                    LONG_CONTEXT_TAP_DIAGNOSTICS_SCHEMA_VERSION
                ),
                "canonical_sha256": canonical_json_sha256(
                    long_context_diagnostics
                ),
                "artifact_validity": "VALID",
                "gate_outcome": "PASS",
                "evidence_maturity": "EXPLORATORY_MODEL",
                "authority_state": "VIEW_ONLY",
                "evidence_class": (
                    LONG_CONTEXT_TAP_DIAGNOSTICS_EVIDENCE_CLASS
                ),
                "claim_classification": (
                    LONG_CONTEXT_TAP_DIAGNOSTICS_CLAIM_CLASSIFICATION
                ),
            },
        ]
    )
    read_model["lineage_nodes"] = lineage_nodes

    lineage_edges = list(read_model["lineage_edges"])
    lineage_edges.extend(
        [
            {
                "from_artifact_id": LONG_CONTEXT_TAP_PROTOCOL_ID,
                "to_artifact_id": long_context_observed["package_id"],
                "relation": "GENERATES",
            },
            {
                "from_artifact_id": long_context_observed["package_id"],
                "to_artifact_id": (
                    LONG_CONTEXT_TAP_DIAGNOSTICS_ARTIFACT_ID
                ),
                "relation": "GENERATES",
            },
            {
                "from_artifact_id": str(catalog["catalog_id"]),
                "to_artifact_id": (
                    LONG_CONTEXT_TAP_DIAGNOSTICS_ARTIFACT_ID
                ),
                "relation": "VALIDATES",
            },
        ]
    )
    read_model["lineage_edges"] = lineage_edges

    source_artifacts = list(read_model["source_artifacts"])
    for artifact_id, role, file_role in (
        (
            LONG_CONTEXT_TAP_PACKAGE_PLAN_ARTIFACT_ID,
            "long_context_module_tap_plan",
            "plan",
        ),
        (
            LONG_CONTEXT_TAP_PACKAGE_VECTORS_ARTIFACT_ID,
            "long_context_module_tap_vectors",
            "visit_vectors",
        ),
        (
            LONG_CONTEXT_TAP_PACKAGE_SUMMARY_ARTIFACT_ID,
            "long_context_module_tap_summary",
            "summary",
        ),
        (
            LONG_CONTEXT_TAP_PACKAGE_MANIFEST_ARTIFACT_ID,
            "long_context_module_tap_manifest",
            "manifest",
        ),
    ):
        source_artifacts.append(
            {
                "artifact_id": artifact_id,
                "role": role,
                "path": long_context_files[file_role]["path"],
                "sha256": long_context_files[file_role]["sha256"],
                "size_bytes": long_context_files[file_role]["size_bytes"],
                "canonical_sha256": long_context_files[file_role][
                    "canonical_sha256"
                ],
            }
        )
    read_model["source_artifacts"] = source_artifacts

    source_bindings = list(read_model["source_bindings"])
    frame_id = str(read_model["observer_frame"]["observer_frame_id"])
    for binding in source_bindings:
        if binding.get("source_binding_id") == "binding_model_atlas_contract":
            binding["artifact_id"] = CONTRACT_ID
            binding["canonical_sha256"] = contract_digest
    source_bindings.extend(
        [
            _make_source_binding(
                binding_id=LONG_CONTEXT_TAP_PACKAGE_BINDING_ID,
                artifact_id=(
                    LONG_CONTEXT_TAP_PACKAGE_MANIFEST_ARTIFACT_ID
                ),
                digest=str(
                    long_context_files["manifest"]["canonical_sha256"]
                ),
                pointer="/package_id",
                frame_id=frame_id,
                evidence_class=(
                    LONG_CONTEXT_TAP_PACKAGE_EVIDENCE_CLASS
                ),
                claim_classification=str(
                    long_context_summary["claim_classification"]
                ),
                rendered_fields=[
                    "package_id",
                    "one_shot_run_id",
                    "protocol_id",
                    "prompt_count",
                    "active_token_count",
                    "measured_vector_count",
                    "abstained_vector_count",
                    "not_applicable_count",
                    "routing_observation_count",
                    "authorization_consumed",
                    "replication_opened",
                ],
            ),
            _make_source_binding(
                binding_id=LONG_CONTEXT_TAP_DIAGNOSTICS_BINDING_ID,
                artifact_id=(
                    LONG_CONTEXT_TAP_PACKAGE_VECTORS_ARTIFACT_ID
                ),
                digest=str(
                    long_context_files["visit_vectors"]["canonical_sha256"]
                ),
                pointer="/0/taps",
                frame_id=frame_id,
                evidence_class=(
                    LONG_CONTEXT_TAP_DIAGNOSTICS_EVIDENCE_CLASS
                ),
                claim_classification=(
                    LONG_CONTEXT_TAP_DIAGNOSTICS_CLAIM_CLASSIFICATION
                ),
                rendered_fields=[
                    "context_length_summary",
                    "subblock_transitions",
                    "loop_pass_transitions",
                    "identical_prelude_check",
                    "cross_tap_identity_check",
                    "attention_kind_summary",
                    "routing_summary",
                ],
            ),
        ]
    )
    read_model["source_bindings"] = source_bindings

    failure_ledger = list(read_model["failure_ledger"])
    failure_ledger.extend(
        [
            {
                "ledger_id": "ledger_long_context_capture_one_shot_consumed",
                "kind": "AUTHORITY_BLOCK",
                "severity": "CRITICAL",
                "title": (
                    "Long-context module-tap/routing capture one-shot is "
                    "consumed"
                ),
                "detail": (
                    "The long-context module-tap/routing capture one-shot for "
                    f"{long_context_section['package_id']} is consumed; no "
                    "retry, refit, or regeneration under the same protocol is "
                    "authorized."
                ),
                "gate_outcome": "BLOCKED",
                "source_binding_id": (
                    LONG_CONTEXT_TAP_PACKAGE_BINDING_ID
                ),
                "blocking": True,
            },
            {
                "ledger_id": "ledger_long_context_early_visits_near_degenerate",
                "kind": "MISSING_EVIDENCE",
                "severity": "HIGH",
                "title": "Long-context early visits are near-degenerate",
                "detail": (
                    "Near-degenerate early visits: the shuffled control's "
                    "differing prompt lengths produced near-identical unit "
                    "states at visit 0 (scale_fit 59,233,962.98) and early "
                    "sliding-window visits have very large scale fits; "
                    "exact-equality abstention does not flag them, so these "
                    "cells must not be treated as substantive geometry."
                ),
                "gate_outcome": "NOT_RUN",
                "source_binding_id": (
                    LONG_CONTEXT_TAP_DIAGNOSTICS_BINDING_ID
                ),
                "blocking": False,
            },
        ]
    )
    read_model["failure_ledger"] = failure_ledger

    blockers = list(read_model["blockers"])
    blockers.extend(
        [
            "LONG_CONTEXT_CAPTURE_ONE_SHOT_CONSUMED",
            "LONG_CONTEXT_EARLY_VISITS_NEAR_DEGENERATE",
        ]
    )
    read_model["blockers"] = blockers

    limitations = list(read_model["limitations"])
    limitations.extend(
        [
            (
                "The long-context module-tap/routing capture covers 2 prompt "
                "groups (16 prompts) of 1,381–1,383 Inkling tokens; its "
                "statistics are descriptive over those groups only."
            ),
            (
                "At visit 0 the positive group's post-attention/post-MLP "
                "states and visit-1 entry state, and all but one shuffled-"
                "control visit-0 state, are near-degenerate (huge scale "
                "fits); they are not mechanism evidence."
            ),
            (
                "MoE routing aggregates describe only the final token's "
                "top-8-of-128 selection per layer visit and do not identify "
                "expert mechanisms or individual neurons."
            ),
        ]
    )
    read_model["limitations"] = limitations

    routing_summary = long_context_diagnostics["routing_summary"]
    routing_all_visit = (
        routing_summary.get("all_visit_columns")
        if isinstance(routing_summary.get("all_visit_columns"), dict)
        else {}
    )
    routing_per_visit = _dict_list(routing_summary.get("per_visit"))
    unique_experts_total = len(
        {
            index
            for entry in routing_per_visit
            for index, count in enumerate(
                entry.get("selection_counts", [])
                if isinstance(entry.get("selection_counts"), list)
                else []
            )
            if _is_int(count) and int(count) > 0
        }
    )
    attention_by_kind = {
        str(entry.get("attention_kind")): entry
        for entry in _dict_list(
            long_context_diagnostics.get("attention_kind_summary")
        )
    }
    sliding_entry = attention_by_kind.get("sliding_window", {})
    full_attention_entry = attention_by_kind.get("full_attention", {})
    context_summary = long_context_diagnostics["context_length_summary"]

    state_summary = read_model["state_summary"]
    state_summary.update(
        {
            "blocker_count": len(blockers),
            "failure_ledger_count": len(failure_ledger),
            "source_binding_count": len(source_bindings),
            "long_context_group_count": int(
                long_context_diagnostics["group_count"]
            ),
            "long_context_prompt_count": int(
                long_context_diagnostics["counts"]["prompt_count"]
            ),
            "long_context_active_token_count": int(
                context_summary["total_active_token_count"]
            ),
            "long_context_min_prompt_token_count": int(
                context_summary["min_prompt_token_count"]
            ),
            "long_context_max_prompt_token_count": int(
                context_summary["max_prompt_token_count"]
            ),
            "long_context_all_prompts_exceed_sliding_window": bool(
                context_summary["all_prompts_exceed_sliding_window"]
            ),
            "long_context_measured_vector_count": int(
                long_context_diagnostics["counts"]["measured_vector_count"]
            ),
            "long_context_abstained_vector_count": int(
                long_context_diagnostics["counts"]["abstained_vector_count"]
            ),
            "long_context_not_applicable_count": int(
                long_context_diagnostics["counts"]["not_applicable_count"]
            ),
            "long_context_routing_observation_count": int(
                long_context_diagnostics["counts"][
                    "routing_observation_count"
                ]
            ),
            "long_context_routing_unique_experts_total": (
                unique_experts_total
            ),
            "long_context_routing_unique_experts_per_visit_min": int(
                routing_all_visit["unique_expert_count_min"]
            ),
            "long_context_routing_unique_experts_per_visit_max": int(
                routing_all_visit["unique_expert_count_max"]
            ),
            "long_context_routing_max_expert_selection_share_max": float(
                routing_all_visit["max_expert_selection_share_max"]
            ),
            "long_context_routing_mean_top8_weight_entropy_mean": float(
                routing_all_visit["mean_top8_weight_entropy_mean"]
            ),
            "long_context_sliding_window_full_coverage_visit_count": int(
                sliding_entry.get("full_coverage_visit_count", 0)
            ),
            "long_context_full_attention_full_coverage_visit_count": int(
                full_attention_entry.get("full_coverage_visit_count", 0)
            ),
            "long_context_attention_transition_mean_rmse_sliding_window": (
                sliding_entry.get("attention_transition_mean_rmse")
            ),
            "long_context_mlp_transition_mean_rmse_sliding_window": (
                sliding_entry.get("mlp_transition_mean_rmse")
            ),
            "long_context_attention_transition_mean_rmse_full_attention": (
                full_attention_entry.get("attention_transition_mean_rmse")
            ),
            "long_context_mlp_transition_mean_rmse_full_attention": (
                full_attention_entry.get("mlp_transition_mean_rmse")
            ),
        }
    )
    read_model["state_summary"] = state_summary
    read_model["long_context_module_tap_routing"] = {
        "package": long_context_section,
        "diagnostics": long_context_diagnostics,
    }
    return read_model


# ---------------------------------------------------------------------------
# 4. Read model validation
# ---------------------------------------------------------------------------


def _referenced_binding_ids(read_model: dict[str, Any]) -> list[str]:
    referenced = list(v3._referenced_binding_ids(read_model))
    section = read_model.get("long_context_module_tap_routing")
    if isinstance(section, dict):
        package = section.get("package")
        if isinstance(package, dict):
            referenced.append(str(package.get("source_binding_id")))
    return referenced


def _empty_validation_report(errors: list[str]) -> dict[str, Any]:
    return {
        "schema_version": VALIDATION_SCHEMA_VERSION,
        "valid": False,
        "errors": sorted(set(errors)),
        "read_model_id": None,
        "layer_count": 0,
        "visit_state_count": 0,
        "captured_visit_count": 0,
        "not_measured_visit_count": 0,
        "g5_cell_count": 0,
        "module_tap_measured_vector_count": 0,
        "module_tap_abstained_vector_count": 0,
        "long_context_prompt_count": 0,
        "long_context_measured_vector_count": 0,
        "long_context_abstained_vector_count": 0,
        "long_context_routing_observation_count": 0,
        "long_context_sliding_window_active": False,
        "long_context_unique_experts_total": 0,
        "subblock_visit_count": 0,
        "loop_pass_layer_count": 0,
        "cross_tap_identity_identical": False,
        "source_binding_count": 0,
        "authority_state": "VIEW_ONLY",
        "scientific_claim_ready": False,
    }


def validate_inkling2_model_atlas_v4_read_model(
    read_model: dict[str, Any],
    *,
    contract: dict[str, Any],
    catalog: dict[str, Any],
    aggregate_package: dict[str, Any],
    capture_package: dict[str, Any],
    module_tap_package: dict[str, Any],
    long_context_module_tap_package: dict[str, Any],
) -> dict[str, Any]:
    """Fail-closed validation of the Inkling2 Model Atlas v4 read model."""
    errors: list[str] = []
    if not isinstance(read_model, dict):
        return _empty_validation_report(["read_model_not_object"])

    contract_validation = validate_inkling2_model_atlas_v4_contract(contract)
    if not contract_validation["valid"]:
        errors.append("contract_invalid")
    catalog_validation = validate_inkling2_model_catalog(catalog)
    if not catalog_validation["valid"]:
        errors.append("catalog_invalid")
    aggregate_valid = (
        isinstance(aggregate_package, dict)
        and aggregate_package.get("valid") is True
    )
    if not aggregate_valid:
        errors.append("aggregate_package_invalid")
    capture_valid = (
        isinstance(capture_package, dict)
        and capture_package.get("valid") is True
    )
    if not capture_valid:
        errors.append("capture_package_invalid")
    module_tap_valid = (
        isinstance(module_tap_package, dict)
        and module_tap_package.get("valid") is True
    )
    if not module_tap_valid:
        errors.append("module_tap_package_invalid")
    long_context_valid = (
        isinstance(long_context_module_tap_package, dict)
        and long_context_module_tap_package.get("valid") is True
    )
    if not long_context_valid:
        errors.append("long_context_module_tap_package_invalid")

    fixed = {
        "schema_version": READ_MODEL_SCHEMA_VERSION,
        "read_model_id": READ_MODEL_ID,
        "product_name": "Horizon Geometry Lab",
        "workspace_name": "Neural Atlas",
        "surface_name": "Inkling Model Atlas",
        "evidence_class": READ_MODEL_EVIDENCE_CLASS,
        "claim_classification": READ_MODEL_CLAIM_CLASSIFICATION,
        "authority_state": "VIEW_ONLY",
        "scientific_claim_ready": False,
        "raw_payloads_included": False,
        "research_recomputation_performed": False,
    }
    for field, expected in fixed.items():
        value = read_model.get(field)
        if isinstance(expected, bool):
            if value is not expected:
                errors.append(f"invalid_read_model_field:{field}")
        elif value != expected:
            errors.append(f"invalid_read_model_field:{field}")
    if not isinstance(read_model.get("created_at"), str) or not read_model.get(
        "created_at"
    ):
        errors.append("invalid_read_model_field:created_at")

    for field in _string_list(contract.get("required_top_level_fields")):
        if field not in read_model:
            errors.append(f"missing_top_level_field:{field}")
    for field in (
        "loop_dynamics",
        "module_tap_package",
        "module_tap_diagnostics",
        "long_context_module_tap_routing",
    ):
        if field not in read_model:
            errors.append(f"missing_top_level_field:{field}")

    prohibited = set(_string_list(contract.get("prohibited_keys")))
    for path in _prohibited_key_paths(read_model, prohibited_keys=prohibited):
        errors.append(f"prohibited_raw_key:{path}")

    contract_ref = read_model.get("contract_ref")
    if not isinstance(contract_ref, dict):
        errors.append("missing_contract_ref")
    else:
        if contract_ref.get("canonical_sha256") != canonical_json_sha256(
            contract
        ):
            errors.append("contract_ref_digest_mismatch")
        if contract_ref.get("contract_id") != CONTRACT_ID:
            errors.append("contract_ref_id_mismatch")
        if contract_ref.get("path") != str(CONTRACT_PATH):
            errors.append("contract_ref_path_mismatch")
    catalog_ref = read_model.get("catalog_ref")
    if not isinstance(catalog_ref, dict):
        errors.append("missing_catalog_ref")
    else:
        if catalog_ref.get("canonical_sha256") != catalog_validation.get(
            "canonical_sha256"
        ):
            errors.append("catalog_ref_digest_mismatch")
        if catalog_ref.get("catalog_id") != catalog.get("catalog_id"):
            errors.append("catalog_ref_id_mismatch")

    observer_frame = read_model.get("observer_frame")
    if not isinstance(observer_frame, dict):
        errors.append("missing_observer_frame")
        frame_id = ""
    else:
        frame_id = str(observer_frame.get("observer_frame_id"))
        for field in _string_list(
            contract.get("required_observer_frame_fields")
        ):
            if field not in observer_frame:
                errors.append(f"missing_observer_frame_field:{field}")
        frame_without_digest = {
            key: value
            for key, value in observer_frame.items()
            if key != "canonical_sha256"
        }
        if observer_frame.get("canonical_sha256") != canonical_json_sha256(
            frame_without_digest
        ):
            errors.append("observer_frame_canonical_digest_mismatch")
        if frame_id != observer.OBSERVER_FRAME_ID:
            errors.append("observer_frame_id_mismatch")

    layers = read_model.get("layers")
    if not isinstance(layers, list) or len(layers) != observer.NUM_HIDDEN_LAYERS:
        errors.append("layer_count_mismatch")
        layer_list: list[dict[str, Any]] = []
    else:
        layer_list = _dict_list(layers)
    required_layer_fields = _string_list(
        contract.get("required_layer_fields")
    )
    for index, layer in enumerate(layer_list):
        for field in _missing_fields(layer, required_layer_fields):
            errors.append(f"missing_layer_field:{index}:{field}")
        if layer.get("layer_index") != index:
            errors.append(f"layer_index_mismatch:{index}")
        if layer.get("evidence_state") != "MEASURED_AGGREGATE_PRESENT":
            errors.append(f"layer_not_measured:{index}")
        if layer.get("measured_visit_indices") != layer.get("visit_indices"):
            errors.append(f"layer_measured_visits_incomplete:{index}")

    visits = read_model.get("visits")
    if not isinstance(visits, list) or len(visits) != observer.VISIT_COUNT + 1:
        errors.append("visit_state_count_mismatch")
        visit_list: list[dict[str, Any]] = []
    else:
        visit_list = _dict_list(visits)
    required_visit_fields = _string_list(contract.get("required_visit_fields"))
    allowed_visit_states = set(
        _string_list(contract.get("allowed_visit_evidence_states"))
    ) or set(VISIT_EVIDENCE_STATES)
    v2_capture_set = set(V2_EXPERIMENT_CAPTURE_VISIT_INDICES)
    computed_measured_visits: list[int] = []
    computed_abstained_visits: list[int] = []
    for index, visit in enumerate(visit_list):
        for field in _missing_fields(visit, required_visit_fields):
            errors.append(f"missing_visit_field:{index}:{field}")
        if visit.get("visit_index") != index:
            errors.append(f"visit_index_mismatch:{index}")
        evidence_state = visit.get("evidence_state")
        if evidence_state not in allowed_visit_states:
            errors.append(f"visit_evidence_state_invalid:{index}")
        status_counts = visit.get("vector_status_counts")
        if (
            not isinstance(status_counts, dict)
            or not status_counts
            or not all(
                key in VECTOR_STATUS_ENUM
                and _is_int(value)
                and int(value) > 0
                for key, value in status_counts.items()
            )
            or sum(int(value) for value in status_counts.values())
            != EXPECTED_OPENED_GROUP_COUNT
        ):
            errors.append(f"visit_vector_status_counts_invalid:{index}")
            status_counts = {}
        measured_group_count, abstained_group_count = (
            v2._visit_group_counts(dict(status_counts))
        )
        if visit.get("measured_group_count") != measured_group_count:
            errors.append(f"visit_measured_group_count_mismatch:{index}")
        if visit.get("abstained_group_count") != abstained_group_count:
            errors.append(f"visit_abstained_group_count_mismatch:{index}")
        expected_evidence_state = v2._visit_evidence_state(
            measured_group_count=measured_group_count,
            abstained_group_count=abstained_group_count,
            status_counts=dict(status_counts),
        )
        if evidence_state != expected_evidence_state:
            if expected_evidence_state == VISIT_EVIDENCE_MEASURED:
                errors.append(f"visit_not_measured:{index}")
            else:
                errors.append(f"visit_evidence_state_mismatch:{index}")
        if evidence_state == VISIT_EVIDENCE_MEASURED:
            computed_measured_visits.append(index)
        elif evidence_state in ABSTAIN_VISIT_EVIDENCE_STATES:
            computed_abstained_visits.append(index)
        if visit.get("captured_in_full_model_capture_package") is not True:
            errors.append(
                f"visit_not_in_full_model_capture_package:{index}"
            )
        if visit.get("captured_in_v2_experiment_package") is not (
            index in v2_capture_set
        ):
            errors.append(f"visit_v2_experiment_flag_mismatch:{index}")
        if visit.get("captured_group_count") != EXPECTED_OPENED_GROUP_COUNT:
            errors.append(f"visit_captured_group_count_mismatch:{index}")

    coverage = read_model.get("visit_coverage")
    if not isinstance(coverage, dict):
        errors.append("missing_visit_coverage")
    else:
        if coverage.get("total_visit_state_count") != observer.VISIT_COUNT + 1:
            errors.append("total_visit_state_count_mismatch")
        if coverage.get("captured_visit_indices") != list(
            CAPTURE_VISIT_INDICES
        ):
            errors.append("captured_visit_indices_mismatch")
        if coverage.get("not_measured_visit_indices") != []:
            errors.append("not_measured_visit_indices_mismatch")
        if coverage.get("captured_count") != EXPECTED_CAPTURED_VISIT_COUNT:
            errors.append("captured_visit_count_mismatch")
        if coverage.get("not_measured_count") != EXPECTED_NOT_MEASURED_VISIT_COUNT:
            errors.append("not_measured_visit_count_mismatch")
        if coverage.get("measured_visit_indices") != computed_measured_visits:
            errors.append("measured_visit_indices_mismatch")
        if coverage.get("measured_count") != len(computed_measured_visits):
            errors.append("measured_visit_count_mismatch")
        if coverage.get("abstained_visit_indices") != computed_abstained_visits:
            errors.append("abstained_visit_indices_mismatch")
        if coverage.get("abstained_count") != len(computed_abstained_visits):
            errors.append("abstained_visit_count_mismatch")
        if coverage.get("identical_prelude_visit_indices") != list(
            IDENTICAL_PRELUDE_VISIT_INDICES
        ):
            errors.append("identical_prelude_visit_indices_mismatch")
        if coverage.get("captured_visit_count_includes_final_readout") is not True:
            errors.append("final_readout_inclusion_mismatch")
        if coverage.get("v2_experiment_package_capture_visit_indices") != list(
            V2_EXPERIMENT_CAPTURE_VISIT_INDICES
        ):
            errors.append("v2_experiment_capture_visit_indices_mismatch")
        if (
            coverage.get("v2_experiment_package_capture_count")
            != EXPECTED_V2_EXPERIMENT_OVERLAP_VISIT_COUNT
        ):
            errors.append("v2_experiment_capture_count_mismatch")
        overlap = coverage.get("overlap_vector_max_absolute_difference")
        if not _is_number(overlap) or float(overlap) < 0.0:
            errors.append("overlap_vector_max_absolute_difference_invalid")
        if capture_valid:
            capture_payloads = capture_package.get("payloads")
            capture_manifest = (
                capture_payloads.get("manifest", {})
                if isinstance(capture_payloads, dict)
                else {}
            )
            if coverage.get("capture_package_id") != capture_manifest.get(
                "package_id"
            ):
                errors.append("capture_package_id_mismatch")
            if coverage.get(
                "capture_one_shot_run_id"
            ) != capture_manifest.get("one_shot_run_id"):
                errors.append("capture_one_shot_run_id_mismatch")

    captured_vectors = _dict_list(read_model.get("captured_visit_vectors"))
    if len(captured_vectors) != EXPECTED_CAPTURED_VISIT_COUNT:
        errors.append("captured_visit_vectors_count_mismatch")
    for index, item in enumerate(captured_vectors):
        if item.get("visit_index") != index:
            errors.append(f"captured_visit_vectors_visit_index_mismatch:{index}")
        if item.get("group_count") != EXPECTED_OPENED_GROUP_COUNT:
            errors.append(f"captured_visit_vectors_group_count_mismatch:{index}")
        group_vectors = _dict_list(item.get("group_vectors"))
        if len(group_vectors) != EXPECTED_OPENED_GROUP_COUNT:
            errors.append(
                f"captured_visit_vectors_group_vectors_mismatch:{index}"
            )
        group_status_counts: Any = Counter()
        for group in group_vectors:
            status = group.get("status")
            if status not in VECTOR_STATUS_ENUM:
                errors.append(
                    f"captured_visit_vectors_status_invalid:{index}"
                )
                break
            vector = group.get("vector")
            if status == VECTOR_STATUS_MEASURED:
                if (
                    not isinstance(vector, list)
                    or len(vector) != len(observer.FORMAL_V1_METRIC_NAMES)
                    or not all(_is_number(value) for value in vector)
                ):
                    errors.append(
                        f"captured_visit_vectors_vector_invalid:{index}"
                    )
                    break
            elif vector is not None:
                errors.append(
                    f"captured_visit_vectors_abstained_vector_present:{index}"
                )
                break
            group_status_counts[str(status)] += 1
        else:
            expected_status_counts = {
                status: int(group_status_counts[status])
                for status in VECTOR_STATUS_ENUM
                if group_status_counts[status] > 0
            }
            measured_groups, abstained_groups = v2._visit_group_counts(
                expected_status_counts
            )
            if (
                item.get("measured_group_count") != measured_groups
                or item.get("abstained_group_count") != abstained_groups
                or item.get("vector_status_counts") != expected_status_counts
            ):
                errors.append(
                    f"captured_visit_vectors_status_counts_invalid:{index}"
                )

    (
        _loop_layer_count,
        _identical_prelude_identical,
    ) = v2._validate_loop_dynamics_structure(
        read_model.get("loop_dynamics"), contract, errors
    )

    # Module-tap package section (v1).
    module_tap_binding = (
        contract.get("module_tap_package_binding")
        if isinstance(contract, dict)
        else {}
    )
    if not isinstance(module_tap_binding, dict):
        module_tap_binding = {}
    module_tap_section = read_model.get("module_tap_package")
    if not isinstance(module_tap_section, dict):
        errors.append("missing_module_tap_package")
        module_tap_measured = 0
        module_tap_abstained = 0
    else:
        for field in (
            "package_id",
            "one_shot_run_id",
            "protocol_id",
            "protocol_canonical_sha256",
            "protocol_file_sha256",
            "authorization_consumed",
            "retry_under_same_protocol_authorized",
            "replication_opened",
            "group_count",
            "visit_state_count",
            "tap_ids",
            "tap_visit_count_per_group",
            "measured_vector_count",
            "abstained_vector_count",
            "not_applicable_count",
            "vector_status_counts",
            "evidence_stage",
            "claim_classification",
        ):
            contract_field = (
                "reserved_run_id" if field == "one_shot_run_id" else field
            )
            if module_tap_section.get(field) != module_tap_binding.get(
                contract_field
            ):
                errors.append(
                    f"module_tap_package_field_mismatch:{field}"
                )
        if module_tap_section.get("source_binding_id") != (
            MODULE_TAP_PACKAGE_BINDING_ID
        ):
            errors.append("module_tap_package_source_binding_mismatch")
        measured = module_tap_section.get("measured_vector_count")
        abstained = module_tap_section.get("abstained_vector_count")
        module_tap_measured = int(measured) if _is_int(measured) else 0
        module_tap_abstained = int(abstained) if _is_int(abstained) else 0

    # Module-tap diagnostics section (v1).
    diagnostics_section = read_model.get("module_tap_diagnostics")
    subblock_visit_count = 0
    loop_pass_layer_count = 0
    cross_tap_identical = False
    if not isinstance(diagnostics_section, dict):
        errors.append("missing_module_tap_diagnostics")
    else:
        if module_tap_valid:
            try:
                diagnostics_validation = (
                    module_tap_diagnostics_module.
                    validate_module_tap_diagnostics(
                        diagnostics_section,
                        tap_package=module_tap_package,
                        catalog=catalog,
                    )
                )
            except ValueError:
                errors.append("module_tap_diagnostics_invalid")
                diagnostics_validation = {"valid": False}
            if not diagnostics_validation.get("valid"):
                errors.append("module_tap_diagnostics_invalid")
                for error in diagnostics_validation.get("errors", [])[:10]:
                    errors.append(f"module_tap_diagnostics_error:{error}")
        counts = (
            diagnostics_section.get("counts")
            if isinstance(diagnostics_section.get("counts"), dict)
            else {}
        )
        subblock_value = counts.get("subblock_visit_count")
        loop_value = counts.get("loop_pass_layer_count")
        subblock_visit_count = (
            int(subblock_value) if _is_int(subblock_value) else 0
        )
        loop_pass_layer_count = (
            int(loop_value) if _is_int(loop_value) else 0
        )
        cross_check = diagnostics_section.get("cross_tap_identity_check")
        if isinstance(cross_check, dict):
            cross_tap_identical = bool(cross_check.get("identical"))
        for field in (
            "measured_vector_count",
            "abstained_vector_count",
            "not_applicable_count",
        ):
            if counts.get(field) != module_tap_binding.get(field):
                errors.append(f"module_tap_diagnostics_count_mismatch:{field}")
        for field, expected in (
            EXPECTED_MODULE_TAP_DIAGNOSTICS_BINDING.items()
        ):
            if field in (
                "sub_block_transitions",
                "state_tap_ids",
                "loop_core_layer_ids",
                "loop_transition_pairs",
                "identical_prelude_visit_indices",
                "cross_tap_identity_excluded_visits",
                "attention_kind_visit_counts",
                "attention_kind_full_coverage_visit_counts",
            ):
                continue
            if field in (
                "schema_version",
                "diagnostic_only",
                "claim_upgrade",
                "gate_effect",
                "computed_from",
                "vector_distance",
                "source_binding_id",
            ):
                if diagnostics_section.get(field) != expected:
                    errors.append(
                        f"invalid_module_tap_diagnostics_field:{field}"
                    )

    # Long-context module-tap/routing package section and diagnostics (v2).
    long_context_binding = (
        contract.get("long_context_module_tap_routing_binding")
        if isinstance(contract, dict)
        else {}
    )
    if not isinstance(long_context_binding, dict):
        long_context_binding = {}
    long_context_section = read_model.get("long_context_module_tap_routing")
    long_context_prompt_count = 0
    long_context_measured = 0
    long_context_abstained = 0
    long_context_routing_observations = 0
    long_context_sliding_window_active = False
    long_context_unique_experts_total = 0
    if not isinstance(long_context_section, dict):
        errors.append("missing_long_context_module_tap_routing")
    else:
        long_context_package = long_context_section.get("package")
        long_context_diagnostics = long_context_section.get("diagnostics")
        if not isinstance(long_context_package, dict):
            errors.append("missing_long_context_module_tap_package")
        else:
            for field in (
                "package_id",
                "one_shot_run_id",
                "protocol_id",
                "protocol_canonical_sha256",
                "protocol_file_sha256",
                "prompt_family_id",
                "prompt_count",
                "group_count",
                "visit_state_count",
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
                "routing_observation_count",
                "authorization_consumed",
                "retry_under_same_protocol_authorized",
                "replication_opened",
                "evidence_stage",
                "claim_classification",
            ):
                contract_field = (
                    "reserved_run_id"
                    if field == "one_shot_run_id"
                    else field
                )
                if long_context_package.get(field) != long_context_binding.get(
                    contract_field
                ):
                    errors.append(
                        "long_context_module_tap_package_field_mismatch:"
                        f"{field}"
                    )
            if long_context_package.get("source_binding_id") != (
                LONG_CONTEXT_TAP_PACKAGE_BINDING_ID
            ):
                errors.append(
                    "long_context_module_tap_package_source_binding_mismatch"
                )
            measured = long_context_package.get("measured_vector_count")
            abstained = long_context_package.get("abstained_vector_count")
            routing_observations = long_context_package.get(
                "routing_observation_count"
            )
            long_context_measured = (
                int(measured) if _is_int(measured) else 0
            )
            long_context_abstained = (
                int(abstained) if _is_int(abstained) else 0
            )
            long_context_routing_observations = (
                int(routing_observations)
                if _is_int(routing_observations)
                else 0
            )
        if not isinstance(long_context_diagnostics, dict):
            errors.append("missing_long_context_module_tap_diagnostics")
        else:
            if long_context_valid:
                try:
                    long_context_diagnostics_validation = (
                        module_tap_diagnostics_v2.
                        validate_module_tap_diagnostics_v2(
                            long_context_diagnostics,
                            tap_package=long_context_module_tap_package,
                            catalog=catalog,
                        )
                    )
                except ValueError:
                    errors.append(
                        "long_context_module_tap_diagnostics_invalid"
                    )
                    long_context_diagnostics_validation = {"valid": False}
                if not long_context_diagnostics_validation.get("valid"):
                    errors.append(
                        "long_context_module_tap_diagnostics_invalid"
                    )
                    for error in long_context_diagnostics_validation.get(
                        "errors", []
                    )[:10]:
                        errors.append(
                            "long_context_module_tap_diagnostics_error:"
                            f"{error}"
                        )
            try:
                _validate_long_context_diagnostics_against_contract(
                    long_context_diagnostics, contract
                )
            except ValueError:
                errors.append(
                    "long_context_module_tap_diagnostics_contract_mismatch"
                )
            long_context_counts = (
                long_context_diagnostics.get("counts")
                if isinstance(
                    long_context_diagnostics.get("counts"), dict
                )
                else {}
            )
            for field in (
                "measured_vector_count",
                "abstained_vector_count",
                "not_applicable_count",
                "routing_observation_count",
            ):
                if long_context_counts.get(field) != (
                    long_context_binding.get(field)
                ):
                    errors.append(
                        "long_context_module_tap_diagnostics_count_mismatch:"
                        f"{field}"
                    )
            prompt_value = long_context_counts.get("prompt_count")
            long_context_prompt_count = (
                int(prompt_value) if _is_int(prompt_value) else 0
            )
            context_summary = (
                long_context_diagnostics.get("context_length_summary")
                if isinstance(
                    long_context_diagnostics.get("context_length_summary"),
                    dict,
                )
                else {}
            )
            long_context_sliding_window_active = bool(
                context_summary.get("all_prompts_exceed_sliding_window")
            )
            routing_summary = (
                long_context_diagnostics.get("routing_summary")
                if isinstance(
                    long_context_diagnostics.get("routing_summary"), dict
                )
                else {}
            )
            routing_per_visit = _dict_list(routing_summary.get("per_visit"))
            long_context_unique_experts_total = len(
                {
                    expert_index
                    for entry in routing_per_visit
                    for expert_index, count in enumerate(
                        entry.get("selection_counts", [])
                        if isinstance(entry.get("selection_counts"), list)
                        else []
                    )
                    if _is_int(count) and int(count) > 0
                }
            )

    bindings = _dict_list(read_model.get("source_bindings"))
    binding_ids = [str(item.get("source_binding_id")) for item in bindings]
    for duplicate in _duplicates(binding_ids):
        errors.append(f"duplicate_source_binding:{duplicate}")
    binding_id_set = set(binding_ids)
    binding_by_id = {
        str(item.get("source_binding_id")): item for item in bindings
    }
    required_binding_fields = _string_list(
        contract.get("required_source_binding_fields")
    )
    artifact_digests: dict[str, str] = {}
    for artifact in _dict_list(read_model.get("source_artifacts")):
        artifact_digests[str(artifact.get("artifact_id"))] = str(
            artifact.get("canonical_sha256")
        )
    if isinstance(catalog.get("catalog_id"), str) and isinstance(
        catalog_validation.get("canonical_sha256"), str
    ):
        artifact_digests[str(catalog["catalog_id"])] = str(
            catalog_validation["canonical_sha256"]
        )
    if isinstance(contract, dict):
        artifact_digests[CONTRACT_ID] = canonical_json_sha256(contract)
    for binding in bindings:
        binding_id = str(binding.get("source_binding_id"))
        for field in _missing_fields(binding, required_binding_fields):
            errors.append(f"missing_binding_field:{binding_id}:{field}")
        artifact_id = str(binding.get("artifact_id"))
        if artifact_id not in artifact_digests:
            errors.append(f"binding_artifact_unknown:{binding_id}")
        elif binding.get("canonical_sha256") != artifact_digests[artifact_id]:
            errors.append(f"binding_digest_mismatch:{binding_id}")
        if binding.get("observer_frame_id") != frame_id:
            errors.append(f"binding_frame_mismatch:{binding_id}")
        if binding.get("split_role") != "NOT_APPLICABLE":
            errors.append(f"binding_split_role_invalid:{binding_id}")
        if not isinstance(binding.get("json_pointer"), str):
            errors.append(f"binding_pointer_invalid:{binding_id}")
        rendered = binding.get("rendered_fields")
        if not isinstance(rendered, list) or not rendered:
            errors.append(f"binding_rendered_fields_invalid:{binding_id}")

    for binding_id, artifact_id in (
        (
            MODULE_TAP_PACKAGE_BINDING_ID,
            MODULE_TAP_PACKAGE_MANIFEST_ARTIFACT_ID,
        ),
        (
            MODULE_TAP_DIAGNOSTICS_BINDING_ID,
            MODULE_TAP_PACKAGE_VECTORS_ARTIFACT_ID,
        ),
        (
            LONG_CONTEXT_TAP_PACKAGE_BINDING_ID,
            LONG_CONTEXT_TAP_PACKAGE_MANIFEST_ARTIFACT_ID,
        ),
        (
            LONG_CONTEXT_TAP_DIAGNOSTICS_BINDING_ID,
            LONG_CONTEXT_TAP_PACKAGE_VECTORS_ARTIFACT_ID,
        ),
    ):
        binding = binding_by_id.get(binding_id)
        if binding is None:
            errors.append(f"missing_source_binding:{binding_id}")
        elif binding.get("artifact_id") != artifact_id:
            errors.append(f"binding_artifact_mismatch:{binding_id}")

    for referenced_id in _referenced_binding_ids(read_model):
        if referenced_id not in binding_id_set:
            errors.append(f"missing_source_binding:{referenced_id}")

    expected: dict[str, Any] | None = None
    if (
        contract_validation["valid"]
        and catalog_validation["valid"]
        and aggregate_valid
        and capture_valid
        and module_tap_valid
        and long_context_valid
        and isinstance(read_model.get("created_at"), str)
        and read_model.get("created_at")
    ):
        try:
            expected = build_inkling2_model_atlas_v4_read_model(
                catalog=catalog,
                aggregate_package=aggregate_package,
                capture_package=capture_package,
                module_tap_package=module_tap_package,
                long_context_module_tap_package=(
                    long_context_module_tap_package
                ),
                contract=contract,
                created_at=str(read_model["created_at"]),
            )
        except ValueError:
            errors.append("expected_read_model_unavailable")
        if expected is not None:
            for section in (
                "subject_ref",
                "contract_ref",
                "catalog_ref",
                "observer_frame",
                "connection",
                "model_identity",
                "architecture",
                "storage_summary",
                "module_families",
                "global_components",
                "layers",
                "visits",
                "visit_coverage",
                "captured_visit_vectors",
                "loop_dynamics",
                "experiment_evidence",
                "lineage_nodes",
                "lineage_edges",
                "source_artifacts",
                "source_bindings",
                "failure_ledger",
                "blockers",
                "limitations",
                "state_summary",
                "module_tap_package",
                "module_tap_diagnostics",
                "long_context_module_tap_routing",
            ):
                if read_model.get(section) != expected.get(section):
                    errors.append(f"read_model_section_mismatch:{section}")
            if canonical_json_sha256(read_model) != canonical_json_sha256(
                expected
            ):
                errors.append("read_model_not_exact_regeneration")
    else:
        errors.append("expected_read_model_unavailable")

    evidence = read_model.get("experiment_evidence")
    g5_cell_count = (
        len(_dict_list(evidence.get("g5_cells")))
        if isinstance(evidence, dict)
        else 0
    )
    captured_count = (
        coverage.get("captured_count", 0) if isinstance(coverage, dict) else 0
    )
    not_measured_count = (
        coverage.get("not_measured_count", 0) if isinstance(coverage, dict) else 0
    )

    return {
        "schema_version": VALIDATION_SCHEMA_VERSION,
        "valid": not errors,
        "errors": sorted(set(errors)),
        "read_model_id": read_model.get("read_model_id"),
        "layer_count": len(layer_list),
        "visit_state_count": len(visit_list),
        "captured_visit_count": captured_count,
        "not_measured_visit_count": not_measured_count,
        "g5_cell_count": g5_cell_count,
        "module_tap_measured_vector_count": module_tap_measured,
        "module_tap_abstained_vector_count": module_tap_abstained,
        "long_context_prompt_count": long_context_prompt_count,
        "long_context_measured_vector_count": long_context_measured,
        "long_context_abstained_vector_count": long_context_abstained,
        "long_context_routing_observation_count": (
            long_context_routing_observations
        ),
        "long_context_sliding_window_active": (
            long_context_sliding_window_active
        ),
        "long_context_unique_experts_total": (
            long_context_unique_experts_total
        ),
        "subblock_visit_count": subblock_visit_count,
        "loop_pass_layer_count": loop_pass_layer_count,
        "cross_tap_identity_identical": cross_tap_identical,
        "source_binding_count": len(bindings),
        "authority_state": "VIEW_ONLY",
        "scientific_claim_ready": False,
    }


# ---------------------------------------------------------------------------
# 5. HTML renderer
# ---------------------------------------------------------------------------


def _format_top_experts(entry: dict[str, Any]) -> str:
    parts: list[str] = []
    for item in _dict_list(entry.get("top_experts")):
        if int(item.get("selection_count", 0)) <= 0:
            continue
        parts.append(
            f"expert {item.get('expert_index')}: "
            f"count {item.get('selection_count')}, "
            f"share {item.get('selection_share')}, "
            f"weight {item.get('mean_router_weight')}"
        )
        if len(parts) == 3:
            break
    return "; ".join(parts) if parts else "—"


def _render_long_context_section(read_model: dict[str, Any]) -> str:
    section = (
        read_model.get("long_context_module_tap_routing")
        if isinstance(read_model.get("long_context_module_tap_routing"), dict)
        else {}
    )
    package = (
        section.get("package")
        if isinstance(section.get("package"), dict)
        else {}
    )
    diagnostics = (
        section.get("diagnostics")
        if isinstance(section.get("diagnostics"), dict)
        else {}
    )
    context = (
        diagnostics.get("context_length_summary")
        if isinstance(diagnostics.get("context_length_summary"), dict)
        else {}
    )
    identical_prelude = (
        diagnostics.get("identical_prelude_check")
        if isinstance(diagnostics.get("identical_prelude_check"), dict)
        else {}
    )
    cross_tap = (
        diagnostics.get("cross_tap_identity_check")
        if isinstance(diagnostics.get("cross_tap_identity_check"), dict)
        else {}
    )
    attention_entries = _dict_list(
        diagnostics.get("attention_kind_summary")
    )
    subblock_entries = _dict_list(
        diagnostics.get("subblock_transitions")
    )
    routing = (
        diagnostics.get("routing_summary")
        if isinstance(diagnostics.get("routing_summary"), dict)
        else {}
    )
    routing_entries = _dict_list(routing.get("per_visit"))

    identity_table = _kv_table(
        [
            (field, package.get(field))
            for field in LONG_CONTEXT_TAP_IDENTITY_FIELDS
        ],
        table_id="long-context-tap-identity-table",
    )
    length_summary_table = _kv_table(
        [
            ("prompt_count", context.get("prompt_count")),
            (
                "min_prompt_token_count",
                context.get("min_prompt_token_count"),
            ),
            (
                "max_prompt_token_count",
                context.get("max_prompt_token_count"),
            ),
            (
                "total_active_token_count",
                context.get("total_active_token_count"),
            ),
            ("sliding_window_size", context.get("sliding_window_size")),
            (
                "sliding_window_exceeded_prompt_count",
                context.get("sliding_window_exceeded_prompt_count"),
            ),
            (
                "all_prompts_exceed_sliding_window",
                context.get("all_prompts_exceed_sliding_window"),
            ),
        ],
        table_id="long-context-length-summary-table",
    )
    length_group_rows_html = "".join(
        "<tr>"
        f"<th>{_escape(entry.get('group_id'))}</th>"
        f"<td>{_escape(entry.get('prompt_set_id'))}</td>"
        f"<td>{_escape(entry.get('prompt_count'))}</td>"
        f"<td>{_escape(entry.get('min_prompt_token_count'))}</td>"
        f"<td>{_escape(entry.get('max_prompt_token_count'))}</td>"
        f"<td>{_escape(entry.get('active_token_count'))}</td>"
        f"<td>{_escape(entry.get('all_prompts_exceed_sliding_window'))}</td>"
        "</tr>"
        for entry in _dict_list(context.get("per_group"))
    )
    length_table = (
        '<table id="long-context-length-table"><thead><tr>'
        "<th>Group</th><th>Prompt set</th><th>Prompts</th>"
        "<th>Min tokens</th><th>Max tokens</th><th>Active tokens</th>"
        "<th>All exceed sliding window</th>"
        "</tr></thead><tbody>"
        + length_group_rows_html
        + "</tbody></table>"
    )
    cross_tap_table = _kv_table(
        [
            ("status", cross_tap.get("status")),
            (
                "compared_visit_count",
                cross_tap.get("compared_visit_count"),
            ),
            (
                "excluded_visit_indices",
                cross_tap.get("excluded_visit_indices"),
            ),
            ("group_count", cross_tap.get("group_count")),
            (
                "max_absolute_difference",
                cross_tap.get("max_absolute_difference"),
            ),
            ("identical", cross_tap.get("identical")),
        ],
        table_id="long-context-cross-tap-table",
    )
    prelude_rows_html = "".join(
        "<tr>"
        f"<th>{_escape(tap_id)}</th>"
        f"<td>{_escape(entry.get('status'))}</td>"
        f"<td>{_escape(entry.get('group_count'))}</td>"
        f"<td>{_escape(entry.get('excluded_group_count'))}</td>"
        f"<td>{_escape(entry.get('max_absolute_difference'))}</td>"
        f"<td>{_escape(entry.get('identical'))}</td>"
        f"<td>{_escape(entry.get('note'))}</td>"
        "</tr>"
        for tap_id in LONG_CONTEXT_TAP_STATE_TAP_IDS
        for entry in (
            identical_prelude.get(tap_id)
            if isinstance(identical_prelude.get(tap_id), dict)
            else {},
        )
    )
    prelude_table = (
        '<table id="long-context-identical-prelude-table"><thead><tr>'
        "<th>State tap</th><th>Status</th><th>Group count</th>"
        "<th>Excluded groups</th><th>Max absolute difference</th>"
        "<th>Identical</th><th>Note</th></tr></thead><tbody>"
        + prelude_rows_html
        + "</tbody></table>"
    )
    attention_rows_html = "".join(
        "<tr>"
        f"<th>{_escape(entry.get('attention_kind'))}</th>"
        f"<td>{_escape(_join_values(entry.get('layer_indices')))}</td>"
        f"<td>{_escape(entry.get('visit_count'))}</td>"
        f"<td>{_escape(entry.get('full_coverage_visit_count'))}</td>"
        f"<td>{_escape(_join_values(entry.get('partial_coverage_visit_indices')))}</td>"
        f"<td>{_escape(entry.get('attention_transition_mean_rmse'))}</td>"
        f"<td>{_escape(entry.get('mlp_transition_mean_rmse'))}</td>"
        f"<td>{_escape(entry.get('whole_layer_transition_mean_rmse'))}</td>"
        "</tr>"
        for entry in attention_entries
    )
    attention_table = (
        '<table id="long-context-attention-kind-table"><thead><tr>'
        "<th>Attention kind</th><th>Layer indices</th>"
        "<th>Visit count</th><th>Full-coverage visit count</th>"
        "<th>Partial-coverage visits</th>"
        "<th>Attention transition mean RMS</th>"
        "<th>MLP transition mean RMS</th>"
        "<th>Whole-layer transition mean RMS</th></tr></thead><tbody>"
        + attention_rows_html
        + "</tbody></table>"
    )
    subblock_rows_html: list[str] = []
    for entry in subblock_entries:
        transitions_by_id = {
            str(transition.get("transition_id")): transition
            for transition in _dict_list(entry.get("transitions"))
        }
        attn = transitions_by_id.get("visit_entry_to_post_attention", {})
        mlp = transitions_by_id.get("post_attention_to_post_mlp", {})
        whole = transitions_by_id.get("visit_entry_to_post_mlp", {})
        subblock_rows_html.append(
            f'<tr class="long-context-subblock-row" '
            f'data-visit-index="{_escape(entry.get("visit_index"))}">'
            f"<td>{_escape(entry.get('visit_index'))}</td>"
            f"<td>{_escape(entry.get('layer_index'))}</td>"
            f"<td>{_escape(entry.get('loop_pass'))}</td>"
            f"<td>{_escape(entry.get('block'))}</td>"
            f"<td>{_escape(entry.get('attention_kind'))}</td>"
            f"<td>{_escape(whole.get('usable_group_count'))}/"
            f"{_escape(whole.get('excluded_group_count'))}</td>"
            f"<td>{_escape(attn.get('mean_vector_rmse'))}</td>"
            f"<td>{_escape(attn.get('max_vector_rmse'))}</td>"
            f"<td>{_escape(mlp.get('mean_vector_rmse'))}</td>"
            f"<td>{_escape(mlp.get('max_vector_rmse'))}</td>"
            f"<td>{_escape(whole.get('mean_vector_rmse'))}</td>"
            f"<td>{_escape(whole.get('max_vector_rmse'))}</td>"
            "</tr>"
        )
    subblock_table = (
        '<table id="long-context-subblock-table"><thead><tr>'
        "<th>Visit</th><th>Layer</th><th>Pass</th><th>Block</th>"
        "<th>Attention kind</th><th>Usable/excluded groups</th>"
        "<th>Attention mean RMS</th><th>Attention max RMS</th>"
        "<th>MLP mean RMS</th><th>MLP max RMS</th>"
        "<th>Whole-layer mean RMS</th><th>Whole-layer max RMS</th>"
        "</tr></thead><tbody>"
        + "".join(subblock_rows_html)
        + "</tbody></table>"
    )
    routing_rows_html: list[str] = []
    for entry in routing_entries:
        routing_rows_html.append(
            f'<tr class="long-context-routing-row" '
            f'data-visit-index="{_escape(entry.get("visit_index"))}">'
            f"<td>{_escape(entry.get('visit_index'))}</td>"
            f"<td>{_escape(entry.get('layer_index'))}</td>"
            f"<td>{_escape(entry.get('loop_pass'))}</td>"
            f"<td>{_escape(entry.get('block'))}</td>"
            f"<td>{_escape(entry.get('attention_kind'))}</td>"
            f"<td>{_escape(entry.get('prompt_observation_count'))}</td>"
            f"<td>{_escape(entry.get('unique_expert_count'))}</td>"
            f"<td>{_escape(entry.get('max_expert_selection_share'))}</td>"
            f"<td>{_escape(entry.get('mean_top8_weight_entropy'))}</td>"
            f"<td>{_escape(_format_top_experts(entry))}</td>"
            "</tr>"
        )
    routing_table = (
        '<table id="long-context-routing-table"><thead><tr>'
        "<th>Visit</th><th>Layer</th><th>Pass</th><th>Block</th>"
        "<th>Attention kind</th><th>Prompt observations</th>"
        "<th>Unique experts</th><th>Max expert share</th>"
        "<th>Mean top-8 entropy</th><th>Top 3 experts</th>"
        "</tr></thead><tbody>"
        + "".join(routing_rows_html)
        + "</tbody></table>"
    )
    return (
        '<section class="panel" id="long-context-module-taps">'
        "<header><div><h2>Long-context module taps and MoE routing</h2>"
        "<p>Aggregate-only long-context module-tap/routing capture v2 "
        "(visit_entry, post_attention, post_mlp, moe_routing) and "
        "descriptive diagnostics over 2 prompt groups (16 prompts) and all 49 "
        "visit states. No live model session and no research recomputation."
        "</p></div><span class=\"chip alert\">DIAGNOSTIC ONLY · E1</span>"
        "</header><div class=\"panel-body\">"
        f'<div class="note">{html.escape(LONG_CONTEXT_CAVEAT_TEXT)}</div>'
        '<div class="note">Near-degenerate cells are not mechanism evidence. '
        "MoE routing aggregates describe only the final token's top-8-of-128 "
        "selection per layer visit.</div>"
        "<h3>Capture package identity</h3>"
        f"{identity_table}"
        "<h3>Context length summary</h3>"
        f"{length_summary_table}{length_table}"
        "<h3>Wiring invariant (cross_tap_identity_check)</h3>"
        f"{cross_tap_table}"
        "<h3>Identical prelude check by state tap</h3>"
        f"{prelude_table}"
        "<h3>Attention kind summary</h3>"
        f"{attention_table}"
        "<h3>Attention vs MLP (sub-block transitions)</h3>"
        "<details open><summary>Table equivalent · long-context sub-block "
        f"transitions (48 visits × 3 transitions)</summary>{subblock_table}"
        "</details>"
        "<h3>MoE routing</h3>"
        "<details open><summary>Table equivalent · MoE routing summary "
        f"(48 visits)</summary>{routing_table}</details>"
        "</div></section>"
    )


def render_inkling2_model_atlas_v4_html(read_model: dict[str, Any]) -> str:
    """Render the static, self-contained, offline Inkling2 Model Atlas v4 page."""
    content = v3.render_inkling2_model_atlas_v3_html(read_model)
    if "Model Atlas v3" not in content:
        raise ValueError(
            "Inkling2 model atlas v4 render anchor missing: title"
        )
    content = content.replace("Model Atlas v3", "Model Atlas v4")
    nav_anchor = '<a href="#module-taps">Module taps</a>\n'
    if nav_anchor not in content:
        raise ValueError(
            "Inkling2 model atlas v4 render anchor missing: nav"
        )
    content = content.replace(
        nav_anchor,
        nav_anchor
        + '<a href="#long-context-module-taps">'
        "Long-context module taps and MoE routing</a>\n",
        1,
    )
    snapshot = (
        read_model.get("long_context_module_tap_routing")
        if isinstance(
            read_model.get("long_context_module_tap_routing"), dict
        )
        else {}
    )
    package = (
        snapshot.get("package")
        if isinstance(snapshot.get("package"), dict)
        else {}
    )
    state_summary = (
        read_model.get("state_summary")
        if isinstance(read_model.get("state_summary"), dict)
        else {}
    )
    snapshot_anchor = "<tr><th>Blockers</th>"
    if snapshot_anchor not in content:
        raise ValueError(
            "Inkling2 model atlas v4 render anchor missing: snapshot"
        )
    snapshot_rows = (
        "<tr><th>Long-context prompts</th>"
        f"<td>{_escape(package.get('prompt_count'))}</td></tr>"
        "<tr><th>Long-context measured vectors</th>"
        f"<td>{_escape(package.get('measured_vector_count'))}</td></tr>"
        "<tr><th>Long-context abstentions</th>"
        f"<td>{_escape(package.get('abstained_vector_count'))}</td></tr>"
        "<tr><th>Long-context routing observations</th>"
        f"<td>{_escape(package.get('routing_observation_count'))}</td></tr>"
        "<tr><th>Long-context unique experts</th>"
        f"<td>{_escape(state_summary.get('long_context_routing_unique_experts_total'))}"
        "</td></tr>"
    )
    content = content.replace(
        snapshot_anchor, snapshot_rows + snapshot_anchor, 1
    )
    section_anchor = '<section class="panel" id="experiment-findings">'
    if section_anchor not in content:
        raise ValueError(
            "Inkling2 model atlas v4 render anchor missing: sections"
        )
    long_context_section = _render_long_context_section(read_model)
    content = content.replace(
        section_anchor, long_context_section + "\n" + section_anchor, 1
    )
    claim_anchor = "It opens no live model session"
    if claim_anchor not in content:
        raise ValueError(
            "Inkling2 model atlas v4 render anchor missing: claim boundary"
        )
    claim_insert = (
        "The aggregate-only long-context module-tap/routing capture v2 "
        "package (2 prompt groups, 16 prompts, 1,381-1,383 Inkling tokens, "
        "1024-token sliding window active) is bound as descriptive "
        "diagnostics only. "
    )
    content = content.replace(
        claim_anchor, claim_insert + claim_anchor, 1
    )
    return content


# ---------------------------------------------------------------------------
# 6. HTML validation
# ---------------------------------------------------------------------------


def validate_inkling2_model_atlas_v4_html(
    content: str,
    *,
    read_model: dict[str, Any],
    contract: dict[str, Any],
    catalog: dict[str, Any],
    aggregate_package: dict[str, Any],
    capture_package: dict[str, Any],
    module_tap_package: dict[str, Any],
    long_context_module_tap_package: dict[str, Any],
) -> dict[str, Any]:
    """Fail-closed validation of the rendered offline Inkling2 Model Atlas v4 HTML."""
    errors: list[str] = []
    read_model_validation = validate_inkling2_model_atlas_v4_read_model(
        read_model,
        contract=contract,
        catalog=catalog,
        aggregate_package=aggregate_package,
        capture_package=capture_package,
        module_tap_package=module_tap_package,
        long_context_module_tap_package=long_context_module_tap_package,
    )
    if not read_model_validation["valid"]:
        errors.append("read_model_invalid")
    if not isinstance(content, str):
        errors.append("html_content_not_text")
        content = ""
    expected = render_inkling2_model_atlas_v4_html(read_model)
    if content != expected:
        errors.append("html_not_exact_regeneration")
    for required in REQUIRED_HTML_TEXT:
        if required not in content:
            errors.append(f"required_html_text_missing:{required}")
    lowered = content.lower()
    for token in PROHIBITED_HTML_SUBSTRINGS:
        if token in lowered:
            errors.append(f"prohibited_html_substring:{token}")
    for key in _string_list(contract.get("prohibited_keys")):
        if f'"{key.lower()}"' in lowered:
            errors.append(f"prohibited_raw_key_rendered:{key}")
    return {
        "schema_version": HTML_VALIDATION_SCHEMA_VERSION,
        "valid": not errors,
        "errors": sorted(set(errors)),
        "browser_network_access_required": False,
        "scientific_claim_ready": False,
    }


# ---------------------------------------------------------------------------
# 7. Package writer
# ---------------------------------------------------------------------------


def _validation_receipt(
    *,
    read_model: dict[str, Any],
    content: str,
    contract: dict[str, Any],
    catalog: dict[str, Any],
    aggregate_package: dict[str, Any],
    capture_package: dict[str, Any],
    module_tap_package: dict[str, Any],
    long_context_module_tap_package: dict[str, Any],
) -> dict[str, Any]:
    model_validation = validate_inkling2_model_atlas_v4_read_model(
        read_model,
        contract=contract,
        catalog=catalog,
        aggregate_package=aggregate_package,
        capture_package=capture_package,
        module_tap_package=module_tap_package,
        long_context_module_tap_package=long_context_module_tap_package,
    )
    html_validation = validate_inkling2_model_atlas_v4_html(
        content,
        read_model=read_model,
        contract=contract,
        catalog=catalog,
        aggregate_package=aggregate_package,
        capture_package=capture_package,
        module_tap_package=module_tap_package,
        long_context_module_tap_package=long_context_module_tap_package,
    )
    return {
        "schema_version": VALIDATION_SCHEMA_VERSION,
        "created_at": read_model.get("created_at"),
        "read_model_id": read_model.get("read_model_id"),
        "read_model_validation": model_validation,
        "html_validation": html_validation,
        "valid": bool(
            model_validation["valid"] and html_validation["valid"]
        ),
        "authority_state": "VIEW_ONLY",
        "scientific_claim_ready": False,
    }


def write_inkling2_model_atlas_v4_package(
    *,
    repo_root: Path,
    output_dir: Path,
    catalog: dict[str, Any],
    aggregate_package: dict[str, Any],
    capture_package: dict[str, Any],
    module_tap_package: dict[str, Any],
    long_context_module_tap_package: dict[str, Any],
    contract: dict[str, Any],
    created_at: str,
) -> dict[str, Any]:
    """Write the four-file Inkling2 Model Atlas v4 package outside Git."""
    repo_root = Path(repo_root)
    output_dir = Path(output_dir)
    assert_path_outside_repo(output_dir, repo_root)
    if output_dir.exists():
        if not output_dir.is_dir() or any(output_dir.iterdir()):
            raise ValueError(
                "Inkling2 model atlas v4 output directory must be absent or "
                "empty"
            )

    read_model = build_inkling2_model_atlas_v4_read_model(
        catalog=catalog,
        aggregate_package=aggregate_package,
        capture_package=capture_package,
        module_tap_package=module_tap_package,
        long_context_module_tap_package=long_context_module_tap_package,
        contract=contract,
        created_at=created_at,
    )
    content = render_inkling2_model_atlas_v4_html(read_model)
    receipt = _validation_receipt(
        read_model=read_model,
        content=content,
        contract=contract,
        catalog=catalog,
        aggregate_package=aggregate_package,
        capture_package=capture_package,
        module_tap_package=module_tap_package,
        long_context_module_tap_package=long_context_module_tap_package,
    )
    if not receipt["valid"]:
        raise ValueError(
            "refuse to write invalid Inkling2 model atlas v4 package"
        )
    if not output_dir.exists():
        output_dir.mkdir(parents=True)

    read_model_path = output_dir / READ_MODEL_FILE_NAME
    html_path = output_dir / "index.html"
    validation_path = output_dir / "validation.json"
    write_json_object(read_model_path, read_model)
    html_path.write_text(content, encoding="utf-8")
    write_json_object(validation_path, receipt)
    manifest = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "package_id": PACKAGE_ID,
        "created_at": read_model.get("created_at"),
        "read_model_id": read_model.get("read_model_id"),
        "authority_state": "VIEW_ONLY",
        "scientific_claim_ready": False,
        "raw_payloads_included": False,
        "files": [
            {
                "role": "read_model",
                "path": read_model_path.name,
                "sha256": _file_sha256(read_model_path),
            },
            {
                "role": "html",
                "path": html_path.name,
                "sha256": _file_sha256(html_path),
            },
            {
                "role": "validation",
                "path": validation_path.name,
                "sha256": _file_sha256(validation_path),
            },
        ],
    }
    write_json_object(output_dir / "manifest.json", manifest)
    return manifest


# ---------------------------------------------------------------------------
# 8. Package loader
# ---------------------------------------------------------------------------


def load_inkling2_model_atlas_v4_package(
    *,
    repo_root: Path,
    package_dir: Path,
    catalog: dict[str, Any],
    aggregate_package: dict[str, Any],
    capture_package: dict[str, Any],
    module_tap_package: dict[str, Any],
    long_context_module_tap_package: dict[str, Any],
    contract: dict[str, Any],
) -> dict[str, Any]:
    """Load and re-validate an exact four-file Inkling2 Model Atlas v4 package."""
    package_dir = Path(package_dir)
    if package_dir.is_symlink():
        raise ValueError("Inkling2 model atlas v4 package contains symlinks")
    if not package_dir.is_dir():
        raise ValueError(
            "Inkling2 model atlas v4 package directory is missing"
        )
    if any(path.is_symlink() for path in package_dir.rglob("*")):
        raise ValueError("Inkling2 model atlas v4 package contains symlinks")
    entries = list(package_dir.iterdir())
    if any(not path.is_file() for path in entries):
        raise ValueError(
            "Inkling2 model atlas v4 package contains non-file entries"
        )
    names = {path.name for path in entries}
    if names != set(PACKAGE_FILE_SET):
        raise ValueError(
            "Inkling2 model atlas v4 package file set mismatch"
        )

    manifest = load_json_object(package_dir / "manifest.json")
    if manifest.get("schema_version") != MANIFEST_SCHEMA_VERSION:
        raise ValueError(
            "Inkling2 model atlas v4 manifest schema mismatch"
        )
    if manifest.get("package_id") != PACKAGE_ID:
        raise ValueError(
            "Inkling2 model atlas v4 manifest package id mismatch"
        )
    if (
        manifest.get("authority_state") != "VIEW_ONLY"
        or manifest.get("scientific_claim_ready") is not False
        or manifest.get("raw_payloads_included") is not False
    ):
        raise ValueError(
            "Inkling2 model atlas v4 manifest claim boundary drift"
        )
    file_entries = _dict_list(manifest.get("files"))
    expected_roles = {"read_model", "html", "validation"}
    roles = [str(item.get("role")) for item in file_entries]
    paths = [str(item.get("path")) for item in file_entries]
    if (
        len(file_entries) != 3
        or set(roles) != expected_roles
        or _duplicates(roles)
    ):
        raise ValueError(
            "Inkling2 model atlas v4 manifest role set mismatch"
        )
    if (
        set(paths) != set(PACKAGE_FILE_SET) - {"manifest.json"}
        or _duplicates(paths)
    ):
        raise ValueError(
            "Inkling2 model atlas v4 manifest path set mismatch"
        )
    for entry in file_entries:
        path = package_dir / str(entry.get("path"))
        digest = entry.get("sha256")
        if not isinstance(digest, str) or not DIGEST_RE.fullmatch(digest):
            raise ValueError(
                "Inkling2 model atlas v4 manifest digest invalid"
            )
        if not path.is_file() or path.is_symlink():
            raise ValueError(
                "Inkling2 model atlas v4 manifest path unsafe"
            )
        if _file_sha256(path) != digest:
            raise ValueError(
                f"Inkling2 model atlas v4 digest mismatch: {path.name}"
            )

    read_model = load_json_object(package_dir / READ_MODEL_FILE_NAME)
    content = (package_dir / "index.html").read_text(encoding="utf-8")
    receipt = load_json_object(package_dir / "validation.json")

    read_model_validation = validate_inkling2_model_atlas_v4_read_model(
        read_model,
        contract=contract,
        catalog=catalog,
        aggregate_package=aggregate_package,
        capture_package=capture_package,
        module_tap_package=module_tap_package,
        long_context_module_tap_package=long_context_module_tap_package,
    )
    if not read_model_validation["valid"]:
        raise ValueError(
            "Inkling2 model atlas v4 read model invalid: "
            f"{read_model_validation['errors']}"
        )
    html_validation = validate_inkling2_model_atlas_v4_html(
        content,
        read_model=read_model,
        contract=contract,
        catalog=catalog,
        aggregate_package=aggregate_package,
        capture_package=capture_package,
        module_tap_package=module_tap_package,
        long_context_module_tap_package=long_context_module_tap_package,
    )
    if not html_validation["valid"]:
        raise ValueError(
            "Inkling2 model atlas v4 html invalid: "
            f"{html_validation['errors']}"
        )
    expected_receipt = _validation_receipt(
        read_model=read_model,
        content=content,
        contract=contract,
        catalog=catalog,
        aggregate_package=aggregate_package,
        capture_package=capture_package,
        module_tap_package=module_tap_package,
        long_context_module_tap_package=long_context_module_tap_package,
    )
    if receipt != expected_receipt or not receipt.get("valid"):
        raise ValueError(
            "Inkling2 model atlas v4 validation receipt is stale or invalid"
        )
    if manifest.get("created_at") != read_model.get(
        "created_at"
    ) or manifest.get("read_model_id") != read_model.get("read_model_id"):
        raise ValueError("Inkling2 model atlas v4 package identity drift")
    return read_model


# ---------------------------------------------------------------------------
# 9. CLI
# ---------------------------------------------------------------------------


def _default_created_at() -> str:
    return (
        datetime.now(UTC)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z")
    )


def _load_catalog_and_contract(
    repo_root: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    catalog = build_inkling2_model_catalog()
    catalog_validation = validate_inkling2_model_catalog(catalog)
    if not catalog_validation["valid"]:
        raise ValueError(
            f"invalid Inkling2 model catalog: {catalog_validation['errors']}"
        )
    contract = load_json_object(repo_root / CONTRACT_PATH)
    contract_validation = validate_inkling2_model_atlas_v4_contract(contract)
    if not contract_validation["valid"]:
        raise ValueError(
            "invalid Inkling2 model atlas v4 contract: "
            f"{contract_validation['errors']}"
        )
    return catalog, contract


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Build the metadata-only Neural Atlas Inkling-2-Mini Model Atlas v4 "
            "four-file package outside Git from the preserved v2 aggregate-only "
            "package, the aggregate-only full-model capture package, the "
            "aggregate-only module-tap capture v1 package, and the aggregate-only "
            "long-context module-tap/routing capture v2 package without "
            "recomputing research metrics."
        )
    )
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--inkling2-package-dir", type=Path, required=True)
    parser.add_argument("--capture-package-dir", type=Path, required=True)
    parser.add_argument("--module-tap-package-dir", type=Path, required=True)
    parser.add_argument(
        "--long-context-tap-package-dir", type=Path, required=True
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--created-at", type=str, default=None)
    args = parser.parse_args(argv)
    repo_root = Path(args.repo_root).expanduser().resolve()
    inkling2_package_dir = Path(args.inkling2_package_dir).expanduser().resolve()
    capture_package_dir = Path(args.capture_package_dir).expanduser().resolve()
    module_tap_package_dir = (
        Path(args.module_tap_package_dir).expanduser().resolve()
    )
    long_context_tap_package_dir = (
        Path(args.long_context_tap_package_dir).expanduser().resolve()
    )
    output_dir = Path(args.output_dir).expanduser().resolve()
    created_at = (
        args.created_at if args.created_at is not None else _default_created_at()
    )
    catalog, contract = _load_catalog_and_contract(repo_root)
    aggregate = v2._load_aggregate_package(
        inkling2_package_dir, repo_root=repo_root
    )
    capture = v2.load_inkling2_capture_package(
        package_dir=capture_package_dir, repo_root=repo_root
    )
    module_tap = module_tap_capture.load_inkling2_module_tap_package(
        package_dir=module_tap_package_dir, repo_root=repo_root
    )
    long_context_tap = (
        module_tap_capture_v2.load_inkling2_module_tap_package_v2(
            package_dir=long_context_tap_package_dir, repo_root=repo_root
        )
    )
    manifest = write_inkling2_model_atlas_v4_package(
        repo_root=repo_root,
        output_dir=output_dir,
        catalog=catalog,
        aggregate_package=aggregate,
        capture_package=capture,
        module_tap_package=module_tap,
        long_context_module_tap_package=long_context_tap,
        contract=contract,
        created_at=created_at,
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


def validate_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Validate an existing Inkling2 Model Atlas v4 four-file package "
            "against its contract, catalog, preserved v2 aggregate-only source, "
            "aggregate-only full-model capture package, aggregate-only "
            "module-tap capture v1 package, and aggregate-only long-context "
            "module-tap/routing capture v2 package."
        )
    )
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--package-dir", type=Path, required=True)
    parser.add_argument("--inkling2-package-dir", type=Path, required=True)
    parser.add_argument("--capture-package-dir", type=Path, required=True)
    parser.add_argument("--module-tap-package-dir", type=Path, required=True)
    parser.add_argument(
        "--long-context-tap-package-dir", type=Path, required=True
    )
    args = parser.parse_args(argv)
    repo_root = Path(args.repo_root).expanduser().resolve()
    package_dir = Path(args.package_dir).expanduser().resolve()
    inkling2_package_dir = Path(args.inkling2_package_dir).expanduser().resolve()
    capture_package_dir = Path(args.capture_package_dir).expanduser().resolve()
    module_tap_package_dir = (
        Path(args.module_tap_package_dir).expanduser().resolve()
    )
    long_context_tap_package_dir = (
        Path(args.long_context_tap_package_dir).expanduser().resolve()
    )
    catalog, contract = _load_catalog_and_contract(repo_root)
    aggregate = v2._load_aggregate_package(
        inkling2_package_dir, repo_root=repo_root
    )
    capture = v2.load_inkling2_capture_package(
        package_dir=capture_package_dir, repo_root=repo_root
    )
    module_tap = module_tap_capture.load_inkling2_module_tap_package(
        package_dir=module_tap_package_dir, repo_root=repo_root
    )
    long_context_tap = (
        module_tap_capture_v2.load_inkling2_module_tap_package_v2(
            package_dir=long_context_tap_package_dir, repo_root=repo_root
        )
    )
    read_model = load_inkling2_model_atlas_v4_package(
        repo_root=repo_root,
        package_dir=package_dir,
        catalog=catalog,
        aggregate_package=aggregate,
        capture_package=capture,
        module_tap_package=module_tap,
        long_context_module_tap_package=long_context_tap,
        contract=contract,
    )
    read_model_validation = validate_inkling2_model_atlas_v4_read_model(
        read_model,
        contract=contract,
        catalog=catalog,
        aggregate_package=aggregate,
        capture_package=capture,
        module_tap_package=module_tap,
        long_context_module_tap_package=long_context_tap,
    )
    content = (package_dir / "index.html").read_text(encoding="utf-8")
    html_validation = validate_inkling2_model_atlas_v4_html(
        content,
        read_model=read_model,
        contract=contract,
        catalog=catalog,
        aggregate_package=aggregate,
        capture_package=capture,
        module_tap_package=module_tap,
        long_context_module_tap_package=long_context_tap,
    )
    report = dict(read_model_validation)
    errors = list(read_model_validation.get("errors", []))
    if not html_validation["valid"]:
        errors.extend(
            f"html:{error}" for error in html_validation.get("errors", [])
        )
    report["errors"] = sorted(set(errors))
    report["valid"] = bool(
        read_model_validation["valid"] and html_validation["valid"]
    )
    report["authority_state"] = "VIEW_ONLY"
    report["scientific_claim_ready"] = False
    emit_validation_result(report)
    return 0


__all__ = [
    "ABSTAIN_VECTOR_STATUSES",
    "ABSTAIN_VISIT_EVIDENCE_STATES",
    "CAPTURE_AUTHORIZATION_FLAG",
    "CAPTURE_VISIT_INDICES",
    "CONTRACT_CANONICAL_SHA256",
    "CONTRACT_ID",
    "CONTRACT_PATH",
    "CONTRACT_SCHEMA_VERSION",
    "CONTRACT_VALIDATION_SCHEMA_VERSION",
    "EXPECTED_LONG_CONTEXT_TAP_DIAGNOSTICS_BINDING",
    "EXPECTED_LONG_CONTEXT_TAP_PACKAGE_FILE_BINDINGS",
    "HTML_VALIDATION_SCHEMA_VERSION",
    "IDENTICAL_PRELUDE_VISIT_INDICES",
    "LONG_CONTEXT_TAP_ABSTAINED_VECTOR_COUNT",
    "LONG_CONTEXT_TAP_ACTIVE_TOKEN_COUNT",
    "LONG_CONTEXT_TAP_DIAGNOSTICS_BINDING_ID",
    "LONG_CONTEXT_TAP_MEASURED_VECTOR_COUNT",
    "LONG_CONTEXT_TAP_NOT_APPLICABLE_COUNT",
    "LONG_CONTEXT_TAP_ONE_SHOT_RUN_ID",
    "LONG_CONTEXT_TAP_PACKAGE_BINDING_ID",
    "LONG_CONTEXT_TAP_PACKAGE_ID",
    "LONG_CONTEXT_TAP_PROTOCOL_CANONICAL_SHA256",
    "LONG_CONTEXT_TAP_PROTOCOL_FILE_SHA256",
    "LONG_CONTEXT_TAP_PROTOCOL_ID",
    "LOOP_CORE_LAYERS",
    "LOOP_TRANSITION_PAIRS",
    "MANIFEST_SCHEMA_VERSION",
    "MODULE_TAP_ABSTAINED_VECTOR_COUNT",
    "MODULE_TAP_DIAGNOSTICS_SCHEMA_VERSION",
    "MODULE_TAP_MEASURED_VECTOR_COUNT",
    "MODULE_TAP_NOT_APPLICABLE_COUNT",
    "MODULE_TAP_ONE_SHOT_RUN_ID",
    "MODULE_TAP_PACKAGE_ID",
    "MODULE_TAP_PACKAGE_ROLE_FILE_NAMES",
    "MODULE_TAP_PROTOCOL_CANONICAL_SHA256",
    "MODULE_TAP_PROTOCOL_FILE_SHA256",
    "MODULE_TAP_PROTOCOL_ID",
    "PACKAGE_FILE_SET",
    "PACKAGE_ID",
    "PROHIBITED_HTML_SUBSTRINGS",
    "READ_MODEL_CLAIM_CLASSIFICATION",
    "READ_MODEL_EVIDENCE_CLASS",
    "READ_MODEL_FILE_NAME",
    "READ_MODEL_ID",
    "READ_MODEL_SCHEMA_VERSION",
    "REQUIRED_HTML_TEXT",
    "VALIDATION_SCHEMA_VERSION",
    "V2_EXPERIMENT_CAPTURE_VISIT_INDICES",
    "build_inkling2_model_atlas_v4_read_model",
    "load_inkling2_model_atlas_v4_package",
    "main",
    "render_inkling2_model_atlas_v4_html",
    "validate_inkling2_model_atlas_v4_contract",
    "validate_inkling2_model_atlas_v4_html",
    "validate_inkling2_model_atlas_v4_read_model",
    "validate_main",
    "write_inkling2_model_atlas_v4_package",
]


if __name__ == "__main__":
    raise SystemExit(main())
