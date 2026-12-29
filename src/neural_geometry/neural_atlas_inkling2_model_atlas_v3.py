"""Metadata-only Neural Atlas surface for the Inkling-2-Mini model catalog (v3).

The v3 surface extends the v2 Inkling Model Atlas by ingesting the executed,
aggregate-only module-tap capture package (``visit_entry``, ``post_attention``,
``post_mlp`` across all 49 visit states and 26 opened groups) and by rendering
declared, purely descriptive module-tap diagnostics alongside the preserved v2
aggregate-only experiment package, the aggregate-only 49-visit full-model
capture package, and the frozen Inkling-2-Mini architecture catalog.

It never imports ``mlx`` or ``omlx``, never loads model weights, never opens a
live model session, never recomputes a research metric, and never retries any
consumed split. Runtime output is written only outside the Git repo.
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
from neural_geometry import inkling2_module_tap_diagnostics as module_tap_diagnostics_module
from neural_geometry import inkling2_observer as observer
from neural_geometry import neural_atlas_inkling2_model_atlas as v1
from neural_geometry import neural_atlas_inkling2_model_atlas_v2 as v2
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


CONTRACT_SCHEMA_VERSION = "sno.neural_atlas_inkling2_model_atlas_contract.v3"
CONTRACT_ID = "neural_atlas_inkling2_model_atlas_v3"
CONTRACT_PATH = Path(
    "protocols/product_contracts/neural_atlas_inkling2_model_atlas_v3.json"
)
CONTRACT_CANONICAL_SHA256 = (
    "8de168c2e15448fe46cbe7b3ac372575b34d5a9d07a1293641cdbb617249819f"
)
READ_MODEL_SCHEMA_VERSION = "sno.neural_atlas_inkling2_model_atlas.v3"
READ_MODEL_ID = "neural_atlas_inkling2_model_atlas_v3"
READ_MODEL_EVIDENCE_CLASS = "NEURAL_ATLAS_METADATA_ONLY_INKLING2_MODEL_ATLAS"
READ_MODEL_CLAIM_CLASSIFICATION = (
    "inkling2_model_atlas_not_measurement_model_or_scientific_evidence"
)
MANIFEST_SCHEMA_VERSION = "sno.neural_atlas_inkling2_model_atlas_manifest.v3"
VALIDATION_SCHEMA_VERSION = "sno.neural_atlas_inkling2_model_atlas_validation.v3"
HTML_VALIDATION_SCHEMA_VERSION = (
    "sno.neural_atlas_inkling2_model_atlas_html_validation.v3"
)
CONTRACT_VALIDATION_SCHEMA_VERSION = (
    "sno.neural_atlas_inkling2_model_atlas_contract_validation.v3"
)
PACKAGE_FILE_SET = (
    "index.html",
    "inkling2_model_atlas_read_model.json",
    "manifest.json",
    "validation.json",
)
READ_MODEL_FILE_NAME = "inkling2_model_atlas_read_model.json"
PACKAGE_ID = "neural_atlas_inkling2_model_atlas_v3_package"

MODULE_TAP_PROTOCOL_ID = "neural_geometry_inkling2_module_tap_capture_protocol_v1"
MODULE_TAP_PROTOCOL_PATH = Path(
    "protocols/measurement_contracts/"
    "neural_geometry_inkling2_module_tap_capture_protocol_v1.json"
)
MODULE_TAP_PROTOCOL_CANONICAL_SHA256 = (
    "e98a7b777cc6ad0a586d1774232630502d4165d10c3ed77bca96b1b11a43c95a"
)
MODULE_TAP_PROTOCOL_FILE_SHA256 = (
    "4ccd70fd845cad1494a28fb4bcd3c9d408938e53cc694e020bb82fa9a667a530"
)
MODULE_TAP_PACKAGE_ID = (
    "inkling2-module-tap-capture-2a7d4f41-a562-4dfd-9c05-f28b7a0745a4"
)
MODULE_TAP_ONE_SHOT_RUN_ID = (
    "pythia410m-inkling2-mini-module-tap-capture-20261227-v1"
)
MODULE_TAP_AUTHORIZATION_FLAG = (
    "--authorize-inkling2-module-tap-capture-one-shot"
)
MODULE_TAP_PACKAGE_ROLE_FILE_NAMES = {
    "plan": "inkling2_module_tap_capture_plan.json",
    "visit_vectors": "inkling2_module_tap_capture_visit_vectors.jsonl",
    "summary": "inkling2_module_tap_capture_summary.json",
    "manifest": "inkling2_module_tap_capture_manifest.json",
}

MODULE_TAP_SCHEMA_VERSION = (
    "sno.neural_geometry_inkling2_module_tap_capture_protocol.v1"
)
MODULE_TAP_PROTOCOL_EVIDENCE_CLASS = (
    "PAYLOAD_FREE_PREEXECUTION_MODULE_TAP_OBSERVER_PROTOCOL"
)
MODULE_TAP_PROTOCOL_CLAIM_CLASSIFICATION = (
    "preexecution_module_tap_protocol_not_model_measurement_or_scientific_evidence"
)
MODULE_TAP_PACKAGE_SCHEMA_VERSION = (
    "sno.inkling2_module_tap_capture_manifest.v1"
)
MODULE_TAP_DIAGNOSTICS_SCHEMA_VERSION = (
    "sno.inkling2_module_tap_diagnostics.v1"
)
MODULE_TAP_DIAGNOSTICS_ARTIFACT_ID = "inkling2_module_tap_diagnostics_v1"
MODULE_TAP_AGGREGATE_CAPTURE_EVIDENCE_CLASS = (
    "INKLING2_MODULE_TAP_AGGREGATE_CAPTURE"
)
MODULE_TAP_DIAGNOSTIC_EVIDENCE_CLASS = "INKLING2_MODULE_TAP_DIAGNOSTIC"
MODULE_TAP_DIAGNOSTICS_CLAIM_CLASSIFICATION = (
    "module_tap_diagnostics_descriptive_only_no_scientific_claim"
)
MODULE_TAP_TAP_IDS = ("visit_entry", "post_attention", "post_mlp")
MODULE_TAP_PACKAGE_MANIFEST_ARTIFACT_ID = "inkling2_module_tap_manifest"
MODULE_TAP_PACKAGE_VECTORS_ARTIFACT_ID = "inkling2_module_tap_vectors"
MODULE_TAP_PACKAGE_BINDING_ID = "binding_module_tap_package"
MODULE_TAP_DIAGNOSTICS_BINDING_ID = "binding_module_tap_diagnostics"
MODULE_TAP_PACKAGE_EVIDENCE_CLASS = MODULE_TAP_AGGREGATE_CAPTURE_EVIDENCE_CLASS

EXPECTED_MODULE_TAP_GROUP_COUNT = 26
EXPECTED_MODULE_TAP_VISIT_STATE_COUNT = 49
EXPECTED_MODULE_TAP_TAP_VISIT_COUNT_PER_GROUP = 145
EXPECTED_MODULE_TAP_MEASURED_VECTOR_COUNT = 3746
EXPECTED_MODULE_TAP_ABSTAINED_VECTOR_COUNT = 24
EXPECTED_MODULE_TAP_NOT_APPLICABLE_COUNT = 52
MODULE_TAP_MEASURED_VECTOR_COUNT = EXPECTED_MODULE_TAP_MEASURED_VECTOR_COUNT
MODULE_TAP_ABSTAINED_VECTOR_COUNT = EXPECTED_MODULE_TAP_ABSTAINED_VECTOR_COUNT
MODULE_TAP_NOT_APPLICABLE_COUNT = EXPECTED_MODULE_TAP_NOT_APPLICABLE_COUNT
EXPECTED_MODULE_TAP_VECTOR_STATUS_COUNTS = {
    "MEASURED_VECTOR": EXPECTED_MODULE_TAP_MEASURED_VECTOR_COUNT,
    "ABSTAIN_IDENTICAL_UNIT_STATES": (
        EXPECTED_MODULE_TAP_ABSTAINED_VECTOR_COUNT
    ),
    "NOT_APPLICABLE_FINAL_READOUT": EXPECTED_MODULE_TAP_NOT_APPLICABLE_COUNT,
}
EXPECTED_MODULE_TAP_CLAIM_CLASSIFICATION = (
    "full_model_capture_metadata_only_no_scientific_claim"
)
EXPECTED_MODULE_TAP_EVIDENCE_STAGE = "E1"
EXPECTED_MODULE_TAP_PACKAGE_FILE_BINDINGS = {
    "plan": {
        "path": MODULE_TAP_PACKAGE_ROLE_FILE_NAMES["plan"],
        "sha256": (
            "43c6c86840250ee8ce36f0b5c7d5f9b53ed76d6827bc917f09f4458783edbd34"
        ),
        "size_bytes": 5484,
    },
    "visit_vectors": {
        "path": MODULE_TAP_PACKAGE_ROLE_FILE_NAMES["visit_vectors"],
        "sha256": (
            "0e34da04755f4095acab138d71c398b629947c23288ac8501a6e16cdcfc481de"
        ),
        "size_bytes": 521481,
    },
    "summary": {
        "path": MODULE_TAP_PACKAGE_ROLE_FILE_NAMES["summary"],
        "sha256": (
            "bada988b2aa93fedcb7db21ed557057f817117673265aa68257a890144a3be9c"
        ),
        "size_bytes": 1443,
    },
    "manifest": {
        "path": MODULE_TAP_PACKAGE_ROLE_FILE_NAMES["manifest"],
        "sha256": (
            "55510c9cf4d1cf21e3674dcb32e55a793d82cfc4bb5caee58ad9fa611d458e9e"
        ),
        "size_bytes": 2455,
    },
}

EXPECTED_MODULE_TAP_SUB_BLOCK_TRANSITIONS = [
    {
        "from_tap": "visit_entry",
        "to_tap": "post_attention",
        "transition_id": "visit_entry_to_post_attention",
    },
    {
        "from_tap": "post_attention",
        "to_tap": "post_mlp",
        "transition_id": "post_attention_to_post_mlp",
    },
    {
        "from_tap": "visit_entry",
        "to_tap": "post_mlp",
        "transition_id": "visit_entry_to_post_mlp",
    },
]
EXPECTED_MODULE_TAP_DIAGNOSTICS_BINDING = {
    "schema_version": MODULE_TAP_DIAGNOSTICS_SCHEMA_VERSION,
    "diagnostic_only": True,
    "claim_upgrade": False,
    "gate_effect": "none",
    "computed_from": (
        "module_tap_capture_package_stored_formal_v1_vectors"
    ),
    "vector_distance": (
        "root_mean_square_over_four_formal_v1_components_without_normalization"
    ),
    "source_binding_id": MODULE_TAP_DIAGNOSTICS_BINDING_ID,
    "state_tap_ids": list(MODULE_TAP_TAP_IDS),
    "sub_block_transitions": [
        dict(item) for item in EXPECTED_MODULE_TAP_SUB_BLOCK_TRANSITIONS
    ],
    "subblock_visit_count": 48,
    "subblock_transition_count": 144,
    "loop_core_layer_ids": list(range(6, 18)),
    "loop_transition_pairs": [[0, 1], [1, 2], [0, 2]],
    "identical_prelude_visit_indices": [6, 18, 30],
    "cross_tap_identity_excluded_visits": [17, 29, 47],
    "cross_tap_identity_compared_visit_count": 45,
    "attention_kind_visit_counts": {
        "sliding_window": 40,
        "full_attention": 8,
    },
    "attention_kind_full_coverage_visit_counts": {
        "sliding_window": 39,
        "full_attention": 8,
    },
}

# Reused v2 constants (shared catalog / detector identity).
CAPTURE_AUTHORIZATION_FLAG = v2.CAPTURE_AUTHORIZATION_FLAG
CAPTURE_INTERFACE_STATE = v2.CAPTURE_INTERFACE_STATE
CAPTURE_PROTOCOL_ID = v2.CAPTURE_PROTOCOL_ID
CAPTURE_PROTOCOL_PATH = v2.CAPTURE_PROTOCOL_PATH
CAPTURE_PROTOCOL_CANONICAL_SHA256 = v2.CAPTURE_PROTOCOL_CANONICAL_SHA256
CAPTURE_PROTOCOL_FILE_SHA256 = v2.CAPTURE_PROTOCOL_FILE_SHA256
CAPTURE_RESERVED_RUN_ID = v2.CAPTURE_RESERVED_RUN_ID
CAPTURE_EVIDENCE_CLASS = v2.CAPTURE_EVIDENCE_CLASS
LOOP_DYNAMICS_EVIDENCE_CLASS = v2.LOOP_DYNAMICS_EVIDENCE_CLASS
CAPTURE_CLAIM_CLASSIFICATION = v2.CAPTURE_CLAIM_CLASSIFICATION
CAPTURE_PROTOCOL_SCHEMA_VERSION = v2.CAPTURE_PROTOCOL_SCHEMA_VERSION
CAPTURE_PROTOCOL_EVIDENCE_CLASS = v2.CAPTURE_PROTOCOL_EVIDENCE_CLASS
CAPTURE_PROTOCOL_CLAIM_CLASSIFICATION = (
    v2.CAPTURE_PROTOCOL_CLAIM_CLASSIFICATION
)
CAPTURE_PACKAGE_SCHEMA_VERSION = v2.CAPTURE_PACKAGE_SCHEMA_VERSION
CAPTURE_PACKAGE_MANIFEST_ARTIFACT_ID = (
    v2.CAPTURE_PACKAGE_MANIFEST_ARTIFACT_ID
)
VECTOR_STATUS_MEASURED = v2.VECTOR_STATUS_MEASURED
VECTOR_STATUS_ABSTAIN_IDENTICAL_UNIT_STATES = (
    v2.VECTOR_STATUS_ABSTAIN_IDENTICAL_UNIT_STATES
)
VECTOR_STATUS_ABSTAIN_CONSTANT_DISTANCE_RANKS = (
    v2.VECTOR_STATUS_ABSTAIN_CONSTANT_DISTANCE_RANKS
)
VECTOR_STATUS_ENUM = v2.VECTOR_STATUS_ENUM
ABSTAIN_VECTOR_STATUSES = v2.ABSTAIN_VECTOR_STATUSES
VISIT_EVIDENCE_MEASURED = v2.VISIT_EVIDENCE_MEASURED
VISIT_EVIDENCE_ABSTAIN_IDENTICAL = v2.VISIT_EVIDENCE_ABSTAIN_IDENTICAL
VISIT_EVIDENCE_ABSTAIN_CONSTANT = v2.VISIT_EVIDENCE_ABSTAIN_CONSTANT
VISIT_EVIDENCE_NOT_MEASURED = v2.VISIT_EVIDENCE_NOT_MEASURED
VISIT_EVIDENCE_STATES = v2.VISIT_EVIDENCE_STATES
ABSTAIN_VISIT_EVIDENCE_STATES = v2.ABSTAIN_VISIT_EVIDENCE_STATES
LOOP_TRANSITION_STATUS_MEASURED = v2.LOOP_TRANSITION_STATUS_MEASURED
LOOP_TRANSITION_STATUS_ABSTAIN = v2.LOOP_TRANSITION_STATUS_ABSTAIN
EXPECTED_VISIT_LEVEL_EVIDENCE_STATE_POLICY = (
    v2.EXPECTED_VISIT_LEVEL_EVIDENCE_STATE_POLICY
)
EXPECTED_OPENED_GROUP_COUNT = v2.EXPECTED_OPENED_GROUP_COUNT
EXPECTED_SEALED_REPLICATION_GROUP_COUNT = (
    v2.EXPECTED_SEALED_REPLICATION_GROUP_COUNT
)
EXPECTED_SEALED_REPLICATION_FAMILY = v2.EXPECTED_SEALED_REPLICATION_FAMILY
V2_EXPERIMENT_CAPTURE_VISIT_INDICES = (
    v2.V2_EXPERIMENT_CAPTURE_VISIT_INDICES
)
CAPTURE_VISIT_INDICES = v2.CAPTURE_VISIT_INDICES
LOOP_CORE_LAYERS = v2.LOOP_CORE_LAYERS
LOOP_TRANSITION_PAIRS = v2.LOOP_TRANSITION_PAIRS
IDENTICAL_PRELUDE_VISIT_INDICES = v2.IDENTICAL_PRELUDE_VISIT_INDICES
DUPLICATE_LOOP_START_VISITS = v2.DUPLICATE_LOOP_START_VISITS
LOOP_VECTOR_DISTANCE = v2.LOOP_VECTOR_DISTANCE
LOOP_DYNAMICS_COMPUTED_FROM = v2.LOOP_DYNAMICS_COMPUTED_FROM
LOOP_DYNAMICS_NOTE = v2.LOOP_DYNAMICS_NOTE
EXPECTED_CAPTURED_VISIT_COUNT = v2.EXPECTED_CAPTURED_VISIT_COUNT
EXPECTED_NOT_MEASURED_VISIT_COUNT = v2.EXPECTED_NOT_MEASURED_VISIT_COUNT
EXPECTED_TOTAL_VISIT_STATE_COUNT = v2.EXPECTED_TOTAL_VISIT_STATE_COUNT
EXPECTED_V2_EXPERIMENT_OVERLAP_VISIT_COUNT = (
    v2.EXPECTED_V2_EXPERIMENT_OVERLAP_VISIT_COUNT
)
EXPECTED_VISIT_BLOCK_RANGES = v2.EXPECTED_VISIT_BLOCK_RANGES
EXPECTED_PACKAGE_ROLES = v2.EXPECTED_PACKAGE_ROLES
EXPECTED_G5_CLASSIFICATIONS = v2.EXPECTED_G5_CLASSIFICATIONS
EXPECTED_GATE_OUTCOMES = v2.EXPECTED_GATE_OUTCOMES
EXPECTED_G4_CONTROL_KEYS = v2.EXPECTED_G4_CONTROL_KEYS
EXPECTED_G5_CONTROL_KEYS = v2.EXPECTED_G5_CONTROL_KEYS
EXPECTED_PROHIBITED_CLAIMS = v2.EXPECTED_PROHIBITED_CLAIMS
EXPECTED_RENDERER_ALLOWED = v2.EXPECTED_RENDERER_ALLOWED
EXPECTED_RENDERER_FORBIDDEN = tuple(
    sorted(set(v2.EXPECTED_RENDERER_FORBIDDEN) | {"module_tap_recomputation"})
)
EXPECTED_OBSERVER_FRAME_FIELDS = v2.EXPECTED_OBSERVER_FRAME_FIELDS
EXPECTED_SOURCE_BINDING_FIELDS = v2.EXPECTED_SOURCE_BINDING_FIELDS
EXPECTED_LAYER_FIELDS = v2.EXPECTED_LAYER_FIELDS
EXPECTED_TOP_LEVEL_FIELDS = tuple(v2.EXPECTED_TOP_LEVEL_FIELDS) + (
    "module_tap_package",
    "module_tap_diagnostics",
)
EXPECTED_VISIT_FIELDS = v2.EXPECTED_VISIT_FIELDS
EXPECTED_LOOP_LAYER_FIELDS = v2.EXPECTED_LOOP_LAYER_FIELDS
EXPECTED_PASS_TRANSITION_FIELDS = v2.EXPECTED_PASS_TRANSITION_FIELDS
EXPECTED_IDENTICAL_PRELUDE_FIELDS = v2.EXPECTED_IDENTICAL_PRELUDE_FIELDS
EXPECTED_CAPTURE_PACKAGE_CONTRACT_FILE_SET = (
    v2.EXPECTED_CAPTURE_PACKAGE_CONTRACT_FILE_SET
)
EXPECTED_DERIVED_DIAGNOSTICS_ALLOWED = (
    v2.EXPECTED_DERIVED_DIAGNOSTICS_ALLOWED
)
RUNTIME_EVIDENCE_CLASS_EXPERIMENT_SCHEDULE = (
    v2.RUNTIME_EVIDENCE_CLASS_EXPERIMENT_SCHEDULE
)
RUNTIME_EVIDENCE_CLASS_PACKAGE = v2.RUNTIME_EVIDENCE_CLASS_PACKAGE

PROHIBITED_FIELD_NAMES = v1.PROHIBITED_KEYS
DIGEST_RE = v2.DIGEST_RE

REQUIRED_HTML_TEXT = (
    "Inkling Model Atlas",
    "Neural Atlas",
    "Inkling-2-Mini",
    "View only",
    "No live model session",
    "No execution authority",
    "No research recomputation",
    "Table equivalent",
    "Full-model capture",
    "Loop dynamics",
    "Not a convergence theorem",
    "Explicit abstention",
    "Module taps",
    "Attention vs MLP",
)
PROHIBITED_HTML_SUBSTRINGS = v2.PROHIBITED_HTML_SUBSTRINGS

MODULE_TAP_IDENTITY_FIELDS = (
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


# ---------------------------------------------------------------------------
# 1. Contract validation
# ---------------------------------------------------------------------------


def validate_inkling2_model_atlas_v3_contract(
    contract: dict[str, Any],
) -> dict[str, Any]:
    """Fail-closed validation of the frozen Inkling2 model-atlas v3 contract."""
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

    # Module-tap capture package binding.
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
                EXPECTED_MODULE_TAP_TAP_VISIT_COUNT_PER_GROUP
            ),
            "group_count": EXPECTED_MODULE_TAP_GROUP_COUNT,
            "visit_state_count": EXPECTED_MODULE_TAP_VISIT_STATE_COUNT,
            "measured_vector_count": (
                EXPECTED_MODULE_TAP_MEASURED_VECTOR_COUNT
            ),
            "abstained_vector_count": (
                EXPECTED_MODULE_TAP_ABSTAINED_VECTOR_COUNT
            ),
            "not_applicable_count": EXPECTED_MODULE_TAP_NOT_APPLICABLE_COUNT,
            "vector_status_counts": dict(
                EXPECTED_MODULE_TAP_VECTOR_STATUS_COUNTS
            ),
            "authorization_consumed": True,
            "retry_under_same_protocol_authorized": False,
            "replication_opened": False,
            "evidence_stage": EXPECTED_MODULE_TAP_EVIDENCE_STAGE,
            "claim_classification": (
                EXPECTED_MODULE_TAP_CLAIM_CLASSIFICATION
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

    # Module-tap diagnostics binding.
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
# 2. Module-tap package helpers
# ---------------------------------------------------------------------------


def _module_tap_files(
    module_tap_package: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    files = module_tap_package.get("files")
    if not isinstance(files, dict):
        raise ValueError("Inkling2 module-tap package files are missing")
    resolved: dict[str, dict[str, Any]] = {}
    for role in ("plan", "summary", "manifest"):
        entry = files.get(role)
        if not isinstance(entry, dict):
            raise ValueError(
                f"Inkling2 module-tap package file is missing: {role}"
            )
        resolved[role] = entry
    vectors = files.get("visit_vectors")
    if not isinstance(vectors, dict):
        vectors = files.get("vectors")
    if not isinstance(vectors, dict):
        raise ValueError(
            "Inkling2 module-tap package file is missing: visit_vectors"
        )
    resolved["visit_vectors"] = vectors
    return resolved


def _module_tap_payloads(
    module_tap_package: dict[str, Any],
) -> tuple[
    dict[str, Any],
    list[dict[str, Any]],
    dict[str, Any],
    dict[str, Any],
]:
    payloads = module_tap_package.get("payloads")
    if not isinstance(payloads, dict):
        raise ValueError("Inkling2 module-tap package payloads are missing")
    plan = _require_dict(payloads.get("plan"), "module_tap.payloads.plan")
    rows = _dict_list(payloads.get("rows"))
    summary = _require_dict(
        payloads.get("summary"), "module_tap.payloads.summary"
    )
    manifest = _require_dict(
        payloads.get("manifest"), "module_tap.payloads.manifest"
    )
    if len(rows) != EXPECTED_MODULE_TAP_GROUP_COUNT:
        raise ValueError(
            "Inkling2 module-tap package row count drifted: "
            f"expected {EXPECTED_MODULE_TAP_GROUP_COUNT}, observed {len(rows)}"
        )
    return plan, rows, summary, manifest


def _validate_module_tap_against_contract(
    *,
    module_tap_package: dict[str, Any],
    plan: dict[str, Any],
    summary: dict[str, Any],
    manifest: dict[str, Any],
    contract: dict[str, Any],
) -> dict[str, Any]:
    binding = contract.get("module_tap_package_binding")
    if not isinstance(binding, dict):
        raise ValueError("Inkling2 module-tap contract binding is missing")
    observed: dict[str, Any] = {
        "package_id": manifest.get("package_id"),
        "one_shot_run_id": manifest.get("one_shot_run_id"),
        "protocol_id": manifest.get("protocol_id"),
        "protocol_canonical_sha256": manifest.get(
            "protocol_canonical_sha256"
        ),
        "protocol_file_sha256": plan.get("protocol_file_sha256"),
        "authorization_consumed": summary.get("authorization_consumed"),
        "retry_under_same_protocol_authorized": summary.get(
            "retry_under_same_protocol_authorized"
        ),
        "replication_opened": summary.get("replication_opened"),
        "group_count": summary.get("group_count"),
        "visit_state_count": summary.get("visit_state_count"),
        "tap_ids": summary.get("tap_ids"),
        "tap_visit_count_per_group": summary.get(
            "tap_visit_count_per_group"
        ),
        "measured_vector_count": summary.get("measured_vector_count"),
        "abstained_vector_count": summary.get("abstained_vector_count"),
        "not_applicable_count": summary.get("not_applicable_count"),
        "vector_status_counts": summary.get("vector_status_counts"),
        "evidence_stage": summary.get("evidence_stage"),
        "claim_classification": summary.get("claim_classification"),
    }
    for field, value in observed.items():
        contract_field = (
            "reserved_run_id" if field == "one_shot_run_id" else field
        )
        if binding.get(contract_field) != value:
            raise ValueError(
                "Inkling2 module-tap package drifted from contract: "
                f"{field}"
            )
    if observed["authorization_consumed"] is not True:
        raise ValueError(
            "Inkling2 module-tap package authorization_consumed must be True"
        )
    if observed["retry_under_same_protocol_authorized"] is not False:
        raise ValueError(
            "Inkling2 module-tap package retry must not be authorized"
        )
    if observed["replication_opened"] is not False:
        raise ValueError("Inkling2 module-tap package replication_opened drift")
    if (
        not isinstance(observed["tap_ids"], list)
        or observed["tap_ids"] != list(MODULE_TAP_TAP_IDS)
    ):
        raise ValueError("Inkling2 module-tap package tap_ids drifted")
    for field in (
        "package_id",
        "one_shot_run_id",
        "protocol_id",
        "protocol_canonical_sha256",
    ):
        if module_tap_package.get(field) != observed[field]:
            raise ValueError(
                f"Inkling2 module-tap ingestion drifted: {field}"
            )
    return observed


def _module_tap_package_section(
    *,
    module_tap_package: dict[str, Any],
    observed: dict[str, Any],
) -> dict[str, Any]:
    return {
        "package_id": observed["package_id"],
        "one_shot_run_id": observed["one_shot_run_id"],
        "protocol_id": observed["protocol_id"],
        "protocol_canonical_sha256": observed["protocol_canonical_sha256"],
        "protocol_file_sha256": observed["protocol_file_sha256"],
        "authorization_consumed": True,
        "retry_under_same_protocol_authorized": False,
        "replication_opened": False,
        "group_count": int(observed["group_count"]),
        "visit_state_count": int(observed["visit_state_count"]),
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
        "evidence_stage": observed["evidence_stage"],
        "claim_classification": observed["claim_classification"],
        "source_package_path_outside_git": str(
            module_tap_package.get("package_dir")
        ),
        "source_binding_id": MODULE_TAP_PACKAGE_BINDING_ID,
    }


# ---------------------------------------------------------------------------
# 3. Read model builder
# ---------------------------------------------------------------------------


def build_inkling2_model_atlas_v3_read_model(
    *,
    catalog: dict[str, Any],
    aggregate_package: dict[str, Any],
    capture_package: dict[str, Any],
    module_tap_package: dict[str, Any],
    contract: dict[str, Any],
    created_at: str,
) -> dict[str, Any]:
    """Build the metadata-only Inkling2 Model Atlas v3 read model."""
    catalog_validation = validate_inkling2_model_catalog(catalog)
    if not catalog_validation["valid"]:
        raise ValueError(
            f"invalid Inkling2 model catalog: {catalog_validation['errors']}"
        )
    contract_validation = validate_inkling2_model_atlas_v3_contract(contract)
    if not contract_validation["valid"]:
        raise ValueError(
            "invalid Inkling2 model atlas v3 contract: "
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
    if not isinstance(created_at, str) or not created_at:
        raise ValueError("created_at must be a nonempty string")

    plan, group_rows, g4_result, g5_result, summary, manifest = (
        v2._aggregate_payloads(aggregate_package)
    )
    capture_plan, capture_rows_raw, capture_summary, capture_manifest = (
        v2._capture_payloads(capture_package)
    )
    if len(capture_rows_raw) != EXPECTED_OPENED_GROUP_COUNT:
        raise ValueError("Inkling2 capture package visit row count drifted")
    capture_rows = sorted(
        capture_rows_raw, key=lambda row: str(row["group_id"])
    )

    (
        module_tap_plan,
        module_tap_rows,
        module_tap_summary,
        module_tap_manifest,
    ) = _module_tap_payloads(module_tap_package)
    module_tap_files = _module_tap_files(module_tap_package)
    module_tap_observed = _validate_module_tap_against_contract(
        module_tap_package=module_tap_package,
        plan=module_tap_plan,
        summary=module_tap_summary,
        manifest=module_tap_manifest,
        contract=contract,
    )
    module_tap_section = _module_tap_package_section(
        module_tap_package=module_tap_package,
        observed=module_tap_observed,
    )
    module_tap_diagnostics = (
        module_tap_diagnostics_module.build_module_tap_diagnostics(
            tap_package=module_tap_package, catalog=catalog
        )
    )
    for field in (
        "measured_vector_count",
        "abstained_vector_count",
        "not_applicable_count",
    ):
        if int(module_tap_diagnostics["counts"][field]) != int(
            module_tap_section[field]
        ):
            raise ValueError(
                f"Inkling2 module-tap diagnostics count drifted: {field}"
            )

    captured_visits = [
        int(item)
        for item in aggregate_package.get(
            "capture_visit_indices", plan.get("capture_visits", [])
        )
    ]
    if captured_visits != list(V2_EXPERIMENT_CAPTURE_VISIT_INDICES):
        raise ValueError("aggregate package capture visits drifted")

    catalog_digest = canonical_json_sha256(catalog)
    contract_digest = canonical_json_sha256(contract)
    files = _require_dict(aggregate_package.get("files"), "aggregate.files")
    plan_digest = str(files["plan"]["canonical_sha256"])
    g4_digest = str(files["g4_result"]["canonical_sha256"])
    g5_digest = str(files["g5_result"]["canonical_sha256"])
    manifest_digest = str(files["manifest"]["canonical_sha256"])
    capture_files = _require_dict(
        capture_package.get("files"), "capture_package.files"
    )
    capture_plan_digest = str(capture_files["plan"]["canonical_sha256"])
    capture_visit_vectors_digest = str(
        capture_files["visit_vectors"]["canonical_sha256"]
    )
    capture_manifest_digest = str(capture_files["manifest"]["canonical_sha256"])
    capture_package_id = str(capture_manifest["package_id"])
    capture_one_shot_run_id = str(capture_manifest["one_shot_run_id"])

    overlap_max_absolute_difference = (
        v2._overlap_vector_max_absolute_difference(
            aggregate_group_rows=group_rows,
            capture_rows=capture_rows,
        )
    )

    observer_frame: dict[str, Any] = {
        "observer_frame_id": observer.OBSERVER_FRAME_ID,
        "system": (
            "Inkling-2-Mini-oQ4e-mtp · Inkling2LoopForConditionalGeneration · "
            "oQ4e MLX on oMLX 0.8.9"
        ),
        "layer_or_state": "48 layer visits (0..47) plus final-norm readout at visit 48",
        "token_or_time": (
            "final non-padding token; observer-ablation cell uses the visit-24 "
            "penultimate token"
        ),
        "distribution": (
            "G4 v0.4 opened roster: 26 prompt groups (14 shortcut_training, "
            "6 shortcut_calibration, 6 primary_evaluation); 4 letters replication "
            "groups sealed"
        ),
        "projection": (
            "oMLX patch capture of the partial block sum entering each layer visit; "
            "final-norm readout at index 48"
        ),
        "metric": "formal-v1 [PSE_v1, Spearman_fidelity, LGD_v1, neighbor_edge_recall]",
        "sampling_or_density": (
            "batch size 1, no padding, text-only without image tokens; 741 prompts, "
            "12,771 active tokens"
        ),
        "intervention_family": "analysis_only_no_intervention",
    }
    observer_frame["canonical_sha256"] = canonical_json_sha256(observer_frame)
    frame_id = str(observer_frame["observer_frame_id"])

    connection = {
        "connection_kind": (
            "METADATA_ONLY_CHECKPOINT_IDENTITY_WITH_AGGREGATE_CAPTURE_PACKAGE"
        ),
        "model_id": observer.MODEL_ID,
        "host_alias": observer.EXPECTED_RUNTIME["host_alias"],
        "host_address": observer.EXPECTED_RUNTIME["address"],
        "hardware": observer.EXPECTED_RUNTIME["hardware"],
        "checkpoint_directory_outside_git": (
            observer.MODEL_DIRECTORY_OUTSIDE_GIT
        ),
        "loader": observer.OBSERVER_LOADER,
        "forward": observer.OBSERVER_FORWARD,
        "live_session_opened": False,
        "model_load_performed": False,
        "model_weights_loaded": False,
        "capture_interface_state": CAPTURE_INTERFACE_STATE,
        "capture_authorization_flag": CAPTURE_AUTHORIZATION_FLAG,
        "capture_protocol_id": CAPTURE_PROTOCOL_ID,
        "capture_protocol_path": str(CAPTURE_PROTOCOL_PATH),
        "capture_execution_authorized": False,
        "capture_package_id": capture_package_id,
        "capture_one_shot_run_id": capture_one_shot_run_id,
        "capture_authorization_consumed": True,
        "capture_retry_under_same_protocol_authorized": False,
        "checkpoint_file_digest_binding": (
            "frozen_in_inkling2_observer_and_catalog"
        ),
    }

    architecture = {
        "text_architecture": catalog["text_architecture"],
        "loop": catalog["loop"],
        "attention": catalog["attention"],
        "moe": catalog["moe"],
        "vision": catalog["vision"],
        "mtp_dspark": catalog["mtp_dspark"],
        "quantization": catalog["quantization"],
    }

    layers: list[dict[str, Any]] = []
    for layer in catalog["layers"]:
        layer_index = int(layer["layer_index"])
        derived = dict(layer)
        derived["measured_visit_indices"] = [
            int(v) for v in layer["visit_indices"]
        ]
        derived["evidence_state"] = "MEASURED_AGGREGATE_PRESENT"
        derived["source_binding_id"] = f"binding_layer_{layer_index:02d}"
        layers.append(derived)

    v2_capture_set = set(V2_EXPERIMENT_CAPTURE_VISIT_INDICES)
    visits: list[dict[str, Any]] = []
    for visit in catalog["visits"]:
        visit_index = int(visit["visit_index"])
        status_counts = v2._status_counts_for_visit(capture_rows, visit_index)
        measured_group_count, abstained_group_count = (
            v2._visit_group_counts(status_counts)
        )
        evidence_state = v2._visit_evidence_state(
            measured_group_count=measured_group_count,
            abstained_group_count=abstained_group_count,
            status_counts=status_counts,
        )
        derived = dict(visit)
        derived["evidence_state"] = evidence_state
        derived["captured_in_v2_experiment_package"] = (
            visit_index in v2_capture_set
        )
        derived["captured_in_full_model_capture_package"] = True
        derived["captured_group_count"] = len(capture_rows)
        derived["measured_group_count"] = measured_group_count
        derived["abstained_group_count"] = abstained_group_count
        derived["vector_status_counts"] = status_counts
        derived["source_binding_id"] = f"binding_visit_{visit_index:02d}"
        visits.append(derived)

    measured_visit_indices = [
        int(visit["visit_index"])
        for visit in visits
        if visit["evidence_state"] == VISIT_EVIDENCE_MEASURED
    ]
    abstained_visit_indices = [
        int(visit["visit_index"])
        for visit in visits
        if visit["evidence_state"] in ABSTAIN_VISIT_EVIDENCE_STATES
    ]
    not_measured_visit_indices = [
        int(visit["visit_index"])
        for visit in visits
        if visit["evidence_state"] == VISIT_EVIDENCE_NOT_MEASURED
    ]
    visit_coverage = {
        "total_visit_state_count": observer.VISIT_COUNT + 1,
        "captured_visit_indices": list(CAPTURE_VISIT_INDICES),
        "captured_count": len(CAPTURE_VISIT_INDICES),
        "measured_visit_indices": measured_visit_indices,
        "measured_count": len(measured_visit_indices),
        "abstained_visit_indices": abstained_visit_indices,
        "abstained_count": len(abstained_visit_indices),
        "not_measured_visit_indices": not_measured_visit_indices,
        "not_measured_count": len(not_measured_visit_indices),
        "identical_prelude_visit_indices": list(
            IDENTICAL_PRELUDE_VISIT_INDICES
        ),
        "captured_visit_count_includes_final_readout": True,
        "v2_experiment_package_capture_visit_indices": list(
            V2_EXPERIMENT_CAPTURE_VISIT_INDICES
        ),
        "v2_experiment_package_capture_count": len(
            V2_EXPERIMENT_CAPTURE_VISIT_INDICES
        ),
        "capture_package_id": capture_package_id,
        "capture_one_shot_run_id": capture_one_shot_run_id,
        "overlap_vector_max_absolute_difference": (
            overlap_max_absolute_difference
        ),
    }

    visits_by_index = {int(visit["visit_index"]): visit for visit in visits}
    captured_visit_vectors: list[dict[str, Any]] = []
    for visit_index in sorted(CAPTURE_VISIT_INDICES):
        visit = visits_by_index[visit_index]
        group_vectors: list[dict[str, Any]] = []
        status_counts_counter: Counter[str] = Counter()
        for row in capture_rows:
            status = str(row["vector_status"][str(visit_index)])
            status_counts_counter[status] += 1
            vector = row["vectors"][str(visit_index)]
            group_vectors.append(
                {
                    "group_id": str(row["group_id"]),
                    "prompt_set_id": str(row["prompt_set_id"]),
                    "role": str(row["role"]),
                    "is_negative_control": bool(row["is_negative_control"]),
                    "status": status,
                    "vector": (
                        list(vector) if isinstance(vector, list) else None
                    ),
                }
            )
        visit_status_counts = {
            status: int(status_counts_counter[status])
            for status in VECTOR_STATUS_ENUM
            if status_counts_counter[status] > 0
        }
        measured_group_count, abstained_group_count = (
            v2._visit_group_counts(visit_status_counts)
        )
        captured_visit_vectors.append(
            {
                "visit_index": visit_index,
                "layer_index": visit["layer_index"],
                "loop_pass": visit["loop_pass"],
                "block": visit["block"],
                "group_count": len(group_vectors),
                "measured_group_count": measured_group_count,
                "abstained_group_count": abstained_group_count,
                "vector_status_counts": visit_status_counts,
                "metric_names": list(observer.FORMAL_V1_METRIC_NAMES),
                "group_vectors": group_vectors,
                "source_binding_id": f"binding_visit_{visit_index:02d}",
            }
        )

    loop_dynamics = v2.build_loop_dynamics_diagnostic(
        catalog=catalog, capture_package=capture_package
    )

    plan_cells_by_id = {
        str(cell.get("cell_id")): cell
        for cell in _dict_list(plan.get("cells"))
    }
    g4_candidate_evaluation = g4_result["candidate"]["evaluation"]
    g4_controls = g4_result["controls"]
    g4_gate_outcome = "PASS" if g4_result["confirmatory_pass"] else "FAIL"

    g5_cells: list[dict[str, Any]] = []
    for index, row in enumerate(g5_result["cell_results"]):
        cell_id = str(row["cell_id"])
        plan_cell = plan_cells_by_id.get(cell_id)
        if plan_cell is None:
            raise ValueError(f"G5 cell is missing from the plan: {cell_id}")
        g5_cells.append(
            {
                "cell_id": cell_id,
                "axis_id": row["axis_id"],
                "source_visit": int(row["source_visit"]),
                "target_visit": int(row["target_visit"]),
                "source_token_position": str(row["source_token_position"]),
                "target_token_position": str(row["target_token_position"]),
                "horizon": int(plan_cell["horizon"]),
                "atlas_scope_expansion_eligible": bool(
                    row["atlas_scope_expansion_eligible"]
                ),
                "classification": str(row["classification"]),
                "gate_outcome": (
                    "PASS"
                    if row["classification"] == "candidate_fixed_map_neighbor"
                    else "FAIL"
                ),
                "candidate_macro_error": float(
                    row["candidate_error"]["macro_error"]
                ),
                "candidate_max_group_error": float(
                    row["candidate_error"]["max_group_error"]
                ),
                "groups_within_tolerance": int(row["groups_within_tolerance"]),
                "required_groups_within_tolerance": int(
                    row["required_groups_within_tolerance"]
                ),
                "tolerance": float(row["tolerance"]),
                "candidate_better_than_all_controls": bool(
                    row["candidate_better_than_all_controls"]
                ),
                "predictive_gate_passed": bool(row["predictive_gate_passed"]),
                "cost_gate_passed": bool(row["cost_gate_passed"]),
                "shortcut_gain": float(row["cost"]["shortcut_gain"]),
                "measured_operational_savings": bool(
                    row["cost"]["measured_operational_savings"]
                ),
                "control_macro_errors": {
                    "same_cell_source_persistence": float(
                        row["controls"]["same_cell_source_persistence"][
                            "macro_error"
                        ]
                    ),
                    "inkling2_training_mean": float(
                        row["controls"]["inkling2_training_mean"]["macro_error"]
                    ),
                    "flat_feature_ablation": float(
                        row["controls"]["flat_feature_ablation"]["macro_error"]
                    ),
                    "coupled_family_block_permutation_B1000_seed_73021": float(
                        row["controls"][
                            "coupled_family_block_permutation_B1000_seed_73021"
                        ]["macro_error"]
                    ),
                },
                "source_binding_id": f"binding_g5_cell_{index:02d}",
            }
        )

    aggregate_package_evidence = {
        "package_id": str(manifest["package_id"]),
        "one_shot_run_id": str(manifest["one_shot_run_id"]),
        "protocol_id": str(manifest["protocol_id"]),
        "protocol_canonical_sha256": str(manifest["protocol_canonical_sha256"]),
        "protocol_file_sha256": str(plan["protocol_file_sha256"]),
        "experiment_set_contract_id": str(
            manifest["experiment_set_contract_id"]
        ),
        "experiment_set_contract_canonical_sha256": str(
            plan["experiment_set_contract_canonical_sha256"]
        ),
        "evidence_stage": summary["evidence_stage"],
        "evidence_maturity": "EXPLORATORY_MODEL",
        "authorization_consumed": True,
        "retry_under_same_protocol_authorized": False,
        "replication_opened": False,
        "opened_group_count": len(group_rows),
        "sealed_replication_group_count": 4,
        "sealed_replication_family": "letters",
        "role_counts": {
            "shortcut_training": 14,
            "shortcut_calibration": 6,
            "primary_evaluation": 6,
        },
        "capture_visit_indices": list(captured_visits),
        "prompt_count": 741,
        "active_token_count": 12771,
        "determinism_max_absolute_difference": 0.0,
        "host": plan["host"],
        "python": plan["python"],
        "platform": plan["platform"],
        "claim_classification": summary["claim_classification"],
        "source_package_path_outside_git": str(aggregate_package["package_dir"]),
        "source_binding_id": "binding_aggregate_package",
    }

    full_model_capture_package = {
        "package_id": capture_package_id,
        "one_shot_run_id": capture_one_shot_run_id,
        "protocol_id": str(capture_manifest["protocol_id"]),
        "protocol_canonical_sha256": str(
            capture_manifest["protocol_canonical_sha256"]
        ),
        "protocol_file_sha256": str(capture_plan["protocol_file_sha256"]),
        "evidence_stage": capture_summary["evidence_stage"],
        "evidence_maturity": "EXPLORATORY_MODEL",
        "authorization_consumed": True,
        "retry_under_same_protocol_authorized": False,
        "replication_opened": False,
        "group_count": len(capture_rows),
        "visit_state_count": observer.VISIT_COUNT + 1,
        "observed_visit_indices": list(CAPTURE_VISIT_INDICES),
        "measured_vector_count": int(
            capture_summary["measured_vector_count"]
        ),
        "abstained_vector_count": int(
            capture_summary["abstained_vector_count"]
        ),
        "vector_status_counts": dict(
            capture_summary["vector_status_counts"]
        ),
        "visit_level_measured_count": len(measured_visit_indices),
        "visit_level_abstained_count": len(abstained_visit_indices),
        "prompt_count": capture_plan["timings"]["prompt_count"],
        "active_token_count": capture_plan["timings"]["active_token_count"],
        "host": capture_plan["host"],
        "python": capture_plan["python"],
        "platform": capture_plan["platform"],
        "claim_classification": capture_summary["claim_classification"],
        "source_package_path_outside_git": str(capture_package["package_dir"]),
        "loop_dynamics_source_binding_id": "binding_loop_dynamics",
        "source_binding_id": "binding_capture_package",
    }

    g4_nominal = {
        "gate_id": "g4_nominal_visit24_to_visit48",
        "label": "Nominal formal-v1 map: visit 24 final token -> visit 48 final readout",
        "input_visit": 24,
        "target_visit": 48,
        "source_token_position": "final_token",
        "target_token_position": "final_token",
        "gate_outcome": g4_gate_outcome,
        "tolerance": g4_result["tolerance"],
        "candidate_macro_error": float(g4_candidate_evaluation["macro_error"]),
        "candidate_max_group_error": float(
            g4_candidate_evaluation["max_group_error"]
        ),
        "groups_within_tolerance": g4_result["groups_within_tolerance"],
        "required_groups_within_tolerance": g4_result[
            "required_groups_within_tolerance"
        ],
        "claim_bearing_group_count": 6,
        "predictive_pass": g4_result["predictive_pass"],
        "within_tolerance_pass": g4_result["within_tolerance_pass"],
        "coupled_family_permutation_pass": g4_result[
            "coupled_family_permutation_pass"
        ],
        "confirmatory_pass": g4_result["confirmatory_pass"],
        "selected_penalty": g4_result["candidate"]["selected_penalty"],
        "structured_subgroup_macro_error": float(
            g4_result["structured_subgroup_macro_error"]
        ),
        "control_subgroup_macro_error": float(
            g4_result["control_subgroup_macro_error"]
        ),
        "controls": {
            "same_cell_source_persistence_macro_error": float(
                g4_controls["same_cell_source_persistence"]["macro_error"]
            ),
            "inkling2_training_mean_macro_error": float(
                g4_controls["inkling2_training_mean"]["macro_error"]
            ),
            "flat_feature_ablation_macro_error": float(
                g4_controls["flat_feature_ablation"]["evaluation"]["macro_error"]
            ),
            "target_permutation_null_empirical_p_value": float(
                g4_controls["target_permutation_null"]["empirical_p_value"]
            ),
            "coupled_family_block_permutation_empirical_p_value": float(
                g4_controls[
                    "coupled_family_block_permutation_B1000_seed_73021"
                ]["empirical_p_value"]
            ),
        },
        "source_binding_id": "binding_g4_nominal",
    }

    experiment_evidence: dict[str, Any] = {
        "aggregate_package": aggregate_package_evidence,
        "g4_nominal": g4_nominal,
        "g5_cells": g5_cells,
        "cell_count": len(g5_cells),
        "candidate_final_token_cell_count": g5_result[
            "candidate_final_token_cell_count"
        ],
        "classification_counts": dict(g5_result["classification_counts"]),
        "scientific_candidate_found": g5_result["scientific_candidate_found"],
        "every_cell_reported": g5_result["every_cell_reported"],
        "atlas_admission_established": False,
        "fresh_prompt_generalization_established": False,
        "replication_established": False,
        "cross_model_transfer_established": False,
        "measured_operational_savings_established": False,
        "product_readiness_established": False,
        "full_model_capture_package": full_model_capture_package,
    }

    lineage_nodes = [
        {
            "artifact_id": v1.EXPECTED_EXPERIMENT_SET_CONTRACT_ID,
            "artifact_kind": "EXPERIMENT_SET_CONTRACT",
            "label": "Frozen Inkling-2-Mini experiment-set contract",
            "schema_version": v1.EXPECTED_EXPERIMENT_SET_CONTRACT_SCHEMA_VERSION,
            "canonical_sha256": (
                v1.EXPECTED_EXPERIMENT_SET_CONTRACT_CANONICAL_SHA256
            ),
            "artifact_validity": "VALID",
            "gate_outcome": "NOT_RUN",
            "evidence_maturity": "CONTRACT",
            "authority_state": "VIEW_ONLY",
            "evidence_class": v1.EXPECTED_EXPERIMENT_SET_CONTRACT_EVIDENCE_CLASS,
            "claim_classification": (
                v1.EXPECTED_EXPERIMENT_SET_CONTRACT_CLAIM_CLASSIFICATION
            ),
        },
        {
            "artifact_id": v1.EXPECTED_PROTOCOL_ID,
            "artifact_kind": "EXECUTION_PROTOCOL",
            "label": "Frozen Inkling-2-Mini v2 execution protocol",
            "schema_version": v1.EXPECTED_PROTOCOL_SCHEMA_VERSION,
            "canonical_sha256": v1.EXPECTED_PROTOCOL_CANONICAL_SHA256,
            "artifact_validity": "VALID",
            "gate_outcome": "NOT_RUN",
            "evidence_maturity": "CONTRACT",
            "authority_state": "VIEW_ONLY",
            "evidence_class": v1.EXPECTED_PROTOCOL_EVIDENCE_CLASS,
            "claim_classification": v1.EXPECTED_PROTOCOL_CLAIM_CLASSIFICATION,
        },
        {
            "artifact_id": str(manifest["package_id"]),
            "artifact_kind": "EXPERIMENT_AGGREGATE_PACKAGE",
            "label": "Preserved Inkling-2-Mini v2 aggregate-only experiment package",
            "schema_version": str(manifest["schema_version"]),
            "canonical_sha256": manifest_digest,
            "artifact_validity": "VALID",
            "gate_outcome": "PASS",
            "evidence_maturity": "EXPLORATORY_MODEL",
            "authority_state": "VIEW_ONLY",
            "evidence_class": RUNTIME_EVIDENCE_CLASS_PACKAGE,
            "claim_classification": str(summary["claim_classification"]),
        },
        {
            "artifact_id": str(catalog["catalog_id"]),
            "artifact_kind": "MODEL_CATALOG",
            "label": "Inkling-2-Mini-oQ4e-mtp architecture and module catalog",
            "schema_version": str(catalog["schema_version"]),
            "canonical_sha256": catalog_digest,
            "artifact_validity": "VALID",
            "gate_outcome": "PASS",
            "evidence_maturity": "CONTRACT",
            "authority_state": "VIEW_ONLY",
            "evidence_class": str(catalog["evidence_class"]),
            "claim_classification": str(catalog["claim_classification"]),
        },
        {
            "artifact_id": CAPTURE_PROTOCOL_ID,
            "artifact_kind": "EXECUTION_PROTOCOL",
            "label": "Frozen Inkling-2-Mini full-model atlas capture protocol",
            "schema_version": CAPTURE_PROTOCOL_SCHEMA_VERSION,
            "canonical_sha256": CAPTURE_PROTOCOL_CANONICAL_SHA256,
            "artifact_validity": "VALID",
            "gate_outcome": "NOT_RUN",
            "evidence_maturity": "CONTRACT",
            "authority_state": "VIEW_ONLY",
            "evidence_class": CAPTURE_PROTOCOL_EVIDENCE_CLASS,
            "claim_classification": CAPTURE_PROTOCOL_CLAIM_CLASSIFICATION,
        },
        {
            "artifact_id": capture_package_id,
            "artifact_kind": "FULL_MODEL_CAPTURE_PACKAGE",
            "label": "Aggregate-only full-model capture package",
            "schema_version": CAPTURE_PACKAGE_SCHEMA_VERSION,
            "canonical_sha256": capture_manifest_digest,
            "artifact_validity": "VALID",
            "gate_outcome": "PASS",
            "evidence_maturity": "EXPLORATORY_MODEL",
            "authority_state": "VIEW_ONLY",
            "evidence_class": CAPTURE_EVIDENCE_CLASS,
            "claim_classification": str(capture_summary["claim_classification"]),
        },
        {
            "artifact_id": MODULE_TAP_PROTOCOL_ID,
            "artifact_kind": "EXECUTION_PROTOCOL",
            "label": "Frozen Inkling-2-Mini module-tap capture protocol",
            "schema_version": MODULE_TAP_SCHEMA_VERSION,
            "canonical_sha256": MODULE_TAP_PROTOCOL_CANONICAL_SHA256,
            "artifact_validity": "VALID",
            "gate_outcome": "NOT_RUN",
            "evidence_maturity": "CONTRACT",
            "authority_state": "VIEW_ONLY",
            "evidence_class": MODULE_TAP_PROTOCOL_EVIDENCE_CLASS,
            "claim_classification": (
                MODULE_TAP_PROTOCOL_CLAIM_CLASSIFICATION
            ),
        },
        {
            "artifact_id": module_tap_observed["package_id"],
            "artifact_kind": "MODULE_TAP_CAPTURE_PACKAGE",
            "label": "Executed Inkling-2-Mini module-tap aggregate-only capture",
            "schema_version": MODULE_TAP_PACKAGE_SCHEMA_VERSION,
            "canonical_sha256": canonical_json_sha256(module_tap_manifest),
            "artifact_validity": "VALID",
            "gate_outcome": "PASS",
            "evidence_maturity": "EXPLORATORY_MODEL",
            "authority_state": "VIEW_ONLY",
            "evidence_class": MODULE_TAP_AGGREGATE_CAPTURE_EVIDENCE_CLASS,
            "claim_classification": str(
                module_tap_summary["claim_classification"]
            ),
        },
        {
            "artifact_id": MODULE_TAP_DIAGNOSTICS_ARTIFACT_ID,
            "artifact_kind": "MODULE_TAP_DIAGNOSTICS",
            "label": "Descriptive module-tap diagnostics",
            "schema_version": MODULE_TAP_DIAGNOSTICS_SCHEMA_VERSION,
            "canonical_sha256": canonical_json_sha256(
                module_tap_diagnostics
            ),
            "artifact_validity": "VALID",
            "gate_outcome": "PASS",
            "evidence_maturity": "EXPLORATORY_MODEL",
            "authority_state": "VIEW_ONLY",
            "evidence_class": MODULE_TAP_DIAGNOSTIC_EVIDENCE_CLASS,
            "claim_classification": (
                MODULE_TAP_DIAGNOSTICS_CLAIM_CLASSIFICATION
            ),
        },
    ]
    lineage_edges = [
        {
            "from_artifact_id": v1.EXPECTED_EXPERIMENT_SET_CONTRACT_ID,
            "to_artifact_id": v1.EXPECTED_PROTOCOL_ID,
            "relation": "BINDS",
        },
        {
            "from_artifact_id": v1.EXPECTED_PROTOCOL_ID,
            "to_artifact_id": str(manifest["package_id"]),
            "relation": "GENERATES",
        },
        {
            "from_artifact_id": str(catalog["catalog_id"]),
            "to_artifact_id": str(manifest["package_id"]),
            "relation": "VALIDATES",
        },
        {
            "from_artifact_id": v1.EXPECTED_EXPERIMENT_SET_CONTRACT_ID,
            "to_artifact_id": str(catalog["catalog_id"]),
            "relation": "BINDS",
        },
        {
            "from_artifact_id": CAPTURE_PROTOCOL_ID,
            "to_artifact_id": capture_package_id,
            "relation": "GENERATES",
        },
        {
            "from_artifact_id": v1.EXPECTED_EXPERIMENT_SET_CONTRACT_ID,
            "to_artifact_id": CAPTURE_PROTOCOL_ID,
            "relation": "BINDS",
        },
        {
            "from_artifact_id": MODULE_TAP_PROTOCOL_ID,
            "to_artifact_id": module_tap_observed["package_id"],
            "relation": "GENERATES",
        },
        {
            "from_artifact_id": module_tap_observed["package_id"],
            "to_artifact_id": MODULE_TAP_DIAGNOSTICS_ARTIFACT_ID,
            "relation": "GENERATES",
        },
        {
            "from_artifact_id": str(catalog["catalog_id"]),
            "to_artifact_id": MODULE_TAP_DIAGNOSTICS_ARTIFACT_ID,
            "relation": "VALIDATES",
        },
    ]

    source_artifacts = [
        {
            "artifact_id": f"inkling2_{role}",
            "role": role,
            "path": files[role]["path"],
            "sha256": files[role]["sha256"],
            "size_bytes": files[role]["size_bytes"],
            "canonical_sha256": files[role]["canonical_sha256"],
        }
        for role in (
            "plan",
            "group_metric_vectors",
            "g4_result",
            "g5_result",
            "summary",
            "manifest",
        )
    ]
    source_artifacts.extend(
        {
            "artifact_id": artifact_id,
            "role": role,
            "path": capture_files[file_role]["path"],
            "sha256": capture_files[file_role]["sha256"],
            "size_bytes": capture_files[file_role]["size_bytes"],
            "canonical_sha256": capture_files[file_role]["canonical_sha256"],
        }
        for artifact_id, role, file_role in (
            ("inkling2_capture_plan", "capture_plan", "plan"),
            (
                "inkling2_capture_visit_vectors",
                "capture_visit_vectors",
                "visit_vectors",
            ),
            ("inkling2_capture_summary", "capture_summary", "summary"),
            ("inkling2_capture_manifest", "capture_manifest", "manifest"),
        )
    )
    source_artifacts.extend(
        {
            "artifact_id": artifact_id,
            "role": role,
            "path": module_tap_files[file_role]["path"],
            "sha256": module_tap_files[file_role]["sha256"],
            "size_bytes": module_tap_files[file_role]["size_bytes"],
            "canonical_sha256": module_tap_files[file_role][
                "canonical_sha256"
            ],
        }
        for artifact_id, role, file_role in (
            ("inkling2_module_tap_plan", "module_tap_plan", "plan"),
            (
                "inkling2_module_tap_vectors",
                "module_tap_vectors",
                "visit_vectors",
            ),
            ("inkling2_module_tap_summary", "module_tap_summary", "summary"),
            ("inkling2_module_tap_manifest", "module_tap_manifest", "manifest"),
        )
    )

    source_bindings: list[dict[str, Any]] = []

    def bind(
        *,
        binding_id: str,
        artifact_id: str,
        digest: str,
        pointer: str,
        evidence_class: str,
        claim_classification: str,
        rendered_fields: list[str],
    ) -> str:
        source_bindings.append(
            {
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
        )
        return binding_id

    for layer in layers:
        bind(
            binding_id=f"binding_layer_{int(layer['layer_index']):02d}",
            artifact_id=str(catalog["catalog_id"]),
            digest=catalog_digest,
            pointer=f"/layers/{int(layer['layer_index'])}",
            evidence_class=str(catalog["evidence_class"]),
            claim_classification=str(catalog["claim_classification"]),
            rendered_fields=[
                "layer_index",
                "block_role",
                "attention_kind",
                "loop_passes",
                "visit_indices",
                "measured_visit_indices",
                "evidence_state",
                "module_family_tensor_counts",
                "tensor_count",
                "stored_bytes",
            ],
        )
    for visit in visits:
        visit_index = int(visit["visit_index"])
        bind(
            binding_id=f"binding_visit_{visit_index:02d}",
            artifact_id="inkling2_capture_plan",
            digest=capture_plan_digest,
            pointer="/capture_visits",
            evidence_class=CAPTURE_EVIDENCE_CLASS,
            claim_classification=str(capture_summary["claim_classification"]),
            rendered_fields=[
                "visit_index",
                "layer_index",
                "loop_pass",
                "block",
                "attention_kind",
                "evidence_state",
                "captured_group_count",
                "measured_group_count",
                "abstained_group_count",
                "vector_status_counts",
            ],
        )
    bind(
        binding_id="binding_g4_nominal",
        artifact_id="inkling2_g4_result",
        digest=g4_digest,
        pointer="/confirmatory_pass",
        evidence_class=RUNTIME_EVIDENCE_CLASS_EXPERIMENT_SCHEDULE,
        claim_classification=str(summary["claim_classification"]),
        rendered_fields=[
            "gate_outcome",
            "tolerance",
            "candidate_macro_error",
            "candidate_max_group_error",
            "groups_within_tolerance",
            "required_groups_within_tolerance",
            "predictive_pass",
            "within_tolerance_pass",
            "coupled_family_permutation_pass",
            "confirmatory_pass",
            "structured_subgroup_macro_error",
            "control_subgroup_macro_error",
            "controls",
        ],
    )
    for index, cell in enumerate(g5_cells):
        bind(
            binding_id=f"binding_g5_cell_{index:02d}",
            artifact_id="inkling2_g5_result",
            digest=g5_digest,
            pointer=f"/cell_results/{index}",
            evidence_class=RUNTIME_EVIDENCE_CLASS_EXPERIMENT_SCHEDULE,
            claim_classification=str(summary["claim_classification"]),
            rendered_fields=[
                "cell_id",
                "axis_id",
                "source_visit",
                "target_visit",
                "classification",
                "gate_outcome",
                "candidate_macro_error",
                "candidate_max_group_error",
                "groups_within_tolerance",
                "required_groups_within_tolerance",
                "tolerance",
                "atlas_scope_expansion_eligible",
                "candidate_better_than_all_controls",
                "predictive_gate_passed",
                "cost_gate_passed",
            ],
        )
    bind(
        binding_id="binding_aggregate_package",
        artifact_id="inkling2_manifest",
        digest=manifest_digest,
        pointer="/package_id",
        evidence_class=RUNTIME_EVIDENCE_CLASS_PACKAGE,
        claim_classification=str(summary["claim_classification"]),
        rendered_fields=[
            "package_id",
            "one_shot_run_id",
            "protocol_id",
            "authorization_consumed",
            "replication_opened",
            "retry_under_same_protocol_authorized",
        ],
    )
    bind(
        binding_id="binding_capture_package",
        artifact_id=CAPTURE_PACKAGE_MANIFEST_ARTIFACT_ID,
        digest=capture_manifest_digest,
        pointer="/package_id",
        evidence_class=CAPTURE_EVIDENCE_CLASS,
        claim_classification=str(capture_summary["claim_classification"]),
        rendered_fields=[
            "package_id",
            "one_shot_run_id",
            "protocol_id",
            "authorization_consumed",
            "replication_opened",
            "retry_under_same_protocol_authorized",
        ],
    )
    bind(
        binding_id="binding_loop_dynamics",
        artifact_id="inkling2_capture_visit_vectors",
        digest=capture_visit_vectors_digest,
        pointer="/0/vectors",
        evidence_class=LOOP_DYNAMICS_EVIDENCE_CLASS,
        claim_classification=str(capture_summary["claim_classification"]),
        rendered_fields=[
            "layer_index",
            "visit_by_pass",
            "pass_transitions",
            "status",
            "usable_group_count",
            "excluded_group_count",
            "mean_vector_rmse",
            "max_vector_rmse",
            "zero_delta",
            "identical_prelude_check",
        ],
    )
    bind(
        binding_id=MODULE_TAP_PACKAGE_BINDING_ID,
        artifact_id=MODULE_TAP_PACKAGE_MANIFEST_ARTIFACT_ID,
        digest=str(
            module_tap_files["manifest"]["canonical_sha256"]
        ),
        pointer="/package_id",
        evidence_class=MODULE_TAP_AGGREGATE_CAPTURE_EVIDENCE_CLASS,
        claim_classification=str(
            module_tap_summary["claim_classification"]
        ),
        rendered_fields=[
            "package_id",
            "one_shot_run_id",
            "protocol_id",
            "tap_ids",
            "measured_vector_count",
            "abstained_vector_count",
            "not_applicable_count",
            "authorization_consumed",
            "retry_under_same_protocol_authorized",
            "replication_opened",
        ],
    )
    bind(
        binding_id=MODULE_TAP_DIAGNOSTICS_BINDING_ID,
        artifact_id=MODULE_TAP_PACKAGE_VECTORS_ARTIFACT_ID,
        digest=str(
            module_tap_files["visit_vectors"]["canonical_sha256"]
        ),
        pointer="/0/taps",
        evidence_class=MODULE_TAP_DIAGNOSTIC_EVIDENCE_CLASS,
        claim_classification=(
            MODULE_TAP_DIAGNOSTICS_CLAIM_CLASSIFICATION
        ),
        rendered_fields=[
            "subblock_transitions",
            "loop_pass_transitions",
            "identical_prelude_check",
            "cross_tap_identity_check",
            "attention_kind_summary",
        ],
    )
    bind(
        binding_id="binding_model_atlas_contract",
        artifact_id=CONTRACT_ID,
        digest=contract_digest,
        pointer="/capture_authorization_flag",
        evidence_class=READ_MODEL_EVIDENCE_CLASS,
        claim_classification=READ_MODEL_CLAIM_CLASSIFICATION,
        rendered_fields=[
            "capture_interface_state",
            "capture_authorization_flag",
            "capture_protocol_id",
            "capture_execution_authorized",
        ],
    )

    failure_ledger = [
        {
            "ledger_id": "ledger_structured_subgroup_above_tolerance",
            "kind": "GATE_FAILURE",
            "severity": "HIGH",
            "title": "Structured subgroup macro error exceeds tolerance",
            "detail": (
                f"Stored structured_subgroup_macro_error={float(g4_result['structured_subgroup_macro_error'])} "
                f"exceeds tolerance {g4_result['tolerance']}; the nominal G4 gate passed "
                "overall but this subgroup remains above tolerance and is preserved."
            ),
            "gate_outcome": "FAIL",
            "source_binding_id": "binding_g4_nominal",
            "blocking": True,
        },
        {
            "ledger_id": "ledger_v1_v2_consumed_no_retry",
            "kind": "AUTHORITY_BLOCK",
            "severity": "CRITICAL",
            "title": "Consumed v1 and v2 one-shots cannot be retried",
            "detail": (
                "The Inkling-2-Mini v1 and v2 one-shots are consumed; no retry, "
                "refit, or regeneration under the same protocol is authorized."
            ),
            "gate_outcome": "BLOCKED",
            "source_binding_id": "binding_aggregate_package",
            "blocking": True,
        },
        {
            "ledger_id": "ledger_replication_groups_sealed",
            "kind": "AUTHORITY_BLOCK",
            "severity": "CRITICAL",
            "title": "Four letters replication groups remain sealed",
            "detail": (
                "The four sealed letters-family replication groups remain unopened; "
                "no replication or fresh-prompt generalization is established."
            ),
            "gate_outcome": "BLOCKED",
            "source_binding_id": "binding_aggregate_package",
            "blocking": True,
        },
        {
            "ledger_id": "ledger_full_model_capture_one_shot_consumed",
            "kind": "AUTHORITY_BLOCK",
            "severity": "CRITICAL",
            "title": "Full-model capture one-shot is consumed",
            "detail": (
                "The full-model capture one-shot is consumed; no retry, refit, or "
                "regeneration under the same protocol is authorized."
            ),
            "gate_outcome": "BLOCKED",
            "source_binding_id": "binding_capture_package",
            "blocking": True,
        },
        {
            "ledger_id": "ledger_atlas_admission_not_established",
            "kind": "AUTHORITY_BLOCK",
            "severity": "HIGH",
            "title": "Atlas admission is not established",
            "detail": (
                "This metadata-only surface establishes no atlas admission, "
                "cross-model transfer, measured operational savings, or product "
                "readiness."
            ),
            "gate_outcome": "BLOCKED",
            "source_binding_id": "binding_aggregate_package",
            "blocking": True,
        },
        {
            "ledger_id": "ledger_module_tap_one_shot_consumed",
            "kind": "AUTHORITY_BLOCK",
            "severity": "CRITICAL",
            "title": "Module-tap capture one-shot is consumed",
            "detail": (
                f"The module-tap capture one-shot for {module_tap_section['package_id']} "
                "is consumed; no retry, refit, or regeneration under the same "
                "protocol is authorized."
            ),
            "gate_outcome": "BLOCKED",
            "source_binding_id": MODULE_TAP_PACKAGE_BINDING_ID,
            "blocking": True,
        },
        {
            "ledger_id": "ledger_sliding_window_inactive_on_frozen_roster",
            "kind": "MISSING_EVIDENCE",
            "severity": "HIGH",
            "title": "Sliding window is inactive on the frozen roster",
            "detail": (
                "The 26-group roster prompts are 6..51 tokens; the 1024-token "
                "sliding window never truncates."
            ),
            "gate_outcome": "NOT_RUN",
            "source_binding_id": MODULE_TAP_DIAGNOSTICS_BINDING_ID,
            "blocking": False,
        },
        {
            "ledger_id": "ledger_module_tap_diagnostics_descriptive_only",
            "kind": "AUTHORITY_BLOCK",
            "severity": "MEDIUM",
            "title": "Module-tap diagnostics are descriptive only",
            "detail": (
                "Attention-vs-MLP and loop-pass RMS differences are unnormalized "
                "descriptive summaries, not a mechanism or neuron-level attribution."
            ),
            "gate_outcome": "BLOCKED",
            "source_binding_id": MODULE_TAP_DIAGNOSTICS_BINDING_ID,
            "blocking": True,
        },
    ]

    blockers = [
        "NO_RETRY_UNDER_CONSUMED_V1_OR_V2_PROTOCOL",
        "FULL_MODEL_CAPTURE_ONE_SHOT_CONSUMED",
        "FOUR_LETTERS_REPLICATION_GROUPS_SEALED",
        "STRUCTURED_SUBGROUP_ABOVE_TOLERANCE",
        "ATLAS_ADMISSION_NOT_ESTABLISHED",
        "FRESH_PROMPT_GENERALIZATION_NOT_ESTABLISHED",
        "PRODUCT_READINESS_NOT_ESTABLISHED",
        "MODULE_TAP_ONE_SHOT_CONSUMED",
        "SLIDING_WINDOW_INACTIVE_ON_FROZEN_ROSTER",
        "MODULE_TAP_DIAGNOSTICS_DESCRIPTIVE_ONLY",
    ]

    limitations = [
        (
            "This surface is metadata-only: it does not establish latent geometry, "
            "mechanism, steering, resonance, measured operational savings, or product "
            "readiness."
        ),
        (
            "The experiment result is an exact finite-roster E2 result over 26 opened "
            "prompt groups only and supports no cross-model transfer, fresh-prompt "
            "generalization, replication, scaling, allometry, mechanism, resonance, "
            "measured operational savings, atlas admission, or product-readiness claim."
        ),
        (
            "The aggregate-only full-model capture package adds E1 aggregate "
            "visit-state evidence only; it persists no prompt text, hidden states, "
            "logits, or weights and upgrades no scientific claim."
        ),
        (
            "Observed states are partial block sums entering each layer visit; visit 48 "
            "is the final-norm readout, not a layer visit."
        ),
        (
            "Visits 6, 18, and 30 are identical prelude states captured at loop start; "
            "visits 18 and 30 are duplicate loop-start visits."
        ),
        (
            "The observer-ablation G5 cell uses the visit-24 penultimate token and is "
            "atlas-ineligible by design."
        ),
        (
            "The Inkling-2-Mini v1 and v2 one-shots are consumed and the full-model "
            "capture one-shot is consumed; none may be retried, refit, or regenerated "
            "under the same protocol."
        ),
        (
            "Loop dynamics are descriptive RMS differences in unnormalized formal-v1 "
            "component units computed from stored aggregate vectors; they are not a "
            "convergence theorem, a fixed-point claim, or a mechanism claim."
        ),
        (
            "The four sealed letters-family replication groups remain sealed and "
            "unopened."
        ),
        (
            "Module-tap diagnostics compare post-attention and post-MLP residual "
            "states at module boundaries; they do not observe individual attention "
            "heads, neurons, or router weights."
        ),
        (
            "Attention-kind summary means use only full 26-group-coverage visits; "
            "visit 0 is partial (24 of 26 groups abstain at visit_entry)."
        ),
        (
            "The 26-group roster prompts are 6..51 tokens, far below the 1024-token "
            "sliding window, so sliding-window vs full-attention differences are "
            "architectural only."
        ),
    ]

    attention_kind_by_name = {
        str(entry.get("attention_kind")): entry
        for entry in _dict_list(
            module_tap_diagnostics.get("attention_kind_summary")
        )
    }
    sliding_entry = attention_kind_by_name.get("sliding_window", {})
    full_attention_entry = attention_kind_by_name.get("full_attention", {})
    module_tap_counts = (
        module_tap_diagnostics.get("counts")
        if isinstance(module_tap_diagnostics.get("counts"), dict)
        else {}
    )
    cross_tap_check = (
        module_tap_diagnostics.get("cross_tap_identity_check")
        if isinstance(
            module_tap_diagnostics.get("cross_tap_identity_check"), dict
        )
        else {}
    )

    state_summary = {
        "layer_count": len(layers),
        "visit_state_count": len(visits),
        "captured_visit_count": len(CAPTURE_VISIT_INDICES),
        "measured_visit_count": len(measured_visit_indices),
        "abstained_visit_count": len(abstained_visit_indices),
        "not_measured_visit_count": len(not_measured_visit_indices),
        "measured_vector_count": int(
            capture_summary["measured_vector_count"]
        ),
        "abstained_vector_count": int(
            capture_summary["abstained_vector_count"]
        ),
        "v2_experiment_capture_visit_count": len(
            V2_EXPERIMENT_CAPTURE_VISIT_INDICES
        ),
        "module_family_count": len(catalog["module_families"]),
        "global_component_count": len(catalog["global_components"]),
        "g4_gate_outcome": g4_gate_outcome,
        "g5_cell_count": len(g5_cells),
        "g5_candidate_cell_count": g5_result["candidate_final_token_cell_count"],
        "g5_classification_counts": dict(g5_result["classification_counts"]),
        "loop_core_layer_count": len(loop_dynamics["layer_transitions"]),
        "identical_prelude_identical": bool(
            loop_dynamics["identical_prelude_check"]["identical"]
        ),
        "module_tap_package_id": module_tap_section["package_id"],
        "module_tap_measured_vector_count": int(
            module_tap_section["measured_vector_count"]
        ),
        "module_tap_abstained_vector_count": int(
            module_tap_section["abstained_vector_count"]
        ),
        "module_tap_not_applicable_count": int(
            module_tap_section["not_applicable_count"]
        ),
        "subblock_visit_count": int(
            module_tap_counts.get("subblock_visit_count", 0)
        ),
        "subblock_transition_count": int(
            module_tap_counts.get("subblock_transition_count", 0)
        ),
        "loop_pass_layer_count": int(
            module_tap_counts.get("loop_pass_layer_count", 0)
        ),
        "cross_tap_identity_identical": bool(
            cross_tap_check.get("identical")
        ),
        "identical_prelude_identical_by_tap": dict(
            module_tap_counts.get("identical_prelude_identical_by_tap", {})
        ),
        "sliding_window_full_coverage_visit_count": int(
            sliding_entry.get("full_coverage_visit_count", 0)
        ),
        "full_attention_visit_count": int(
            full_attention_entry.get("visit_count", 0)
        ),
        "attention_transition_mean_rmse_sliding_window": (
            sliding_entry.get("attention_transition_mean_rmse")
        ),
        "mlp_transition_mean_rmse_sliding_window": (
            sliding_entry.get("mlp_transition_mean_rmse")
        ),
        "attention_transition_mean_rmse_full_attention": (
            full_attention_entry.get("attention_transition_mean_rmse")
        ),
        "mlp_transition_mean_rmse_full_attention": (
            full_attention_entry.get("mlp_transition_mean_rmse")
        ),
        "capture_authorization_consumed": True,
        "blocker_count": len(blockers),
        "failure_ledger_count": len(failure_ledger),
        "source_binding_count": len(source_bindings),
        "live_session_opened": False,
        "model_load_performed": False,
        "scientific_claim_ready": False,
        "atlas_admission_established": False,
    }

    return {
        "schema_version": READ_MODEL_SCHEMA_VERSION,
        "read_model_id": READ_MODEL_ID,
        "created_at": created_at,
        "product_name": "Horizon Geometry Lab",
        "workspace_name": "Neural Atlas",
        "surface_name": "Inkling Model Atlas",
        "subject_ref": {
            "subject_id": observer.MODEL_ID,
            "subject_kind": "LOCAL_MODEL_CHECKPOINT",
            "label": "Inkling-2-Mini-oQ4e-mtp · oQ4e MLX · M1 Max",
        },
        "contract_ref": {
            "contract_id": CONTRACT_ID,
            "path": str(CONTRACT_PATH),
            "canonical_sha256": contract_digest,
        },
        "catalog_ref": {
            "catalog_id": catalog["catalog_id"],
            "schema_version": catalog["schema_version"],
            "canonical_sha256": catalog_digest,
        },
        "evidence_class": READ_MODEL_EVIDENCE_CLASS,
        "claim_classification": READ_MODEL_CLAIM_CLASSIFICATION,
        "authority_state": "VIEW_ONLY",
        "scientific_claim_ready": False,
        "raw_payloads_included": False,
        "research_recomputation_performed": False,
        "observer_frame": observer_frame,
        "connection": connection,
        "model_identity": catalog["model_identity"],
        "architecture": architecture,
        "storage_summary": catalog["storage_summary"],
        "module_families": catalog["module_families"],
        "global_components": catalog["global_components"],
        "layers": layers,
        "visits": visits,
        "visit_coverage": visit_coverage,
        "captured_visit_vectors": captured_visit_vectors,
        "loop_dynamics": loop_dynamics,
        "experiment_evidence": experiment_evidence,
        "lineage_nodes": lineage_nodes,
        "lineage_edges": lineage_edges,
        "source_artifacts": source_artifacts,
        "source_bindings": source_bindings,
        "failure_ledger": failure_ledger,
        "blockers": blockers,
        "limitations": limitations,
        "state_summary": state_summary,
        "module_tap_package": module_tap_section,
        "module_tap_diagnostics": module_tap_diagnostics,
    }


# ---------------------------------------------------------------------------
# 4. Read model validation
# ---------------------------------------------------------------------------


def _referenced_binding_ids(read_model: dict[str, Any]) -> list[str]:
    referenced = list(v2._referenced_binding_ids(read_model))
    for section_name in ("module_tap_package", "module_tap_diagnostics"):
        section = read_model.get(section_name)
        if isinstance(section, dict):
            referenced.append(str(section.get("source_binding_id")))
    return referenced


def validate_inkling2_model_atlas_v3_read_model(
    read_model: dict[str, Any],
    *,
    contract: dict[str, Any],
    catalog: dict[str, Any],
    aggregate_package: dict[str, Any],
    capture_package: dict[str, Any],
    module_tap_package: dict[str, Any],
) -> dict[str, Any]:
    """Fail-closed validation of the Inkling2 Model Atlas v3 read model."""
    errors: list[str] = []
    if not isinstance(read_model, dict):
        return {
            "schema_version": VALIDATION_SCHEMA_VERSION,
            "valid": False,
            "errors": ["read_model_not_object"],
            "read_model_id": None,
            "layer_count": 0,
            "visit_state_count": 0,
            "captured_visit_count": 0,
            "not_measured_visit_count": 0,
            "g5_cell_count": 0,
            "module_tap_measured_vector_count": 0,
            "module_tap_abstained_vector_count": 0,
            "subblock_visit_count": 0,
            "loop_pass_layer_count": 0,
            "cross_tap_identity_identical": False,
            "source_binding_count": 0,
            "authority_state": "VIEW_ONLY",
            "scientific_claim_ready": False,
        }

    contract_validation = validate_inkling2_model_atlas_v3_contract(contract)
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
    for field in ("loop_dynamics", "module_tap_package", "module_tap_diagnostics"):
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

    # Module-tap package section.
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

    # Module-tap diagnostics section.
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
            if field in ("schema_version", "diagnostic_only", "claim_upgrade", "gate_effect", "computed_from", "vector_distance", "source_binding_id"):
                if diagnostics_section.get(field) != expected:
                    errors.append(
                        f"invalid_module_tap_diagnostics_field:{field}"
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
        (MODULE_TAP_PACKAGE_BINDING_ID, MODULE_TAP_PACKAGE_MANIFEST_ARTIFACT_ID),
        (
            MODULE_TAP_DIAGNOSTICS_BINDING_ID,
            MODULE_TAP_PACKAGE_VECTORS_ARTIFACT_ID,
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
        and isinstance(read_model.get("created_at"), str)
        and read_model.get("created_at")
    ):
        try:
            expected = build_inkling2_model_atlas_v3_read_model(
                catalog=catalog,
                aggregate_package=aggregate_package,
                capture_package=capture_package,
                module_tap_package=module_tap_package,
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

_escape = v2._escape
_join_values = v2._join_values
_kv_table = v2._kv_table


def render_inkling2_model_atlas_v3_html(read_model: dict[str, Any]) -> str:
    """Render the static, self-contained, offline Inkling2 Model Atlas v3 page."""
    identity = (
        read_model.get("model_identity")
        if isinstance(read_model.get("model_identity"), dict)
        else {}
    )
    connection = (
        read_model.get("connection")
        if isinstance(read_model.get("connection"), dict)
        else {}
    )
    observer_frame = (
        read_model.get("observer_frame")
        if isinstance(read_model.get("observer_frame"), dict)
        else {}
    )
    architecture = (
        read_model.get("architecture")
        if isinstance(read_model.get("architecture"), dict)
        else {}
    )
    storage = (
        read_model.get("storage_summary")
        if isinstance(read_model.get("storage_summary"), dict)
        else {}
    )
    families = _dict_list(read_model.get("module_families"))
    global_components = _dict_list(read_model.get("global_components"))
    layers = _dict_list(read_model.get("layers"))
    visits = _dict_list(read_model.get("visits"))
    coverage = (
        read_model.get("visit_coverage")
        if isinstance(read_model.get("visit_coverage"), dict)
        else {}
    )
    captured_vectors = _dict_list(read_model.get("captured_visit_vectors"))
    loop_dynamics = (
        read_model.get("loop_dynamics")
        if isinstance(read_model.get("loop_dynamics"), dict)
        else {}
    )
    experiment_evidence = (
        read_model.get("experiment_evidence")
        if isinstance(read_model.get("experiment_evidence"), dict)
        else {}
    )
    aggregate = (
        experiment_evidence.get("aggregate_package")
        if isinstance(experiment_evidence.get("aggregate_package"), dict)
        else {}
    )
    capture_evidence = (
        experiment_evidence.get("full_model_capture_package")
        if isinstance(
            experiment_evidence.get("full_model_capture_package"), dict
        )
        else {}
    )
    g4 = (
        experiment_evidence.get("g4_nominal")
        if isinstance(experiment_evidence.get("g4_nominal"), dict)
        else {}
    )
    g5_cells = _dict_list(experiment_evidence.get("g5_cells"))
    lineage_nodes = _dict_list(read_model.get("lineage_nodes"))
    lineage_edges = _dict_list(read_model.get("lineage_edges"))
    source_artifacts = _dict_list(read_model.get("source_artifacts"))
    ledger = _dict_list(read_model.get("failure_ledger"))
    blockers = _string_list(read_model.get("blockers"))
    limitations = _string_list(read_model.get("limitations"))
    catalog_ref = (
        read_model.get("catalog_ref")
        if isinstance(read_model.get("catalog_ref"), dict)
        else {}
    )
    contract_ref = (
        read_model.get("contract_ref")
        if isinstance(read_model.get("contract_ref"), dict)
        else {}
    )
    state_summary = (
        read_model.get("state_summary")
        if isinstance(read_model.get("state_summary"), dict)
        else {}
    )
    module_tap_package = (
        read_model.get("module_tap_package")
        if isinstance(read_model.get("module_tap_package"), dict)
        else {}
    )
    module_tap_diagnostics = (
        read_model.get("module_tap_diagnostics")
        if isinstance(read_model.get("module_tap_diagnostics"), dict)
        else {}
    )
    module_tap_counts = (
        module_tap_diagnostics.get("counts")
        if isinstance(module_tap_diagnostics.get("counts"), dict)
        else {}
    )
    text_arch = (
        architecture.get("text_architecture")
        if isinstance(architecture.get("text_architecture"), dict)
        else {}
    )
    loop = (
        architecture.get("loop")
        if isinstance(architecture.get("loop"), dict)
        else {}
    )
    attention = (
        architecture.get("attention")
        if isinstance(architecture.get("attention"), dict)
        else {}
    )
    moe = (
        architecture.get("moe")
        if isinstance(architecture.get("moe"), dict)
        else {}
    )
    vision = (
        architecture.get("vision")
        if isinstance(architecture.get("vision"), dict)
        else {}
    )
    mtp = (
        architecture.get("mtp_dspark")
        if isinstance(architecture.get("mtp_dspark"), dict)
        else {}
    )
    metric_names = list(observer.FORMAL_V1_METRIC_NAMES)

    # Section 1: model identity.
    identity_rows: list[tuple[str, Any]] = [
        ("model_id", identity.get("model_id")),
        ("base_model_id", identity.get("base_model_id")),
        ("architecture", identity.get("architecture")),
        ("model_type", identity.get("model_type")),
        ("text_model_type", identity.get("text_model_type")),
        ("quantization_label", identity.get("quantization_label")),
        ("checkpoint_file_count", identity.get("checkpoint_file_count")),
        (
            "checkpoint_total_size_bytes",
            identity.get("checkpoint_total_size_bytes"),
        ),
        (
            "host",
            f"{identity.get('host_alias')} · {identity.get('host_address')}",
        ),
        ("hardware", identity.get("hardware")),
        ("observer_frame_id", identity.get("observer_frame_id")),
        ("catalog_id", catalog_ref.get("catalog_id")),
        ("catalog_schema_version", catalog_ref.get("schema_version")),
        ("catalog_canonical_sha256", catalog_ref.get("canonical_sha256")),
        ("contract_id", contract_ref.get("contract_id")),
        ("contract_canonical_sha256", contract_ref.get("canonical_sha256")),
    ]
    identity_table = _kv_table(identity_rows, table_id="identity-table")
    observer_frame_table = _kv_table(
        [
            (field, observer_frame.get(field))
            for field in (
                "observer_frame_id",
                "system",
                "layer_or_state",
                "token_or_time",
                "distribution",
                "projection",
                "metric",
                "sampling_or_density",
                "intervention_family",
                "canonical_sha256",
            )
        ],
        table_id="observer-frame-table",
    )

    # Section 2: connection.
    connection_rows: list[tuple[str, Any]] = [
        ("connection_kind", connection.get("connection_kind")),
        ("model_id", connection.get("model_id")),
        (
            "host",
            f"{connection.get('host_alias')} · {connection.get('host_address')}",
        ),
        ("hardware", connection.get("hardware")),
        (
            "checkpoint_directory_outside_git",
            connection.get("checkpoint_directory_outside_git"),
        ),
        ("loader", connection.get("loader")),
        ("forward", connection.get("forward")),
        ("live_session_opened", connection.get("live_session_opened")),
        ("model_load_performed", connection.get("model_load_performed")),
        ("model_weights_loaded", connection.get("model_weights_loaded")),
        ("capture_interface_state", connection.get("capture_interface_state")),
        (
            "capture_authorization_flag",
            connection.get("capture_authorization_flag"),
        ),
        ("capture_protocol_id", connection.get("capture_protocol_id")),
        ("capture_protocol_path", connection.get("capture_protocol_path")),
        (
            "capture_execution_authorized",
            connection.get("capture_execution_authorized"),
        ),
        ("capture_package_id", connection.get("capture_package_id")),
        ("capture_one_shot_run_id", connection.get("capture_one_shot_run_id")),
        (
            "capture_authorization_consumed",
            connection.get("capture_authorization_consumed"),
        ),
        (
            "capture_retry_under_same_protocol_authorized",
            connection.get("capture_retry_under_same_protocol_authorized"),
        ),
        (
            "checkpoint_file_digest_binding",
            connection.get("checkpoint_file_digest_binding"),
        ),
    ]
    connection_table = _kv_table(connection_rows, table_id="connection-table")

    # Section 3: architecture catalog.
    architecture_facts = [
        f"{text_arch.get('num_hidden_layers')} text layers (hidden size {text_arch.get('hidden_size')})",
        f"{loop.get('visit_count')} layer visits (0..47) plus final readout at visit {loop.get('final_readout_index')}",
        f"loop core layers {loop.get('core_start')}..{int(loop.get('core_end', 0)) - 1} × {loop.get('num_passes')} passes (is_varloop {str(bool(loop.get('is_varloop'))).lower()})",
        f"{attention.get('sliding_window_layer_count')} sliding-window layers vs {attention.get('global_attention_layer_count')} full-attention layers ({_join_values(attention.get('global_attention_layer_ids'))})",
        f"MoE: {moe.get('n_routed_experts')} routed experts, top-{moe.get('num_experts_per_tok')}, {moe.get('n_shared_experts')} shared experts",
        f"vision tower: {vision.get('num_hidden_layers')} layers (outside the text visit schedule)",
        f"DSpark MTP: {mtp.get('num_hidden_layers')} draft layers in {mtp.get('source_file')}",
        f"attention-residual blocks: {len(loop.get('attention_res_blocks', []))} × {loop.get('attention_res_block_size')} layers",
    ]
    architecture_facts_html = "".join(
        f"<li>{html.escape(item)}</li>" for item in architecture_facts
    )
    family_rows = "".join(
        "<tr>"
        f"<th>{_escape(family.get('family_id'))}</th>"
        f"<td>{_escape(family.get('label'))}</td>"
        f"<td>{_escape(family.get('scope'))}</td>"
        f"<td>{_escape(family.get('tensor_count'))}</td>"
        f"<td>{_escape(family.get('stored_bytes'))}</td>"
        f"<td>{_escape(family.get('description'))}</td>"
        "</tr>"
        for family in families
    )
    global_component_rows = "".join(
        "<tr>"
        f"<th>{_escape(component.get('component_id'))}</th>"
        f"<td>{_escape(component.get('label'))}</td>"
        f"<td>{_escape(component.get('tensor_count'))}</td>"
        f"<td>{_escape(component.get('stored_bytes'))}</td>"
        f"<td>{_escape(component.get('description'))}</td>"
        "</tr>"
        for component in global_components
    )
    storage_table = _kv_table(
        [(str(key), value) for key, value in sorted(storage.items())],
        table_id="storage-table",
    )

    # Section 4: full visit map.
    visit_cells_html: list[str] = []
    visit_table_rows: list[str] = []
    for visit in visits:
        visit_index = int(visit.get("visit_index", 0))
        evidence_state = str(visit.get("evidence_state"))
        is_measured = evidence_state == VISIT_EVIDENCE_MEASURED
        is_abstained = evidence_state in ABSTAIN_VISIT_EVIDENCE_STATES
        in_v2_package = visit.get("captured_in_v2_experiment_package") is True
        capture_scope = (
            "v2 experiment + full capture" if in_v2_package else "full capture"
        )
        css_state = (
            "visit-measured"
            if is_measured
            else ("visit-abstained" if is_abstained else "visit-unmeasured")
        )
        abstention_html = (
            ""
            if is_measured
            else (
                '<span class="visit-abstention">Explicit abstention</span>'
                "<small>Not measured</small>"
            )
        )
        visit_cells_html.append(
            f'<button type="button" class="visit-cell inspectable {css_state}" '
            f'data-binding-id="{_escape(visit.get("source_binding_id"))}" '
            f'data-visit-index="{visit_index}">'
            f'<span class="visit-index">V{visit_index:02d}</span>'
            f'<span>L{_escape(visit.get("layer_index"))}</span>'
            f'<span>pass {_escape(visit.get("loop_pass"))}</span>'
            f'<span class="visit-block">{_escape(visit.get("block"))}</span>'
            f'<span class="visit-attention">{_escape(visit.get("attention_kind"))}</span>'
            f'<span class="visit-state">{_escape(evidence_state)}</span>'
            f'<span class="visit-counts">measured {_escape(visit.get("measured_group_count"))} / abstained {_escape(visit.get("abstained_group_count"))}</span>'
            f"{abstention_html}"
            f"<small>{html.escape(capture_scope)}</small>"
            "</button>"
        )
        visit_table_rows.append(
            f'<tr class="visit-row" data-visit-index="{visit_index}">'
            f"<td>{visit_index}</td>"
            f"<td>{_escape(visit.get('layer_index'))}</td>"
            f"<td>{_escape(visit.get('loop_pass'))}</td>"
            f"<td>{_escape(visit.get('block'))}</td>"
            f"<td>{_escape(visit.get('attention_kind'))}</td>"
            f"<td>{_escape(evidence_state)}</td>"
            f"<td>{'Measured' if is_measured else 'Not measured'}</td>"
            f"<td>{_escape(visit.get('measured_group_count'))}</td>"
            f"<td>{_escape(visit.get('abstained_group_count'))}</td>"
            f"<td>{_escape(visit.get('vector_status_counts'))}</td>"
            f"<td>{_escape(visit.get('captured_in_v2_experiment_package'))}</td>"
            f"<td>{_escape(visit.get('captured_in_full_model_capture_package'))}</td>"
            f"<td>{_escape(visit.get('captured_group_count'))}</td>"
            f"<td>{_escape(visit.get('identical_prelude_state'))}</td>"
            f"<td>{_escape(visit.get('duplicate_loop_start_visit'))}</td>"
            f"<td>{_escape(visit.get('source_binding_id'))}</td>"
            "</tr>"
        )
    visit_table = (
        '<table id="visit-table"><thead><tr>'
        "<th>Visit</th><th>Layer</th><th>Loop pass</th><th>Block</th>"
        "<th>Attention</th><th>Evidence state</th><th>Measurement</th>"
        "<th>Measured groups</th><th>Abstained groups</th>"
        "<th>Vector status counts</th>"
        "<th>In v2 experiment package</th><th>In full capture package</th>"
        "<th>Captured groups</th><th>Identical prelude</th>"
        "<th>Duplicate loop start</th><th>Source binding</th>"
        "</tr></thead><tbody>"
        + "".join(visit_table_rows)
        + "</tbody></table>"
    )
    visit_summary_note = (
        f"{coverage.get('captured_count')} of "
        f"{coverage.get('total_visit_state_count')} visit states are captured "
        "from the aggregate-only full-model capture package; "
        f"{coverage.get('measured_count')} measured, "
        f"{coverage.get('abstained_count')} explicitly abstained, "
        f"{coverage.get('not_measured_count')} not measured; "
        "no value is imputed. "
        f"Module taps: {module_tap_package.get('group_count')} groups × "
        f"{module_tap_package.get('tap_visit_count_per_group')} tap visits; "
        f"{module_tap_package.get('measured_vector_count')} measured vectors, "
        f"{module_tap_package.get('abstained_vector_count')} explicit abstentions "
        "(visit_entry at visit 0), "
        f"{module_tap_package.get('not_applicable_count')} not-applicable "
        "final-readout cells."
    )

    # Section 5: layer x module-family matrix.
    family_ids = [str(family.get("family_id")) for family in families]
    layer_rows_html: list[str] = []
    layer_family_rows_html: list[str] = []
    for layer in layers:
        layer_index = int(layer.get("layer_index", 0))
        counts = (
            layer.get("module_family_tensor_counts")
            if isinstance(layer.get("module_family_tensor_counts"), dict)
            else {}
        )
        counts_text = ", ".join(
            f"{key}={value}" for key, value in sorted(counts.items())
        )
        layer_rows_html.append(
            f'<tr class="layer-row inspectable" data-layer-index="{layer_index}" '
            f'data-binding-id="{_escape(layer.get("source_binding_id"))}">'
            f"<td>{layer_index}</td>"
            f"<td>{_escape(layer.get('block_role'))}</td>"
            f"<td>{_escape(layer.get('attention_kind'))}</td>"
            f"<td>{_escape(_join_values(layer.get('loop_passes')))}</td>"
            f"<td>{_escape(_join_values(layer.get('visit_indices')))}</td>"
            f"<td>{_escape(_join_values(layer.get('measured_visit_indices')))}</td>"
            f"<td>{_escape(layer.get('tensor_count'))}</td>"
            f"<td>{_escape(layer.get('stored_bytes'))}</td>"
            f"<td>{_escape(layer.get('evidence_state'))}</td>"
            f"<td>{_escape(layer.get('has_loop_controller'))}</td>"
            f"<td>{_escape(counts_text)}</td>"
            f"<td>{_escape(layer.get('source_binding_id'))}</td>"
            "</tr>"
        )
        family_cells = "".join(
            f"<td>{_escape(counts.get(family_id, 0))}</td>"
            for family_id in family_ids
        )
        layer_family_rows_html.append(
            f'<tr class="layer-family-row"><th>L{layer_index:02d}</th>{family_cells}</tr>'
        )
    layer_table = (
        '<table id="layer-table"><thead><tr>'
        "<th>Layer</th><th>Block role</th><th>Attention</th><th>Loop passes</th>"
        "<th>Visit indices</th><th>Measured visits</th><th>Tensor count</th>"
        "<th>Stored bytes</th><th>Evidence state</th><th>Loop controller</th>"
        "<th>Family tensor counts</th><th>Source binding</th>"
        "</tr></thead><tbody>"
        + "".join(layer_rows_html)
        + "</tbody></table>"
    )
    layer_family_table = (
        '<table id="layer-family-matrix"><thead><tr><th>Layer</th>'
        + "".join(
            f"<th>{html.escape(family_id)}</th>" for family_id in family_ids
        )
        + "</tr></thead><tbody>"
        + "".join(layer_family_rows_html)
        + "</tbody></table>"
    )

    # Section 6: full-model capture.
    capture_rows: list[tuple[str, Any]] = [
        (field, capture_evidence.get(field))
        for field in v2.CAPTURE_IDENTITY_FIELDS
    ]
    for extra in sorted(
        set(capture_evidence) - set(v2.CAPTURE_IDENTITY_FIELDS)
    ):
        capture_rows.append((extra, capture_evidence.get(extra)))
    capture_table = _kv_table(capture_rows, table_id="capture-table")
    capture_note = (
        "One-shot full-model capture is consumed; retry under the same protocol "
        "is forbidden. No live model session is opened by this view."
    )

    # Section 7: loop dynamics.
    loop_identity_rows: list[tuple[str, Any]] = [
        ("schema_version", loop_dynamics.get("schema_version")),
        ("diagnostic_only", loop_dynamics.get("diagnostic_only")),
        ("claim_upgrade", loop_dynamics.get("claim_upgrade")),
        ("gate_effect", loop_dynamics.get("gate_effect")),
        ("computed_from", loop_dynamics.get("computed_from")),
        ("metric_names", loop_dynamics.get("metric_names")),
        ("vector_distance", loop_dynamics.get("vector_distance")),
        ("group_count", loop_dynamics.get("group_count")),
        ("source_binding_id", loop_dynamics.get("source_binding_id")),
    ]
    loop_identity_table = _kv_table(
        loop_identity_rows, table_id="loop-dynamics-identity-table"
    )
    prelude_check = (
        loop_dynamics.get("identical_prelude_check")
        if isinstance(loop_dynamics.get("identical_prelude_check"), dict)
        else {}
    )
    prelude_measured = (
        prelude_check.get("status") == LOOP_TRANSITION_STATUS_MEASURED
    )
    prelude_max_difference = prelude_check.get("max_absolute_difference")
    if not prelude_measured and prelude_max_difference is None:
        prelude_max_difference = "Not measured"
    prelude_check_table = _kv_table(
        [
            ("status", prelude_check.get("status")),
            ("visit_indices", prelude_check.get("visit_indices")),
            ("group_count", prelude_check.get("group_count")),
            (
                "excluded_group_count",
                prelude_check.get("excluded_group_count"),
            ),
            ("max_absolute_difference", prelude_max_difference),
            ("identical", prelude_check.get("identical")),
            ("note", prelude_check.get("note")),
            (
                "group_max_absolute_difference",
                prelude_check.get("group_max_absolute_difference"),
            ),
        ],
        table_id="identical-prelude-table",
    )
    loop_transitions = _dict_list(loop_dynamics.get("layer_transitions"))
    pair_labels = [
        f"{pair[0]}→{pair[1]}" for pair in LOOP_TRANSITION_PAIRS
    ]
    transition_summary_header = (
        "<th>Layer</th><th>Visit pass 0</th><th>Visit pass 1</th>"
        "<th>Visit pass 2</th>"
        + "".join(
            f"<th>{html.escape(label)} status</th>"
            f"<th>{html.escape(label)} usable groups</th>"
            f"<th>{html.escape(label)} excluded groups</th>"
            f"<th>{html.escape(label)} mean vector RMSE</th>"
            f"<th>{html.escape(label)} max vector RMSE</th>"
            f"<th>{html.escape(label)} identical groups</th>"
            f"<th>{html.escape(label)} zero delta</th>"
            for label in pair_labels
        )
    )
    transition_summary_rows_html: list[str] = []
    metric_mean_rows_html: list[str] = []
    metric_max_rows_html: list[str] = []
    group_rmse_rows_html: list[str] = []
    for layer_entry in loop_transitions:
        layer_index = layer_entry.get("layer_index")
        visit_by_pass = (
            layer_entry.get("visit_by_pass")
            if isinstance(layer_entry.get("visit_by_pass"), dict)
            else {}
        )
        transitions = _dict_list(layer_entry.get("pass_transitions"))
        summary_cells = [
            f"<td>{_escape(layer_index)}</td>",
            f"<td>{_escape(visit_by_pass.get('0'))}</td>",
            f"<td>{_escape(visit_by_pass.get('1'))}</td>",
            f"<td>{_escape(visit_by_pass.get('2'))}</td>",
        ]
        for transition in transitions:
            measured = (
                transition.get("status") == LOOP_TRANSITION_STATUS_MEASURED
            )
            if measured:
                summary_cells.append(
                    f"<td>{_escape(transition.get('status'))}</td>"
                    f"<td>{_escape(transition.get('usable_group_count'))}</td>"
                    f"<td>{_escape(transition.get('excluded_group_count'))}</td>"
                    f"<td>{_escape(transition.get('mean_vector_rmse'))}</td>"
                    f"<td>{_escape(transition.get('max_vector_rmse'))}</td>"
                    f"<td>{_escape(transition.get('identical_group_count'))}</td>"
                    f"<td>{_escape(transition.get('zero_delta'))}</td>"
                )
            else:
                summary_cells.append(
                    f"<td>{_escape(transition.get('status'))}</td>"
                    f"<td>{_escape(transition.get('usable_group_count'))}</td>"
                    f"<td>{_escape(transition.get('excluded_group_count'))}</td>"
                    "<td>Not measured</td><td>Not measured</td>"
                    "<td>Not measured</td><td>Not measured</td>"
                )
        transition_summary_rows_html.append(
            f'<tr class="loop-transition-row" data-layer-index="{_escape(layer_index)}">'
            + "".join(summary_cells)
            + "</tr>"
        )
        for transition in transitions:
            label = f"{transition.get('from_pass')}→{transition.get('to_pass')}"
            measured = (
                transition.get("status") == LOOP_TRANSITION_STATUS_MEASURED
            )
            mean_map = (
                transition.get("per_metric_mean_absolute_delta")
                if isinstance(
                    transition.get("per_metric_mean_absolute_delta"), dict
                )
                else {}
            )
            max_map = (
                transition.get("per_metric_max_absolute_delta")
                if isinstance(
                    transition.get("per_metric_max_absolute_delta"), dict
                )
                else {}
            )
            metric_mean_values = "".join(
                (
                    f"<td>{_escape(mean_map.get(name))}</td>"
                    if measured
                    else "<td>Not measured</td>"
                )
                for name in metric_names
            )
            metric_max_values = "".join(
                (
                    f"<td>{_escape(max_map.get(name))}</td>"
                    if measured
                    else "<td>Not measured</td>"
                )
                for name in metric_names
            )
            metric_mean_rows_html.append(
                f'<tr class="loop-metric-mean-row" '
                f'data-layer-index="{_escape(layer_index)}" '
                f'data-transition="{_escape(label)}">'
                f"<td>{_escape(layer_index)}</td>"
                f"<td>{_escape(label)}</td>"
                f"{metric_mean_values}</tr>"
            )
            metric_max_rows_html.append(
                f'<tr class="loop-metric-max-row" '
                f'data-layer-index="{_escape(layer_index)}" '
                f'data-transition="{_escape(label)}">'
                f"<td>{_escape(layer_index)}</td>"
                f"<td>{_escape(label)}</td>"
                f"{metric_max_values}</tr>"
            )
            if measured:
                group_rmse_cells = (
                    f"<td>{_escape(transition.get('identical_group_count'))}</td>"
                    f"<td>{_escape(transition.get('zero_delta'))}</td>"
                    f"<td>{_escape(transition.get('group_vector_rmse'))}</td>"
                )
            else:
                group_rmse_cells = (
                    "<td>Not measured</td><td>Not measured</td>"
                    "<td>Not measured</td>"
                )
            group_rmse_rows_html.append(
                f'<tr class="loop-group-rmse-row" '
                f'data-layer-index="{_escape(layer_index)}" '
                f'data-transition="{_escape(label)}">'
                f"<td>{_escape(layer_index)}</td>"
                f"<td>{_escape(label)}</td>"
                f"<td>{_escape(transition.get('status'))}</td>"
                f"<td>{_escape(transition.get('usable_group_count'))}</td>"
                f"<td>{_escape(transition.get('excluded_group_count'))}</td>"
                f"<td>{_escape(transition.get('group_count'))}</td>"
                f"<td>{_escape(transition.get('from_visit'))}</td>"
                f"<td>{_escape(transition.get('to_visit'))}</td>"
                f"{group_rmse_cells}"
                "</tr>"
            )
    transition_summary_table = (
        '<table id="loop-transition-table"><thead><tr>'
        + transition_summary_header
        + "</tr></thead><tbody>"
        + "".join(transition_summary_rows_html)
        + "</tbody></table>"
    )
    metric_mean_table = (
        '<table id="loop-metric-mean-table"><thead><tr>'
        "<th>Layer</th><th>Transition</th>"
        + "".join(f"<th>{html.escape(name)}</th>" for name in metric_names)
        + "</tr></thead><tbody>"
        + "".join(metric_mean_rows_html)
        + "</tbody></table>"
    )
    metric_max_table = (
        '<table id="loop-metric-max-table"><thead><tr>'
        "<th>Layer</th><th>Transition</th>"
        + "".join(f"<th>{html.escape(name)}</th>" for name in metric_names)
        + "</tr></thead><tbody>"
        + "".join(metric_max_rows_html)
        + "</tbody></table>"
    )
    group_rmse_table = (
        '<table id="loop-group-rmse-table"><thead><tr>'
        "<th>Layer</th><th>Transition</th><th>Status</th>"
        "<th>Usable groups</th><th>Excluded groups</th><th>Group count</th>"
        "<th>From visit</th><th>To visit</th><th>Identical groups</th>"
        "<th>Zero delta</th><th>Per-group vector RMSE</th>"
        "</tr></thead><tbody>"
        + "".join(group_rmse_rows_html)
        + "</tbody></table>"
    )
    loop_note = (
        "Loop dynamics are diagnostic only; no claim upgrade. "
        "Not a convergence theorem."
    )

    # Section 8: module taps.
    module_tap_identity_table = _kv_table(
        [
            (field, module_tap_package.get(field))
            for field in MODULE_TAP_IDENTITY_FIELDS
        ],
        table_id="module-tap-identity-table",
    )
    cross_tap_check = (
        module_tap_diagnostics.get("cross_tap_identity_check")
        if isinstance(
            module_tap_diagnostics.get("cross_tap_identity_check"), dict
        )
        else {}
    )
    cross_tap_table = _kv_table(
        [
            ("status", cross_tap_check.get("status")),
            (
                "compared_visit_count",
                cross_tap_check.get("compared_visit_count"),
            ),
            (
                "excluded_visit_indices",
                cross_tap_check.get("excluded_visit_indices"),
            ),
            ("group_count", cross_tap_check.get("group_count")),
            (
                "max_absolute_difference",
                cross_tap_check.get("max_absolute_difference"),
            ),
            ("identical", cross_tap_check.get("identical")),
        ],
        table_id="module-tap-cross-tap-table",
    )
    tap_prelude = (
        module_tap_diagnostics.get("identical_prelude_check")
        if isinstance(
            module_tap_diagnostics.get("identical_prelude_check"), dict
        )
        else {}
    )
    module_tap_prelude_rows_html = "".join(
        "<tr>"
        f"<th>{_escape(tap_id)}</th>"
        f"<td>{_escape(entry.get('status'))}</td>"
        f"<td>{_escape(entry.get('group_count'))}</td>"
        f"<td>{_escape(entry.get('excluded_group_count'))}</td>"
        f"<td>{_escape(entry.get('max_absolute_difference'))}</td>"
        f"<td>{_escape(entry.get('identical'))}</td>"
        f"<td>{_escape(entry.get('note'))}</td>"
        "</tr>"
        for tap_id in MODULE_TAP_TAP_IDS
        for entry in (
            tap_prelude.get(tap_id)
            if isinstance(tap_prelude.get(tap_id), dict)
            else {},
        )
    )
    module_tap_prelude_table = (
        '<table id="module-tap-identical-prelude-table"><thead><tr>'
        "<th>State tap</th><th>Status</th><th>Group count</th>"
        "<th>Excluded groups</th><th>Max absolute difference</th>"
        "<th>Identical</th><th>Note</th></tr></thead><tbody>"
        + module_tap_prelude_rows_html
        + "</tbody></table>"
    )
    module_tap_attention_rows_html = "".join(
        "<tr>"
        f"<th>{_escape(entry.get('attention_kind'))}</th>"
        f"<td>{_escape(_join_values(entry.get('layer_indices')))}</td>"
        f"<td>{_escape(entry.get('full_coverage_visit_count'))}</td>"
        f"<td>{_escape(_join_values(entry.get('partial_coverage_visit_indices')))}</td>"
        f"<td>{_escape(entry.get('attention_transition_mean_rmse'))}</td>"
        f"<td>{_escape(entry.get('mlp_transition_mean_rmse'))}</td>"
        f"<td>{_escape(entry.get('whole_layer_transition_mean_rmse'))}</td>"
        "</tr>"
        for entry in _dict_list(
            module_tap_diagnostics.get("attention_kind_summary")
        )
    )
    module_tap_attention_table = (
        '<table id="module-tap-attention-kind-table"><thead><tr>'
        "<th>Attention kind</th><th>Layer indices</th>"
        "<th>Full-coverage visit count</th><th>Partial-coverage visits</th>"
        "<th>Attention transition mean RMS</th><th>MLP transition mean RMS</th>"
        "<th>Whole-layer transition mean RMS</th></tr></thead><tbody>"
        + module_tap_attention_rows_html
        + "</tbody></table>"
    )
    module_tap_subblock_rows_html: list[str] = []
    for entry in _dict_list(
        module_tap_diagnostics.get("subblock_transitions")
    ):
        transitions = _dict_list(entry.get("transitions"))
        attn = transitions[0] if len(transitions) > 0 else {}
        mlp = transitions[1] if len(transitions) > 1 else {}
        whole = transitions[2] if len(transitions) > 2 else {}
        module_tap_subblock_rows_html.append(
            f'<tr class="module-tap-subblock-row" '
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
    module_tap_subblock_table = (
        '<table id="module-tap-subblock-table"><thead><tr>'
        "<th>Visit</th><th>Layer</th><th>Pass</th><th>Block</th>"
        "<th>Attention kind</th><th>Usable/excluded groups</th>"
        "<th>Attention mean RMS</th><th>Attention max RMS</th>"
        "<th>MLP mean RMS</th><th>MLP max RMS</th>"
        "<th>Whole-layer mean RMS</th><th>Whole-layer max RMS</th>"
        "</tr></thead><tbody>"
        + "".join(module_tap_subblock_rows_html)
        + "</tbody></table>"
    )
    module_tap_loop_rows_html: list[str] = []
    for layer_entry in _dict_list(
        module_tap_diagnostics.get("loop_pass_transitions")
    ):
        taps = (
            layer_entry.get("taps")
            if isinstance(layer_entry.get("taps"), dict)
            else {}
        )
        for tap_id in MODULE_TAP_TAP_IDS:
            for transition in _dict_list(taps.get(tap_id)):
                module_tap_loop_rows_html.append(
                    f'<tr class="module-tap-loop-row" '
                    f'data-layer-index="{_escape(layer_entry.get("layer_index"))}" '
                    f'data-tap="{_escape(tap_id)}">'
                    f"<td>{_escape(layer_entry.get('layer_index'))}</td>"
                    f"<td>{_escape(tap_id)}</td>"
                    f"<td>{_escape(transition.get('from_pass'))}→"
                    f"{_escape(transition.get('to_pass'))}</td>"
                    f"<td>{_escape(transition.get('from_visit'))}→"
                    f"{_escape(transition.get('to_visit'))}</td>"
                    f"<td>{_escape(transition.get('status'))}</td>"
                    f"<td>{_escape(transition.get('usable_group_count'))}/"
                    f"{_escape(transition.get('excluded_group_count'))}</td>"
                    f"<td>{_escape(transition.get('mean_vector_rmse'))}</td>"
                    f"<td>{_escape(transition.get('max_vector_rmse'))}</td>"
                    f"<td>{_escape(transition.get('zero_delta'))}</td>"
                    "</tr>"
                )
    module_tap_loop_table = (
        '<table id="module-tap-loop-pass-table"><thead><tr>'
        "<th>Layer</th><th>Tap</th><th>From pass → to pass</th>"
        "<th>From visit → to visit</th><th>Status</th>"
        "<th>Usable/excluded groups</th><th>Mean vector RMS</th>"
        "<th>Max vector RMS</th><th>Zero delta</th>"
        "</tr></thead><tbody>"
        + "".join(module_tap_loop_rows_html)
        + "</tbody></table>"
    )
    module_tap_note = (
        "Diagnostic only; no claim upgrade. Not a convergence theorem. "
        "Sliding window (1024 tokens) is inactive on the 6..51 token frozen roster."
    )
    module_tap_abstention_note = (
        f"Module-tap capture records "
        f"{module_tap_package.get('measured_vector_count')} measured vectors, "
        f"{module_tap_package.get('abstained_vector_count')} explicit abstentions "
        "(visit_entry at visit 0), and "
        f"{module_tap_package.get('not_applicable_count')} not-applicable "
        "post-tap cells at the visit-48 final readout. "
        "No value is imputed."
    )

    # Section 9: experiment findings.
    aggregate_rows: list[tuple[str, Any]] = [
        ("package_id", aggregate.get("package_id")),
        ("one_shot_run_id", aggregate.get("one_shot_run_id")),
        ("protocol_id", aggregate.get("protocol_id")),
        (
            "protocol_canonical_sha256",
            aggregate.get("protocol_canonical_sha256"),
        ),
        ("protocol_file_sha256", aggregate.get("protocol_file_sha256")),
        (
            "experiment_set_contract_id",
            aggregate.get("experiment_set_contract_id"),
        ),
        (
            "experiment_set_contract_canonical_sha256",
            aggregate.get("experiment_set_contract_canonical_sha256"),
        ),
        ("evidence_stage", aggregate.get("evidence_stage")),
        ("evidence_maturity", aggregate.get("evidence_maturity")),
        ("authorization_consumed", aggregate.get("authorization_consumed")),
        (
            "retry_under_same_protocol_authorized",
            aggregate.get("retry_under_same_protocol_authorized"),
        ),
        ("replication_opened", aggregate.get("replication_opened")),
        ("opened_group_count", aggregate.get("opened_group_count")),
        (
            "sealed_replication_group_count",
            aggregate.get("sealed_replication_group_count"),
        ),
        (
            "sealed_replication_family",
            aggregate.get("sealed_replication_family"),
        ),
        ("role_counts", aggregate.get("role_counts")),
        ("capture_visit_indices", aggregate.get("capture_visit_indices")),
        ("prompt_count", aggregate.get("prompt_count")),
        ("active_token_count", aggregate.get("active_token_count")),
        (
            "determinism_max_absolute_difference",
            aggregate.get("determinism_max_absolute_difference"),
        ),
        ("host", aggregate.get("host")),
        ("python", aggregate.get("python")),
        ("platform", aggregate.get("platform")),
        ("claim_classification", aggregate.get("claim_classification")),
        (
            "source_package_path_outside_git",
            aggregate.get("source_package_path_outside_git"),
        ),
        ("source_binding_id", aggregate.get("source_binding_id")),
    ]
    aggregate_table = _kv_table(aggregate_rows, table_id="aggregate-table")
    g4_controls = (
        g4.get("controls") if isinstance(g4.get("controls"), dict) else {}
    )
    g4_rows: list[tuple[str, Any]] = [
        ("gate_id", g4.get("gate_id")),
        ("label", g4.get("label")),
        ("input_visit", g4.get("input_visit")),
        ("target_visit", g4.get("target_visit")),
        ("source_token_position", g4.get("source_token_position")),
        ("target_token_position", g4.get("target_token_position")),
        ("gate_outcome", g4.get("gate_outcome")),
        ("tolerance", g4.get("tolerance")),
        ("candidate_macro_error", g4.get("candidate_macro_error")),
        ("candidate_max_group_error", g4.get("candidate_max_group_error")),
        ("groups_within_tolerance", g4.get("groups_within_tolerance")),
        (
            "required_groups_within_tolerance",
            g4.get("required_groups_within_tolerance"),
        ),
        ("claim_bearing_group_count", g4.get("claim_bearing_group_count")),
        ("predictive_pass", g4.get("predictive_pass")),
        ("within_tolerance_pass", g4.get("within_tolerance_pass")),
        (
            "coupled_family_permutation_pass",
            g4.get("coupled_family_permutation_pass"),
        ),
        ("confirmatory_pass", g4.get("confirmatory_pass")),
        ("selected_penalty", g4.get("selected_penalty")),
        (
            "structured_subgroup_macro_error",
            g4.get("structured_subgroup_macro_error"),
        ),
        (
            "control_subgroup_macro_error",
            g4.get("control_subgroup_macro_error"),
        ),
    ] + [
        (f"controls.{key}", value)
        for key, value in sorted(g4_controls.items())
    ]
    g4_table = _kv_table(g4_rows, table_id="g4-table")

    g5_rows_html: list[str] = []
    for cell in g5_cells:
        controls = (
            cell.get("control_macro_errors")
            if isinstance(cell.get("control_macro_errors"), dict)
            else {}
        )
        controls_text = "; ".join(
            f"{key}={value}" for key, value in sorted(controls.items())
        )
        g5_rows_html.append(
            f'<tr class="g5-cell-row" data-cell-id="{_escape(cell.get("cell_id"))}">'
            f"<th>{_escape(cell.get('cell_id'))}</th>"
            f"<td>{_escape(cell.get('axis_id'))}</td>"
            f"<td>{_escape(cell.get('source_visit'))} → {_escape(cell.get('target_visit'))}</td>"
            f"<td>{_escape(cell.get('source_token_position'))} → {_escape(cell.get('target_token_position'))}</td>"
            f"<td>{_escape(cell.get('horizon'))}</td>"
            f"<td>{_escape(cell.get('classification'))}</td>"
            f"<td>{_escape(cell.get('gate_outcome'))}</td>"
            f"<td>{_escape(cell.get('candidate_macro_error'))}</td>"
            f"<td>{_escape(cell.get('candidate_max_group_error'))}</td>"
            f"<td>{_escape(cell.get('groups_within_tolerance'))}/{_escape(cell.get('required_groups_within_tolerance'))}</td>"
            f"<td>{_escape(cell.get('tolerance'))}</td>"
            f"<td>{_escape(cell.get('shortcut_gain'))}</td>"
            f"<td>{_escape(cell.get('measured_operational_savings'))}</td>"
            f"<td>{_escape(cell.get('atlas_scope_expansion_eligible'))}</td>"
            f"<td>{_escape(cell.get('predictive_gate_passed'))}</td>"
            f"<td>{_escape(cell.get('cost_gate_passed'))}</td>"
            f"<td>{_escape(cell.get('candidate_better_than_all_controls'))}</td>"
            f"<td>{_escape(controls_text)}</td>"
            f"<td>{_escape(cell.get('source_binding_id'))}</td>"
            "</tr>"
        )
    g5_table = (
        '<table id="g5-table"><thead><tr>'
        "<th>Cell</th><th>Axis</th><th>Source → target</th>"
        "<th>Token position</th><th>Horizon</th><th>Classification</th>"
        "<th>Gate outcome</th><th>Candidate macro error</th>"
        "<th>Candidate max group error</th><th>Groups within / required</th>"
        "<th>Tolerance</th><th>Shortcut gain</th>"
        "<th>Measured operational savings</th>"
        "<th>Atlas scope expansion eligible</th><th>Predictive gate</th>"
        "<th>Cost gate</th><th>Better than all controls</th>"
        "<th>Controls macro error</th><th>Source binding</th>"
        "</tr></thead><tbody>"
        + "".join(g5_rows_html)
        + "</tbody></table>"
    )

    vector_blocks: list[str] = []
    for item in captured_vectors:
        metric_list = _string_list(item.get("metric_names")) or metric_names
        header = "".join(
            f"<th>{html.escape(name)}</th>" for name in metric_list
        )
        rows_html = []
        for group in _dict_list(item.get("group_vectors")):
            status = str(group.get("status", VECTOR_STATUS_MEASURED))
            if status == VECTOR_STATUS_MEASURED:
                vector = group.get("vector")
                values = vector if isinstance(vector, list) else []
                value_cells = "".join(
                    f"<td>{_escape(value)}</td>" for value in values
                )
            else:
                value_cells = "".join(
                    "<td>Not measured</td>" for _ in metric_list
                )
            rows_html.append(
                f'<tr class="vector-row">'
                f"<td>{_escape(group.get('group_id'))}</td>"
                f"<td>{_escape(group.get('role'))}</td>"
                f"<td>{_escape(status)}</td>"
                f"{value_cells}</tr>"
            )
        vector_blocks.append(
            f'<table class="vector-table" data-visit-index="{int(item.get("visit_index", 0))}">'
            f'<caption>Visit {int(item.get("visit_index", 0))} · '
            f'layer {_escape(item.get("layer_index"))} · '
            f'pass {_escape(item.get("loop_pass"))} · '
            f'{_escape(item.get("block"))} · '
            f'{_escape(item.get("source_binding_id"))} · '
            f'{int(item.get("group_count", 0))} groups · '
            f'{int(item.get("measured_group_count", 0))} measured / '
            f'{int(item.get("abstained_group_count", 0))} abstained</caption>'
            f"<thead><tr><th>Group</th><th>Role</th><th>Status</th>"
            f"{header}</tr></thead>"
            f"<tbody>{''.join(rows_html)}</tbody></table>"
        )

    # Section 10: evidence and boundaries.
    ledger_rows_html = "".join(
        f'<tr class="ledger-row">'
        f"<th>{_escape(entry.get('ledger_id'))}</th>"
        f"<td>{_escape(entry.get('kind'))}</td>"
        f"<td>{_escape(entry.get('severity'))}</td>"
        f"<td>{_escape(entry.get('title'))}</td>"
        f"<td>{_escape(entry.get('detail'))}</td>"
        f"<td>{_escape(entry.get('gate_outcome'))}</td>"
        f"<td>{_escape(entry.get('blocking'))}</td>"
        f"<td>{_escape(entry.get('source_binding_id'))}</td>"
        "</tr>"
        for entry in ledger
    )
    ledger_table = (
        '<table id="failure-ledger-table"><thead><tr>'
        "<th>Ledger ID</th><th>Kind</th><th>Severity</th><th>Title</th>"
        "<th>Detail</th><th>Gate outcome</th><th>Blocking</th>"
        "<th>Source binding</th>"
        "</tr></thead><tbody>"
        + ledger_rows_html
        + "</tbody></table>"
    )
    artifact_rows_html = "".join(
        "<tr>"
        f"<th>{_escape(artifact.get('artifact_id'))}</th>"
        f"<td>{_escape(artifact.get('role'))}</td>"
        f"<td>{_escape(artifact.get('path'))}</td>"
        f"<td>{_escape(artifact.get('sha256'))}</td>"
        f"<td>{_escape(artifact.get('size_bytes'))}</td>"
        f"<td>{_escape(artifact.get('canonical_sha256'))}</td>"
        "</tr>"
        for artifact in source_artifacts
    )
    artifact_table = (
        '<table id="source-artifacts-table"><thead><tr>'
        "<th>Artifact ID</th><th>Role</th><th>Path</th><th>SHA-256</th>"
        "<th>Size bytes</th><th>Canonical SHA-256</th>"
        "</tr></thead><tbody>"
        + artifact_rows_html
        + "</tbody></table>"
    )
    lineage_rows_html = "".join(
        "<tr>"
        f"<th>{_escape(node.get('artifact_id'))}</th>"
        f"<td>{_escape(node.get('artifact_kind'))}</td>"
        f"<td>{_escape(node.get('schema_version'))}</td>"
        f"<td>{_escape(node.get('canonical_sha256'))}</td>"
        f"<td>{_escape(node.get('artifact_validity'))}</td>"
        f"<td>{_escape(node.get('gate_outcome'))}</td>"
        f"<td>{_escape(node.get('evidence_maturity'))}</td>"
        f"<td>{_escape(node.get('authority_state'))}</td>"
        f"<td>{_escape(node.get('evidence_class'))}</td>"
        f"<td>{_escape(node.get('claim_classification'))}</td>"
        "</tr>"
        for node in lineage_nodes
    )
    lineage_table = (
        '<table id="lineage-table"><thead><tr>'
        "<th>Artifact ID</th><th>Kind</th><th>Schema</th><th>Canonical SHA-256</th>"
        "<th>Validity</th><th>Gate outcome</th><th>Maturity</th>"
        "<th>Authority state</th><th>Evidence class</th><th>Claim classification</th>"
        "</tr></thead><tbody>"
        + lineage_rows_html
        + "</tbody></table>"
    )
    lineage_edges_html = "".join(
        f"<li>{_escape(edge.get('from_artifact_id'))} → "
        f"{_escape(edge.get('to_artifact_id'))} · "
        f"{_escape(edge.get('relation'))}</li>"
        for edge in lineage_edges
    )
    blockers_html = "".join(
        f"<li>{html.escape(item)}</li>" for item in blockers
    )
    limitations_html = "".join(
        f"<li>{html.escape(item)}</li>" for item in limitations
    )

    captured_visit_count = coverage.get("captured_count")
    total_visit_state_count = coverage.get("total_visit_state_count")
    measured_visit_count = coverage.get("measured_count")
    abstained_visit_count = coverage.get("abstained_count")
    not_measured_visit_count = coverage.get("not_measured_count")
    visit_chip_text = (
        f"{captured_visit_count} / {total_visit_state_count} VISIT STATES CAPTURED"
        f" · {measured_visit_count} MEASURED"
        f" · {abstained_visit_count} ABSTAINED"
        f" · {not_measured_visit_count} NOT MEASURED"
    )
    claim_boundary_text = (
        "This surface is a metadata-only Neural Atlas view over the frozen "
        "Inkling-2-Mini architecture catalog, the preserved v2 aggregate-only "
        "experiment package, the aggregate-only full-model capture package, and "
        "the executed aggregate-only module-tap capture package. "
        f"{measured_visit_count} visit states are MEASURED_AGGREGATE_PRESENT "
        f"from stored aggregate vectors; {abstained_visit_count} visit states "
        "are explicitly abstained with no vector and are never imputed; "
        f"{not_measured_visit_count} visit states are not measured. "
        "Module-tap diagnostics are descriptive only and are not a convergence "
        "theorem, mechanism claim, or neuron-level attribution. "
        "It opens no live model session, loads no weights, authorizes no capture "
        "or retry, establishes no atlas admission, and makes no scientific claim "
        "beyond the exact finite-roster E2 result already recorded. Loop dynamics "
        "are diagnostic only. Table equivalent views accompany every visual. "
        "No research recomputation · No live model session · No execution "
        "authority · View only."
    )

    model_json = json.dumps(read_model, sort_keys=True, separators=(",", ":"))
    safe_model_json = (
        model_json.replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
    )

    content = f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src data:; base-uri 'none'; form-action 'none'">
<title>Neural Atlas · Inkling-2-Mini Model Atlas v3</title>
<style>
:root{{--bg:#071014;--panel:#0b171c;--panel2:#0e1d23;--line:#233840;--text:#dce8e8;--muted:#81979c;--cyan:#79d7d0;--amber:#d6ad61;--red:#d36f67;--violet:#9c8acb;--mono:ui-monospace,SFMono-Regular,Menlo,monospace;--sans:Inter,ui-sans-serif,system-ui,sans-serif}}
*{{box-sizing:border-box}}
body{{margin:0;background:var(--bg);color:var(--text);font:13px/1.45 var(--sans);min-width:1024px}}
button{{font:inherit;color:inherit}}
.shell{{display:grid;grid-template-columns:176px minmax(680px,1fr) 300px;min-height:100vh}}
aside,.inspector{{background:#081216;border-right:1px solid var(--line);padding:18px}}
.inspector{{border-right:0;border-left:1px solid var(--line);overflow-wrap:anywhere}}
.brand{{font:700 12px var(--mono);letter-spacing:.12em;color:var(--cyan);margin-bottom:20px}}
nav a{{display:block;padding:7px 8px;color:var(--muted);text-decoration:none;border-left:2px solid transparent}}
nav a:hover{{color:var(--text);border-left-color:var(--cyan)}}
main{{padding:18px;min-width:0}}
.context{{display:flex;flex-wrap:wrap;gap:8px;align-items:center;border-bottom:1px solid var(--line);padding-bottom:12px;margin-bottom:16px}}
.chip{{font:700 9px var(--mono);letter-spacing:.06em;text-transform:uppercase;border:1px solid var(--line);padding:3px 6px}}
.chip.alert{{color:var(--amber);border-color:#765e31}}
.chip.block{{color:var(--red);border-color:#713d38}}
h1{{font-size:20px;margin:0 0 4px}}
h2{{font-size:16px;margin:0}}
h3{{font-size:13px;margin:0}}
h4{{font-size:11px;margin:12px 0 4px;color:var(--cyan);font-family:var(--mono)}}
p{{color:var(--muted)}}
.eyebrow{{font:9px var(--mono);color:var(--muted);letter-spacing:.08em;text-transform:uppercase}}
.panel{{background:var(--panel);border:1px solid var(--line);margin-bottom:14px}}
.panel>header{{display:flex;justify-content:space-between;align-items:center;gap:10px;padding:11px 12px;border-bottom:1px solid var(--line)}}
.panel-body{{padding:10px}}
table{{width:100%;border-collapse:collapse;margin:6px 0;font-size:11px}}
th,td{{border:1px solid var(--line);padding:5px 6px;text-align:left;vertical-align:top;overflow-wrap:anywhere}}
th{{color:var(--text);font-weight:600}}
.facts{{margin:6px 0 0;padding-left:18px}}
.facts li{{margin-bottom:4px}}
.visit-grid{{display:grid;grid-template-columns:repeat(7,minmax(130px,1fr));gap:6px}}
.visit-cell{{display:flex;flex-direction:column;gap:2px;align-items:flex-start;background:var(--panel2);border:1px solid var(--line);padding:7px;text-align:left;cursor:pointer;min-height:104px}}
.visit-cell:hover,.visit-cell:focus{{outline:1px solid var(--cyan);outline-offset:-2px}}
.visit-index{{font:700 12px var(--mono)}}
.visit-measured{{border-color:#356a67;background:#0d2024}}
.visit-measured .visit-state{{color:var(--cyan)}}
.visit-unmeasured{{background:repeating-linear-gradient(135deg,#0e1d23,#0e1d23 7px,#12262d 7px,#12262d 14px)}}
.visit-unmeasured .visit-state{{color:var(--amber)}}
.visit-abstained{{border-color:#765e31;background:repeating-linear-gradient(135deg,#1a1710,#1a1710 7px,#221d12 7px,#221d12 14px)}}
.visit-abstained .visit-state{{color:var(--amber)}}
.visit-abstention{{font:700 9px var(--mono);color:var(--amber)}}
.visit-counts{{font:9px var(--mono);color:var(--muted)}}
.visit-state{{font:700 9px var(--mono)}}
.visit-cell small{{color:var(--muted);font-size:9px;font-family:var(--mono)}}
.visit-block{{font:9px var(--mono);color:var(--muted)}}
.visit-attention{{font:9px var(--mono);color:var(--muted)}}
details{{border-top:1px solid var(--line);padding:8px 10px;margin-top:8px}}
summary{{cursor:pointer;font:10px var(--mono);color:var(--muted)}}
.note{{border-left:2px solid var(--amber);padding:6px 10px;margin:8px 0;background:#0e1d23}}
.tag{{display:inline-block;font:700 9px var(--mono);border:1px solid var(--line);padding:2px 5px;margin-right:4px}}
.tag-pass{{color:var(--cyan);border-color:#356a67}}
.tag-fail{{color:var(--red);border-color:#713d38}}
.tag-block{{color:var(--amber);border-color:#765e31}}
.inspector h2{{font-size:15px;margin-bottom:4px}}
.inspector-grid{{display:grid;gap:0;margin-top:14px}}
.inspector-grid div{{display:grid;grid-template-columns:90px 1fr;gap:8px;padding:8px 0;border-top:1px solid var(--line)}}
.inspector-grid dt{{font:9px var(--mono);color:var(--muted)}}
.inspector-grid dd{{margin:0;font:10px var(--mono)}}
.limitations{{margin-top:16px;padding-top:8px;border-top:1px solid var(--line)}}
.limitations li{{color:var(--muted);margin-bottom:8px}}
[hidden]{{display:none!important}}
@media(max-width:1100px){{.shell{{grid-template-columns:150px minmax(600px,1fr) 280px}}.visit-grid{{grid-template-columns:repeat(5,minmax(120px,1fr))}}}}
@media print{{body{{background:white;color:#111;min-width:0}}aside{{display:none}}.shell{{display:block}}main{{padding:0}}.inspector{{border:1px solid #888;margin-top:12px}}.panel,.visit-cell{{background:white;border-color:#aaa}}.state,p,.eyebrow{{color:#333}}}}
@media(prefers-reduced-motion:reduce){{*{{scroll-behavior:auto!important;transition:none!important}}}}
</style></head><body>
<div class="shell">
<aside>
<div class="brand">HORIZON GEOMETRY LAB</div>
<p class="eyebrow">Neural Atlas</p>
<nav aria-label="Inkling2 Model Atlas sections">
<a href="#model-identity">Model identity</a>
<a href="#model-connection">Model connection</a>
<a href="#architecture-catalog">Architecture catalog</a>
<a href="#visit-map">Full visit map</a>
<a href="#layer-family-matrix">Layer × module-family matrix</a>
<a href="#full-model-capture">Full-model capture</a>
<a href="#loop-dynamics">Loop dynamics</a>
<a href="#module-taps">Module taps</a>
<a href="#experiment-findings">Experiment findings</a>
<a href="#evidence-boundaries">Evidence and boundaries</a>
</nav>
<p class="eyebrow">Snapshot</p>
<table aria-label="State summary">
<tbody>
<tr><th>Layers</th><td>{_escape(state_summary.get('layer_count'))}</td></tr>
<tr><th>Visit states</th><td>{_escape(state_summary.get('visit_state_count'))}</td></tr>
<tr><th>Captured visits</th><td>{_escape(state_summary.get('captured_visit_count'))}</td></tr>
<tr><th>Measured visits</th><td>{_escape(state_summary.get('measured_visit_count'))}</td></tr>
<tr><th>Abstained visits</th><td>{_escape(state_summary.get('abstained_visit_count'))}</td></tr>
<tr><th>Not measured</th><td>{_escape(state_summary.get('not_measured_visit_count'))}</td></tr>
<tr><th>Measured vectors</th><td>{_escape(state_summary.get('measured_vector_count'))}</td></tr>
<tr><th>Abstained vectors</th><td>{_escape(state_summary.get('abstained_vector_count'))}</td></tr>
<tr><th>G4 outcome</th><td>{_escape(state_summary.get('g4_gate_outcome'))}</td></tr>
<tr><th>G5 cells</th><td>{_escape(state_summary.get('g5_cell_count'))}</td></tr>
<tr><th>Loop core layers</th><td>{_escape(state_summary.get('loop_core_layer_count'))}</td></tr>
<tr><th>Identical prelude</th><td>{_escape(state_summary.get('identical_prelude_identical'))}</td></tr>
<tr><th>Module-tap measured vectors</th><td>{_escape(module_tap_package.get('measured_vector_count'))}</td></tr>
<tr><th>Module-tap abstentions</th><td>{_escape(module_tap_package.get('abstained_vector_count'))}</td></tr>
<tr><th>Module-tap not applicable</th><td>{_escape(module_tap_package.get('not_applicable_count'))}</td></tr>
<tr><th>Sub-block visits</th><td>{_escape(module_tap_counts.get('subblock_visit_count'))}</td></tr>
<tr><th>Loop-pass layers</th><td>{_escape(module_tap_counts.get('loop_pass_layer_count'))}</td></tr>
<tr><th>Cross-tap identical</th><td>{_escape(module_tap_counts.get('cross_tap_identity_identical'))}</td></tr>
<tr><th>Blockers</th><td>{_escape(state_summary.get('blocker_count'))}</td></tr>
<tr><th>Bindings</th><td>{_escape(state_summary.get('source_binding_count'))}</td></tr>
</tbody></table>
</aside>
<main>
<div class="context">
<span class="chip">VIEW_ONLY</span>
<span class="chip block">NO LIVE MODEL SESSION</span>
<span class="chip block">NO EXECUTION AUTHORITY</span>
<span class="chip alert">SCIENTIFIC CLAIM NOT READY</span>
<span class="chip">View only</span>
<span class="chip">{html.escape(visit_chip_text)}</span>
</div>
<header>
<span class="eyebrow">Inkling Model Atlas · Neural Atlas</span>
<h1>Neural Atlas · Inkling-2-Mini Model Atlas v3</h1>
<p>Inkling Model Atlas v3 for Inkling-2-Mini-oQ4e-mtp. Metadata only. No live model session · No execution authority · No research recomputation.</p>
</header>

<section class="panel" id="model-identity">
<header><div><h2>Model identity</h2><p>Frozen checkpoint, host, observer-frame, catalog, and contract identity.</p></div><span class="chip">VIEW_ONLY</span></header>
<div class="panel-body">{identity_table}{observer_frame_table}</div>
</section>

<section class="panel" id="model-connection">
<header><div><h2>Model connection</h2><p>Metadata-only checkpoint identity. No live session opened and no model loaded.</p></div><span class="chip block">NO LIVE MODEL SESSION</span></header>
<div class="panel-body">{connection_table}</div>
</section>

<section class="panel" id="architecture-catalog">
<header><div><h2>Architecture catalog</h2><p>Frozen architectural inventory derived from the checkpoint metadata only.</p></div><span class="chip">{len(layers)} LAYERS</span></header>
<div class="panel-body">
<ul class="facts">{architecture_facts_html}</ul>
<h3>Module families</h3>
<table id="module-family-table"><thead><tr><th>Family ID</th><th>Label</th><th>Scope</th><th>Tensor count</th><th>Stored bytes</th><th>Description</th></tr></thead><tbody>{family_rows}</tbody></table>
<h3>Global components</h3>
<table id="global-component-table"><thead><tr><th>Component ID</th><th>Label</th><th>Tensor count</th><th>Stored bytes</th><th>Description</th></tr></thead><tbody>{global_component_rows}</tbody></table>
<h3>Storage summary</h3>
{storage_table}
</div>
</section>

<section class="panel" id="visit-map">
<header><div><h2>Full visit map</h2><p>All 49 visit states (0..48): 48 layer visits plus the final-norm readout at visit 48. Visit states are measured from the aggregate-only full-model capture package where measurable. Degenerate visit states are recorded as an Explicit abstention with no vector and no imputation.</p></div><span class="chip">{_escape(measured_visit_count)} MEASURED · {_escape(abstained_visit_count)} ABSTAINED · {_escape(not_measured_visit_count)} NOT MEASURED</span></header>
<div class="panel-body">
<div class="note">{html.escape(visit_summary_note)}</div>
<div class="visit-grid" aria-label="49 visit states">{''.join(visit_cells_html)}</div>
<details open><summary>Table equivalent · full visit map (49 rows)</summary>{visit_table}</details>
</div>
</section>

<section class="panel" id="layer-family-matrix">
<header><div><h2>Layer × module-family matrix</h2><p>24 text layers, measured visit indices, tensor counts, and per-layer family tensor counts.</p></div><span class="chip">{len(layers)} LAYERS</span></header>
<div class="panel-body">
<details open><summary>Table equivalent · layer view (24 rows)</summary>{layer_table}</details>
<h3>Per-layer module-family tensor counts</h3>
{layer_family_table}
</div>
</section>

<section class="panel" id="full-model-capture">
<header><div><h2>Full-model capture</h2><p>Aggregate-only full-model visit-state capture identity over all 49 visit states and 26 opened groups. No prompt text, hidden states, logits, or weights.</p></div><span class="chip alert">E1 · EXPLORATORY_MODEL</span></header>
<div class="panel-body">
<h3>Capture package identity</h3>
{capture_table}
<div class="note">{html.escape(capture_note)}</div>
</div>
</section>

<section class="panel" id="loop-dynamics">
<header><div><h2>Loop dynamics</h2><p>Descriptive loop-pass vector differences computed from stored aggregate formal-v1 vectors for the 12 loop-core layers 6..17.</p></div><span class="chip alert">DIAGNOSTIC ONLY</span></header>
<div class="panel-body">
<div class="note">{html.escape(loop_note)}</div>
<h3>Diagnostic identity</h3>
{loop_identity_table}
<h3>Identical prelude check</h3>
{prelude_check_table}
<h3>Layer pass transitions</h3>
{transition_summary_table}
<h3>Per-metric mean absolute delta</h3>
{metric_mean_table}
<h3>Per-metric maximum absolute delta</h3>
{metric_max_table}
<details><summary>Table equivalent · per-group vector RMSE (12 layers × 3 transitions)</summary>{group_rmse_table}</details>
</div>
</section>

<section class="panel" id="module-taps">
<header><div><h2>Module taps</h2><p>Aggregate-only module-tap capture (visit_entry, post_attention, post_mlp) and descriptive diagnostics over 26 opened groups and all 49 visit states. No live model session and no research recomputation.</p></div><span class="chip alert">DIAGNOSTIC ONLY · E1</span></header>
<div class="panel-body">
<div class="note">{html.escape(module_tap_note)}</div>
<div class="note">{html.escape(module_tap_abstention_note)}</div>
<h3>Module-tap package identity</h3>
{module_tap_identity_table}
<h3>Wiring invariant (cross_tap_identity_check)</h3>
{cross_tap_table}
<h3>Identical prelude check by state tap</h3>
{module_tap_prelude_table}
<h3>Attention kind summary</h3>
{module_tap_attention_table}
<h3>Attention vs MLP</h3>
<details open><summary>Table equivalent · sub-block transitions (48 visits × 3 transitions)</summary>{module_tap_subblock_table}</details>
<details><summary>Table equivalent · loop-pass transitions (12 layers × 3 taps × 3 pass pairs)</summary>{module_tap_loop_table}</details>
</div>
</section>

<section class="panel" id="experiment-findings">
<header><div><h2>Experiment findings</h2><p>Preserved v2 aggregate-only package results. Exact finite-roster E2 evidence only; no research recomputation.</p></div><span class="chip alert">E2 · EXPLORATORY_MODEL</span></header>
<div class="panel-body">
<h3>Aggregate package identity</h3>
{aggregate_table}
<h3>G4 nominal result</h3>
{g4_table}
<h3>G5 localization cells</h3>
<div class="note">The observer-ablation cell (observer-ablation__visit24-penultimate-to48-final) is atlas-ineligible by design. No values are imputed.</div>
{g5_table}
<h3>Captured visit vectors</h3>
<details><summary>Table equivalent · captured visit vectors (49 visits × 26 groups)</summary>{''.join(vector_blocks)}</details>
</div>
</section>

<section class="panel" id="evidence-boundaries">
<header><div><h2>Evidence and boundaries</h2><p>Blockers, failure ledger, source artifacts, lineage, limitations, and claim boundary.</p></div><span class="chip block">NO EXECUTION AUTHORITY</span></header>
<div class="panel-body">
<h3>Blockers</h3>
<ul id="blockers">{blockers_html}</ul>
<h3>Failure ledger</h3>
{ledger_table}
<h3>Source artifacts</h3>
{artifact_table}
<h3>Lineage</h3>
{lineage_table}
<ul class="facts">{lineage_edges_html}</ul>
<h3>Limitations</h3>
<ul id="limitations">{limitations_html}</ul>
<h3>Claim boundary</h3>
<p id="claim-boundary">{html.escape(claim_boundary_text)}</p>
</div>
</section>
<footer><p><strong>Inkling Model Atlas</strong> · Table equivalent views accompany every visual. View only. No live model session · No execution authority · No research recomputation · SCIENTIFIC CLAIM NOT READY.</p></footer>
</main>
<aside class="inspector" aria-live="polite">
<span class="eyebrow">SELECTED DECLARED MARK</span>
<h2>Evidence inspector</h2>
<p>Select a visit or layer row to inspect its exact source binding.</p>
<dl class="inspector-grid">
<div><dt>BINDING</dt><dd id="i-binding">—</dd></div>
<div><dt>ARTIFACT</dt><dd id="i-artifact">—</dd></div>
<div><dt>DIGEST</dt><dd id="i-digest">—</dd></div>
<div><dt>JSON POINTER</dt><dd id="i-pointer">—</dd></div>
<div><dt>OBSERVER FRAME</dt><dd id="i-frame">—</dd></div>
<div><dt>SPLIT ROLE</dt><dd id="i-split">—</dd></div>
<div><dt>EVIDENCE CLASS</dt><dd id="i-evidence">—</dd></div>
<div><dt>CLAIM CLASS</dt><dd id="i-claim">—</dd></div>
<div><dt>RENDERED FIELDS</dt><dd id="i-fields">—</dd></div>
</dl>
<ul class="limitations">{limitations_html}</ul>
</aside>
</div>
<script type="application/json" id="read-model">{safe_model_json}</script>
<script>
const model=JSON.parse(document.getElementById('read-model').textContent);
const bindings=new Map(model.source_bindings.map(x=>[x.source_binding_id,x]));
function inspect(id){{
  const b=bindings.get(id);
  if(!b)return;
  const fields={{'i-binding':b.source_binding_id,'i-artifact':b.artifact_id,'i-digest':b.canonical_sha256,'i-pointer':b.json_pointer,'i-frame':b.observer_frame_id,'i-split':b.split_role,'i-evidence':b.evidence_class,'i-claim':b.claim_classification,'i-fields':b.rendered_fields.join(', ')}};
  for(const [key,value] of Object.entries(fields)){{document.getElementById(key).textContent=value;}}
}}
document.querySelectorAll('.inspectable').forEach(x=>x.addEventListener('click',()=>inspect(x.dataset.bindingId)));
inspect('binding_visit_00');
</script>
</body></html>'''
    return content


# ---------------------------------------------------------------------------
# 6. HTML validation
# ---------------------------------------------------------------------------


def validate_inkling2_model_atlas_v3_html(
    content: str,
    *,
    read_model: dict[str, Any],
    contract: dict[str, Any],
    catalog: dict[str, Any],
    aggregate_package: dict[str, Any],
    capture_package: dict[str, Any],
    module_tap_package: dict[str, Any],
) -> dict[str, Any]:
    """Fail-closed validation of the rendered offline Inkling2 Model Atlas v3 HTML."""
    errors: list[str] = []
    read_model_validation = validate_inkling2_model_atlas_v3_read_model(
        read_model,
        contract=contract,
        catalog=catalog,
        aggregate_package=aggregate_package,
        capture_package=capture_package,
        module_tap_package=module_tap_package,
    )
    if not read_model_validation["valid"]:
        errors.append("read_model_invalid")
    if not isinstance(content, str):
        errors.append("html_content_not_text")
        content = ""
    expected = render_inkling2_model_atlas_v3_html(read_model)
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
) -> dict[str, Any]:
    model_validation = validate_inkling2_model_atlas_v3_read_model(
        read_model,
        contract=contract,
        catalog=catalog,
        aggregate_package=aggregate_package,
        capture_package=capture_package,
        module_tap_package=module_tap_package,
    )
    html_validation = validate_inkling2_model_atlas_v3_html(
        content,
        read_model=read_model,
        contract=contract,
        catalog=catalog,
        aggregate_package=aggregate_package,
        capture_package=capture_package,
        module_tap_package=module_tap_package,
    )
    return {
        "schema_version": VALIDATION_SCHEMA_VERSION,
        "created_at": read_model.get("created_at"),
        "read_model_id": read_model.get("read_model_id"),
        "read_model_validation": model_validation,
        "html_validation": html_validation,
        "valid": bool(model_validation["valid"] and html_validation["valid"]),
        "authority_state": "VIEW_ONLY",
        "scientific_claim_ready": False,
    }


def write_inkling2_model_atlas_v3_package(
    *,
    repo_root: Path,
    output_dir: Path,
    catalog: dict[str, Any],
    aggregate_package: dict[str, Any],
    capture_package: dict[str, Any],
    module_tap_package: dict[str, Any],
    contract: dict[str, Any],
    created_at: str,
) -> dict[str, Any]:
    """Write the four-file Inkling2 Model Atlas v3 package outside Git."""
    repo_root = Path(repo_root)
    output_dir = Path(output_dir)
    assert_path_outside_repo(output_dir, repo_root)
    if output_dir.exists():
        if not output_dir.is_dir() or any(output_dir.iterdir()):
            raise ValueError(
                "Inkling2 model atlas v3 output directory must be absent or empty"
            )

    read_model = build_inkling2_model_atlas_v3_read_model(
        catalog=catalog,
        aggregate_package=aggregate_package,
        capture_package=capture_package,
        module_tap_package=module_tap_package,
        contract=contract,
        created_at=created_at,
    )
    content = render_inkling2_model_atlas_v3_html(read_model)
    receipt = _validation_receipt(
        read_model=read_model,
        content=content,
        contract=contract,
        catalog=catalog,
        aggregate_package=aggregate_package,
        capture_package=capture_package,
        module_tap_package=module_tap_package,
    )
    if not receipt["valid"]:
        raise ValueError("refuse to write invalid Inkling2 model atlas v3 package")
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


def load_inkling2_model_atlas_v3_package(
    *,
    repo_root: Path,
    package_dir: Path,
    catalog: dict[str, Any],
    aggregate_package: dict[str, Any],
    capture_package: dict[str, Any],
    module_tap_package: dict[str, Any],
    contract: dict[str, Any],
) -> dict[str, Any]:
    """Load and re-validate an exact four-file Inkling2 Model Atlas v3 package."""
    package_dir = Path(package_dir)
    if package_dir.is_symlink():
        raise ValueError("Inkling2 model atlas v3 package contains symlinks")
    if not package_dir.is_dir():
        raise ValueError("Inkling2 model atlas v3 package directory is missing")
    if any(path.is_symlink() for path in package_dir.rglob("*")):
        raise ValueError("Inkling2 model atlas v3 package contains symlinks")
    entries = list(package_dir.iterdir())
    if any(not path.is_file() for path in entries):
        raise ValueError(
            "Inkling2 model atlas v3 package contains non-file entries"
        )
    names = {path.name for path in entries}
    if names != set(PACKAGE_FILE_SET):
        raise ValueError("Inkling2 model atlas v3 package file set mismatch")

    manifest = load_json_object(package_dir / "manifest.json")
    if manifest.get("schema_version") != MANIFEST_SCHEMA_VERSION:
        raise ValueError("Inkling2 model atlas v3 manifest schema mismatch")
    if manifest.get("package_id") != PACKAGE_ID:
        raise ValueError("Inkling2 model atlas v3 manifest package id mismatch")
    if (
        manifest.get("authority_state") != "VIEW_ONLY"
        or manifest.get("scientific_claim_ready") is not False
        or manifest.get("raw_payloads_included") is not False
    ):
        raise ValueError("Inkling2 model atlas v3 manifest claim boundary drift")
    file_entries = _dict_list(manifest.get("files"))
    expected_roles = {"read_model", "html", "validation"}
    roles = [str(item.get("role")) for item in file_entries]
    paths = [str(item.get("path")) for item in file_entries]
    if (
        len(file_entries) != 3
        or set(roles) != expected_roles
        or _duplicates(roles)
    ):
        raise ValueError("Inkling2 model atlas v3 manifest role set mismatch")
    if (
        set(paths) != set(PACKAGE_FILE_SET) - {"manifest.json"}
        or _duplicates(paths)
    ):
        raise ValueError("Inkling2 model atlas v3 manifest path set mismatch")
    for entry in file_entries:
        path = package_dir / str(entry.get("path"))
        digest = entry.get("sha256")
        if not isinstance(digest, str) or not DIGEST_RE.fullmatch(digest):
            raise ValueError("Inkling2 model atlas v3 manifest digest invalid")
        if not path.is_file() or path.is_symlink():
            raise ValueError("Inkling2 model atlas v3 manifest path unsafe")
        if _file_sha256(path) != digest:
            raise ValueError(
                f"Inkling2 model atlas v3 digest mismatch: {path.name}"
            )

    read_model = load_json_object(package_dir / READ_MODEL_FILE_NAME)
    content = (package_dir / "index.html").read_text(encoding="utf-8")
    receipt = load_json_object(package_dir / "validation.json")

    read_model_validation = validate_inkling2_model_atlas_v3_read_model(
        read_model,
        contract=contract,
        catalog=catalog,
        aggregate_package=aggregate_package,
        capture_package=capture_package,
        module_tap_package=module_tap_package,
    )
    if not read_model_validation["valid"]:
        raise ValueError(
            "Inkling2 model atlas v3 read model invalid: "
            f"{read_model_validation['errors']}"
        )
    html_validation = validate_inkling2_model_atlas_v3_html(
        content,
        read_model=read_model,
        contract=contract,
        catalog=catalog,
        aggregate_package=aggregate_package,
        capture_package=capture_package,
        module_tap_package=module_tap_package,
    )
    if not html_validation["valid"]:
        raise ValueError(
            "Inkling2 model atlas v3 html invalid: "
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
    )
    if receipt != expected_receipt or not receipt.get("valid"):
        raise ValueError(
            "Inkling2 model atlas v3 validation receipt is stale or invalid"
        )
    if manifest.get("created_at") != read_model.get(
        "created_at"
    ) or manifest.get("read_model_id") != read_model.get("read_model_id"):
        raise ValueError("Inkling2 model atlas v3 package identity drift")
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
    contract_validation = validate_inkling2_model_atlas_v3_contract(contract)
    if not contract_validation["valid"]:
        raise ValueError(
            f"invalid Inkling2 model atlas v3 contract: {contract_validation['errors']}"
        )
    return catalog, contract


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Build the metadata-only Neural Atlas Inkling-2-Mini Model Atlas v3 "
            "four-file package outside Git from the preserved v2 aggregate-only "
            "package, the aggregate-only full-model capture package, and the "
            "aggregate-only module-tap capture package without recomputing "
            "research metrics."
        )
    )
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--inkling2-package-dir", type=Path, required=True)
    parser.add_argument("--capture-package-dir", type=Path, required=True)
    parser.add_argument("--module-tap-package-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--created-at", type=str, default=None)
    args = parser.parse_args(argv)
    repo_root = Path(args.repo_root).expanduser().resolve()
    inkling2_package_dir = Path(args.inkling2_package_dir).expanduser().resolve()
    capture_package_dir = Path(args.capture_package_dir).expanduser().resolve()
    module_tap_package_dir = (
        Path(args.module_tap_package_dir).expanduser().resolve()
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
    manifest = write_inkling2_model_atlas_v3_package(
        repo_root=repo_root,
        output_dir=output_dir,
        catalog=catalog,
        aggregate_package=aggregate,
        capture_package=capture,
        module_tap_package=module_tap,
        contract=contract,
        created_at=created_at,
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


def validate_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Validate an existing Inkling2 Model Atlas v3 four-file package "
            "against its contract, catalog, preserved v2 aggregate-only source, "
            "aggregate-only full-model capture package, and aggregate-only "
            "module-tap capture package."
        )
    )
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--package-dir", type=Path, required=True)
    parser.add_argument("--inkling2-package-dir", type=Path, required=True)
    parser.add_argument("--capture-package-dir", type=Path, required=True)
    parser.add_argument("--module-tap-package-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    repo_root = Path(args.repo_root).expanduser().resolve()
    package_dir = Path(args.package_dir).expanduser().resolve()
    inkling2_package_dir = Path(args.inkling2_package_dir).expanduser().resolve()
    capture_package_dir = Path(args.capture_package_dir).expanduser().resolve()
    module_tap_package_dir = (
        Path(args.module_tap_package_dir).expanduser().resolve()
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
    read_model = load_inkling2_model_atlas_v3_package(
        repo_root=repo_root,
        package_dir=package_dir,
        catalog=catalog,
        aggregate_package=aggregate,
        capture_package=capture,
        module_tap_package=module_tap,
        contract=contract,
    )
    read_model_validation = validate_inkling2_model_atlas_v3_read_model(
        read_model,
        contract=contract,
        catalog=catalog,
        aggregate_package=aggregate,
        capture_package=capture,
        module_tap_package=module_tap,
    )
    content = (package_dir / "index.html").read_text(encoding="utf-8")
    html_validation = validate_inkling2_model_atlas_v3_html(
        content,
        read_model=read_model,
        contract=contract,
        catalog=catalog,
        aggregate_package=aggregate,
        capture_package=capture,
        module_tap_package=module_tap,
    )
    report = {
        "schema_version": VALIDATION_SCHEMA_VERSION,
        "valid": bool(
            read_model_validation["valid"] and html_validation["valid"]
        ),
        "read_model_id": read_model_validation["read_model_id"],
        "layer_count": read_model_validation["layer_count"],
        "visit_state_count": read_model_validation["visit_state_count"],
        "captured_visit_count": read_model_validation["captured_visit_count"],
        "not_measured_visit_count": read_model_validation[
            "not_measured_visit_count"
        ],
        "g5_cell_count": read_model_validation["g5_cell_count"],
        "module_tap_measured_vector_count": read_model_validation[
            "module_tap_measured_vector_count"
        ],
        "module_tap_abstained_vector_count": read_model_validation[
            "module_tap_abstained_vector_count"
        ],
        "subblock_visit_count": read_model_validation["subblock_visit_count"],
        "loop_pass_layer_count": read_model_validation[
            "loop_pass_layer_count"
        ],
        "cross_tap_identity_identical": read_model_validation[
            "cross_tap_identity_identical"
        ],
        "authority_state": "VIEW_ONLY",
        "scientific_claim_ready": False,
    }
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
    "EXPECTED_MODULE_TAP_DIAGNOSTICS_BINDING",
    "EXPECTED_MODULE_TAP_PACKAGE_FILE_BINDINGS",
    "HTML_VALIDATION_SCHEMA_VERSION",
    "IDENTICAL_PRELUDE_VISIT_INDICES",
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
    "build_inkling2_model_atlas_v3_read_model",
    "load_inkling2_model_atlas_v3_package",
    "main",
    "render_inkling2_model_atlas_v3_html",
    "validate_inkling2_model_atlas_v3_contract",
    "validate_inkling2_model_atlas_v3_html",
    "validate_inkling2_model_atlas_v3_read_model",
    "validate_main",
    "write_inkling2_model_atlas_v3_package",
]


if __name__ == "__main__":
    raise SystemExit(main())
