"""Metadata-only Neural Atlas surface for the Inkling-2-Mini model catalog.

This module renders the frozen payload-free Inkling-2-Mini-oQ4e-mtp model
catalog together with the preserved v2 aggregate-only Inkling experiment
package as a static, offline Neural Atlas read model and HTML page.

It never imports ``mlx`` or ``omlx``, never loads model weights, never opens
a live model session, never recomputes a research metric, and never retries
any consumed split. Runtime output is written only outside the Git repo.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import math
import re
from collections import Counter
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from neural_geometry import inkling2_observer as observer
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
    CATALOG_SCHEMA_VERSION,
    CATALOG_ID,
    CONFIG_JSON_SHA256,
    GLOBAL_ATTENTION_LAYER_IDS,
    MODULE_FAMILY_IDS,
    SLIDING_WINDOW_LAYER_IDS,
    WEIGHT_INDEX_SHA256,
    build_inkling2_model_catalog,
    validate_inkling2_model_catalog,
)


CONTRACT_SCHEMA_VERSION = "sno.neural_atlas_inkling2_model_atlas_contract.v1"
CONTRACT_ID = "neural_atlas_inkling2_model_atlas_v1"
CONTRACT_PATH = Path("protocols/product_contracts/neural_atlas_inkling2_model_atlas_v1.json")
CONTRACT_CANONICAL_SHA256 = (
    "528fa6bd20abe4a4f86035ecbacc69180daa019d56a4f7ccf7b2e8cd4b1adb65"
)
READ_MODEL_SCHEMA_VERSION = "sno.neural_atlas_inkling2_model_atlas.v1"
READ_MODEL_ID = "neural_atlas_inkling2_model_atlas_v1"
READ_MODEL_EVIDENCE_CLASS = "NEURAL_ATLAS_METADATA_ONLY_INKLING2_MODEL_ATLAS"
READ_MODEL_CLAIM_CLASSIFICATION = (
    "inkling2_model_atlas_not_measurement_model_or_scientific_evidence"
)
MANIFEST_SCHEMA_VERSION = "sno.neural_atlas_inkling2_model_atlas_manifest.v1"
VALIDATION_SCHEMA_VERSION = "sno.neural_atlas_inkling2_model_atlas_validation.v1"
HTML_VALIDATION_SCHEMA_VERSION = (
    "sno.neural_atlas_inkling2_model_atlas_html_validation.v1"
)
CONTRACT_VALIDATION_SCHEMA_VERSION = (
    "sno.neural_atlas_inkling2_model_atlas_contract_validation.v1"
)
AGGREGATE_INGESTION_SCHEMA_VERSION = "sno.inkling2_aggregate_package_ingestion.v1"
PACKAGE_FILE_SET = (
    "index.html",
    "inkling2_model_atlas_read_model.json",
    "manifest.json",
    "validation.json",
)
READ_MODEL_FILE_NAME = "inkling2_model_atlas_read_model.json"
CAPTURE_AUTHORIZATION_FLAG = "--authorize-inkling2-model-atlas-capture-one-shot"
CAPTURE_INTERFACE_STATE = "FAIL_CLOSED_AWAITING_ONE_SHOT_AUTHORIZATION"
CAPTURE_PROTOCOL_ID = "neural_geometry_inkling2_model_atlas_capture_protocol_v1"
CAPTURE_PROTOCOL_PATH = Path(
    "protocols/measurement_contracts/neural_geometry_inkling2_model_atlas_capture_protocol_v1.json"
)
AGGREGATE_PACKAGE_ROLES = {
    "plan": "inkling2_plan.json",
    "group_metric_vectors": "inkling2_group_metric_vectors.jsonl",
    "g4_result": "inkling2_g4_result.json",
    "g5_result": "inkling2_g5_result.json",
    "summary": "inkling2_summary.json",
    "manifest": "inkling2_manifest.json",
}

CAPTURE_VISIT_INDICES = (8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48)
EXPECTED_CAPTURED_VISIT_COUNT = 11
EXPECTED_NOT_MEASURED_VISIT_COUNT = 38
IDENTICAL_PRELUDE_VISIT_INDICES = (6, 18, 30)
DUPLICATE_LOOP_START_VISITS = (18, 30)
ROLE_COUNTS = {
    "shortcut_training": 14,
    "shortcut_calibration": 6,
    "primary_evaluation": 6,
}

EXPECTED_EXPERIMENT_SET_CONTRACT_ID = "neural_geometry_inkling2_mini_experiment_set_v1"
EXPECTED_EXPERIMENT_SET_CONTRACT_CANONICAL_SHA256 = (
    "9ecfbbdb6a01890293147512cc2090812b8e3d6c4ba97499a141889bb0c16e0f"
)
EXPECTED_EXPERIMENT_SET_CONTRACT_SCHEMA_VERSION = (
    "sno.neural_geometry_inkling2_mini_experiment_set.v1"
)
EXPECTED_EXPERIMENT_SET_CONTRACT_EVIDENCE_CLASS = (
    "PAYLOAD_FREE_PREEXECUTION_CROSS_MODEL_OBSERVER_CONTRACT"
)
EXPECTED_EXPERIMENT_SET_CONTRACT_CLAIM_CLASSIFICATION = (
    "preexecution_contract_not_model_measurement_or_scientific_evidence"
)
EXPECTED_PROTOCOL_ID = "neural_geometry_inkling2_mini_execution_protocol_v2"
EXPECTED_PROTOCOL_CANONICAL_SHA256 = (
    "ed52c58e12aedf31c23abb97ca111acf60d41c38ffe20b50a905d36c09b47954"
)
EXPECTED_PROTOCOL_FILE_SHA256 = (
    "55d9e49d88ce74972da21610b50423e1fa3b14234de4d4910400e2bc5d0ba150"
)
EXPECTED_PROTOCOL_SCHEMA_VERSION = (
    "sno.neural_geometry_inkling2_mini_execution_protocol.v2"
)
EXPECTED_PROTOCOL_EVIDENCE_CLASS = "PREEXECUTION_ONE_SHOT_EXECUTION_PROTOCOL"
EXPECTED_PROTOCOL_CLAIM_CLASSIFICATION = (
    "governed_execution_protocol_not_scientific_evidence"
)
EXPECTED_PACKAGE_ID = "inkling2-experiment-041b3531-31e3-49d5-b4bc-2ce80da84916"
EXPECTED_ONE_SHOT_RUN_ID = "pythia410m-inkling2-mini-localization-20261226-v2"

PLAN_SCHEMA_VERSION = "sno.inkling2_execution_plan.v1"
GROUP_VECTORS_SCHEMA_VERSION = "sno.inkling2_group_metric_vectors.v1"
G4_RESULT_SCHEMA_VERSION = "sno.inkling2_g4_nominal_result.v1"
G5_RESULT_SCHEMA_VERSION = "sno.inkling2_g5_localization_result.v1"
EXPECTED_SUMMARY_SCHEMA_VERSION = "sno.inkling2_experiment_summary.v1"
EXPECTED_PACKAGE_MANIFEST_SCHEMA_VERSION = "sno.inkling2_experiment_manifest.v1"

PROHIBITED_KEYS = (
    "prompt_text",
    "prompts",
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
)
EXPECTED_PROHIBITED_CLAIMS = (
    "cross_model_transfer",
    "fresh_prompt_generalization",
    "replication",
    "scaling",
    "allometry",
    "mechanism",
    "resonance",
    "measured_operational_savings",
    "atlas_admission",
    "product_readiness",
    "steering_safety",
)
EXPECTED_RENDERER_ALLOWED = (
    "filter_existing_rows",
    "sort_existing_rows",
    "select_existing_rows",
    "render_presentation_coordinates",
    "export_metadata_only_view_state",
)
EXPECTED_RENDERER_FORBIDDEN = (
    "research_metric_recomputation",
    "threshold_or_adapter_selection",
    "missing_value_imputation",
    "primary_replication_pooling",
    "evidence_class_inference",
    "research_execution",
    "retry_authorization",
    "steering_or_control",
    "live_model_capture",
)
EXPECTED_GATE_OUTCOMES = (
    "PASS",
    "FAIL",
    "ABSTAIN",
    "BLOCKED",
    "MISSING",
    "NOT_RUN",
)
EXPECTED_G5_CLASSIFICATIONS = (
    "candidate_fixed_map_neighbor",
    "predictive_only_neighbor",
    "control_equivalent_neighbor",
    "partial_or_heterogeneous_neighbor",
    "no_observed_fixed_map_neighbor",
)
EXPECTED_VISIT_EVIDENCE_STATES = (
    "MEASURED_AGGREGATE_PRESENT",
    "NOT_MEASURED",
)
EXPECTED_OBSERVER_FRAME_FIELDS = (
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
EXPECTED_SOURCE_BINDING_FIELDS = (
    "source_binding_id",
    "artifact_id",
    "canonical_sha256",
    "json_pointer",
    "observer_frame_id",
    "split_role",
    "evidence_class",
    "claim_classification",
    "rendered_fields",
)
EXPECTED_LAYER_FIELDS = (
    "layer_index",
    "block_role",
    "attention_res_block",
    "attention_kind",
    "loop_passes",
    "visit_indices",
    "module_family_tensor_counts",
    "tensor_count",
    "stored_bytes",
    "expert_quantization",
    "has_loop_controller",
    "has_attn_input_query",
    "has_mlp_input_query",
    "measured_visit_indices",
    "evidence_state",
    "source_binding_id",
)
EXPECTED_VISIT_FIELDS = (
    "visit_index",
    "layer_index",
    "loop_pass",
    "block",
    "attention_kind",
    "capture_semantics",
    "identical_prelude_state",
    "duplicate_loop_start_visit",
    "evidence_state",
    "captured_in_aggregate_package",
    "captured_group_count",
    "source_binding_id",
)
EXPECTED_TOP_LEVEL_FIELDS = (
    "schema_version",
    "read_model_id",
    "created_at",
    "product_name",
    "workspace_name",
    "surface_name",
    "subject_ref",
    "contract_ref",
    "catalog_ref",
    "evidence_class",
    "claim_classification",
    "authority_state",
    "scientific_claim_ready",
    "raw_payloads_included",
    "research_recomputation_performed",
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
    "experiment_evidence",
    "lineage_nodes",
    "lineage_edges",
    "source_artifacts",
    "source_bindings",
    "failure_ledger",
    "blockers",
    "limitations",
    "state_summary",
)
EXPECTED_VISIT_BLOCK_RANGES = {
    "coda": [42, 47],
    "final_readout": [48, 48],
    "loop_core": [6, 41],
    "prelude": [0, 5],
}
EXPECTED_PACKAGE_ROLES = {
    "html": "index.html",
    "read_model": READ_MODEL_FILE_NAME,
    "validation": "validation.json",
}
EXPECTED_G4_CONTROL_KEYS = (
    "same_cell_source_persistence",
    "inkling2_training_mean",
    "flat_feature_ablation",
    "target_permutation_null",
    "coupled_family_block_permutation_B1000_seed_73021",
)
EXPECTED_G5_CONTROL_KEYS = (
    "same_cell_source_persistence",
    "inkling2_training_mean",
    "flat_feature_ablation",
    "coupled_family_block_permutation_B1000_seed_73021",
)
RUNTIME_EVIDENCE_CLASS_CAPTURE_SCHEDULE = (
    "INKLING2_AGGREGATE_ONLY_V2_CAPTURE_SCHEDULE"
)
RUNTIME_EVIDENCE_CLASS_EXPERIMENT_SCHEDULE = (
    "E2_EXACT_ROSTER_CONFIRMATORY_RESULT"
)
RUNTIME_EVIDENCE_CLASS_PACKAGE = "INKLING2_AGGREGATE_ONLY_V2_PACKAGE"

DIGEST_RE = re.compile(r"^[0-9a-f]{64}$")

REQUIRED_HTML_TEXT = (
    "Inkling Model Atlas",
    "Neural Atlas",
    "Inkling-2-Mini",
    "View only",
    "No live model session",
    "No execution authority",
    "No research recomputation",
    "Table equivalent",
    "Not measured",
)
PROHIBITED_HTML_SUBSTRINGS = (
    "http://",
    "https://",
    "fetch(",
    "xmlhttprequest",
    "<iframe",
    "<object",
    "<embed",
    "discovered mechanism",
    "proves true topology",
    "is a causal transition",
    "production ready",
    "steering safe",
    "validated sno",
)


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------


def _dict_list(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, dict)]


def _string_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, str) and item]


def _missing_fields(payload: dict[str, Any], required: Iterable[str]) -> list[str]:
    return sorted(field for field in required if field not in payload)


def _duplicates(values: Iterable[str]) -> list[str]:
    return sorted(value for value, count in Counter(values).items() if count > 1)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_digest(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _is_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _prohibited_key_paths(
    value: Any, *, prohibited_keys: set[str], path: str = "$"
) -> list[str]:
    found: list[str] = []
    if isinstance(value, dict):
        for key, item in value.items():
            next_path = f"{path}.{key}"
            if str(key).lower() in prohibited_keys:
                found.append(next_path)
            found.extend(
                _prohibited_key_paths(
                    item, prohibited_keys=prohibited_keys, path=next_path
                )
            )
    elif isinstance(value, list):
        for index, item in enumerate(value):
            found.extend(
                _prohibited_key_paths(
                    item, prohibited_keys=prohibited_keys, path=f"{path}[{index}]"
                )
            )
    return found


def _check_fixed(
    container: dict[str, Any],
    field: str,
    expected: Any,
    errors: list[str],
    *,
    prefix: str = "",
) -> None:
    value = container.get(field)
    if isinstance(expected, bool):
        if value is not expected:
            errors.append(f"invalid_contract_field:{prefix}{field}")
    elif isinstance(expected, list):
        if value != expected:
            errors.append(f"invalid_contract_field:{prefix}{field}")
    elif value != expected:
        errors.append(f"invalid_contract_field:{prefix}{field}")


# ---------------------------------------------------------------------------
# 1. Contract validation
# ---------------------------------------------------------------------------


def validate_inkling2_model_atlas_contract(contract: dict[str, Any]) -> dict[str, Any]:
    """Fail-closed validation of the frozen Inkling2 model-atlas contract."""
    if not isinstance(contract, dict):
        return {
            "schema_version": CONTRACT_VALIDATION_SCHEMA_VERSION,
            "valid": False,
            "errors": ["contract_not_object"],
            "contract_id": None,
            "canonical_sha256": None,
            "scientific_claim_ready": False,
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
        "catalog_id": CATALOG_ID,
        "catalog_schema_version": CATALOG_SCHEMA_VERSION,
        "catalog_canonical_sha256": CATALOG_CANONICAL_SHA256,
        "authority_state": "VIEW_ONLY",
        "scientific_claim_ready": False,
        "raw_payloads_included": False,
        "research_recomputation_allowed": False,
        "live_model_connection_authorized": False,
        "model_load_authorized": False,
        "expected_captured_visit_count": EXPECTED_CAPTURED_VISIT_COUNT,
        "expected_not_measured_visit_count": EXPECTED_NOT_MEASURED_VISIT_COUNT,
        "capture_authorization_flag": CAPTURE_AUTHORIZATION_FLAG,
        "capture_protocol_id": CAPTURE_PROTOCOL_ID,
        "capture_protocol_path": str(CAPTURE_PROTOCOL_PATH),
        "identical_prelude_visit_indices": list(IDENTICAL_PRELUDE_VISIT_INDICES),
        "duplicate_loop_start_visits": list(DUPLICATE_LOOP_START_VISITS),
        "global_attention_layer_ids": list(GLOBAL_ATTENTION_LAYER_IDS),
        "sliding_window_layer_ids": list(SLIDING_WINDOW_LAYER_IDS),
        "attention_res_blocks": [list(block) for block in ATTENTION_RES_BLOCKS],
        "visit_block_ranges": dict(EXPECTED_VISIT_BLOCK_RANGES),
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
                int(item["size_bytes"]) for item in observer.FROZEN_MODEL_FILES.values()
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

    # Aggregate package binding.
    binding = contract.get("aggregate_package_binding")
    if not isinstance(binding, dict):
        errors.append("missing_contract_field:aggregate_package_binding")
    else:
        expected_binding = {
            "package_id": EXPECTED_PACKAGE_ID,
            "one_shot_run_id": EXPECTED_ONE_SHOT_RUN_ID,
            "protocol_id": EXPECTED_PROTOCOL_ID,
            "protocol_canonical_sha256": EXPECTED_PROTOCOL_CANONICAL_SHA256,
            "protocol_file_sha256": EXPECTED_PROTOCOL_FILE_SHA256,
            "experiment_set_contract_id": EXPECTED_EXPERIMENT_SET_CONTRACT_ID,
            "experiment_set_contract_canonical_sha256": (
                EXPECTED_EXPERIMENT_SET_CONTRACT_CANONICAL_SHA256
            ),
            "role_counts": dict(ROLE_COUNTS),
            "capture_visit_indices": list(CAPTURE_VISIT_INDICES),
            "authorization_consumed": True,
            "replication_opened": False,
            "retry_under_same_protocol_authorized": False,
            "evidence_stage": "E2",
            "evidence_maturity": "EXPLORATORY_MODEL",
            "opened_group_count": 26,
            "sealed_replication_group_count": 4,
            "sealed_replication_family": "letters",
        }
        for field, expected in expected_binding.items():
            _check_fixed(
                binding,
                field,
                expected,
                errors,
                prefix="aggregate_package_binding.",
            )
        file_bindings = binding.get("package_file_bindings")
        if not isinstance(file_bindings, dict) or set(file_bindings) != set(
            AGGREGATE_PACKAGE_ROLES
        ):
            errors.append("invalid_aggregate_package_file_bindings")
        else:
            for role, name in AGGREGATE_PACKAGE_ROLES.items():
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

    # Allow-lists and enumerations.
    allowed_checks = {
        "allowed_capture_interface_states": [CAPTURE_INTERFACE_STATE],
        "allowed_g5_classifications": list(EXPECTED_G5_CLASSIFICATIONS),
        "allowed_gate_outcomes": list(EXPECTED_GATE_OUTCOMES),
        "allowed_module_family_ids": list(MODULE_FAMILY_IDS),
        "allowed_visit_evidence_states": list(EXPECTED_VISIT_EVIDENCE_STATES),
    }
    for field, expected in allowed_checks.items():
        values = contract.get(field)
        if values != expected:
            errors.append(f"invalid_contract_field:{field}")

    # Package file set and roles.
    if contract.get("package_file_set") != list(PACKAGE_FILE_SET):
        errors.append("invalid_contract_field:package_file_set")
    if contract.get("package_roles") != dict(EXPECTED_PACKAGE_ROLES):
        errors.append("invalid_contract_field:package_roles")
    if contract.get("aggregate_package_file_names") != list(
        AGGREGATE_PACKAGE_ROLES.values()
    ):
        errors.append("invalid_contract_field:aggregate_package_file_names")
    if contract.get("aggregate_package_roles") != dict(AGGREGATE_PACKAGE_ROLES):
        errors.append("invalid_contract_field:aggregate_package_roles")

    # Required field lists.
    required_lists = {
        "required_layer_fields": list(EXPECTED_LAYER_FIELDS),
        "required_visit_fields": list(EXPECTED_VISIT_FIELDS),
        "required_observer_frame_fields": list(EXPECTED_OBSERVER_FRAME_FIELDS),
        "required_source_binding_fields": list(EXPECTED_SOURCE_BINDING_FIELDS),
        "required_top_level_fields": list(EXPECTED_TOP_LEVEL_FIELDS),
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
        or not set(PROHIBITED_KEYS) <= set(prohibited_keys)
    ):
        errors.append("invalid_contract_field:prohibited_keys")
    prohibited_claims = contract.get("prohibited_claims")
    if (
        not isinstance(prohibited_claims, list)
        or not all(isinstance(item, str) and item for item in prohibited_claims)
        or len(prohibited_claims) != len(set(prohibited_claims))
        or not set(EXPECTED_PROHIBITED_CLAIMS) <= set(prohibited_claims)
    ):
        errors.append("invalid_contract_field:prohibited_claims")
    claims_not_supported = contract.get("claims_not_supported")
    if (
        not isinstance(claims_not_supported, list)
        or not claims_not_supported
        or not all(isinstance(item, str) and item for item in claims_not_supported)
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
            or not all(isinstance(item, str) and item for item in allowed_permissions)
            or not set(EXPECTED_RENDERER_ALLOWED) <= set(allowed_permissions)
        ):
            errors.append("invalid_contract_field:renderer_permissions.allowed")
        if (
            not isinstance(forbidden_permissions, list)
            or not all(isinstance(item, str) and item for item in forbidden_permissions)
            or not set(EXPECTED_RENDERER_FORBIDDEN) <= set(forbidden_permissions)
        ):
            errors.append("invalid_contract_field:renderer_permissions.forbidden")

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
        "scientific_claim_ready": False,
    }


# ---------------------------------------------------------------------------
# 2. Aggregate package ingestion
# ---------------------------------------------------------------------------


def _require_dict(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object")
    return value


def _require_number(value: Any, label: str) -> float:
    if not _is_number(value):
        raise ValueError(f"{label} must be a finite number")
    return float(value)


def _validate_vector_entry(
    entry: Any, *, label: str, capture_visits: list[int]
) -> None:
    vectors = _require_dict(entry, label)
    final = _require_dict(vectors.get("final"), f"{label}.final")
    expected_keys = {str(visit) for visit in capture_visits}
    if set(final) != expected_keys:
        raise ValueError(f"{label}.final keys must match the capture visits")
    for key, vector in final.items():
        if (
            not isinstance(vector, list)
            or len(vector) != len(observer.FORMAL_V1_METRIC_NAMES)
            or not all(_is_number(item) for item in vector)
        ):
            raise ValueError(
                f"{label}.final[{key}] must be a finite "
                f"{len(observer.FORMAL_V1_METRIC_NAMES)}-number vector"
            )


def validate_inkling2_aggregate_package(
    package_dir: Path, *, contract: dict[str, Any]
) -> dict[str, Any]:
    """Read and validate the existing v2 aggregate-only six-file package.

    This validates file bindings, schema envelopes, and cross-file
    consistency only. It does not recompute G4/G5 analysis and does not
    access a model.
    """
    contract_validation = validate_inkling2_model_atlas_contract(contract)
    if not contract_validation["valid"]:
        raise ValueError(
            f"invalid Inkling2 model atlas contract: {contract_validation['errors']}"
        )
    binding = contract.get("aggregate_package_binding")
    if not isinstance(binding, dict):
        raise ValueError("contract aggregate_package_binding is missing")

    root = Path(package_dir).expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"Inkling2 aggregate package directory missing: {root}")
    if any(path.is_symlink() for path in root.rglob("*")):
        raise ValueError("Inkling2 aggregate package contains symlinks")
    entries = list(root.iterdir())
    if any(not path.is_file() for path in entries):
        raise ValueError("Inkling2 aggregate package contains non-file entries")
    observed_names = {path.name for path in entries}
    expected_names = set(AGGREGATE_PACKAGE_ROLES.values())
    if observed_names != expected_names:
        raise ValueError("Inkling2 aggregate package file set is not exact")

    file_bindings = binding.get("package_file_bindings")
    if not isinstance(file_bindings, dict):
        raise ValueError("contract package_file_bindings is missing")

    observed_files: dict[str, dict[str, Any]] = {}
    for role, name in AGGREGATE_PACKAGE_ROLES.items():
        path = root / name
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Inkling2 aggregate package file is unsafe: {role}")
        sha256 = _file_sha256(path)
        size_bytes = path.stat().st_size
        frozen = file_bindings.get(role)
        if not isinstance(frozen, dict):
            raise ValueError(
                f"Inkling2 aggregate package contract binding missing: {role}"
            )
        if (
            frozen.get("path") != name
            or frozen.get("sha256") != sha256
            or frozen.get("size_bytes") != size_bytes
        ):
            raise ValueError(
                f"Inkling2 aggregate package file binding mismatch: {role}"
            )
        observed_files[role] = {
            "path": str(path),
            "sha256": sha256,
            "size_bytes": size_bytes,
        }

    plan = load_json_object(root / AGGREGATE_PACKAGE_ROLES["plan"])
    g4_result = load_json_object(root / AGGREGATE_PACKAGE_ROLES["g4_result"])
    g5_result = load_json_object(root / AGGREGATE_PACKAGE_ROLES["g5_result"])
    summary = load_json_object(root / AGGREGATE_PACKAGE_ROLES["summary"])
    manifest = load_json_object(root / AGGREGATE_PACKAGE_ROLES["manifest"])
    group_rows = [
        json.loads(line)
        for line in (root / AGGREGATE_PACKAGE_ROLES["group_metric_vectors"])
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]

    # Manifest validation.
    if manifest.get("schema_version") != EXPECTED_PACKAGE_MANIFEST_SCHEMA_VERSION:
        raise ValueError("Inkling2 aggregate package manifest schema drifted")
    for field, expected in (
        ("package_id", binding.get("package_id")),
        ("one_shot_run_id", binding.get("one_shot_run_id")),
        ("protocol_id", binding.get("protocol_id")),
        (
            "protocol_canonical_sha256",
            binding.get("protocol_canonical_sha256"),
        ),
        (
            "experiment_set_contract_id",
            binding.get("experiment_set_contract_id"),
        ),
    ):
        if not isinstance(expected, str) or not expected:
            raise ValueError(f"contract aggregate binding missing: {field}")
        if manifest.get(field) != expected:
            raise ValueError(f"Inkling2 aggregate package manifest mismatch: {field}")
    for field, expected in (
        ("complete", True),
        ("atomic_publish", True),
        ("manifest_written_last", True),
        ("authorization_consumed", True),
        ("replication_opened", False),
        ("retry_under_same_protocol_authorized", False),
        ("record_count", 26),
        ("cell_count", 9),
    ):
        value = manifest.get(field)
        if isinstance(expected, bool):
            if value is not expected:
                raise ValueError(
                    f"Inkling2 aggregate package manifest boundary: {field}"
                )
        elif not _is_int(value) or value != expected:
            raise ValueError(
                f"Inkling2 aggregate package manifest boundary: {field}"
            )

    manifest_artifacts = manifest.get("artifacts")
    if not isinstance(manifest_artifacts, dict):
        raise ValueError("Inkling2 aggregate package manifest artifacts missing")
    expected_artifact_roles = set(AGGREGATE_PACKAGE_ROLES) - {"manifest"}
    if set(manifest_artifacts) != expected_artifact_roles:
        raise ValueError("Inkling2 aggregate package manifest artifact roles drifted")
    for role in sorted(expected_artifact_roles):
        entry = manifest_artifacts.get(role)
        if not isinstance(entry, dict):
            raise ValueError(f"Inkling2 aggregate package manifest artifact invalid: {role}")
        observed_name = Path(observed_files[role]["path"]).name
        if (
            entry.get("path") != observed_name
            or entry.get("sha256") != observed_files[role]["sha256"]
            or entry.get("size_bytes") != observed_files[role]["size_bytes"]
        ):
            raise ValueError(
                f"Inkling2 aggregate package manifest artifact mismatch: {role}"
            )

    # Plan validation.
    if plan.get("schema_version") != PLAN_SCHEMA_VERSION:
        raise ValueError("Inkling2 aggregate package plan schema drifted")
    if plan.get("model_id") != observer.MODEL_ID:
        raise ValueError("Inkling2 aggregate package plan model_id drifted")
    capture_visits = list(CAPTURE_VISIT_INDICES)
    if plan.get("capture_visits") != capture_visits:
        raise ValueError("Inkling2 aggregate package plan capture_visits drifted")
    timings = _require_dict(plan.get("timings"), "plan.timings")
    if timings.get("prompt_count") != 741:
        raise ValueError("Inkling2 aggregate package plan prompt_count drifted")
    if timings.get("active_token_count") != 12771:
        raise ValueError("Inkling2 aggregate package plan active_token_count drifted")
    determinism = _require_dict(
        plan.get("determinism_check"), "plan.determinism_check"
    )
    if (
        determinism.get("passed") is not True
        or determinism.get("max_absolute_difference") != 0.0
        or isinstance(determinism.get("max_absolute_difference"), bool)
    ):
        raise ValueError("Inkling2 aggregate package plan determinism check failed")
    for field in (
        "raw_payloads_persisted",
        "prompt_text_persisted",
        "hidden_states_persisted",
        "logits_persisted",
    ):
        if plan.get(field) is not False:
            raise ValueError(f"Inkling2 aggregate package plan boundary: {field}")
    for field in ("host", "python", "platform"):
        if not isinstance(plan.get(field), str) or not plan.get(field):
            raise ValueError(f"Inkling2 aggregate package plan missing: {field}")
    if (
        plan.get("experiment_set_contract_canonical_sha256")
        != binding.get("experiment_set_contract_canonical_sha256")
    ):
        raise ValueError(
            "Inkling2 aggregate package plan experiment-set binding drifted"
        )
    if (
        plan.get("protocol_canonical_sha256")
        != binding.get("protocol_canonical_sha256")
    ):
        raise ValueError("Inkling2 aggregate package plan protocol binding drifted")
    if plan.get("protocol_id") != binding.get("protocol_id"):
        raise ValueError("Inkling2 aggregate package plan protocol id drifted")
    if plan.get("protocol_file_sha256") != binding.get("protocol_file_sha256"):
        raise ValueError("Inkling2 aggregate package plan protocol file drift")
    plan_cells = _dict_list(plan.get("cells"))
    if len(plan_cells) != 9:
        raise ValueError("Inkling2 aggregate package plan cell count drifted")
    plan_cell_ids = [str(cell.get("cell_id")) for cell in plan_cells]
    if len(set(plan_cell_ids)) != len(plan_cell_ids):
        raise ValueError("Inkling2 aggregate package plan cell ids duplicate")

    # Group metric vector rows.
    if len(group_rows) != 26:
        raise ValueError("Inkling2 aggregate package group row count drifted")
    group_ids: list[str] = []
    role_counter: Counter[str] = Counter()
    for index, row in enumerate(group_rows):
        if not isinstance(row, dict):
            raise ValueError(f"Inkling2 group row {index} is not a JSON object")
        if row.get("schema_version") != GROUP_VECTORS_SCHEMA_VERSION:
            raise ValueError(f"Inkling2 group row {index} schema drifted")
        group_id = row.get("group_id")
        if not isinstance(group_id, str) or not group_id:
            raise ValueError(f"Inkling2 group row {index} missing group_id")
        group_ids.append(group_id)
        role = row.get("role")
        if not isinstance(role, str) or role not in ROLE_COUNTS:
            raise ValueError(f"Inkling2 group row {index} role invalid")
        role_counter[role] += 1
        if not isinstance(row.get("is_negative_control"), bool):
            raise ValueError(
                f"Inkling2 group row {index} is_negative_control must be boolean"
            )
        for field in ("prompt_set_id",):
            if not isinstance(row.get(field), str) or not row.get(field):
                raise ValueError(f"Inkling2 group row {index} missing {field}")
        for field in (
            "prompt_count",
            "unit_count",
            "active_token_count",
            "pair_count",
        ):
            if not _is_int(row.get(field)):
                raise ValueError(f"Inkling2 group row {index} missing {field}")
        _validate_vector_entry(
            row.get("vectors"),
            label=f"group_row[{index}].vectors",
            capture_visits=capture_visits,
        )
        scale_fit = _require_dict(row.get("scale_fit"), f"group_row[{index}].scale_fit")
        scale_final = _require_dict(
            scale_fit.get("final"), f"group_row[{index}].scale_fit.final"
        )
        if set(scale_final) != {str(visit) for visit in capture_visits}:
            raise ValueError(
                f"Inkling2 group row {index} scale_fit.final keys drifted"
            )
        for key, value in scale_final.items():
            _require_number(value, f"group_row[{index}].scale_fit.final[{key}]")
    if len(set(group_ids)) != len(group_ids):
        raise ValueError("Inkling2 aggregate package group ids are not unique")
    if dict(role_counter) != ROLE_COUNTS:
        raise ValueError("Inkling2 aggregate package role counts drifted")

    # G4 nominal result.
    if g4_result.get("schema_version") != G4_RESULT_SCHEMA_VERSION:
        raise ValueError("Inkling2 G4 result schema drifted")
    if g4_result.get("metric_names") != list(observer.FORMAL_V1_METRIC_NAMES):
        raise ValueError("Inkling2 G4 result metric names drifted")
    for field in (
        "predictive_pass",
        "within_tolerance_pass",
        "coupled_family_permutation_pass",
        "confirmatory_pass",
    ):
        if g4_result.get(field) is not True:
            raise ValueError(f"Inkling2 G4 result attribute not true: {field}")
    if g4_result.get("tolerance") != 0.5:
        raise ValueError("Inkling2 G4 result tolerance drifted")
    if g4_result.get("required_groups_within_tolerance") != 4:
        raise ValueError("Inkling2 G4 required group count drifted")
    if g4_result.get("groups_within_tolerance") != 4:
        raise ValueError("Inkling2 G4 group count drifted")
    candidate = _require_dict(g4_result.get("candidate"), "g4.candidate")
    candidate_evaluation = _require_dict(
        candidate.get("evaluation"), "g4.candidate.evaluation"
    )
    _require_number(
        candidate_evaluation.get("macro_error"), "g4.candidate.evaluation.macro_error"
    )
    _require_number(
        candidate_evaluation.get("max_group_error"),
        "g4.candidate.evaluation.max_group_error",
    )
    _require_number(
        candidate.get("selected_penalty"), "g4.candidate.selected_penalty"
    )
    _require_number(
        g4_result.get("structured_subgroup_macro_error"),
        "g4.structured_subgroup_macro_error",
    )
    _require_number(
        g4_result.get("control_subgroup_macro_error"),
        "g4.control_subgroup_macro_error",
    )
    g4_controls = _require_dict(g4_result.get("controls"), "g4.controls")
    for control_key in EXPECTED_G4_CONTROL_KEYS:
        if control_key not in g4_controls:
            raise ValueError(f"Inkling2 G4 result missing control: {control_key}")
    _require_number(
        _require_dict(
            g4_controls.get("same_cell_source_persistence"),
            "g4.controls.same_cell_source_persistence",
        ).get("macro_error"),
        "g4.controls.same_cell_source_persistence.macro_error",
    )
    _require_number(
        _require_dict(
            g4_controls.get("inkling2_training_mean"),
            "g4.controls.inkling2_training_mean",
        ).get("macro_error"),
        "g4.controls.inkling2_training_mean.macro_error",
    )
    _require_number(
        _require_dict(
            _require_dict(
                g4_controls.get("flat_feature_ablation"),
                "g4.controls.flat_feature_ablation",
            ).get("evaluation"),
            "g4.controls.flat_feature_ablation.evaluation",
        ).get("macro_error"),
        "g4.controls.flat_feature_ablation.evaluation.macro_error",
    )
    _require_number(
        _require_dict(
            g4_controls.get("target_permutation_null"),
            "g4.controls.target_permutation_null",
        ).get("empirical_p_value"),
        "g4.controls.target_permutation_null.empirical_p_value",
    )
    _require_number(
        _require_dict(
            g4_controls.get("coupled_family_block_permutation_B1000_seed_73021"),
            "g4.controls.coupled_family_block_permutation_B1000_seed_73021",
        ).get("empirical_p_value"),
        "g4.controls.coupled_family_block_permutation_B1000_seed_73021.empirical_p_value",
    )

    # G5 localization result.
    if g5_result.get("schema_version") != G5_RESULT_SCHEMA_VERSION:
        raise ValueError("Inkling2 G5 result schema drifted")
    cell_results = _dict_list(g5_result.get("cell_results"))
    if len(cell_results) != 9:
        raise ValueError("Inkling2 G5 result cell_results length drifted")
    for field, expected in (
        ("cell_count", 9),
        ("every_cell_reported", True),
        ("candidate_final_token_cell_count", 9),
        ("scientific_candidate_found", True),
        ("replication_opened", False),
    ):
        value = g5_result.get(field)
        if isinstance(expected, bool):
            if value is not expected:
                raise ValueError(f"Inkling2 G5 result boundary: {field}")
        elif not _is_int(value) or value != expected:
            raise ValueError(f"Inkling2 G5 result boundary: {field}")
    allowed_classifications = set(EXPECTED_G5_CLASSIFICATIONS)
    for index, row in enumerate(cell_results):
        cell_id = row.get("cell_id")
        if not isinstance(cell_id, str) or cell_id not in plan_cell_ids:
            raise ValueError(f"Inkling2 G5 cell {index} cell_id not in plan")
        if row.get("classification") not in allowed_classifications:
            raise ValueError(f"Inkling2 G5 cell {index} classification invalid")
        if not _is_int(row.get("source_visit")) or not _is_int(row.get("target_visit")):
            raise ValueError(f"Inkling2 G5 cell {index} visit reference invalid")
        for field in (
            "axis_id",
            "source_token_position",
            "target_token_position",
        ):
            if not isinstance(row.get(field), str) or not row.get(field):
                raise ValueError(f"Inkling2 G5 cell {index} missing {field}")
        candidate_error = _require_dict(
            row.get("candidate_error"), f"g5.cell_results[{index}].candidate_error"
        )
        _require_number(
            candidate_error.get("macro_error"),
            f"g5.cell_results[{index}].candidate_error.macro_error",
        )
        _require_number(
            candidate_error.get("max_group_error"),
            f"g5.cell_results[{index}].candidate_error.max_group_error",
        )
        controls = _require_dict(
            row.get("controls"), f"g5.cell_results[{index}].controls"
        )
        for control_key in EXPECTED_G5_CONTROL_KEYS:
            control_entry = controls.get(control_key)
            if not isinstance(control_entry, dict):
                raise ValueError(
                    f"Inkling2 G5 cell {index} missing control: {control_key}"
                )
            _require_number(
                control_entry.get("macro_error"),
                f"g5.cell_results[{index}].controls.{control_key}.macro_error",
            )
        cost = _require_dict(row.get("cost"), f"g5.cell_results[{index}].cost")
        _require_number(
            cost.get("shortcut_gain"), f"g5.cell_results[{index}].cost.shortcut_gain"
        )
        if not isinstance(cost.get("measured_operational_savings"), bool):
            raise ValueError(
                f"Inkling2 G5 cell {index} cost.measured_operational_savings invalid"
            )
        for field in (
            "groups_within_tolerance",
            "required_groups_within_tolerance",
        ):
            if not _is_int(row.get(field)):
                raise ValueError(f"Inkling2 G5 cell {index} missing {field}")
        _require_number(
            row.get("tolerance"), f"g5.cell_results[{index}].tolerance"
        )
        for field in (
            "atlas_scope_expansion_eligible",
            "predictive_gate_passed",
            "cost_gate_passed",
            "candidate_better_than_all_controls",
        ):
            if not isinstance(row.get(field), bool):
                raise ValueError(
                    f"Inkling2 G5 cell {index} {field} must be boolean"
                )

    # Summary validation.
    if summary.get("schema_version") != EXPECTED_SUMMARY_SCHEMA_VERSION:
        raise ValueError("Inkling2 aggregate package summary schema drifted")
    if summary.get("package_id") != manifest.get("package_id"):
        raise ValueError("Inkling2 aggregate package summary package_id drifted")
    for field in (
        "replication_opened",
        "retry_under_same_protocol_authorized",
    ):
        if summary.get(field) is not False:
            raise ValueError(f"Inkling2 aggregate package summary boundary: {field}")
    if summary.get("authorization_consumed") is not True:
        raise ValueError("Inkling2 aggregate package summary authorization drift")
    if summary.get("evidence_stage") != "E2":
        raise ValueError("Inkling2 aggregate package summary evidence_stage drifted")
    if summary.get("g4_primary_macro_error") != candidate_evaluation.get(
        "macro_error"
    ):
        raise ValueError("Inkling2 aggregate package summary G4 macro error drifted")
    if summary.get("g4_confirmatory_pass") != g4_result.get("confirmatory_pass"):
        raise ValueError("Inkling2 aggregate package summary G4 confirmatory drifted")
    if summary.get("g4_predictive_pass") != g4_result.get("predictive_pass"):
        raise ValueError("Inkling2 aggregate package summary G4 predictive drifted")
    if summary.get("candidate_final_token_cell_count") != 9:
        raise ValueError("Inkling2 aggregate package summary candidate cell drift")
    if summary.get("classification_counts") != {
        "candidate_fixed_map_neighbor": 9
    }:
        raise ValueError(
            "Inkling2 aggregate package summary classification counts drifted"
        )

    payloads = {
        "plan": plan,
        "group_rows": group_rows,
        "g4_result": g4_result,
        "g5_result": g5_result,
        "summary": summary,
        "manifest": manifest,
    }
    payload_by_role = {
        "plan": plan,
        "group_metric_vectors": group_rows,
        "g4_result": g4_result,
        "g5_result": g5_result,
        "summary": summary,
        "manifest": manifest,
    }
    files: dict[str, dict[str, Any]] = {}
    for role, entry in observed_files.items():
        files[role] = {
            "path": entry["path"],
            "sha256": entry["sha256"],
            "size_bytes": entry["size_bytes"],
            "canonical_sha256": _canonical_digest(payload_by_role[role]),
        }

    return {
        "schema_version": AGGREGATE_INGESTION_SCHEMA_VERSION,
        "valid": True,
        "package_dir": str(root),
        "package_id": manifest["package_id"],
        "one_shot_run_id": manifest["one_shot_run_id"],
        "protocol_id": manifest["protocol_id"],
        "protocol_canonical_sha256": manifest["protocol_canonical_sha256"],
        "experiment_set_contract_id": manifest["experiment_set_contract_id"],
        "experiment_set_contract_canonical_sha256": plan[
            "experiment_set_contract_canonical_sha256"
        ],
        "capture_visit_indices": capture_visits,
        "group_count": len(group_rows),
        "cell_count": len(cell_results),
        "research_recomputation_performed": False,
        "payloads": payloads,
        "files": files,
    }


# ---------------------------------------------------------------------------
# 3. Read model builder
# ---------------------------------------------------------------------------


def _aggregate_payloads(
    aggregate_package: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    payloads = aggregate_package.get("payloads")
    if not isinstance(payloads, dict):
        raise ValueError("aggregate package payloads are missing")
    plan = _require_dict(payloads.get("plan"), "aggregate.payloads.plan")
    group_rows = _dict_list(payloads.get("group_rows"))
    g4_result = _require_dict(
        payloads.get("g4_result"), "aggregate.payloads.g4_result"
    )
    g5_result = _require_dict(
        payloads.get("g5_result"), "aggregate.payloads.g5_result"
    )
    summary = _require_dict(payloads.get("summary"), "aggregate.payloads.summary")
    manifest = _require_dict(
        payloads.get("manifest"), "aggregate.payloads.manifest"
    )
    return plan, group_rows, g4_result, g5_result, summary, manifest


def build_inkling2_model_atlas_read_model(
    *,
    catalog: dict[str, Any],
    aggregate_package: dict[str, Any],
    contract: dict[str, Any],
    created_at: str,
) -> dict[str, Any]:
    """Build the metadata-only Inkling2 Model Atlas read model."""
    catalog_validation = validate_inkling2_model_catalog(catalog)
    if not catalog_validation["valid"]:
        raise ValueError(
            f"invalid Inkling2 model catalog: {catalog_validation['errors']}"
        )
    contract_validation = validate_inkling2_model_atlas_contract(contract)
    if not contract_validation["valid"]:
        raise ValueError(
            f"invalid Inkling2 model atlas contract: {contract_validation['errors']}"
        )
    if not isinstance(aggregate_package, dict) or aggregate_package.get(
        "valid"
    ) is not True:
        raise ValueError("Inkling2 aggregate package is not valid")
    if not isinstance(created_at, str) or not created_at:
        raise ValueError("created_at must be a nonempty string")

    plan, group_rows, g4_result, g5_result, summary, manifest = _aggregate_payloads(
        aggregate_package
    )
    captured_visits = [int(item) for item in aggregate_package.get(
        "capture_visit_indices", plan.get("capture_visits", [])
    )]
    if captured_visits != list(CAPTURE_VISIT_INDICES):
        raise ValueError("aggregate package capture visits drifted")
    captured_set = set(captured_visits)
    catalog_digest = canonical_json_sha256(catalog)
    contract_digest = canonical_json_sha256(contract)
    files = _require_dict(aggregate_package.get("files"), "aggregate.files")
    plan_digest = str(files["plan"]["canonical_sha256"])
    g4_digest = str(files["g4_result"]["canonical_sha256"])
    g5_digest = str(files["g5_result"]["canonical_sha256"])
    manifest_digest = str(files["manifest"]["canonical_sha256"])
    summary_digest = str(files["summary"]["canonical_sha256"])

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
        "connection_kind": "METADATA_ONLY_CHECKPOINT_IDENTITY",
        "model_id": observer.MODEL_ID,
        "host_alias": observer.EXPECTED_RUNTIME["host_alias"],
        "host_address": observer.EXPECTED_RUNTIME["address"],
        "hardware": observer.EXPECTED_RUNTIME["hardware"],
        "checkpoint_directory_outside_git": observer.MODEL_DIRECTORY_OUTSIDE_GIT,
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
        measured = [
            int(v) for v in layer["visit_indices"] if int(v) in captured_set
        ]
        derived["measured_visit_indices"] = measured
        derived["evidence_state"] = (
            "MEASURED_AGGREGATE_PRESENT" if measured else "NOT_MEASURED"
        )
        derived["source_binding_id"] = f"binding_layer_{layer_index:02d}"
        layers.append(derived)

    visits: list[dict[str, Any]] = []
    for visit in catalog["visits"]:
        visit_index = int(visit["visit_index"])
        captured = visit_index in captured_set
        derived = dict(visit)
        derived["evidence_state"] = (
            "MEASURED_AGGREGATE_PRESENT" if captured else "NOT_MEASURED"
        )
        derived["captured_in_aggregate_package"] = captured
        derived["captured_group_count"] = len(group_rows) if captured else None
        derived["source_binding_id"] = f"binding_visit_{visit_index:02d}"
        visits.append(derived)

    not_measured_visits = sorted(
        index for index in range(observer.VISIT_COUNT + 1) if index not in captured_set
    )
    visit_coverage = {
        "total_visit_state_count": observer.VISIT_COUNT + 1,
        "captured_visit_indices": list(captured_visits),
        "captured_count": len(captured_visits),
        "not_measured_visit_indices": not_measured_visits,
        "not_measured_count": len(not_measured_visits),
        "identical_prelude_visit_indices": list(IDENTICAL_PRELUDE_VISIT_INDICES),
        "captured_visit_count_includes_final_readout": True,
    }

    sorted_group_rows = sorted(group_rows, key=lambda row: str(row["group_id"]))
    visits_by_index = {int(visit["visit_index"]): visit for visit in visits}
    captured_visit_vectors: list[dict[str, Any]] = []
    for visit_index in sorted(captured_visits):
        visit = visits_by_index[visit_index]
        group_vectors = [
            {
                "group_id": str(row["group_id"]),
                "prompt_set_id": str(row["prompt_set_id"]),
                "role": str(row["role"]),
                "is_negative_control": bool(row["is_negative_control"]),
                "vector": list(row["vectors"]["final"][str(visit_index)]),
            }
            for row in sorted_group_rows
        ]
        captured_visit_vectors.append(
            {
                "visit_index": visit_index,
                "layer_index": visit["layer_index"],
                "loop_pass": visit["loop_pass"],
                "block": visit["block"],
                "group_count": len(group_vectors),
                "metric_names": list(observer.FORMAL_V1_METRIC_NAMES),
                "group_vectors": group_vectors,
                "source_binding_id": f"binding_visit_{visit_index:02d}",
            }
        )

    plan_cells_by_id = {
        str(cell.get("cell_id")): cell for cell in _dict_list(plan.get("cells"))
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
                        row["controls"]["same_cell_source_persistence"]["macro_error"]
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
        "experiment_set_contract_id": str(manifest["experiment_set_contract_id"]),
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
    }

    lineage_nodes = [
        {
            "artifact_id": EXPECTED_EXPERIMENT_SET_CONTRACT_ID,
            "artifact_kind": "EXPERIMENT_SET_CONTRACT",
            "label": "Frozen Inkling-2-Mini experiment-set contract",
            "schema_version": EXPECTED_EXPERIMENT_SET_CONTRACT_SCHEMA_VERSION,
            "canonical_sha256": (
                EXPECTED_EXPERIMENT_SET_CONTRACT_CANONICAL_SHA256
            ),
            "artifact_validity": "VALID",
            "gate_outcome": "NOT_RUN",
            "evidence_maturity": "CONTRACT",
            "authority_state": "VIEW_ONLY",
            "evidence_class": EXPECTED_EXPERIMENT_SET_CONTRACT_EVIDENCE_CLASS,
            "claim_classification": (
                EXPECTED_EXPERIMENT_SET_CONTRACT_CLAIM_CLASSIFICATION
            ),
        },
        {
            "artifact_id": EXPECTED_PROTOCOL_ID,
            "artifact_kind": "EXECUTION_PROTOCOL",
            "label": "Frozen Inkling-2-Mini v2 execution protocol",
            "schema_version": EXPECTED_PROTOCOL_SCHEMA_VERSION,
            "canonical_sha256": EXPECTED_PROTOCOL_CANONICAL_SHA256,
            "artifact_validity": "VALID",
            "gate_outcome": "NOT_RUN",
            "evidence_maturity": "CONTRACT",
            "authority_state": "VIEW_ONLY",
            "evidence_class": EXPECTED_PROTOCOL_EVIDENCE_CLASS,
            "claim_classification": EXPECTED_PROTOCOL_CLAIM_CLASSIFICATION,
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
    ]
    lineage_edges = [
        {
            "from_artifact_id": EXPECTED_EXPERIMENT_SET_CONTRACT_ID,
            "to_artifact_id": EXPECTED_PROTOCOL_ID,
            "relation": "BINDS",
        },
        {
            "from_artifact_id": EXPECTED_PROTOCOL_ID,
            "to_artifact_id": str(manifest["package_id"]),
            "relation": "GENERATES",
        },
        {
            "from_artifact_id": str(catalog["catalog_id"]),
            "to_artifact_id": str(manifest["package_id"]),
            "relation": "VALIDATES",
        },
        {
            "from_artifact_id": EXPECTED_EXPERIMENT_SET_CONTRACT_ID,
            "to_artifact_id": str(catalog["catalog_id"]),
            "relation": "BINDS",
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
        if visit["captured_in_aggregate_package"] is True:
            bind(
                binding_id=f"binding_visit_{visit_index:02d}",
                artifact_id="inkling2_plan",
                digest=plan_digest,
                pointer="/capture_visits",
                evidence_class=RUNTIME_EVIDENCE_CLASS_CAPTURE_SCHEDULE,
                claim_classification=str(summary["claim_classification"]),
                rendered_fields=[
                    "visit_index",
                    "layer_index",
                    "loop_pass",
                    "block",
                    "attention_kind",
                    "evidence_state",
                    "captured_group_count",
                ],
            )
        else:
            bind(
                binding_id=f"binding_visit_{visit_index:02d}",
                artifact_id=str(catalog["catalog_id"]),
                digest=catalog_digest,
                pointer=f"/visits/{visit_index}",
                evidence_class=str(catalog["evidence_class"]),
                claim_classification=str(catalog["claim_classification"]),
                rendered_fields=[
                    "visit_index",
                    "layer_index",
                    "loop_pass",
                    "block",
                    "attention_kind",
                    "evidence_state",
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
                f"overall but this subgroup remains above tolerance and is preserved."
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
                "The Inkling-2-Mini v1 and v2 one-shots are consumed; no retry, refit, or "
                "regeneration under the same protocol is authorized."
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
                "The four sealed letters-family replication groups remain unopened; no "
                "replication or fresh-prompt generalization is established."
            ),
            "gate_outcome": "BLOCKED",
            "source_binding_id": "binding_aggregate_package",
            "blocking": True,
        },
        {
            "ledger_id": "ledger_live_capture_not_authorized",
            "kind": "AUTHORITY_BLOCK",
            "severity": "CRITICAL",
            "title": "Live full-model capture is not authorized",
            "detail": (
                f"Capture interface state is {CAPTURE_INTERFACE_STATE}; a future live capture "
                f"requires {CAPTURE_AUTHORIZATION_FLAG}. No live session is opened and no model "
                "is loaded."
            ),
            "gate_outcome": "BLOCKED",
            "source_binding_id": "binding_model_atlas_contract",
            "blocking": True,
        },
        {
            "ledger_id": "ledger_visits_not_measured",
            "kind": "MISSING_EVIDENCE",
            "severity": "HIGH",
            "title": "38 of 49 visit states are not measured",
            "detail": (
                f"{len(not_measured_visits)} of {observer.VISIT_COUNT + 1} visit states are unmeasured; "
                "no values are imputed and unmeasured visits are rendered as Not measured."
            ),
            "gate_outcome": "NOT_RUN",
            "source_binding_id": "binding_model_atlas_contract",
            "blocking": False,
        },
        {
            "ledger_id": "ledger_atlas_admission_not_established",
            "kind": "AUTHORITY_BLOCK",
            "severity": "HIGH",
            "title": "Atlas admission is not established",
            "detail": (
                "This metadata-only surface establishes no atlas admission, cross-model "
                "transfer, measured operational savings, or product readiness."
            ),
            "gate_outcome": "BLOCKED",
            "source_binding_id": "binding_aggregate_package",
            "blocking": True,
        },
    ]

    blockers = [
        "NO_RETRY_UNDER_CONSUMED_V1_OR_V2_PROTOCOL",
        "FOUR_LETTERS_REPLICATION_GROUPS_SEALED",
        "STRUCTURED_SUBGROUP_ABOVE_TOLERANCE",
        "VISITS_NOT_MEASURED_38_OF_49",
        "LIVE_FULL_MODEL_CAPTURE_NOT_AUTHORIZED",
        "ATLAS_ADMISSION_NOT_ESTABLISHED",
        "FRESH_PROMPT_GENERALIZATION_NOT_ESTABLISHED",
        "PRODUCT_READINESS_NOT_ESTABLISHED",
    ]

    limitations = [
        (
            "This surface is metadata-only: it does not establish latent geometry, "
            "mechanism, steering, resonance, measured operational savings, or product readiness."
        ),
        (
            "The experiment result is an exact finite-roster E2 result over 26 opened prompt "
            "groups only and supports no cross-model transfer, fresh-prompt generalization, "
            "replication, scaling, allometry, mechanism, resonance, measured operational "
            "savings, atlas admission, or product-readiness claim."
        ),
        (
            "38 of 49 visit states are unmeasured and are rendered as Not measured; no value "
            "is imputed, interpolated, or invented."
        ),
        (
            "Observed states are partial block sums entering each layer visit; visit 48 is the "
            "final-norm readout, not a layer visit."
        ),
        (
            "Visits 6, 18, and 30 are identical prelude states captured at loop start; visits "
            "18 and 30 are duplicate loop-start visits."
        ),
        (
            "The observer-ablation G5 cell uses the visit-24 penultimate token and is "
            "atlas-ineligible by design."
        ),
        (
            "The Inkling-2-Mini v1 and v2 one-shots are consumed and may not be retried, refit, "
            "or regenerated under the same protocol."
        ),
        (
            "No live model session is opened, no model is loaded, and no live capture is "
            f"authorized; the capture interface stays {CAPTURE_INTERFACE_STATE} until a "
            f"separate explicit {CAPTURE_AUTHORIZATION_FLAG} authorization."
        ),
        (
            "The four sealed letters-family replication groups remain sealed and unopened."
        ),
    ]

    state_summary = {
        "layer_count": len(layers),
        "visit_state_count": len(visits),
        "captured_visit_count": len(captured_visits),
        "not_measured_visit_count": len(not_measured_visits),
        "module_family_count": len(catalog["module_families"]),
        "global_component_count": len(catalog["global_components"]),
        "g4_gate_outcome": g4_gate_outcome,
        "g5_cell_count": len(g5_cells),
        "g5_candidate_cell_count": g5_result["candidate_final_token_cell_count"],
        "g5_classification_counts": dict(g5_result["classification_counts"]),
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
        "experiment_evidence": experiment_evidence,
        "lineage_nodes": lineage_nodes,
        "lineage_edges": lineage_edges,
        "source_artifacts": source_artifacts,
        "source_bindings": source_bindings,
        "failure_ledger": failure_ledger,
        "blockers": blockers,
        "limitations": limitations,
        "state_summary": state_summary,
    }


# ---------------------------------------------------------------------------
# 4. Read model validation
# ---------------------------------------------------------------------------


def _referenced_binding_ids(read_model: dict[str, Any]) -> list[str]:
    referenced: list[str] = []
    for layer in _dict_list(read_model.get("layers")):
        referenced.append(str(layer.get("source_binding_id")))
    for visit in _dict_list(read_model.get("visits")):
        referenced.append(str(visit.get("source_binding_id")))
    for item in _dict_list(read_model.get("captured_visit_vectors")):
        referenced.append(str(item.get("source_binding_id")))
    for entry in _dict_list(read_model.get("failure_ledger")):
        referenced.append(str(entry.get("source_binding_id")))
    evidence = read_model.get("experiment_evidence")
    if isinstance(evidence, dict):
        aggregate = evidence.get("aggregate_package")
        if isinstance(aggregate, dict):
            referenced.append(str(aggregate.get("source_binding_id")))
        g4_nominal = evidence.get("g4_nominal")
        if isinstance(g4_nominal, dict):
            referenced.append(str(g4_nominal.get("source_binding_id")))
        for cell in _dict_list(evidence.get("g5_cells")):
            referenced.append(str(cell.get("source_binding_id")))
    return referenced


def validate_inkling2_model_atlas_read_model(
    read_model: dict[str, Any],
    *,
    contract: dict[str, Any],
    catalog: dict[str, Any],
    aggregate_package: dict[str, Any],
) -> dict[str, Any]:
    """Fail-closed validation of the Inkling2 Model Atlas read model."""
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
            "source_binding_count": 0,
            "scientific_claim_ready": False,
            "authority_state": "VIEW_ONLY",
        }

    contract_validation = validate_inkling2_model_atlas_contract(contract)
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

    prohibited = set(_string_list(contract.get("prohibited_keys")))
    for path in _prohibited_key_paths(read_model, prohibited_keys=prohibited):
        errors.append(f"prohibited_raw_key:{path}")

    # Explicit ref/digest checks.
    contract_ref = read_model.get("contract_ref")
    if not isinstance(contract_ref, dict):
        errors.append("missing_contract_ref")
    else:
        if contract_ref.get("canonical_sha256") != canonical_json_sha256(contract):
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
        for field in _string_list(contract.get("required_observer_frame_fields")):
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

    # Explicit layer and visit checks.
    layers = read_model.get("layers")
    if not isinstance(layers, list) or len(layers) != observer.NUM_HIDDEN_LAYERS:
        errors.append("layer_count_mismatch")
        layer_list: list[dict[str, Any]] = []
    else:
        layer_list = _dict_list(layers)
    required_layer_fields = _string_list(contract.get("required_layer_fields"))
    for index, layer in enumerate(layer_list):
        for field in _missing_fields(layer, required_layer_fields):
            errors.append(f"missing_layer_field:{index}:{field}")
        if layer.get("layer_index") != index:
            errors.append(f"layer_index_mismatch:{index}")
    visits = read_model.get("visits")
    if not isinstance(visits, list) or len(visits) != observer.VISIT_COUNT + 1:
        errors.append("visit_state_count_mismatch")
        visit_list: list[dict[str, Any]] = []
    else:
        visit_list = _dict_list(visits)
    required_visit_fields = _string_list(contract.get("required_visit_fields"))
    for index, visit in enumerate(visit_list):
        for field in _missing_fields(visit, required_visit_fields):
            errors.append(f"missing_visit_field:{index}:{field}")
        if visit.get("visit_index") != index:
            errors.append(f"visit_index_mismatch:{index}")

    coverage = read_model.get("visit_coverage")
    if not isinstance(coverage, dict):
        errors.append("missing_visit_coverage")
    else:
        expected_captured = list(CAPTURE_VISIT_INDICES)
        expected_not_measured = [
            index
            for index in range(observer.VISIT_COUNT + 1)
            if index not in set(CAPTURE_VISIT_INDICES)
        ]
        if coverage.get("captured_visit_indices") != expected_captured:
            errors.append("captured_visit_indices_mismatch")
        if coverage.get("not_measured_visit_indices") != expected_not_measured:
            errors.append("not_measured_visit_indices_mismatch")
        if coverage.get("captured_count") != EXPECTED_CAPTURED_VISIT_COUNT:
            errors.append("captured_visit_count_mismatch")
        if coverage.get("not_measured_count") != EXPECTED_NOT_MEASURED_VISIT_COUNT:
            errors.append("not_measured_visit_count_mismatch")
        if coverage.get("identical_prelude_visit_indices") != list(
            IDENTICAL_PRELUDE_VISIT_INDICES
        ):
            errors.append("identical_prelude_visit_indices_mismatch")
        if coverage.get("captured_visit_count_includes_final_readout") is not True:
            errors.append("final_readout_inclusion_mismatch")

    # Source bindings.
    bindings = _dict_list(read_model.get("source_bindings"))
    binding_ids = [str(item.get("source_binding_id")) for item in bindings]
    for duplicate in _duplicates(binding_ids):
        errors.append(f"duplicate_source_binding:{duplicate}")
    binding_id_set = set(binding_ids)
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

    for referenced_id in _referenced_binding_ids(read_model):
        if referenced_id not in binding_id_set:
            errors.append(f"missing_source_binding:{referenced_id}")

    # Exact regeneration comparison.
    expected: dict[str, Any] | None = None
    if (
        contract_validation["valid"]
        and catalog_validation["valid"]
        and aggregate_valid
        and isinstance(read_model.get("created_at"), str)
        and read_model.get("created_at")
    ):
        expected = build_inkling2_model_atlas_read_model(
            catalog=catalog,
            aggregate_package=aggregate_package,
            contract=contract,
            created_at=str(read_model["created_at"]),
        )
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
            "experiment_evidence",
            "lineage_nodes",
            "lineage_edges",
            "source_artifacts",
            "source_bindings",
            "failure_ledger",
            "blockers",
            "limitations",
            "state_summary",
        ):
            if read_model.get(section) != expected.get(section):
                errors.append(f"read_model_section_mismatch:{section}")
        if canonical_json_sha256(read_model) != canonical_json_sha256(expected):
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
        "source_binding_count": len(bindings),
        "scientific_claim_ready": False,
        "authority_state": "VIEW_ONLY",
    }


# ---------------------------------------------------------------------------
# 5. HTML renderer
# ---------------------------------------------------------------------------


def _escape(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (list, dict)):
        return html.escape(json.dumps(value, sort_keys=True, separators=(",", ":")))
    return html.escape(str(value))


def _join_values(value: Any) -> str:
    if isinstance(value, list):
        return ", ".join(str(item) for item in value) if value else "—"
    return "—" if value is None else str(value)


def _kv_table(rows: list[tuple[str, Any]], *, table_id: str = "") -> str:
    id_attr = f' id="{html.escape(table_id)}"' if table_id else ""
    body = "".join(
        f"<tr><th>{html.escape(label)}</th><td>{_escape(value)}</td></tr>"
        for label, value in rows
    )
    return (
        f"<table{id_attr}><thead><tr><th>Field</th><th>Value</th></tr></thead>"
        f"<tbody>{body}</tbody></table>"
    )


def render_inkling2_model_atlas_html(read_model: dict[str, Any]) -> str:
    """Render the static, self-contained, offline Inkling2 Model Atlas page."""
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
    evidence = (
        read_model.get("experiment_evidence")
        if isinstance(read_model.get("experiment_evidence"), dict)
        else {}
    )
    aggregate = (
        evidence.get("aggregate_package")
        if isinstance(evidence.get("aggregate_package"), dict)
        else {}
    )
    g4 = (
        evidence.get("g4_nominal")
        if isinstance(evidence.get("g4_nominal"), dict)
        else {}
    )
    g5_cells = _dict_list(evidence.get("g5_cells"))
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
    text_arch = (
        architecture.get("text_architecture")
        if isinstance(architecture.get("text_architecture"), dict)
        else {}
    )
    loop = architecture.get("loop") if isinstance(architecture.get("loop"), dict) else {}
    attention = (
        architecture.get("attention")
        if isinstance(architecture.get("attention"), dict)
        else {}
    )
    moe = architecture.get("moe") if isinstance(architecture.get("moe"), dict) else {}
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

    # Section 1: model identity.
    identity_rows: list[tuple[str, Any]] = [
        ("model_id", identity.get("model_id")),
        ("base_model_id", identity.get("base_model_id")),
        ("architecture", identity.get("architecture")),
        ("model_type", identity.get("model_type")),
        ("text_model_type", identity.get("text_model_type")),
        ("quantization_label", identity.get("quantization_label")),
        ("checkpoint_file_count", identity.get("checkpoint_file_count")),
        ("checkpoint_total_size_bytes", identity.get("checkpoint_total_size_bytes")),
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
        ("capture_authorization_flag", connection.get("capture_authorization_flag")),
        ("capture_protocol_id", connection.get("capture_protocol_id")),
        ("capture_protocol_path", connection.get("capture_protocol_path")),
        ("capture_execution_authorized", connection.get("capture_execution_authorized")),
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

    # Section 4: visit map.
    visit_cells_html: list[str] = []
    visit_table_rows: list[str] = []
    for visit in visits:
        visit_index = int(visit.get("visit_index", 0))
        captured = visit.get("captured_in_aggregate_package") is True
        evidence_state = str(visit.get("evidence_state"))
        display_state = (
            "MEASURED_AGGREGATE_PRESENT" if captured else "Not measured"
        )
        marker_parts = []
        if visit.get("identical_prelude_state") is True:
            marker_parts.append("identical prelude")
        if visit.get("duplicate_loop_start_visit") is True:
            marker_parts.append("duplicate loop start")
        markers = " · ".join(marker_parts)
        css_state = "visit-measured" if captured else "visit-unmeasured"
        visit_cells_html.append(
            f'<button type="button" class="visit-cell inspectable {css_state}" '
            f'data-binding-id="{_escape(visit.get("source_binding_id"))}" '
            f'data-visit-index="{visit_index}">'
            f'<span class="visit-index">V{visit_index:02d}</span>'
            f'<span>L{_escape(visit.get("layer_index"))}</span>'
            f'<span>pass {_escape(visit.get("loop_pass"))}</span>'
            f'<span class="visit-block">{_escape(visit.get("block"))}</span>'
            f'<span class="visit-attention">{_escape(visit.get("attention_kind"))}</span>'
            f'<span class="visit-state">{html.escape(display_state)}</span>'
            f'<small>{_escape(evidence_state)}'
            f'{(" · " + html.escape(markers)) if markers else ""}</small>'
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
            f"<td>{html.escape(display_state)}</td>"
            f"<td>{_escape(visit.get('identical_prelude_state'))}</td>"
            f"<td>{_escape(visit.get('duplicate_loop_start_visit'))}</td>"
            f"<td>{_escape(visit.get('captured_group_count'))}</td>"
            f"<td>{_escape(visit.get('source_binding_id'))}</td>"
            "</tr>"
        )
    visit_table = (
        '<table id="visit-table"><thead><tr>'
        "<th>Visit</th><th>Layer</th><th>Loop pass</th><th>Block</th>"
        "<th>Attention</th><th>Evidence state</th><th>Display</th>"
        "<th>Identical prelude</th><th>Duplicate loop start</th>"
        "<th>Captured groups</th><th>Source binding</th>"
        "</tr></thead><tbody>"
        + "".join(visit_table_rows)
        + "</tbody></table>"
    )

    # Section 5: layer × module-family matrix.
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
        + "".join(f"<th>{html.escape(family_id)}</th>" for family_id in family_ids)
        + "</tr></thead><tbody>"
        + "".join(layer_family_rows_html)
        + "</tbody></table>"
    )

    # Section 6: experiment findings.
    aggregate_rows: list[tuple[str, Any]] = [
        ("package_id", aggregate.get("package_id")),
        ("one_shot_run_id", aggregate.get("one_shot_run_id")),
        ("protocol_id", aggregate.get("protocol_id")),
        ("protocol_canonical_sha256", aggregate.get("protocol_canonical_sha256")),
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
    ] + [(f"controls.{key}", value) for key, value in sorted(g4_controls.items())]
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
        metric_names = _string_list(item.get("metric_names")) or list(
            observer.FORMAL_V1_METRIC_NAMES
        )
        header = "".join(
            f"<th>{html.escape(name)}</th>" for name in metric_names
        )
        rows_html = []
        for group in _dict_list(item.get("group_vectors")):
            vector = group.get("vector")
            values = vector if isinstance(vector, list) else []
            value_cells = "".join(f"<td>{_escape(value)}</td>" for value in values)
            rows_html.append(
                f'<tr class="vector-row">'
                f"<td>{_escape(group.get('group_id'))}</td>"
                f"<td>{_escape(group.get('role'))}</td>"
                f"{value_cells}</tr>"
            )
        vector_blocks.append(
            f'<table class="vector-table" data-visit-index="{int(item.get("visit_index", 0))}">'
            f'<caption>Visit {int(item.get("visit_index", 0))} · '
            f'layer {_escape(item.get("layer_index"))} · '
            f'pass {_escape(item.get("loop_pass"))} · '
            f'{_escape(item.get("block"))} · '
            f'{_escape(item.get("source_binding_id"))} · '
            f'{int(item.get("group_count", 0))} groups</caption>'
            f"<thead><tr><th>Group</th><th>Role</th>"
            f"{header}</tr></thead>"
            f"<tbody>{''.join(rows_html)}</tbody></table>"
        )

    # Section 7: evidence and boundaries.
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

    model_json = json.dumps(read_model, sort_keys=True, separators=(",", ":"))
    safe_model_json = (
        model_json.replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
    )

    content = f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src data:; base-uri 'none'; form-action 'none'">
<title>Neural Atlas · Inkling-2-Mini Model Atlas</title>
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
<a href="#experiment-findings">Experiment findings</a>
<a href="#evidence-boundaries">Evidence and boundaries</a>
</nav>
<p class="eyebrow">Snapshot</p>
<table aria-label="State summary">
<tbody>
<tr><th>Layers</th><td>{_escape(state_summary.get('layer_count'))}</td></tr>
<tr><th>Visit states</th><td>{_escape(state_summary.get('visit_state_count'))}</td></tr>
<tr><th>Captured visits</th><td>{_escape(state_summary.get('captured_visit_count'))}</td></tr>
<tr><th>Not measured</th><td>{_escape(state_summary.get('not_measured_visit_count'))}</td></tr>
<tr><th>G4 outcome</th><td>{_escape(state_summary.get('g4_gate_outcome'))}</td></tr>
<tr><th>G5 cells</th><td>{_escape(state_summary.get('g5_cell_count'))}</td></tr>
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
</div>
<header>
<span class="eyebrow">Inkling Model Atlas · Neural Atlas</span>
<h1>Neural Atlas · Inkling-2-Mini Model Atlas</h1>
<p>Inkling Model Atlas for Inkling-2-Mini-oQ4e-mtp. Metadata only. No live model session · No execution authority · No research recomputation.</p>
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
<header><div><h2>Full visit map</h2><p>All 49 visit states (0..48): 48 layer visits plus the final-norm readout at visit 48. Unmeasured visits are shown as Not measured and never imputed.</p></div><span class="chip">{coverage.get('captured_count')} CAPTURED · {coverage.get('not_measured_count')} NOT MEASURED</span></header>
<div class="panel-body">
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

<section class="panel" id="experiment-findings">
<header><div><h2>Experiment findings</h2><p>Preserved v2 aggregate-only package results. Exact finite-roster E2 evidence only; no research recomputation.</p></div><span class="chip alert">E2 · EXPLORATORY_MODEL</span></header>
<div class="panel-body">
<h3>Aggregate package identity</h3>
{aggregate_table}
<h3>G4 nominal result</h3>
{g4_table}
<h3>G5 localization cells</h3>
<div class="note">The observer-ablation cell (observer-ablation__visit24-penultimate-to48-final) is atlas-ineligible by design. 38 of 49 visit states are unmeasured; no values are imputed.</div>
{g5_table}
<h3>Captured visit vectors</h3>
<details><summary>Table equivalent · captured visit vectors (11 visits × 26 groups)</summary>{''.join(vector_blocks)}</details>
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
<p id="claim-boundary">This surface is a metadata-only Neural Atlas view over the frozen Inkling-2-Mini architecture catalog and the preserved v2 aggregate-only experiment package. It opens no live model session, loads no weights, authorizes no capture, establishes no atlas admission, and makes no scientific claim beyond the exact finite-roster E2 result already recorded. No research recomputation · No live model session · No execution authority · View only.</p>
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
inspect('binding_visit_08');
</script>
</body></html>'''
    return content


# ---------------------------------------------------------------------------
# 6. HTML validation
# ---------------------------------------------------------------------------


def validate_inkling2_model_atlas_html(
    content: str,
    *,
    read_model: dict[str, Any],
    contract: dict[str, Any],
    catalog: dict[str, Any],
    aggregate_package: dict[str, Any],
) -> dict[str, Any]:
    """Fail-closed validation of the rendered offline Inkling2 Model Atlas HTML."""
    errors: list[str] = []
    read_model_validation = validate_inkling2_model_atlas_read_model(
        read_model,
        contract=contract,
        catalog=catalog,
        aggregate_package=aggregate_package,
    )
    if not read_model_validation["valid"]:
        errors.append("read_model_invalid")
    if not isinstance(content, str):
        errors.append("html_content_not_text")
        content = ""
    expected = render_inkling2_model_atlas_html(read_model)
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
) -> dict[str, Any]:
    model_validation = validate_inkling2_model_atlas_read_model(
        read_model,
        contract=contract,
        catalog=catalog,
        aggregate_package=aggregate_package,
    )
    html_validation = validate_inkling2_model_atlas_html(
        content,
        read_model=read_model,
        contract=contract,
        catalog=catalog,
        aggregate_package=aggregate_package,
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


def write_inkling2_model_atlas_package(
    *,
    repo_root: Path,
    output_dir: Path,
    catalog: dict[str, Any],
    aggregate_package: dict[str, Any],
    contract: dict[str, Any],
    created_at: str,
) -> dict[str, Any]:
    """Write the four-file Inkling2 Model Atlas package outside Git."""
    repo_root = Path(repo_root)
    output_dir = Path(output_dir)
    assert_path_outside_repo(output_dir, repo_root)
    if output_dir.exists():
        if not output_dir.is_dir() or any(output_dir.iterdir()):
            raise ValueError("Inkling2 model atlas output directory must be absent or empty")

    read_model = build_inkling2_model_atlas_read_model(
        catalog=catalog,
        aggregate_package=aggregate_package,
        contract=contract,
        created_at=created_at,
    )
    content = render_inkling2_model_atlas_html(read_model)
    receipt = _validation_receipt(
        read_model=read_model,
        content=content,
        contract=contract,
        catalog=catalog,
        aggregate_package=aggregate_package,
    )
    if not receipt["valid"]:
        raise ValueError("refuse to write invalid Inkling2 model atlas package")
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
        "package_id": "neural_atlas_inkling2_model_atlas_package_v1",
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


def load_inkling2_model_atlas_package(
    *,
    repo_root: Path,
    package_dir: Path,
    catalog: dict[str, Any],
    aggregate_package: dict[str, Any],
    contract: dict[str, Any],
) -> dict[str, Any]:
    """Load and re-validate an exact four-file Inkling2 Model Atlas package."""
    package_dir = Path(package_dir)
    if package_dir.is_symlink():
        raise ValueError("Inkling2 model atlas package contains symlinks")
    if not package_dir.is_dir():
        raise ValueError("Inkling2 model atlas package directory is missing")
    if any(path.is_symlink() for path in package_dir.rglob("*")):
        raise ValueError("Inkling2 model atlas package contains symlinks")
    entries = list(package_dir.iterdir())
    if any(not path.is_file() for path in entries):
        raise ValueError("Inkling2 model atlas package contains non-file entries")
    names = {path.name for path in entries}
    if names != set(PACKAGE_FILE_SET):
        raise ValueError("Inkling2 model atlas package file set mismatch")

    manifest = load_json_object(package_dir / "manifest.json")
    if manifest.get("schema_version") != MANIFEST_SCHEMA_VERSION:
        raise ValueError("Inkling2 model atlas manifest schema mismatch")
    if manifest.get("package_id") != "neural_atlas_inkling2_model_atlas_package_v1":
        raise ValueError("Inkling2 model atlas manifest package id mismatch")
    if (
        manifest.get("authority_state") != "VIEW_ONLY"
        or manifest.get("scientific_claim_ready") is not False
        or manifest.get("raw_payloads_included") is not False
    ):
        raise ValueError("Inkling2 model atlas manifest claim boundary drift")
    file_entries = _dict_list(manifest.get("files"))
    expected_roles = {"read_model", "html", "validation"}
    roles = [str(item.get("role")) for item in file_entries]
    paths = [str(item.get("path")) for item in file_entries]
    if len(file_entries) != 3 or set(roles) != expected_roles or _duplicates(roles):
        raise ValueError("Inkling2 model atlas manifest role set mismatch")
    if (
        set(paths) != set(PACKAGE_FILE_SET) - {"manifest.json"}
        or _duplicates(paths)
    ):
        raise ValueError("Inkling2 model atlas manifest path set mismatch")
    for entry in file_entries:
        path = package_dir / str(entry.get("path"))
        digest = entry.get("sha256")
        if not isinstance(digest, str) or not DIGEST_RE.fullmatch(digest):
            raise ValueError("Inkling2 model atlas manifest digest invalid")
        if not path.is_file() or path.is_symlink():
            raise ValueError("Inkling2 model atlas manifest path unsafe")
        if _file_sha256(path) != digest:
            raise ValueError(
                f"Inkling2 model atlas digest mismatch: {path.name}"
            )

    read_model = load_json_object(package_dir / READ_MODEL_FILE_NAME)
    content = (package_dir / "index.html").read_text(encoding="utf-8")
    receipt = load_json_object(package_dir / "validation.json")

    read_model_validation = validate_inkling2_model_atlas_read_model(
        read_model,
        contract=contract,
        catalog=catalog,
        aggregate_package=aggregate_package,
    )
    if not read_model_validation["valid"]:
        raise ValueError(
            "Inkling2 model atlas read model invalid: "
            f"{read_model_validation['errors']}"
        )
    html_validation = validate_inkling2_model_atlas_html(
        content,
        read_model=read_model,
        contract=contract,
        catalog=catalog,
        aggregate_package=aggregate_package,
    )
    if not html_validation["valid"]:
        raise ValueError(
            f"Inkling2 model atlas html invalid: {html_validation['errors']}"
        )
    expected_receipt = _validation_receipt(
        read_model=read_model,
        content=content,
        contract=contract,
        catalog=catalog,
        aggregate_package=aggregate_package,
    )
    if receipt != expected_receipt or not receipt.get("valid"):
        raise ValueError("Inkling2 model atlas validation receipt is stale or invalid")
    if manifest.get("created_at") != read_model.get(
        "created_at"
    ) or manifest.get("read_model_id") != read_model.get("read_model_id"):
        raise ValueError("Inkling2 model atlas package identity drift")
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
    contract_validation = validate_inkling2_model_atlas_contract(contract)
    if not contract_validation["valid"]:
        raise ValueError(
            f"invalid Inkling2 model atlas contract: {contract_validation['errors']}"
        )
    return catalog, contract


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Build the metadata-only Neural Atlas Inkling-2-Mini Model Atlas "
            "four-file package outside Git from the preserved v2 aggregate-only "
            "package without recomputing research metrics."
        )
    )
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--inkling2-package-dir", type=Path, required=True
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--created-at", type=str, default=None)
    args = parser.parse_args(argv)
    repo_root = Path(args.repo_root).expanduser().resolve()
    inkling2_package_dir = Path(args.inkling2_package_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    created_at = args.created_at if args.created_at is not None else _default_created_at()
    catalog, contract = _load_catalog_and_contract(repo_root)
    aggregate = validate_inkling2_aggregate_package(
        inkling2_package_dir, contract=contract
    )
    manifest = write_inkling2_model_atlas_package(
        repo_root=repo_root,
        output_dir=output_dir,
        catalog=catalog,
        aggregate_package=aggregate,
        contract=contract,
        created_at=created_at,
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


def validate_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Validate an existing Inkling2 Model Atlas four-file package "
            "against its contract, catalog, and preserved v2 aggregate-only source."
        )
    )
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--package-dir", type=Path, required=True)
    parser.add_argument(
        "--inkling2-package-dir", type=Path, required=True
    )
    args = parser.parse_args(argv)
    repo_root = Path(args.repo_root).expanduser().resolve()
    package_dir = Path(args.package_dir).expanduser().resolve()
    inkling2_package_dir = Path(args.inkling2_package_dir).expanduser().resolve()
    catalog, contract = _load_catalog_and_contract(repo_root)
    aggregate = validate_inkling2_aggregate_package(
        inkling2_package_dir, contract=contract
    )
    read_model = load_inkling2_model_atlas_package(
        repo_root=repo_root,
        package_dir=package_dir,
        catalog=catalog,
        aggregate_package=aggregate,
        contract=contract,
    )
    read_model_validation = validate_inkling2_model_atlas_read_model(
        read_model,
        contract=contract,
        catalog=catalog,
        aggregate_package=aggregate,
    )
    content = (package_dir / "index.html").read_text(encoding="utf-8")
    html_validation = validate_inkling2_model_atlas_html(
        content,
        read_model=read_model,
        contract=contract,
        catalog=catalog,
        aggregate_package=aggregate,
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
        "authority_state": "VIEW_ONLY",
        "scientific_claim_ready": False,
    }
    emit_validation_result(report)
    return 0


__all__ = [
    "AGGREGATE_PACKAGE_ROLES",
    "CAPTURE_AUTHORIZATION_FLAG",
    "CAPTURE_INTERFACE_STATE",
    "CAPTURE_PROTOCOL_ID",
    "CAPTURE_PROTOCOL_PATH",
    "CONTRACT_CANONICAL_SHA256",
    "CONTRACT_ID",
    "CONTRACT_PATH",
    "CONTRACT_SCHEMA_VERSION",
    "HTML_VALIDATION_SCHEMA_VERSION",
    "MANIFEST_SCHEMA_VERSION",
    "PACKAGE_FILE_SET",
    "PROHIBITED_HTML_SUBSTRINGS",
    "READ_MODEL_CLAIM_CLASSIFICATION",
    "READ_MODEL_EVIDENCE_CLASS",
    "READ_MODEL_FILE_NAME",
    "READ_MODEL_ID",
    "READ_MODEL_SCHEMA_VERSION",
    "REQUIRED_HTML_TEXT",
    "VALIDATION_SCHEMA_VERSION",
    "build_inkling2_model_atlas_read_model",
    "load_inkling2_model_atlas_package",
    "main",
    "render_inkling2_model_atlas_html",
    "validate_inkling2_aggregate_package",
    "validate_inkling2_model_atlas_contract",
    "validate_inkling2_model_atlas_html",
    "validate_inkling2_model_atlas_read_model",
    "validate_main",
    "write_inkling2_model_atlas_package",
]
