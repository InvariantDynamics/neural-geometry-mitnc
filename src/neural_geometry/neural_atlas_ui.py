from __future__ import annotations

import hashlib
import html
import json
import re
from collections import Counter, deque
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from neural_geometry.artifact_io import (
    assert_path_outside_repo,
    canonical_json_sha256,
    load_json_object,
    write_json_object,
)
from neural_geometry.neural_atlas_visuals import (
    build_atlas_field_scene,
    load_atlas_field_contract,
    render_atlas_field,
    validate_atlas_field_scene,
)

READ_MODEL_CONTRACT_SCHEMA_VERSION = "sno.neural_atlas_ui_read_model_contract.v1"
READ_MODEL_SCHEMA_VERSION = "sno.neural_atlas_ui_read_model.v1"
READ_MODEL_EVIDENCE_CLASS = "NEURAL_ATLAS_METADATA_ONLY_UI_READ_MODEL"
READ_MODEL_CLAIM_CLASSIFICATION = (
    "metadata_ui_read_model_not_measurement_model_or_scientific_evidence"
)
READ_MODEL_VALIDATION_SCHEMA_VERSION = "sno.neural_atlas_ui_read_model_validation.v1"
EVIDENCE_COCKPIT_SCHEMA_VERSION = "sno.neural_atlas_evidence_cockpit.v1"
EVIDENCE_COCKPIT_VALIDATION_SCHEMA_VERSION = (
    "sno.neural_atlas_evidence_cockpit_validation.v1"
)
WORKSPACE_MANIFEST_CONTRACT_SCHEMA_VERSION = (
    "sno.neural_atlas_workspace_manifest_contract.v1"
)
WORKSPACE_MANIFEST_SCHEMA_VERSION = "sno.neural_atlas_workspace_manifest.v1"
WORKSPACE_MANIFEST_EVIDENCE_CLASS = "NEURAL_ATLAS_METADATA_ONLY_WORKSPACE_MANIFEST"
WORKSPACE_MANIFEST_CLAIM_CLASSIFICATION = (
    "workspace_manifest_not_measurement_model_or_scientific_evidence"
)
WORKSPACE_MANIFEST_VALIDATION_SCHEMA_VERSION = (
    "sno.neural_atlas_workspace_manifest_validation.v1"
)
CONTRACT_PATH = Path("protocols/product_contracts/neural_atlas_ui_read_model_v1.json")
WORKSPACE_MANIFEST_CONTRACT_PATH = Path(
    "protocols/product_contracts/neural_atlas_workspace_manifest_v1.json"
)

DIGEST_RE = re.compile(r"^[0-9a-f]{64}$")
FAILURE_LEDGER_KINDS = {
    "GATE_FAILURE",
    "AUTHORITY_BLOCK",
    "MISSING_EVIDENCE",
    "ABSTENTION",
    "INVALID_ARTIFACT",
}
FAILURE_LEDGER_SEVERITIES = {"CRITICAL", "HIGH", "MEDIUM", "INFO"}
REQUIRED_FAILURE_LEDGER_FIELDS = {
    "ledger_id",
    "kind",
    "severity",
    "title",
    "detail",
    "gate_outcome",
    "source_binding_id",
    "blocking",
}
REQUIRED_HTML_SECTIONS = (
    "Neural Atlas",
    "Evidence cockpit",
    "Atlas Field",
    "Presentation coordinates only",
    "Evidence lineage",
    "Gate matrix",
    "Failure and abstention ledger",
    "Evidence inspector",
    "Observer frame",
    "View only",
    "No research execution authority",
)
PROHIBITED_HTML_SUBSTRINGS = (
    "http://",
    "https://",
    "fetch(",
    "xmlhttprequest",
    "<iframe",
    "<object",
    "<embed",
)

PACKAGE_FILE_SET = (
    "index.html",
    "neural_atlas_read_model.json",
    "validation.json",
    "workspace_manifest.json",
)
EXPECTED_WORKSPACE_ENTRY_SPECS = {
    "COCKPIT_HTML": {
        "path": "index.html",
        "media_type": "text/html",
    },
    "READ_MODEL": {
        "path": "neural_atlas_read_model.json",
        "media_type": "application/json",
    },
    "PACKAGE_VALIDATION": {
        "path": "validation.json",
        "media_type": "application/json",
    },
}


def _dict_list(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, dict)]


def _string_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item) for item in value if isinstance(item, str) and item]


def _missing_fields(payload: dict[str, Any], required: Iterable[str]) -> list[str]:
    return sorted(field for field in required if field not in payload)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _duplicate_values(values: Iterable[str]) -> list[str]:
    counts = Counter(values)
    return sorted(value for value, count in counts.items() if count > 1)


def _prohibited_key_paths(
    value: Any, *, prohibited_keys: set[str], path: str = "$"
) -> list[str]:
    found: list[str] = []
    if isinstance(value, dict):
        for key, item in value.items():
            key_text = str(key)
            next_path = f"{path}.{key_text}"
            if key_text.lower() in prohibited_keys:
                found.append(next_path)
            found.extend(
                _prohibited_key_paths(
                    item,
                    prohibited_keys=prohibited_keys,
                    path=next_path,
                )
            )
    elif isinstance(value, list):
        for index, item in enumerate(value):
            found.extend(
                _prohibited_key_paths(
                    item,
                    prohibited_keys=prohibited_keys,
                    path=f"{path}[{index}]",
                )
            )
    return found


def _lineage_has_cycle(node_ids: set[str], edges: list[dict[str, Any]]) -> bool:
    adjacency: dict[str, set[str]] = {node_id: set() for node_id in node_ids}
    indegree: dict[str, int] = {node_id: 0 for node_id in node_ids}
    for edge in edges:
        source = edge.get("from_artifact_id")
        target = edge.get("to_artifact_id")
        if source not in node_ids or target not in node_ids or source == target:
            continue
        if target not in adjacency[str(source)]:
            adjacency[str(source)].add(str(target))
            indegree[str(target)] += 1
    queue = deque(node_id for node_id, degree in indegree.items() if degree == 0)
    visited = 0
    while queue:
        node_id = queue.popleft()
        visited += 1
        for target in adjacency[node_id]:
            indegree[target] -= 1
            if indegree[target] == 0:
                queue.append(target)
    return visited != len(node_ids)


def validate_read_model_contract(contract: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    if contract.get("schema_version") != READ_MODEL_CONTRACT_SCHEMA_VERSION:
        errors.append("invalid_contract_schema_version")
    if contract.get("read_model_schema_version") != READ_MODEL_SCHEMA_VERSION:
        errors.append("invalid_read_model_schema_binding")
    if contract.get("read_model_evidence_class") != READ_MODEL_EVIDENCE_CLASS:
        errors.append("invalid_read_model_evidence_class_binding")
    if (
        contract.get("read_model_claim_classification")
        != READ_MODEL_CLAIM_CLASSIFICATION
    ):
        errors.append("invalid_read_model_claim_classification_binding")
    if contract.get("scientific_claim_ready") is not False:
        errors.append("scientific_claim_ready_must_be_false")

    for field in (
        "allowed_artifact_validity_states",
        "allowed_authority_states",
        "allowed_evidence_maturity_states",
        "allowed_gate_outcomes",
        "allowed_lineage_relations",
        "allowed_split_roles",
        "required_top_level_fields",
        "lineage_node_required_fields",
        "observer_frame_required_fields",
        "required_gate_cell_fields",
        "required_source_binding_fields",
    ):
        values = _string_list(contract.get(field))
        if not values or len(values) != len(set(values)):
            errors.append(f"invalid_or_duplicate_contract_values:{field}")

    raw_policy = contract.get("raw_payload_policy")
    if not isinstance(raw_policy, dict):
        errors.append("missing_raw_payload_policy")
    else:
        if raw_policy.get("raw_payloads_rendered") is not False:
            errors.append("raw_payload_rendering_must_be_false")
        if raw_policy.get("browser_network_access") is not False:
            errors.append("browser_network_access_must_be_false")
        if not _string_list(raw_policy.get("prohibited_keys")):
            errors.append("missing_prohibited_raw_payload_keys")

    authority = contract.get("ui_authority")
    if not isinstance(authority, dict) or not authority:
        errors.append("missing_ui_authority_contract")
    elif any(value is not False for value in authority.values()):
        errors.append("ui_authority_must_be_false")

    renderer_permissions = contract.get("renderer_permissions")
    if not isinstance(renderer_permissions, dict):
        errors.append("missing_renderer_permissions")
    else:
        if "research_execution" not in _string_list(
            renderer_permissions.get("forbidden")
        ):
            errors.append("research_execution_must_be_forbidden")
        if "filter_existing_rows" not in _string_list(
            renderer_permissions.get("allowed")
        ):
            errors.append("existing_row_filtering_must_be_allowed")

    return {
        "schema_version": "sno.neural_atlas_ui_read_model_contract_validation.v1",
        "evidence_class": "NEURAL_ATLAS_UI_READ_MODEL_CONTRACT_VALIDATION",
        "claim_classification": (
            "ui_read_model_contract_validation_not_scientific_evidence"
        ),
        "valid": not errors,
        "errors": sorted(set(errors)),
    }


def validate_workspace_manifest_contract(contract: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    if contract.get("schema_version") != WORKSPACE_MANIFEST_CONTRACT_SCHEMA_VERSION:
        errors.append("invalid_workspace_manifest_contract_schema_version")
    if contract.get("manifest_schema_version") != WORKSPACE_MANIFEST_SCHEMA_VERSION:
        errors.append("invalid_workspace_manifest_schema_binding")
    if contract.get("manifest_evidence_class") != WORKSPACE_MANIFEST_EVIDENCE_CLASS:
        errors.append("invalid_workspace_manifest_evidence_class_binding")
    if (
        contract.get("manifest_claim_classification")
        != WORKSPACE_MANIFEST_CLAIM_CLASSIFICATION
    ):
        errors.append("invalid_workspace_manifest_claim_classification_binding")
    if contract.get("scientific_claim_ready") is not False:
        errors.append("workspace_manifest_scientific_claim_ready_must_be_false")
    if contract.get("authority_state") != "VIEW_ONLY":
        errors.append("workspace_manifest_authority_must_be_view_only")
    if contract.get("raw_payloads_included") is not False:
        errors.append("workspace_manifest_raw_payloads_must_be_false")
    if contract.get("browser_network_access") is not False:
        errors.append("workspace_manifest_browser_network_access_must_be_false")
    if contract.get("recursive_artifact_discovery") is not False:
        errors.append("workspace_manifest_recursive_discovery_must_be_false")

    for field in ("required_top_level_fields", "required_entry_fields"):
        values = _string_list(contract.get(field))
        if not values or len(values) != len(set(values)):
            errors.append(f"invalid_or_duplicate_workspace_contract_values:{field}")

    allowed_entries = _dict_list(contract.get("allowed_entries"))
    allowed_roles = [str(entry.get("role")) for entry in allowed_entries]
    if _duplicate_values(allowed_roles):
        errors.append("duplicate_workspace_manifest_contract_roles")
    allowed_by_role = {str(entry.get("role")): entry for entry in allowed_entries}
    if set(allowed_by_role) != set(EXPECTED_WORKSPACE_ENTRY_SPECS):
        errors.append("invalid_workspace_manifest_allowed_roles")
    for role, expected in EXPECTED_WORKSPACE_ENTRY_SPECS.items():
        entry = allowed_by_role.get(role)
        if entry is None:
            continue
        if entry.get("path") != expected["path"]:
            errors.append(f"invalid_workspace_manifest_allowed_path:{role}")
        if entry.get("media_type") != expected["media_type"]:
            errors.append(f"invalid_workspace_manifest_media_type:{role}")

    load_policy = contract.get("load_policy")
    if not isinstance(load_policy, dict):
        errors.append("missing_workspace_manifest_load_policy")
    else:
        required_policy = {
            "absolute_paths": "reject",
            "cockpit_html_validation": "required",
            "digest_match": "required",
            "exact_directory_file_set": True,
            "package_validation": "required",
            "parent_traversal": "reject",
            "read_model_validation": "required",
            "symlinks": "reject",
        }
        for field, expected in required_policy.items():
            if load_policy.get(field) != expected:
                errors.append(f"invalid_workspace_manifest_load_policy:{field}")

    return {
        "schema_version": (
            "sno.neural_atlas_workspace_manifest_contract_validation.v1"
        ),
        "evidence_class": "NEURAL_ATLAS_WORKSPACE_MANIFEST_CONTRACT_VALIDATION",
        "claim_classification": (
            "workspace_manifest_contract_validation_not_scientific_evidence"
        ),
        "valid": not errors,
        "errors": sorted(set(errors)),
    }


def validate_neural_atlas_workspace_manifest(
    manifest: dict[str, Any],
    workspace_contract: dict[str, Any],
) -> dict[str, Any]:
    errors: list[str] = []
    contract_validation = validate_workspace_manifest_contract(workspace_contract)
    if not contract_validation["valid"]:
        errors.append("invalid_workspace_manifest_contract")

    required_top = _string_list(workspace_contract.get("required_top_level_fields"))
    missing_top = _missing_fields(manifest, required_top)
    if missing_top:
        errors.append("missing_workspace_manifest_top_level_fields")
    if manifest.get("schema_version") != WORKSPACE_MANIFEST_SCHEMA_VERSION:
        errors.append("invalid_workspace_manifest_schema_version")
    if manifest.get("evidence_class") != WORKSPACE_MANIFEST_EVIDENCE_CLASS:
        errors.append("invalid_workspace_manifest_evidence_class")
    if manifest.get("claim_classification") != WORKSPACE_MANIFEST_CLAIM_CLASSIFICATION:
        errors.append("invalid_workspace_manifest_claim_classification")
    if manifest.get("scientific_claim_ready") is not False:
        errors.append("workspace_manifest_scientific_claim_ready_must_be_false")
    if manifest.get("authority_state") != "VIEW_ONLY":
        errors.append("workspace_manifest_authority_must_be_view_only")
    if manifest.get("raw_payloads_included") is not False:
        errors.append("workspace_manifest_raw_payloads_must_be_false")
    if manifest.get("browser_network_access_required") is not False:
        errors.append("workspace_manifest_network_access_must_be_false")
    if manifest.get("recursive_artifact_discovery_performed") is not False:
        errors.append("workspace_manifest_recursive_discovery_must_be_false")
    for field in ("workspace_id", "created_at"):
        if not isinstance(manifest.get(field), str) or not manifest.get(field):
            errors.append(f"invalid_workspace_manifest_identity_field:{field}")

    contract_ref = manifest.get("contract_ref")
    if not isinstance(contract_ref, dict):
        errors.append("missing_workspace_manifest_contract_ref")
    else:
        if contract_ref.get("path") != str(WORKSPACE_MANIFEST_CONTRACT_PATH):
            errors.append("invalid_workspace_manifest_contract_path")
        if contract_ref.get("canonical_sha256") != canonical_json_sha256(
            workspace_contract
        ):
            errors.append("invalid_workspace_manifest_contract_digest")

    entries = _dict_list(manifest.get("entries"))
    required_entry_fields = _string_list(
        workspace_contract.get("required_entry_fields")
    )
    roles = [str(entry.get("role")) for entry in entries]
    paths = [str(entry.get("path")) for entry in entries]
    if _duplicate_values(roles):
        errors.append("duplicate_workspace_manifest_roles")
    if _duplicate_values(paths):
        errors.append("duplicate_workspace_manifest_paths")
    if set(roles) != set(EXPECTED_WORKSPACE_ENTRY_SPECS):
        errors.append("workspace_manifest_entry_roles_mismatch")
    for entry in entries:
        role = str(entry.get("role"))
        if _missing_fields(entry, required_entry_fields):
            errors.append(f"invalid_workspace_manifest_entry_fields:{role}")
        expected = EXPECTED_WORKSPACE_ENTRY_SPECS.get(role)
        if expected is None:
            continue
        path_text = entry.get("path")
        if path_text != expected["path"]:
            errors.append(f"workspace_manifest_entry_path_mismatch:{role}")
        if entry.get("media_type") != expected["media_type"]:
            errors.append(f"workspace_manifest_entry_media_type_mismatch:{role}")
        if not isinstance(path_text, str) or Path(path_text).name != path_text:
            errors.append(f"workspace_manifest_entry_path_unsafe:{role}")
        if not DIGEST_RE.fullmatch(str(entry.get("canonical_sha256", ""))):
            errors.append(f"workspace_manifest_entry_digest_invalid:{role}")

    return {
        "schema_version": WORKSPACE_MANIFEST_VALIDATION_SCHEMA_VERSION,
        "evidence_class": "NEURAL_ATLAS_WORKSPACE_MANIFEST_VALIDATION",
        "claim_classification": (
            "workspace_manifest_validation_not_scientific_evidence"
        ),
        "valid": not errors,
        "errors": sorted(set(errors)),
        "missing_required_top_level_fields": missing_top,
        "workspace_id": manifest.get("workspace_id"),
        "entry_count": len(entries),
        "raw_payloads_read": False,
        "recursive_artifact_discovery_performed": False,
        "research_recomputation_performed": False,
    }


def build_state_summary(
    read_model: dict[str, Any], contract: dict[str, Any]
) -> dict[str, Any]:
    gate_cells = _dict_list(read_model.get("gate_cells"))

    def full_counts(field: str, allowed_field: str) -> dict[str, int]:
        counts = Counter(str(cell.get(field)) for cell in gate_cells)
        return {
            state: counts.get(state, 0)
            for state in _string_list(contract.get(allowed_field))
        }

    return {
        "gate_outcome_counts": full_counts("gate_outcome", "allowed_gate_outcomes"),
        "artifact_validity_counts": full_counts(
            "artifact_validity", "allowed_artifact_validity_states"
        ),
        "evidence_maturity_counts": full_counts(
            "evidence_maturity", "allowed_evidence_maturity_states"
        ),
        "authority_state_counts": full_counts(
            "authority_state", "allowed_authority_states"
        ),
        "lineage_node_count": len(_dict_list(read_model.get("lineage_nodes"))),
        "source_binding_count": len(_dict_list(read_model.get("source_bindings"))),
        "failure_ledger_count": len(_dict_list(read_model.get("failure_ledger"))),
    }


def validate_neural_atlas_read_model(
    read_model: dict[str, Any], contract: dict[str, Any]
) -> dict[str, Any]:
    errors: list[str] = []
    contract_validation = validate_read_model_contract(contract)
    if not contract_validation["valid"]:
        errors.append("invalid_read_model_contract")

    required_top = _string_list(contract.get("required_top_level_fields"))
    missing_top = _missing_fields(read_model, required_top)
    if missing_top:
        errors.append("missing_required_top_level_fields")

    if read_model.get("schema_version") != READ_MODEL_SCHEMA_VERSION:
        errors.append("invalid_read_model_schema_version")
    if read_model.get("evidence_class") != READ_MODEL_EVIDENCE_CLASS:
        errors.append("invalid_read_model_evidence_class")
    if read_model.get("claim_classification") != READ_MODEL_CLAIM_CLASSIFICATION:
        errors.append("invalid_read_model_claim_classification")
    if read_model.get("scientific_claim_ready") is not False:
        errors.append("scientific_claim_ready_must_be_false")
    if read_model.get("raw_payloads_rendered") is not False:
        errors.append("raw_payloads_rendered_must_be_false")

    contract_ref = read_model.get("contract_ref")
    expected_contract_digest = canonical_json_sha256(contract)
    if not isinstance(contract_ref, dict):
        errors.append("missing_contract_ref")
    else:
        if contract_ref.get("contract_id") != READ_MODEL_CONTRACT_SCHEMA_VERSION:
            errors.append("invalid_contract_ref_id")
        if contract_ref.get("canonical_sha256") != expected_contract_digest:
            errors.append("invalid_contract_ref_digest")
        if contract_ref.get("path") != str(CONTRACT_PATH):
            errors.append("invalid_contract_ref_path")

    state_fields = {
        "artifact_validity": "allowed_artifact_validity_states",
        "gate_outcome": "allowed_gate_outcomes",
        "evidence_maturity": "allowed_evidence_maturity_states",
        "authority_state": "allowed_authority_states",
    }
    for field, allowed_field in state_fields.items():
        if read_model.get(field) not in set(_string_list(contract.get(allowed_field))):
            errors.append(f"invalid_top_level_state:{field}")

    subject_ref = read_model.get("subject_ref")
    if not isinstance(subject_ref, dict) or _missing_fields(
        subject_ref, ("subject_id", "subject_kind", "label")
    ):
        errors.append("invalid_subject_ref")

    frames = _dict_list(read_model.get("observer_frames"))
    frame_required = _string_list(contract.get("observer_frame_required_fields"))
    frame_ids = [str(frame.get("observer_frame_id")) for frame in frames]
    if not frames:
        errors.append("missing_observer_frames")
    if _duplicate_values(frame_ids):
        errors.append("duplicate_observer_frame_ids")
    for frame in frames:
        if _missing_fields(frame, frame_required):
            errors.append("invalid_observer_frame_fields")
            continue
        frame_digest = frame.get("canonical_sha256")
        frame_without_digest = {
            key: value for key, value in frame.items() if key != "canonical_sha256"
        }
        if frame_digest != canonical_json_sha256(frame_without_digest):
            errors.append(
                f"observer_frame_digest_mismatch:{frame.get('observer_frame_id')}"
            )

    nodes = _dict_list(read_model.get("lineage_nodes"))
    node_required = _string_list(contract.get("lineage_node_required_fields"))
    node_ids = [str(node.get("artifact_id")) for node in nodes]
    node_by_id = {str(node.get("artifact_id")): node for node in nodes}
    if not nodes:
        errors.append("missing_lineage_nodes")
    if _duplicate_values(node_ids):
        errors.append("duplicate_lineage_node_ids")
    for node in nodes:
        if _missing_fields(node, node_required):
            errors.append("invalid_lineage_node_fields")
        if not DIGEST_RE.fullmatch(str(node.get("canonical_sha256", ""))):
            errors.append(f"invalid_lineage_digest:{node.get('artifact_id')}")
        for field, allowed_field in state_fields.items():
            if node.get(field) not in set(_string_list(contract.get(allowed_field))):
                errors.append(
                    f"invalid_lineage_state:{node.get('artifact_id')}:{field}"
                )

    edges = _dict_list(read_model.get("lineage_edges"))
    allowed_relations = set(_string_list(contract.get("allowed_lineage_relations")))
    edge_keys: list[str] = []
    for edge in edges:
        source = str(edge.get("from_artifact_id"))
        target = str(edge.get("to_artifact_id"))
        relation = str(edge.get("relation"))
        edge_keys.append(f"{source}|{relation}|{target}")
        if source not in node_by_id or target not in node_by_id:
            errors.append("lineage_edge_references_unknown_node")
        if source == target:
            errors.append("lineage_self_edge")
        if relation not in allowed_relations:
            errors.append("invalid_lineage_relation")
    if _duplicate_values(edge_keys):
        errors.append("duplicate_lineage_edges")
    if nodes and _lineage_has_cycle(set(node_ids), edges):
        errors.append("lineage_cycle_detected")

    bindings = _dict_list(read_model.get("source_bindings"))
    binding_required = _string_list(contract.get("required_source_binding_fields"))
    binding_ids = [str(binding.get("source_binding_id")) for binding in bindings]
    binding_by_id = {
        str(binding.get("source_binding_id")): binding for binding in bindings
    }
    if not bindings:
        errors.append("missing_source_bindings")
    if _duplicate_values(binding_ids):
        errors.append("duplicate_source_binding_ids")
    mark_ids: list[str] = []
    allowed_splits = set(_string_list(contract.get("allowed_split_roles")))
    for binding in bindings:
        if _missing_fields(binding, binding_required):
            errors.append("invalid_source_binding_fields")
        mark_ids.append(f"{binding.get('view_id')}|{binding.get('mark_id')}")
        node = node_by_id.get(str(binding.get("source_artifact_id")))
        if node is None:
            errors.append("source_binding_references_unknown_artifact")
        else:
            if binding.get("source_artifact_digest") != node.get("canonical_sha256"):
                errors.append(
                    f"source_binding_digest_mismatch:{binding.get('source_binding_id')}"
                )
            if binding.get("source_schema_version") != node.get("schema_version"):
                errors.append(
                    f"source_binding_schema_mismatch:{binding.get('source_binding_id')}"
                )
        if binding.get("observer_frame_id") not in set(frame_ids):
            errors.append(
                f"source_binding_unknown_frame:{binding.get('source_binding_id')}"
            )
        if binding.get("split_role") not in allowed_splits:
            errors.append(
                f"source_binding_invalid_split:{binding.get('source_binding_id')}"
            )
        pointer = binding.get("source_json_pointer")
        if not isinstance(pointer, str) or not pointer.startswith("/"):
            errors.append(
                f"source_binding_invalid_json_pointer:{binding.get('source_binding_id')}"
            )
    if _duplicate_values(mark_ids):
        errors.append("duplicate_view_mark_ids")

    gate_cells = _dict_list(read_model.get("gate_cells"))
    gate_required = _string_list(contract.get("required_gate_cell_fields"))
    gate_ids = [str(cell.get("gate_id")) for cell in gate_cells]
    if not gate_cells:
        errors.append("missing_gate_cells")
    if _duplicate_values(gate_ids):
        errors.append("duplicate_gate_ids")
    for cell in gate_cells:
        if _missing_fields(cell, gate_required):
            errors.append("invalid_gate_cell_fields")
        for field, allowed_field in state_fields.items():
            if cell.get(field) not in set(_string_list(contract.get(allowed_field))):
                errors.append(f"invalid_gate_cell_state:{cell.get('gate_id')}:{field}")
        if cell.get("observer_frame_id") not in set(frame_ids):
            errors.append(f"gate_cell_unknown_frame:{cell.get('gate_id')}")
        if cell.get("split_role") not in allowed_splits:
            errors.append(f"gate_cell_invalid_split:{cell.get('gate_id')}")
        if cell.get("source_binding_id") not in binding_by_id:
            errors.append(f"gate_cell_unknown_binding:{cell.get('gate_id')}")

    ledger = _dict_list(read_model.get("failure_ledger"))
    ledger_ids = [str(item.get("ledger_id")) for item in ledger]
    if _duplicate_values(ledger_ids):
        errors.append("duplicate_failure_ledger_ids")
    for item in ledger:
        if _missing_fields(item, REQUIRED_FAILURE_LEDGER_FIELDS):
            errors.append("invalid_failure_ledger_fields")
        if item.get("kind") not in FAILURE_LEDGER_KINDS:
            errors.append(f"invalid_failure_ledger_kind:{item.get('ledger_id')}")
        if item.get("severity") not in FAILURE_LEDGER_SEVERITIES:
            errors.append(f"invalid_failure_ledger_severity:{item.get('ledger_id')}")
        if item.get("gate_outcome") not in set(
            _string_list(contract.get("allowed_gate_outcomes"))
        ):
            errors.append(f"invalid_failure_ledger_outcome:{item.get('ledger_id')}")
        if item.get("source_binding_id") not in binding_by_id:
            errors.append(f"failure_ledger_unknown_binding:{item.get('ledger_id')}")

    expected_summary = build_state_summary(read_model, contract)
    if read_model.get("state_summary") != expected_summary:
        errors.append("state_summary_mismatch")

    if read_model.get("gate_outcome") in {"FAIL", "BLOCKED"} and not _string_list(
        read_model.get("blockers")
    ):
        errors.append("failed_or_blocked_workspace_requires_blockers")
    if not _string_list(read_model.get("limitations")):
        errors.append("missing_limitations")

    prohibited_keys = {
        key.lower()
        for key in _string_list(
            (contract.get("raw_payload_policy") or {}).get("prohibited_keys")
            if isinstance(contract.get("raw_payload_policy"), dict)
            else []
        )
    }
    prohibited_paths = _prohibited_key_paths(
        read_model, prohibited_keys=prohibited_keys
    )
    if prohibited_paths:
        errors.append("prohibited_raw_payload_keys_present")

    return {
        "schema_version": READ_MODEL_VALIDATION_SCHEMA_VERSION,
        "evidence_class": "NEURAL_ATLAS_UI_READ_MODEL_VALIDATION",
        "claim_classification": (
            "ui_read_model_validation_not_measurement_model_or_scientific_evidence"
        ),
        "valid": not errors,
        "errors": sorted(set(errors)),
        "missing_required_top_level_fields": missing_top,
        "prohibited_key_paths": prohibited_paths,
        "workspace_id": read_model.get("workspace_id"),
        "gate_cell_count": len(gate_cells),
        "lineage_node_count": len(nodes),
        "source_binding_count": len(bindings),
        "research_recomputation_performed": False,
        "raw_payloads_read": False,
    }


def _stage2g_v3_observer_frame() -> dict[str, Any]:
    frame: dict[str, Any] = {
        "observer_frame_id": "stage2g_v3_development_check_aggregate_frame_v1",
        "system": "synthetic_known_geometry_stage2g_v3",
        "layer_or_state": "synthetic_chart_aggregate",
        "token_or_time": "not_applicable",
        "distribution": "V3_SUCCESSOR_DEVELOPMENT_CHECK",
        "projection": "declared_preserving_and_destructive_frame_set",
        "metric": "PS_v1_PSE_v1_LGD_v1_topology_OOD",
        "sampling_or_density": "matched_family_cluster_noise_missingness_strata",
        "intervention_family": "analysis_only_no_intervention",
    }
    frame["canonical_sha256"] = canonical_json_sha256(frame)
    return frame


def build_stage2g_v3_failure_read_model(
    *,
    failure_review: dict[str, Any],
    contract: dict[str, Any],
    created_at: str = "2026-08-04T23:30:00Z",
) -> dict[str, Any]:
    if failure_review.get("schema_version") != (
        "sno.known_geometry_stage2g_v3_failure_review.v1"
    ):
        raise ValueError(
            "Stage 2G v3 adapter requires the validated failure-review schema"
        )
    if failure_review.get("decision") != (
        "FAILURE_PRESERVED_SUCCESSOR_DESIGN_NOT_AUTHORIZED"
    ):
        raise ValueError("Stage 2G v3 adapter requires the preserved failure decision")
    if failure_review.get("v3_retry_authorized") is not False:
        raise ValueError("Stage 2G v3 adapter refuses a retry-authorized source")

    observed = failure_review.get("observed_failure")
    operational = failure_review.get("operational_adjudication")
    lgd = failure_review.get("LGD_failure_adjudication")
    ood = failure_review.get("OOD_failure_adjudication")
    if not all(isinstance(value, dict) for value in (observed, operational, lgd, ood)):
        raise ValueError(
            "Stage 2G v3 failure review is missing aggregate adjudication fields"
        )
    observed = dict(observed)
    operational = dict(operational)
    lgd = dict(lgd)
    ood = dict(ood)

    frame = _stage2g_v3_observer_frame()
    frame_id = str(frame["observer_frame_id"])
    review_id = "stage2g_v3_failure_review_payload_v1"
    plan_id = str(observed["development_plan_id"])
    execution_id = str(observed["development_execution_id"])
    review_digest = canonical_json_sha256(failure_review)

    lineage_nodes = [
        {
            "artifact_id": plan_id,
            "artifact_kind": "DEVELOPMENT_PLAN",
            "label": "Frozen v3 development execution plan",
            "schema_version": "sno.known_geometry_stage2g_v3_development_plan.v1",
            "canonical_sha256": observed["development_plan_canonical_sha256"],
            "artifact_validity": "VALID",
            "gate_outcome": "PASS",
            "evidence_maturity": "CONTRACT",
            "authority_state": "VIEW_ONLY",
            "evidence_class": "STAGE2G_V3_DEVELOPMENT_PLAN_CONTRACT",
            "claim_classification": "development_plan_not_measurement_or_scientific_evidence",
        },
        {
            "artifact_id": execution_id,
            "artifact_kind": "DEVELOPMENT_EXECUTION_SUMMARY",
            "label": "Consumed v3 development execution",
            "schema_version": "sno.known_geometry_stage2g_v3_development_summary.v1",
            "canonical_sha256": observed["development_summary_canonical_sha256"],
            "artifact_validity": "VALID",
            "gate_outcome": "FAIL",
            "evidence_maturity": "SYNTHETIC_DIAGNOSTIC",
            "authority_state": "EXECUTION_BLOCKED",
            "evidence_class": "STAGE2G_V3_AGGREGATE_ONLY_DEVELOPMENT_EXECUTION",
            "claim_classification": "development_failure_not_heldout_model_or_scientific_evidence",
        },
        {
            "artifact_id": review_id,
            "artifact_kind": "FAILURE_REVIEW",
            "label": "Aggregate-only v3 failure adjudication",
            "schema_version": failure_review["schema_version"],
            "canonical_sha256": review_digest,
            "artifact_validity": "VALID",
            "gate_outcome": "FAIL",
            "evidence_maturity": "SYNTHETIC_DIAGNOSTIC",
            "authority_state": "EXECUTION_BLOCKED",
            "evidence_class": failure_review["evidence_class"],
            "claim_classification": failure_review["claim_classification"],
        },
    ]
    lineage_edges = [
        {
            "from_artifact_id": plan_id,
            "to_artifact_id": execution_id,
            "relation": "GENERATES",
        },
        {
            "from_artifact_id": execution_id,
            "to_artifact_id": review_id,
            "relation": "SUMMARIZES",
        },
    ]

    gate_definitions = [
        (
            "v3_runner_completion",
            "Runner completed aggregate check path",
            "runner",
            "operational_completion",
            "PASS",
            "Completed all planned development cases and persisted aggregate-only evidence.",
            "/operational_adjudication/v3_runner_completed_check_aggregation",
        ),
        (
            "v3_ps_ordering",
            "PS v1 matched ordering margin",
            "all_recognition_families",
            "PS_v1",
            "PASS",
            f"Reported minimum check margin {observed['check_minimum_matched_PS_v1_margin']:.12f}.",
            "/observed_failure/check_minimum_matched_PS_v1_margin",
        ),
        (
            "v3_pse_ordering",
            "PSE v1 matched ordering margin",
            "all_recognition_families",
            "PSE_v1",
            "PASS",
            f"Reported minimum check margin {observed['check_minimum_matched_PSE_v1_margin']:.12f}.",
            "/observed_failure/check_minimum_matched_PSE_v1_margin",
        ),
        (
            "v3_lgd_ordering",
            "LGD v1 matched ordering margin",
            "stochastic_line_and_tree",
            "LGD_v1",
            "FAIL",
            f"Reported minimum check margin {observed['check_minimum_matched_LGD_v1_margin']:.12f}; high-noise collapse-control inversion confirmed.",
            "/LGD_failure_adjudication/recorded_check_margin",
        ),
        (
            "v3_ood_error_limit",
            "Observer OOD error limit",
            "out_of_library",
            "OOD_error_rate",
            "FAIL",
            f"Observed {ood['observed_error_count']} errors; {ood['excess_error_count']} above the frozen maximum.",
            "/OOD_failure_adjudication/excess_error_count",
        ),
        (
            "v3_retry_authority",
            "Retry under the consumed v3 role",
            "authority",
            "retry_authority",
            "BLOCKED",
            "The consumed development role is closed and may not be retried.",
            "/v3_retry_authorized",
        ),
        (
            "v3_calibration_authority",
            "Calibration access",
            "authority",
            "calibration_authority",
            "BLOCKED",
            "The development failure blocks calibration access.",
            "/calibration_authorized",
        ),
        (
            "v3_model_authority",
            "Model inference access",
            "authority",
            "model_inference_authority",
            "BLOCKED",
            "The development result does not authorize model inference.",
            "/model_inference_authorized",
        ),
    ]

    source_bindings: list[dict[str, Any]] = []
    gate_cells: list[dict[str, Any]] = []
    for (
        gate_id,
        label,
        family_id,
        endpoint_id,
        outcome,
        detail,
        pointer,
    ) in gate_definitions:
        binding_id = f"binding_{gate_id}"
        source_bindings.append(
            {
                "source_binding_id": binding_id,
                "view_id": "overview",
                "mark_id": f"gate_cell_{gate_id}",
                "display_field": endpoint_id,
                "source_artifact_id": review_id,
                "source_artifact_digest": review_digest,
                "source_schema_version": failure_review["schema_version"],
                "source_json_pointer": pointer,
                "observer_frame_id": frame_id,
                "split_role": "DEVELOPMENT",
                "evidence_class": failure_review["evidence_class"],
                "claim_classification": failure_review["claim_classification"],
            }
        )
        gate_cells.append(
            {
                "gate_id": gate_id,
                "label": label,
                "family_id": family_id,
                "observer_frame_id": frame_id,
                "split_role": "DEVELOPMENT",
                "endpoint_id": endpoint_id,
                "artifact_validity": "VALID",
                "gate_outcome": outcome,
                "evidence_maturity": "SYNTHETIC_DIAGNOSTIC",
                "authority_state": (
                    "VIEW_ONLY" if outcome == "PASS" else "EXECUTION_BLOCKED"
                ),
                "decision_detail": detail,
                "source_binding_id": binding_id,
            }
        )

    failure_ledger = [
        {
            "ledger_id": "ledger_lgd_high_noise_control_inversion",
            "kind": "GATE_FAILURE",
            "severity": "CRITICAL",
            "title": "High-noise LGD control inversion",
            "detail": str(lgd["recorded_minimum_localized_to"]),
            "gate_outcome": "FAIL",
            "source_binding_id": "binding_v3_lgd_ordering",
            "blocking": True,
        },
        {
            "ledger_id": "ledger_ood_finite_sample_overrun",
            "kind": "GATE_FAILURE",
            "severity": "HIGH",
            "title": "OOD error gate exceeded",
            "detail": str(ood["status"]),
            "gate_outcome": "FAIL",
            "source_binding_id": "binding_v3_ood_error_limit",
            "blocking": True,
        },
        {
            "ledger_id": "ledger_no_retry_boundary",
            "kind": "AUTHORITY_BLOCK",
            "severity": "CRITICAL",
            "title": "Consumed role cannot be retried",
            "detail": "A successor design requires a separate payload-free decision and fresh contract.",
            "gate_outcome": "BLOCKED",
            "source_binding_id": "binding_v3_retry_authority",
            "blocking": True,
        },
    ]

    read_model: dict[str, Any] = {
        "schema_version": READ_MODEL_SCHEMA_VERSION,
        "workspace_id": "neural_atlas_stage2g_v3_failure_review_v1",
        "created_at": created_at,
        "product_name": "Horizon Geometry Lab",
        "workspace_name": "Neural Atlas",
        "subject_ref": {
            "subject_id": execution_id,
            "subject_kind": "SYNTHETIC_DEVELOPMENT_EXECUTION",
            "label": "Stage 2G v3 preserved development failure",
        },
        "contract_ref": {
            "contract_id": READ_MODEL_CONTRACT_SCHEMA_VERSION,
            "path": str(CONTRACT_PATH),
            "canonical_sha256": canonical_json_sha256(contract),
        },
        "artifact_validity": "VALID",
        "gate_outcome": "FAIL",
        "evidence_maturity": "SYNTHETIC_DIAGNOSTIC",
        "authority_state": "EXECUTION_BLOCKED",
        "evidence_class": READ_MODEL_EVIDENCE_CLASS,
        "claim_classification": READ_MODEL_CLAIM_CLASSIFICATION,
        "scientific_claim_ready": False,
        "observer_frames": [frame],
        "lineage_nodes": lineage_nodes,
        "lineage_edges": lineage_edges,
        "source_bindings": source_bindings,
        "gate_cells": gate_cells,
        "failure_ledger": failure_ledger,
        "state_summary": {},
        "blockers": [
            "FAIL_DEVELOPMENT_CHECK",
            "NO_RETRY",
            "CALIBRATION_BLOCKED",
            "MODEL_INFERENCE_BLOCKED",
        ],
        "limitations": [
            "Aggregate-only synthetic development evidence.",
            "The exact failing cluster and missingness stratum are not recoverable from persisted aggregates.",
            "The OOD miss is a frozen gate failure and not a confirmed structural defect.",
            "This UI read model does not establish latent geometry, model behavior, steering, safety, or production readiness.",
        ],
        "raw_payloads_rendered": False,
    }
    read_model["state_summary"] = build_state_summary(read_model, contract)
    return read_model


def build_ui_state_gallery_read_model(
    *,
    state_fixture: dict[str, Any],
    contract: dict[str, Any],
) -> dict[str, Any]:
    if state_fixture.get("schema_version") != (
        "sno.neural_atlas_ui_state_gallery_fixture.v1"
    ):
        raise ValueError("state gallery adapter requires the v1 fixture schema")
    states = _dict_list(state_fixture.get("states"))
    if not states:
        raise ValueError("state gallery fixture requires at least one state")

    frame: dict[str, Any] = {
        "observer_frame_id": "neural_atlas_ui_state_gallery_frame_v1",
        "system": "synthetic_ui_state_gallery",
        "layer_or_state": "interface_contract",
        "token_or_time": "not_applicable",
        "distribution": "deterministic_ui_fixture",
        "projection": "metadata_only_state_projection",
        "metric": "not_applicable_ui_state",
        "sampling_or_density": "one_row_per_declared_state",
        "intervention_family": "none",
    }
    frame["canonical_sha256"] = canonical_json_sha256(frame)
    frame_id = str(frame["observer_frame_id"])
    fixture_digest = canonical_json_sha256(state_fixture)
    fixture_id = str(state_fixture.get("fixture_id"))
    node = {
        "artifact_id": fixture_id,
        "artifact_kind": "UI_STATE_FIXTURE",
        "label": "Deterministic Neural Atlas state gallery",
        "schema_version": state_fixture["schema_version"],
        "canonical_sha256": fixture_digest,
        "artifact_validity": "VALID",
        "gate_outcome": "NOT_RUN",
        "evidence_maturity": "CONTRACT",
        "authority_state": "VIEW_ONLY",
        "evidence_class": "NEURAL_ATLAS_UI_STATE_FIXTURE",
        "claim_classification": "ui_state_fixture_not_research_or_scientific_evidence",
    }

    bindings: list[dict[str, Any]] = []
    cells: list[dict[str, Any]] = []
    ledger: list[dict[str, Any]] = []
    for index, state in enumerate(states):
        state_id = str(state.get("state_id"))
        outcome = str(state.get("gate_outcome"))
        binding_id = f"binding_state_gallery_{state_id}"
        bindings.append(
            {
                "source_binding_id": binding_id,
                "view_id": "overview",
                "mark_id": f"state_gallery_{state_id}",
                "display_field": "gate_outcome",
                "source_artifact_id": fixture_id,
                "source_artifact_digest": fixture_digest,
                "source_schema_version": state_fixture["schema_version"],
                "source_json_pointer": f"/states/{index}/gate_outcome",
                "observer_frame_id": frame_id,
                "split_role": "CONTRACT_ONLY",
                "evidence_class": node["evidence_class"],
                "claim_classification": node["claim_classification"],
            }
        )
        cells.append(
            {
                "gate_id": f"state_gallery_{state_id}",
                "label": str(state.get("label")),
                "family_id": "ui_state_gallery",
                "observer_frame_id": frame_id,
                "split_role": "CONTRACT_ONLY",
                "endpoint_id": "ui_state_rendering",
                "artifact_validity": str(state.get("artifact_validity")),
                "gate_outcome": outcome,
                "evidence_maturity": "CONTRACT",
                "authority_state": str(state.get("authority_state")),
                "decision_detail": str(state.get("detail")),
                "source_binding_id": binding_id,
            }
        )
        if outcome in {"FAIL", "ABSTAIN", "BLOCKED", "MISSING"}:
            kind = {
                "FAIL": "GATE_FAILURE",
                "ABSTAIN": "ABSTENTION",
                "BLOCKED": "AUTHORITY_BLOCK",
                "MISSING": "MISSING_EVIDENCE",
            }[outcome]
            ledger.append(
                {
                    "ledger_id": f"ledger_state_gallery_{state_id}",
                    "kind": kind,
                    "severity": "INFO" if outcome == "ABSTAIN" else "HIGH",
                    "title": str(state.get("label")),
                    "detail": str(state.get("detail")),
                    "gate_outcome": outcome,
                    "source_binding_id": binding_id,
                    "blocking": outcome in {"FAIL", "BLOCKED", "MISSING"},
                }
            )

    read_model: dict[str, Any] = {
        "schema_version": READ_MODEL_SCHEMA_VERSION,
        "workspace_id": "neural_atlas_ui_state_gallery_v1",
        "created_at": str(state_fixture.get("created_at")),
        "product_name": "Horizon Geometry Lab",
        "workspace_name": "Neural Atlas",
        "subject_ref": {
            "subject_id": fixture_id,
            "subject_kind": "UI_STATE_FIXTURE",
            "label": "Evidence-state rendering gallery",
        },
        "contract_ref": {
            "contract_id": READ_MODEL_CONTRACT_SCHEMA_VERSION,
            "path": str(CONTRACT_PATH),
            "canonical_sha256": canonical_json_sha256(contract),
        },
        "artifact_validity": "VALID",
        "gate_outcome": "FAIL",
        "evidence_maturity": "CONTRACT",
        "authority_state": "VIEW_ONLY",
        "evidence_class": READ_MODEL_EVIDENCE_CLASS,
        "claim_classification": READ_MODEL_CLAIM_CLASSIFICATION,
        "scientific_claim_ready": False,
        "observer_frames": [frame],
        "lineage_nodes": [node],
        "lineage_edges": [],
        "source_bindings": bindings,
        "gate_cells": cells,
        "failure_ledger": ledger,
        "state_summary": {},
        "blockers": [
            "UI_FIXTURE_ONLY",
            "NO_RESEARCH_AUTHORITY",
        ],
        "limitations": [
            "Deterministic interface fixture only.",
            "Rows exercise visual states and contain no research measurements.",
        ],
        "raw_payloads_rendered": False,
    }
    read_model["state_summary"] = build_state_summary(read_model, contract)
    return read_model


def _html_text(value: Any) -> str:
    if value is None:
        return ""
    return html.escape(str(value))


def _status_class(value: Any) -> str:
    normalized = str(value).lower().replace("_", "-")
    if normalized in {"pass", "valid", "view-only"}:
        return "positive"
    if normalized in {"fail", "invalid", "execution-blocked"}:
        return "negative"
    if normalized in {"abstain", "separate-authorization-required"}:
        return "caution"
    if normalized in {"blocked"}:
        return "blocked"
    return "neutral"


def _status_badge(value: Any, *, label: str | None = None) -> str:
    text = str(label if label is not None else value)
    return (
        f'<span class="status {_status_class(value)}">'
        f'<span class="status-mark" aria-hidden="true"></span>{_html_text(text)}</span>'
    )


def _lineage_html(read_model: dict[str, Any]) -> str:
    nodes = _dict_list(read_model.get("lineage_nodes"))
    cards: list[str] = []
    for index, node in enumerate(nodes):
        arrow = (
            '<span class="lineage-arrow" aria-hidden="true">→</span>' if index else ""
        )
        cards.append(
            arrow
            + '<button class="lineage-node inspectable" type="button" '
            + f'data-artifact-id="{_html_text(node.get("artifact_id"))}">'
            + f'<span class="lineage-kind">{_html_text(node.get("artifact_kind"))}</span>'
            + f"<strong>{_html_text(node.get('label'))}</strong>"
            + '<span class="lineage-states">'
            + _status_badge(node.get("artifact_validity"))
            + _status_badge(node.get("gate_outcome"))
            + "</span>"
            + "</button>"
        )
    return "".join(cards)


def _gate_rows_html(read_model: dict[str, Any]) -> str:
    rows: list[str] = []
    for cell in _dict_list(read_model.get("gate_cells")):
        outcome = str(cell.get("gate_outcome"))
        rows.append(
            f'<tr data-outcome="{_html_text(outcome)}" data-gate-id="{_html_text(cell.get("gate_id"))}">'
            '<td class="gate-name"><button class="gate-select inspectable" type="button" '
            f'data-binding-id="{_html_text(cell.get("source_binding_id"))}">'
            f"<strong>{_html_text(cell.get('label'))}</strong>"
            f"<span>{_html_text(cell.get('gate_id'))}</span></button></td>"
            f"<td>{_html_text(cell.get('family_id'))}</td>"
            f"<td><code>{_html_text(cell.get('endpoint_id'))}</code></td>"
            f"<td>{_status_badge(outcome)}</td>"
            f"<td>{_status_badge(cell.get('artifact_validity'))}</td>"
            f"<td>{_status_badge(cell.get('authority_state'))}</td>"
            f'<td class="decision-detail">{_html_text(cell.get("decision_detail"))}</td>'
            "</tr>"
        )
    return "".join(rows)


def _ledger_html(read_model: dict[str, Any]) -> str:
    items: list[str] = []
    for entry in _dict_list(read_model.get("failure_ledger")):
        items.append(
            '<button class="ledger-entry inspectable" type="button" '
            f'data-binding-id="{_html_text(entry.get("source_binding_id"))}">'
            '<span class="ledger-topline">'
            f'<span class="severity severity-{_html_text(str(entry.get("severity")).lower())}">'
            f"{_html_text(entry.get('severity'))}</span>"
            f"{_status_badge(entry.get('gate_outcome'))}</span>"
            f"<strong>{_html_text(entry.get('title'))}</strong>"
            f"<span>{_html_text(entry.get('detail'))}</span>"
            "</button>"
        )
    return "".join(items)


def _state_count_html(read_model: dict[str, Any], outcome: str) -> str:
    counts = read_model.get("state_summary", {}).get("gate_outcome_counts", {})
    count = counts.get(outcome, 0) if isinstance(counts, dict) else 0
    return (
        '<button class="filter-control" type="button" '
        f'data-filter="{_html_text(outcome)}" aria-pressed="false">'
        f"{_status_badge(outcome)}<strong>{_html_text(count)}</strong></button>"
    )


def _safe_script_json(payload: dict[str, Any]) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).replace(
        "</", "<\\/"
    )


def render_evidence_cockpit(read_model: dict[str, Any]) -> str:
    frame = _dict_list(read_model.get("observer_frames"))[0]
    blockers = _string_list(read_model.get("blockers"))
    limitations = _string_list(read_model.get("limitations"))
    model_json = _safe_script_json(read_model)
    atlas_field_contract = load_atlas_field_contract()
    atlas_field_scene = build_atlas_field_scene(
        read_model=read_model,
        contract=atlas_field_contract,
    )
    atlas_field_html = render_atlas_field(atlas_field_scene)
    atlas_field_json = _safe_script_json(atlas_field_scene)
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src data:; base-uri 'none'; form-action 'none'">
  <meta name="color-scheme" content="dark">
  <title>Neural Atlas — Evidence cockpit</title>
  <style>
    :root {{
      --bg: #071014;
      --panel: #0b171c;
      --panel-2: #0e1d23;
      --line: #20333b;
      --line-strong: #35515c;
      --text: #e6edf0;
      --muted: #8fa3aa;
      --cyan: #5dd4d8;
      --cyan-soft: #12353a;
      --amber: #e9b657;
      --amber-soft: #382c16;
      --red: #ff6b64;
      --red-soft: #3e1d1e;
      --gray: #77868b;
      --focus: #a6f3f2;
      --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      --sans: Inter, ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }}
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; min-width: 1024px; background: var(--bg); color: var(--text); font: 13px/1.45 var(--sans); }}
    button, input {{ font: inherit; }}
    button {{ color: inherit; }}
    button:focus-visible {{ outline: 2px solid var(--focus); outline-offset: 2px; }}
    code {{ font-family: var(--mono); font-size: 11px; color: #b7c9ce; }}
    .context-bar {{ min-height: 68px; display: grid; grid-template-columns: minmax(300px, 1fr) auto; gap: 24px; align-items: center; padding: 10px 18px; border-bottom: 1px solid var(--line-strong); background: #091318; }}
    .brand {{ display: flex; align-items: center; gap: 14px; min-width: 0; }}
    .brand-mark {{ width: 34px; height: 34px; position: relative; border: 1px solid var(--cyan); background: radial-gradient(circle at 50% 50%, rgba(93,212,216,.18), transparent 58%); }}
    .brand-mark::before, .brand-mark::after {{ content: ""; position: absolute; inset: 7px; border: 1px solid var(--line-strong); transform: rotate(45deg); }}
    .brand-mark::after {{ inset: 12px; border-color: var(--cyan); }}
    .eyebrow {{ color: var(--cyan); text-transform: uppercase; letter-spacing: .13em; font: 600 10px/1 var(--mono); }}
    h1 {{ margin: 4px 0 0; font-size: 18px; letter-spacing: -.01em; }}
    .context-states {{ display: flex; gap: 7px; align-items: center; justify-content: end; flex-wrap: wrap; }}
    .status {{ display: inline-flex; align-items: center; gap: 6px; min-height: 24px; padding: 3px 8px; border: 1px solid var(--line-strong); background: #0a1418; font: 650 10px/1 var(--mono); letter-spacing: .04em; text-transform: uppercase; white-space: nowrap; }}
    .status-mark {{ width: 7px; height: 7px; border: 1px solid currentColor; }}
    .status.positive {{ color: var(--cyan); border-color: #28646a; background: var(--cyan-soft); }}
    .status.positive .status-mark {{ background: currentColor; }}
    .status.negative {{ color: var(--red); border-color: #773837; background: var(--red-soft); }}
    .status.negative .status-mark {{ background: currentColor; transform: rotate(45deg); }}
    .status.caution {{ color: var(--amber); border-color: #6f572b; background: var(--amber-soft); }}
    .status.caution .status-mark {{ border-radius: 50%; }}
    .status.blocked {{ color: #ff8a82; border-color: #6b3b3c; background: repeating-linear-gradient(135deg, #2d1b1c, #2d1b1c 5px, #231719 5px, #231719 10px); }}
    .status.neutral {{ color: #b2bfc3; }}
    .app-grid {{ display: grid; grid-template-columns: 184px minmax(650px, 1fr) 320px; min-height: calc(100vh - 112px); }}
    .sidebar {{ border-right: 1px solid var(--line); padding: 16px 12px; background: #081216; }}
    .nav-label {{ margin: 0 8px 8px; color: var(--muted); text-transform: uppercase; letter-spacing: .12em; font: 600 10px/1 var(--mono); }}
    .nav-item {{ width: 100%; display: flex; align-items: center; justify-content: space-between; padding: 9px 10px; border: 1px solid transparent; background: transparent; text-align: left; color: var(--muted); }}
    .nav-item.active {{ color: var(--text); border-color: var(--line-strong); background: var(--panel-2); box-shadow: inset 2px 0 0 var(--cyan); }}
    .nav-item[disabled] {{ opacity: .47; }}
    .nav-state {{ font: 600 9px/1 var(--mono); color: var(--muted); text-transform: uppercase; }}
    .workspace-meta {{ margin-top: 22px; padding: 12px 9px; border-top: 1px solid var(--line); color: var(--muted); }}
    .workspace-meta code {{ display: block; margin-top: 6px; overflow-wrap: anywhere; }}
    main {{ padding: 18px; min-width: 0; background-image: linear-gradient(rgba(53,81,92,.08) 1px, transparent 1px), linear-gradient(90deg, rgba(53,81,92,.07) 1px, transparent 1px); background-size: 34px 34px; }}
    .instrument-header {{ display: flex; align-items: end; justify-content: space-between; gap: 20px; margin-bottom: 14px; }}
    .instrument-header h2 {{ margin: 2px 0 0; font-size: 24px; letter-spacing: -.025em; }}
    .instrument-header p {{ margin: 4px 0 0; color: var(--muted); }}
    .view-ref {{ text-align: right; color: var(--muted); }}
    .view-ref code {{ display: block; max-width: 360px; overflow: hidden; text-overflow: ellipsis; }}
    .state-deck {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; margin-bottom: 12px; }}
    .state-card {{ min-height: 84px; padding: 11px 12px; border: 1px solid var(--line); background: rgba(11,23,28,.94); }}
    .state-card > span:first-child {{ display: block; color: var(--muted); text-transform: uppercase; letter-spacing: .09em; font: 600 9px/1 var(--mono); }}
    .state-card strong {{ display: block; margin: 9px 0 5px; font: 650 14px/1.1 var(--mono); }}
    .state-card small {{ color: var(--muted); }}
    .panel {{ margin-bottom: 12px; border: 1px solid var(--line); background: rgba(11,23,28,.96); }}
    .panel-head {{ display: flex; align-items: center; justify-content: space-between; gap: 16px; min-height: 42px; padding: 8px 12px; border-bottom: 1px solid var(--line); }}
    .panel-head h3 {{ margin: 0; font-size: 13px; letter-spacing: .015em; }}
    .panel-head span {{ color: var(--muted); font-size: 11px; }}
    .lineage {{ display: flex; align-items: stretch; gap: 8px; overflow-x: auto; padding: 12px; }}
    .lineage-node {{ min-width: 200px; max-width: 250px; display: flex; flex-direction: column; align-items: flex-start; gap: 7px; padding: 11px; border: 1px solid var(--line-strong); background: var(--panel-2); text-align: left; cursor: pointer; }}
    .lineage-node:hover {{ border-color: var(--cyan); }}
    .lineage-kind {{ color: var(--muted); font: 600 9px/1 var(--mono); letter-spacing: .08em; }}
    .lineage-states {{ display: flex; gap: 5px; flex-wrap: wrap; }}
    .lineage-arrow {{ align-self: center; color: var(--cyan); font: 18px/1 var(--mono); }}
    .filters {{ display: flex; gap: 6px; align-items: center; flex-wrap: wrap; }}
    .filter-control {{ display: inline-flex; align-items: center; gap: 7px; padding: 3px; border: 1px solid transparent; background: transparent; cursor: pointer; }}
    .filter-control strong {{ min-width: 16px; color: var(--muted); font: 600 11px/1 var(--mono); }}
    .filter-control[aria-pressed="true"] {{ border-color: var(--cyan); background: var(--cyan-soft); }}
    .table-wrap {{ max-width: 100%; overflow: auto; }}
    table {{ width: 100%; border-collapse: collapse; }}
    th {{ position: sticky; top: 0; padding: 8px 10px; background: #0d1a1f; color: var(--muted); text-align: left; text-transform: uppercase; letter-spacing: .07em; font: 600 9px/1 var(--mono); }}
    td {{ padding: 9px 10px; border-top: 1px solid var(--line); vertical-align: middle; color: #cad6da; }}
    tbody tr:hover {{ background: rgba(93,212,216,.035); }}
    tbody tr.is-hidden {{ display: none; }}
    .gate-name {{ min-width: 215px; }}
    .gate-select {{ display: block; width: 100%; border: 0; background: transparent; padding: 0; text-align: left; cursor: pointer; }}
    .gate-select strong {{ display: block; color: var(--text); font-size: 12px; }}
    .gate-select span {{ display: block; margin-top: 3px; color: var(--muted); font: 10px/1.2 var(--mono); }}
    .decision-detail {{ min-width: 260px; color: var(--muted); }}
    .ledger-grid {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 8px; padding: 12px; }}
    .ledger-entry {{ min-width: 0; min-height: 132px; display: flex; flex-direction: column; align-items: flex-start; gap: 8px; padding: 11px; border: 1px solid #593034; background: #1b1416; text-align: left; cursor: pointer; }}
    .ledger-entry:hover {{ border-color: var(--red); }}
    .ledger-entry > span:last-child {{ color: #b7a3a5; }}
    .ledger-entry code, .ledger-entry span {{ max-width: 100%; overflow-wrap: anywhere; }}
    .ledger-topline {{ width: 100%; display: flex; justify-content: space-between; gap: 8px; }}
    .severity {{ font: 700 9px/24px var(--mono); letter-spacing: .08em; }}
    .severity-critical {{ color: var(--red); }}
    .severity-high {{ color: var(--amber); }}
    .atlas-visual {{ min-width: 0; }}
    .atlas-visual-header {{ display: flex; align-items: end; justify-content: space-between; gap: 24px; margin-bottom: 12px; }}
    .atlas-visual-header h2 {{ margin: 3px 0 0; font-size: clamp(28px, 3.2vw, 46px); line-height: .94; letter-spacing: -.045em; }}
    .atlas-visual-header p {{ max-width: 680px; margin: 9px 0 0; color: var(--muted); }}
    .atlas-lens-controls {{ display: inline-flex; padding: 3px; border: 1px solid var(--line-strong); background: #071014; }}
    .atlas-lens-controls button {{ min-width: 94px; padding: 7px 10px; border: 0; border-right: 1px solid var(--line); background: transparent; color: var(--muted); cursor: pointer; font: 650 10px/1 var(--mono); letter-spacing: .06em; text-transform: uppercase; }}
    .atlas-lens-controls button:last-child {{ border-right: 0; }}
    .atlas-lens-controls button[aria-pressed="true"] {{ background: var(--cyan-soft); color: var(--cyan); box-shadow: inset 0 -2px 0 var(--cyan); }}
    .atlas-disclaimer {{ display: flex; gap: 8px; margin-bottom: 10px; padding: 8px 10px; border-left: 2px solid var(--amber); background: rgba(56,44,22,.52); color: #c8b88f; font: 10px/1.4 var(--mono); }}
    .atlas-disclaimer strong {{ color: var(--amber); text-transform: uppercase; letter-spacing: .06em; }}
    .atlas-scene-grid {{ display: grid; grid-template-columns: minmax(0, 1fr); gap: 10px; }}
    .atlas-stage {{ position: relative; min-width: 0; min-height: 540px; overflow: hidden; border: 1px solid #31535d; background: #061015; box-shadow: inset 0 0 80px rgba(0,0,0,.42), 0 18px 50px rgba(0,0,0,.18); }}
    .atlas-stage::before {{ content: ""; position: absolute; z-index: 1; inset: 0; pointer-events: none; background: linear-gradient(90deg, rgba(93,212,216,.06), transparent 19%, transparent 81%, rgba(255,107,100,.05)); box-shadow: inset 0 0 0 1px rgba(93,212,216,.04); }}
    .atlas-field-svg {{ display: block; width: 100%; height: 100%; min-height: 540px; }}
    .atlas-depth-planes path {{ fill: none; stroke: #5dd4d8; stroke-width: 1; stroke-opacity: .1; }}
    .atlas-stratum-line {{ fill: none; stroke-width: 1.5; stroke-dasharray: 2 8; opacity: .58; }}
    .atlas-stratum-line.stratum-supported {{ stroke: var(--cyan); }}
    .atlas-stratum-line.stratum-fracture {{ stroke: var(--red); stroke-dasharray: 12 5 2 5; }}
    .atlas-stratum-line.stratum-authority-boundary {{ stroke: var(--amber); }}
    .atlas-stratum-line.stratum-unresolved {{ stroke: var(--gray); }}
    .atlas-stratum-label, .atlas-axis-label {{ fill: #759098; font: 600 9px var(--mono); letter-spacing: .11em; text-transform: uppercase; }}
    .atlas-axis-label {{ text-anchor: end; fill: #547079; font-size: 8px; }}
    .atlas-thread {{ fill: none; stroke: #5dd4d8; stroke-width: 1; stroke-opacity: .17; transition: opacity .24s ease, stroke-width .24s ease; }}
    .atlas-thread.outcome-fail {{ stroke: var(--red); stroke-opacity: .32; }}
    .atlas-thread.outcome-blocked {{ stroke: var(--amber); stroke-opacity: .22; stroke-dasharray: 4 5; }}
    .atlas-aperture ellipse, .atlas-aperture circle:not(.atlas-aperture-field), .atlas-aperture path {{ fill: none; stroke: var(--cyan); stroke-width: 1; stroke-opacity: .36; transform-origin: 600px 280px; }}
    .atlas-aperture ellipse:first-of-type {{ animation: atlas-orbit 16s linear infinite; }}
    .atlas-aperture ellipse:nth-of-type(2) {{ animation: atlas-orbit-reverse 20s linear infinite; }}
    .atlas-aperture circle:not(.atlas-aperture-field) {{ fill: #d6ffff; fill-opacity: .5; filter: url(#atlas-glow); animation: atlas-breathe 4.6s ease-in-out infinite; }}
    .atlas-mark {{ cursor: pointer; transition: opacity .26s ease, filter .26s ease; transform-box: fill-box; transform-origin: center; }}
    .atlas-mark:focus {{ outline: none; filter: url(#atlas-glow); }}
    .atlas-mark:focus .atlas-halo {{ stroke-width: 2.5; stroke-opacity: .95; }}
    .atlas-halo {{ fill: none; stroke: var(--cyan); stroke-width: 1; stroke-opacity: .28; transform-box: fill-box; transform-origin: center; animation: atlas-node-breathe 3.8s ease-in-out infinite; }}
    .atlas-core {{ fill: #aafcff; fill-opacity: .82; stroke: #e4ffff; stroke-width: 1.3; filter: url(#atlas-glow); }}
    .atlas-tick, .atlas-cross {{ fill: none; stroke: #a9c2c8; stroke-width: 1; }}
    .atlas-endpoint {{ fill: #d7e7ea; font: 650 10px var(--mono); }}
    .atlas-state-label {{ fill: #78919a; font: 650 8px var(--mono); letter-spacing: .1em; }}
    .atlas-mark.outcome-fail .atlas-halo, .atlas-mark.outcome-fail .atlas-core {{ stroke: var(--red); }}
    .atlas-mark.outcome-fail .atlas-core {{ fill: #ff6b64; }}
    .atlas-mark.outcome-fail .atlas-state-label {{ fill: #ff918b; }}
    .atlas-mark.outcome-fail .atlas-halo {{ animation: atlas-fracture-pulse 2.1s ease-out infinite; }}
    .atlas-mark.outcome-blocked .atlas-halo, .atlas-mark.outcome-blocked .atlas-core {{ stroke: var(--amber); }}
    .atlas-mark.outcome-blocked .atlas-core {{ fill: #2e2514; }}
    .atlas-mark.outcome-blocked .atlas-cross {{ stroke: var(--amber); }}
    .atlas-mark.outcome-blocked .atlas-state-label {{ fill: #e9b657; }}
    .atlas-stage[data-lens="FRACTURE"] .atlas-mark:not(.outcome-fail):not(.outcome-blocked) {{ opacity: .16; }}
    .atlas-stage[data-lens="FRACTURE"] .atlas-mark.outcome-fail, .atlas-stage[data-lens="FRACTURE"] .atlas-mark.outcome-blocked {{ filter: url(#atlas-glow); }}
    .atlas-stage[data-lens="PROVENANCE"] .atlas-thread {{ stroke-opacity: .68; stroke-width: 1.7; }}
    .atlas-stage[data-lens="PROVENANCE"] .atlas-aperture-field {{ opacity: .34; }}
    .atlas-scan line {{ stroke: #8effff; stroke-width: 1; stroke-opacity: .65; }}
    .atlas-scan rect {{ fill: url(#atlas-aperture-gradient); opacity: .12; }}
    .atlas-scan {{ animation: atlas-scan 11s linear infinite; }}
    .atlas-stage-chrome {{ position: absolute; z-index: 2; left: 14px; right: 14px; display: flex; justify-content: space-between; gap: 18px; pointer-events: none; color: #6f8991; font: 9px/1.35 var(--mono); letter-spacing: .06em; text-transform: uppercase; }}
    .atlas-stage-chrome code {{ max-width: 68%; overflow: hidden; color: #9eb7bd; text-overflow: ellipsis; white-space: nowrap; }}
    .atlas-stage-chrome-top {{ top: 12px; }}
    .atlas-stage-chrome-bottom {{ bottom: 11px; }}
    .atlas-telemetry {{ min-width: 0; display: grid; grid-template-columns: 150px minmax(300px, 1.35fr) minmax(250px, 1fr) 150px; gap: 14px; padding: 14px; border: 1px solid var(--line-strong); background: linear-gradient(90deg, #0b1b20, #091318); }}
    .atlas-telemetry-head {{ display: flex; align-items: center; justify-content: space-between; gap: 12px; padding-bottom: 12px; border-bottom: 1px solid var(--line); }}
    .atlas-telemetry-head strong {{ color: var(--text); font: 650 11px/1 var(--mono); }}
    .atlas-telemetry dl {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); margin: 0; }}
    .atlas-telemetry dl div {{ display: flex; flex-direction: column; justify-content: center; gap: 8px; padding: 0 12px; border-left: 1px solid var(--line); }}
    .atlas-telemetry dt {{ color: var(--muted); font: 10px/1 var(--mono); text-transform: uppercase; }}
    .atlas-telemetry dd {{ margin: 0; font: 650 24px/.9 var(--mono); }}
    .atlas-count-positive {{ color: var(--cyan); }}
    .atlas-count-negative {{ color: var(--red); }}
    .atlas-count-caution {{ color: var(--amber); }}
    .atlas-frame-signature {{ display: grid; align-content: center; gap: 5px; padding-left: 14px; border-left: 1px solid var(--line); }}
    .atlas-frame-signature span {{ color: var(--muted); font: 650 8px/1 var(--mono); letter-spacing: .09em; text-transform: uppercase; }}
    .atlas-frame-signature code {{ overflow-wrap: anywhere; color: #b9cdd2; }}
    .atlas-legend {{ display: grid; align-content: center; gap: 8px; padding-left: 14px; border-left: 1px solid var(--line); }}
    .atlas-legend span {{ display: flex; align-items: center; gap: 8px; color: var(--muted); font: 9px/1 var(--mono); text-transform: uppercase; }}
    .atlas-legend-mark {{ width: 9px; height: 9px; display: inline-block; border: 1px solid currentColor; }}
    .atlas-legend-mark.pass {{ color: var(--cyan); border-radius: 50%; background: var(--cyan); }}
    .atlas-legend-mark.fail {{ color: var(--red); background: var(--red); transform: rotate(45deg); }}
    .atlas-legend-mark.blocked {{ color: var(--amber); background: repeating-linear-gradient(135deg, transparent, transparent 2px, currentColor 2px, currentColor 3px); }}
    .atlas-telemetry > p {{ display: none; }}
    @keyframes atlas-orbit {{ to {{ transform: rotate(360deg); }} }}
    @keyframes atlas-orbit-reverse {{ to {{ transform: rotate(-360deg); }} }}
    @keyframes atlas-breathe {{ 0%, 100% {{ opacity: .62; }} 50% {{ opacity: 1; }} }}
    @keyframes atlas-node-breathe {{ 0%, 100% {{ transform: scale(.86); opacity: .24; }} 50% {{ transform: scale(1.08); opacity: .5; }} }}
    @keyframes atlas-fracture-pulse {{ 0% {{ transform: scale(.72); opacity: .72; }} 80%, 100% {{ transform: scale(1.28); opacity: .05; }} }}
    @keyframes atlas-scan {{ from {{ transform: translateX(-170px); }} to {{ transform: translateX(1200px); }} }}
    .inspector {{ border-left: 1px solid var(--line); padding: 16px; background: #091318; overflow: auto; }}
    .inspector h2 {{ margin: 2px 0 4px; font-size: 16px; }}
    .inspector-intro {{ margin: 0 0 16px; color: var(--muted); }}
    .inspector-grid {{ margin: 0; }}
    .inspector-grid div {{ padding: 9px 0; border-top: 1px solid var(--line); }}
    .inspector-grid dt {{ color: var(--muted); text-transform: uppercase; letter-spacing: .08em; font: 600 9px/1 var(--mono); }}
    .inspector-grid dd {{ margin: 5px 0 0; overflow-wrap: anywhere; }}
    .inspector-grid dd.mono {{ font: 10px/1.45 var(--mono); color: #bed0d4; }}
    .frame-box {{ margin-top: 16px; padding: 11px; border: 1px solid var(--line-strong); background: var(--panel); }}
    .frame-box h3 {{ margin: 0 0 9px; font-size: 11px; }}
    .frame-box p {{ margin: 4px 0; color: var(--muted); }}
    .frame-box code {{ display: block; color: var(--text); overflow-wrap: anywhere; word-break: break-word; }}
    .export-box {{ margin-top: 16px; padding: 11px; border: 1px solid var(--line-strong); background: var(--panel); }}
    .export-box h3 {{ margin: 0 0 7px; font-size: 11px; }}
    .export-box p {{ margin: 5px 0 9px; color: var(--muted); font-size: 11px; }}
    .export-box textarea {{ width: 100%; min-height: 70px; resize: vertical; padding: 8px; border: 1px solid var(--line-strong); background: #071014; color: var(--text); font: 11px/1.4 var(--sans); }}
    .export-actions {{ display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px; }}
    .export-action {{ padding: 6px 8px; border: 1px solid #28646a; background: var(--cyan-soft); color: var(--cyan); cursor: pointer; font: 650 9px/1 var(--mono); text-transform: uppercase; }}
    .export-state {{ display: block; margin-top: 8px; color: var(--amber); font: 10px/1.4 var(--mono); }}
    .limitations {{ margin: 16px 0 0; padding: 0; list-style: none; }}
    .limitations li {{ padding: 7px 0 7px 14px; border-top: 1px solid var(--line); color: var(--muted); position: relative; }}
    .limitations li::before {{ content: "—"; position: absolute; left: 0; color: var(--amber); }}
    .status-rail {{ min-height: 44px; display: flex; align-items: center; gap: 10px; padding: 7px 18px; border-top: 1px solid var(--line-strong); background: #0b1317; overflow-x: auto; }}
    .status-rail strong {{ white-space: nowrap; color: var(--red); font: 650 10px/1 var(--mono); text-transform: uppercase; letter-spacing: .08em; }}
    .blocker {{ padding: 4px 8px; border-left: 2px solid var(--red); background: var(--red-soft); font: 10px/1.2 var(--mono); white-space: nowrap; }}
    .authority-note {{ margin-left: auto; color: var(--muted); white-space: nowrap; }}
    .filter-warning {{ display: none; padding: 7px 12px; border-top: 1px solid #6f572b; background: var(--amber-soft); color: var(--amber); }}
    .filter-warning.visible {{ display: block; }}
    @media (max-width: 1260px) {{
      .app-grid {{ grid-template-columns: 164px minmax(620px, 1fr); }}
      .nav-item {{ padding-inline: 6px; font-size: 12px; }}
      .nav-state {{ font-size: 8px; }}
      .inspector {{ grid-column: 1 / -1; border-left: 0; border-top: 1px solid var(--line); }}
      .ledger-grid {{ grid-template-columns: 1fr; }}
      .atlas-stage, .atlas-field-svg {{ min-height: 520px; }}
      .atlas-telemetry {{ grid-template-columns: 130px minmax(290px, 1.4fr) minmax(220px, 1fr); gap: 10px; }}
      .atlas-telemetry-head, .atlas-telemetry dl, .atlas-frame-signature, .atlas-legend {{ min-width: 0; }}
      .atlas-legend {{ display: none; }}
    }}
    @media print {{
      :root {{ --bg: #fff; --panel: #fff; --panel-2: #f5f7f8; --line: #ccd4d7; --line-strong: #9aa9ae; --text: #101619; --muted: #526067; }}
      body {{ min-width: 0; background: white; color: #101619; }}
      .sidebar, .filters, .atlas-lens-controls {{ display: none; }}
      .app-grid {{ display: block; }}
      .context-bar, .inspector, .status-rail, main {{ background: white; }}
      main {{ padding: 10px 0; background-image: none; }}
      .panel, .state-card, .atlas-stage {{ break-inside: avoid; background: white; }}
      .atlas-telemetry {{ margin-top: 8px; }}
    }}
    @media (prefers-reduced-motion: reduce) {{
      * {{ scroll-behavior: auto !important; }}
      .atlas-aperture *, .atlas-halo, .atlas-scan {{ animation: none !important; }}
    }}
  </style>
</head>
<body data-schema-version="{_html_text(EVIDENCE_COCKPIT_SCHEMA_VERSION)}">
  <header class="context-bar">
    <div class="brand">
      <span class="brand-mark" aria-hidden="true"></span>
      <div><span class="eyebrow">{_html_text(read_model.get("product_name"))}</span><h1>Neural Atlas · {_html_text(read_model.get("subject_ref", {}).get("label"))}</h1></div>
    </div>
    <div class="context-states" aria-label="Workspace state">
      {_status_badge(read_model.get("artifact_validity"), label="Artifact " + str(read_model.get("artifact_validity")))}
      {_status_badge(read_model.get("gate_outcome"), label="Gate " + str(read_model.get("gate_outcome")))}
      {_status_badge(read_model.get("evidence_maturity"))}
      {_status_badge(read_model.get("authority_state"), label="Authority " + str(read_model.get("authority_state")))}
    </div>
  </header>
  <div class="app-grid">
    <nav class="sidebar" aria-label="Neural Atlas instruments">
      <p class="nav-label">Instruments</p>
      <button class="nav-item active" type="button" data-view-target="overview" aria-current="page"><span>Overview</span><span class="nav-state">Live</span></button>
      <button class="nav-item" type="button" disabled><span>Frames</span><span class="nav-state">Next</span></button>
      <button class="nav-item" type="button" data-view-target="atlas_field"><span>Atlas</span><span class="nav-state">Visual α</span></button>
      <button class="nav-item" type="button" disabled><span>Shadows</span><span class="nav-state">Planned</span></button>
      <button class="nav-item" type="button" disabled><span>Tomography</span><span class="nav-state">Planned</span></button>
      <button class="nav-item" type="button" disabled><span>Reconstruction</span><span class="nav-state">Planned</span></button>
      <button class="nav-item" type="button" disabled><span>Evidence</span><span class="nav-state">Next</span></button>
      <div class="workspace-meta"><span class="nav-label">Pinned workspace</span><code>{_html_text(read_model.get("workspace_id"))}</code><code>{_html_text(read_model.get("created_at"))}</code></div>
    </nav>
    <main>
      <div class="instrument-view" id="overview-view" data-view="overview">
        <div class="instrument-header">
        <div><span class="eyebrow">Read-only instrument</span><h2>Evidence cockpit</h2><p>Valid package, failed gate, preserved authority boundary.</p></div>
        <div class="view-ref">Read model<code>{_html_text(read_model.get("schema_version"))}</code></div>
      </div>
        <section class="state-deck" aria-label="Four-axis state model">
        <article class="state-card"><span>Artifact validity</span><strong>{_html_text(read_model.get("artifact_validity"))}</strong><small>Software contract satisfied</small></article>
        <article class="state-card"><span>Gate outcome</span><strong>{_html_text(read_model.get("gate_outcome"))}</strong><small>Frozen development decision</small></article>
        <article class="state-card"><span>Evidence maturity</span><strong>{_html_text(read_model.get("evidence_maturity"))}</strong><small>Not model-facing evidence</small></article>
        <article class="state-card"><span>Authority</span><strong>{_html_text(read_model.get("authority_state"))}</strong><small>View only</small></article>
      </section>
        <section class="panel">
        <div class="panel-head"><h3>Evidence lineage</h3><span>Plan → execution → adjudication</span></div>
        <div class="lineage">{_lineage_html(read_model)}</div>
      </section>
        <section class="panel">
        <div class="panel-head">
          <div><h3>Gate matrix</h3><span>Declared order · no automatic winner selection</span></div>
          <div class="filters" aria-label="Gate filters">
            <button class="filter-control" type="button" data-filter="ALL" aria-pressed="true"><span class="status neutral"><span class="status-mark"></span>All</span></button>
            {_state_count_html(read_model, "FAIL")}
            {_state_count_html(read_model, "BLOCKED")}
            {_state_count_html(read_model, "PASS")}
            {_state_count_html(read_model, "ABSTAIN")}
          </div>
        </div>
        <div class="filter-warning" role="status">Failures are hidden by the current filter. Select All or Fail to restore them.</div>
        <div class="table-wrap"><table>
          <thead><tr><th>Gate</th><th>Family</th><th>Endpoint</th><th>Outcome</th><th>Artifact</th><th>Authority</th><th>Decision detail</th></tr></thead>
          <tbody>{_gate_rows_html(read_model)}</tbody>
        </table></div>
      </section>
        <section class="panel">
        <div class="panel-head"><h3>Failure and abstention ledger</h3><span>Blocking evidence remains visible</span></div>
        <div class="ledger-grid">{_ledger_html(read_model)}</div>
        </section>
      </div>
      <div class="instrument-view" id="atlas-field-view" data-view="atlas_field" hidden>
        {atlas_field_html}
      </div>
    </main>
    <aside class="inspector" aria-live="polite">
      <span class="eyebrow">Selected evidence</span>
      <h2>Evidence inspector</h2>
      <p class="inspector-intro">Select a gate, ledger entry, or lineage node to inspect its exact source binding.</p>
      <dl class="inspector-grid">
        <div><dt>Selection</dt><dd id="inspect-label">No mark selected</dd></div>
        <div><dt>Rendered value</dt><dd id="inspect-value">—</dd></div>
        <div><dt>Source artifact</dt><dd id="inspect-artifact" class="mono">—</dd></div>
        <div><dt>Canonical digest</dt><dd id="inspect-digest" class="mono">—</dd></div>
        <div><dt>Source schema</dt><dd id="inspect-schema" class="mono">—</dd></div>
        <div><dt>Source pointer</dt><dd id="inspect-pointer" class="mono">—</dd></div>
        <div><dt>Evidence class</dt><dd id="inspect-evidence" class="mono">—</dd></div>
        <div><dt>Claim classification</dt><dd id="inspect-claim" class="mono">—</dd></div>
        <div><dt>Split role</dt><dd id="inspect-split">—</dd></div>
      </dl>
      <section class="frame-box">
        <h3>Observer frame</h3>
        <p><code>{_html_text(frame.get("observer_frame_id"))}</code></p>
        <p>{_html_text(frame.get("system"))} · {_html_text(frame.get("layer_or_state"))}</p>
        <p>{_html_text(frame.get("projection"))}</p>
        <p>{_html_text(frame.get("metric"))}</p>
        <p><code>{_html_text(frame.get("canonical_sha256"))}</code></p>
      </section>
      <section class="export-box" aria-labelledby="view-state-export-heading">
        <h3 id="view-state-export-heading">Metadata-only view-state export</h3>
        <p>Records the current filter, selected source binding, observer frame, and an optional reviewer annotation. Notes never become source evidence.</p>
        <label class="nav-label" for="reviewer-annotation">Reviewer annotation</label>
        <textarea id="reviewer-annotation" maxlength="2000" placeholder="Optional review note; not source evidence"></textarea>
        <div class="export-actions">
          <button class="export-action" type="button" data-export-format="JSON">Export JSON</button>
          <button class="export-action" type="button" data-export-format="HTML">Export HTML</button>
          <button class="export-action" type="button" data-export-format="MARKDOWN">Export Markdown</button>
        </div>
        <output id="export-state" class="export-state">All gates visible · hidden failures 0</output>
      </section>
      <ul class="limitations">{"".join(f"<li>{_html_text(item)}</li>" for item in limitations)}</ul>
    </aside>
  </div>
  <footer class="status-rail">
    <strong>Claim blockers</strong>
    {"".join(f'<span class="blocker">{_html_text(blocker)}</span>' for blocker in blockers)}
    <span class="authority-note">No research execution authority · No metric recomputation</span>
  </footer>
  <script id="read-model-data" type="application/json">{model_json}</script>
  <script id="atlas-field-scene-data" type="application/json">{atlas_field_json}</script>
  <script>
    (() => {{
      const model = JSON.parse(document.getElementById('read-model-data').textContent);
      const atlasFieldScene = JSON.parse(document.getElementById('atlas-field-scene-data').textContent);
      const bindingById = Object.fromEntries(model.source_bindings.map(item => [item.source_binding_id, item]));
      const artifactById = Object.fromEntries(model.lineage_nodes.map(item => [item.artifact_id, item]));
      const gateByBinding = Object.fromEntries(model.gate_cells.map(item => [item.source_binding_id, item]));
      const ledgerByBinding = Object.fromEntries(model.failure_ledger.map(item => [item.source_binding_id, item]));
      let selectedBindingId = null;
      let currentFilter = 'ALL';
      let currentInstrument = 'OVERVIEW';
      const setText = (id, value) => {{ document.getElementById(id).textContent = value ?? '—'; }};
      const inspectBinding = (bindingId) => {{
        const binding = bindingById[bindingId];
        if (!binding) return;
        selectedBindingId = bindingId;
        const gate = gateByBinding[bindingId];
        const ledger = ledgerByBinding[bindingId];
        setText('inspect-label', gate?.label ?? ledger?.title ?? binding.mark_id);
        setText('inspect-value', gate?.decision_detail ?? ledger?.detail ?? binding.display_field);
        setText('inspect-artifact', binding.source_artifact_id);
        setText('inspect-digest', binding.source_artifact_digest);
        setText('inspect-schema', binding.source_schema_version);
        setText('inspect-pointer', binding.source_json_pointer);
        setText('inspect-evidence', binding.evidence_class);
        setText('inspect-claim', binding.claim_classification);
        setText('inspect-split', binding.split_role);
      }};
      document.querySelectorAll('[data-binding-id]').forEach(button => {{
        button.addEventListener('click', () => inspectBinding(button.dataset.bindingId));
      }});
      document.querySelectorAll('.atlas-mark[data-binding-id]').forEach(mark => {{
        mark.addEventListener('keydown', event => {{
          if (event.key === 'Enter' || event.key === ' ') {{
            event.preventDefault();
            inspectBinding(mark.dataset.bindingId);
          }}
        }});
      }});
      document.querySelectorAll('[data-artifact-id]').forEach(button => {{
        button.addEventListener('click', () => {{
          const artifact = artifactById[button.dataset.artifactId];
          if (!artifact) return;
          setText('inspect-label', artifact.label);
          setText('inspect-value', artifact.gate_outcome + ' · ' + artifact.artifact_validity);
          setText('inspect-artifact', artifact.artifact_id);
          setText('inspect-digest', artifact.canonical_sha256);
          setText('inspect-schema', artifact.schema_version);
          setText('inspect-pointer', 'lineage node');
          setText('inspect-evidence', artifact.evidence_class);
          setText('inspect-claim', artifact.claim_classification);
          setText('inspect-split', 'DEVELOPMENT');
        }});
      }});
      const controls = [...document.querySelectorAll('[data-filter]')];
      const rows = [...document.querySelectorAll('tbody tr[data-outcome]')];
      const warning = document.querySelector('.filter-warning');
      controls.forEach(control => control.addEventListener('click', () => {{
        const filter = control.dataset.filter;
        currentFilter = filter;
        controls.forEach(item => item.setAttribute('aria-pressed', String(item === control)));
        rows.forEach(row => row.classList.toggle('is-hidden', filter !== 'ALL' && row.dataset.outcome !== filter));
        const hiddenFailures = model.gate_cells.filter(item => item.gate_outcome === 'FAIL' && filter !== 'ALL' && filter !== 'FAIL').length;
        warning.classList.toggle('visible', hiddenFailures > 0);
        setText('export-state', `${{filter === 'ALL' ? 'All gates visible' : `Filter ${{filter}} active`}} · hidden failures ${{hiddenFailures}}`);
      }}));
      const viewControls = [...document.querySelectorAll('[data-view-target]')];
      const instrumentViews = [...document.querySelectorAll('.instrument-view[data-view]')];
      const setActiveView = viewId => {{
        instrumentViews.forEach(view => {{ view.hidden = view.dataset.view !== viewId; }});
        viewControls.forEach(control => {{
          const active = control.dataset.viewTarget === viewId;
          control.classList.toggle('active', active);
          if (active) control.setAttribute('aria-current', 'page');
          else control.removeAttribute('aria-current');
        }});
        currentInstrument = viewId === 'atlas_field' ? 'ATLAS_FIELD' : 'OVERVIEW';
      }};
      viewControls.forEach(control => control.addEventListener('click', () => setActiveView(control.dataset.viewTarget)));
      const atlasLensCopy = {{
        STRUCTURE: 'Structure lens · all source-bound marks visible',
        FRACTURE: 'Fracture lens · failed and blocked marks emphasized; no state hidden',
        PROVENANCE: 'Provenance lens · presentation threads emphasized; select any mark for its exact source'
      }};
      const atlasStage = document.getElementById('atlas-field');
      const atlasLensStatus = document.getElementById('atlas-lens-status');
      document.querySelectorAll('[data-atlas-lens]').forEach(control => control.addEventListener('click', () => {{
        const lens = control.dataset.atlasLens;
        if (!atlasFieldScene || !['STRUCTURE', 'FRACTURE', 'PROVENANCE'].includes(lens)) return;
        atlasStage.dataset.lens = lens;
        document.querySelectorAll('[data-atlas-lens]').forEach(item => item.setAttribute('aria-pressed', String(item === control)));
        atlasLensStatus.textContent = atlasLensCopy[lens];
      }}));
      const canonical = value => {{
        if (Array.isArray(value)) return '[' + value.map(canonical).join(',') + ']';
        if (value && typeof value === 'object') return '{{' + Object.keys(value).sort().map(key => JSON.stringify(key) + ':' + canonical(value[key])).join(',') + '}}';
        return JSON.stringify(value);
      }};
      const sha256 = async value => {{
        const bytes = new TextEncoder().encode(value);
        const digest = await crypto.subtle.digest('SHA-256', bytes);
        return [...new Uint8Array(digest)].map(byte => byte.toString(16).padStart(2, '0')).join('');
      }};
      const safeBinding = binding => {{
        const fields = ['source_binding_id', 'view_id', 'mark_id', 'display_field', 'source_artifact_id', 'source_artifact_digest', 'source_schema_version', 'source_json_pointer', 'observer_frame_id', 'split_role', 'evidence_class', 'claim_classification'];
        return Object.fromEntries(fields.map(field => [field, binding[field]]));
      }};
      const buildViewState = async () => {{
        const visibleCells = model.gate_cells.filter(item => currentFilter === 'ALL' || item.gate_outcome === currentFilter);
        const hiddenCells = model.gate_cells.filter(item => !visibleCells.includes(item));
        const visibleBindingIds = new Set(visibleCells.map(item => item.source_binding_id));
        const selectedBinding = selectedBindingId ? bindingById[selectedBindingId] : null;
        const selectedGate = selectedBindingId ? gateByBinding[selectedBindingId] : null;
        const noteBody = document.getElementById('reviewer-annotation').value.trim();
        const annotations = [];
        if (noteBody) {{
          const identity = {{body: noteBody, created_at: model.created_at, classification: 'REVIEWER_ANNOTATION_NOT_SOURCE_EVIDENCE'}};
          annotations.push({{annotation_id: 'reviewer_annotation_' + (await sha256(canonical(identity))).slice(0, 20), ...identity}});
        }}
        const payload = {{
          schema_version: 'sno.neural_atlas_view_state.v1',
          created_at: model.created_at,
          contract_ref: {{
            path: 'protocols/product_contracts/neural_atlas_view_state_v1.json',
            canonical_sha256: '9b427357004817139167f0f1ce440b8e71bddf7fea475384c55bf5741a46c82b'
          }},
          workspace_ref: {{
            workspace_id: model.workspace_id,
            workspace_manifest_schema_version: 'sno.neural_atlas_workspace_manifest.v1',
            workspace_manifest_contract_path: 'protocols/product_contracts/neural_atlas_workspace_manifest_v1.json',
            workspace_manifest_contract_digest: '31e544a0ef208849374f0329e3ad48577e133cc64a4b4785c3a4a60ed8de79c2',
            read_model_digest: await sha256(canonical(model))
          }},
          selected_instrument: currentInstrument,
          selected_mark: selectedBinding ? {{
            source_binding: safeBinding(selectedBinding),
            display_label: selectedGate?.label ?? selectedBinding.mark_id,
            rendered_value: selectedGate?.decision_detail ?? selectedBinding.display_field
          }} : null,
          filters: {{gate_outcome: currentFilter}},
          sort: {{field: 'PROTOCOL_ORDER', direction: 'ASC'}},
          visibility_summary: {{
            total_gate_count: model.gate_cells.length,
            visible_gate_count: visibleCells.length,
            hidden_gate_count: hiddenCells.length,
            visible_gate_ids: visibleCells.map(item => item.gate_id),
            hidden_failure_count: hiddenCells.filter(item => item.gate_outcome === 'FAIL').length,
            hidden_missing_count: hiddenCells.filter(item => item.gate_outcome === 'MISSING').length
          }},
          visible_source_bindings: model.source_bindings.filter(item => visibleBindingIds.has(item.source_binding_id)).map(safeBinding),
          observer_frames: model.observer_frames,
          reviewer_annotations: annotations,
          export_formats: ['JSON', 'HTML', 'MARKDOWN'],
          evidence_class: 'NEURAL_ATLAS_METADATA_ONLY_VIEW_STATE',
          claim_classification: 'view_state_not_measurement_model_or_scientific_evidence',
          scientific_claim_ready: false,
          authority_state: 'VIEW_ONLY',
          raw_payloads_included: false,
          research_recomputation_performed: false,
          limitations: [
            'This export records a metadata-only reviewer view, not raw source payloads.',
            'Reviewer annotations are commentary and are not source evidence.',
            'This export does not establish a measurement, model result, or scientific claim.'
          ]
        }};
        payload.view_state_id = 'neural_atlas_view_state_' + (await sha256(canonical(payload))).slice(0, 24);
        return payload;
      }};
      const markdownFor = state => {{
        const selected = state.selected_mark;
        const selectedText = selected ? `${{selected.display_label}} — \\`${{selected.source_binding.source_binding_id}}\\` → \\`${{selected.source_binding.source_artifact_id}}${{selected.source_binding.source_json_pointer}}\\`` : 'None';
        const safeNote = text => text.replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;').replaceAll('[', '&#91;').replaceAll(']', '&#93;');
        const notes = state.reviewer_annotations.length ? state.reviewer_annotations.map(item => `- ${{safeNote(item.body)}} _(reviewer annotation; not source evidence)_`).join('\\n') : '- None';
        return `# Neural Atlas view-state export\n\n- View state: \\`${{state.view_state_id}}\\`\n- Workspace: \\`${{state.workspace_ref.workspace_id}}\\`\n- Instrument: \\`${{state.selected_instrument}}\\`\n- Filter: \\`${{state.filters.gate_outcome}}\\`\n- Sort: \\`${{state.sort.field}} ${{state.sort.direction}}\\`\n- Visible gates: ${{state.visibility_summary.visible_gate_count}} of ${{state.visibility_summary.total_gate_count}}\n- Hidden failures: **${{state.visibility_summary.hidden_failure_count}}**\n- Hidden missing evidence: **${{state.visibility_summary.hidden_missing_count}}**\n- Authority: \\`VIEW_ONLY\\`\n- Raw payloads included: \\`false\\`\n\n## Selected mark\n\n${{selectedText}}\n\n## Reviewer annotations\n\n${{notes}}\n\n## Limitations\n\n${{state.limitations.map(item => '- ' + item).join('\\n')}}\n`;
      }};
      const downloadViewState = async format => {{
        const state = await buildViewState();
        const markdown = markdownFor(state);
        const escapeHtml = text => text.replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;');
        const content = format === 'JSON' ? JSON.stringify(state, null, 2) + '\\n' : format === 'HTML' ? `<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Neural Atlas view-state export</title><style>body{{max-width:900px;margin:40px auto;padding:0 24px;color:#172126;background:#fff;font:14px/1.55 system-ui,sans-serif}}pre{{white-space:pre-wrap;overflow-wrap:anywhere}}@media print{{body{{margin:0;max-width:none}}}}</style></head><body><pre>${{escapeHtml(markdown)}}</pre></body></html>\n` : markdown;
        const extension = format === 'MARKDOWN' ? 'md' : format.toLowerCase();
        const mediaType = format === 'JSON' ? 'application/json' : format === 'HTML' ? 'text/html' : 'text/markdown';
        const url = URL.createObjectURL(new Blob([content], {{type: mediaType}}));
        const link = document.createElement('a');
        link.href = url;
        link.download = `neural-atlas-${{state.view_state_id}}.${{extension}}`;
        link.click();
        URL.revokeObjectURL(url);
        setText('export-state', `Exported ${{format}} · hidden failures ${{state.visibility_summary.hidden_failure_count}}`);
      }};
      document.querySelectorAll('[data-export-format]').forEach(button => button.addEventListener('click', () => downloadViewState(button.dataset.exportFormat)));
      const firstFailure = model.gate_cells.find(item => item.gate_outcome === 'FAIL');
      if (firstFailure) inspectBinding(firstFailure.source_binding_id);
    }})();
  </script>
</body>
</html>
"""


def validate_evidence_cockpit_html(
    content: str,
    *,
    read_model: dict[str, Any],
    contract: dict[str, Any],
) -> dict[str, Any]:
    errors: list[str] = []
    read_model_validation = validate_neural_atlas_read_model(read_model, contract)
    if not read_model_validation["valid"]:
        errors.append("invalid_read_model")
    atlas_field_contract = load_atlas_field_contract()
    atlas_field_scene = build_atlas_field_scene(
        read_model=read_model,
        contract=atlas_field_contract,
    )
    atlas_field_validation = validate_atlas_field_scene(
        atlas_field_scene,
        read_model=read_model,
        contract=atlas_field_contract,
    )
    if not atlas_field_validation["valid"]:
        errors.append("invalid_atlas_field_scene")

    missing_sections = [text for text in REQUIRED_HTML_SECTIONS if text not in content]
    if missing_sections:
        errors.append("missing_required_evidence_cockpit_sections")

    lower_content = content.lower()
    prohibited_html = [
        text for text in PROHIBITED_HTML_SUBSTRINGS if text in lower_content
    ]
    prohibited_keys = [
        key
        for key in _string_list(
            (contract.get("raw_payload_policy") or {}).get("prohibited_keys")
            if isinstance(contract.get("raw_payload_policy"), dict)
            else []
        )
        if key.lower() in lower_content
    ]
    if prohibited_html:
        errors.append("external_or_unsafe_html_surface_present")
    if prohibited_keys:
        errors.append("prohibited_raw_payload_text_present")

    required_source_text = {
        str(read_model.get("workspace_id")),
        str(read_model.get("claim_classification")),
        *[
            str(cell.get("gate_id"))
            for cell in _dict_list(read_model.get("gate_cells"))
        ],
        *[
            str(item.get("ledger_id"))
            for item in _dict_list(read_model.get("failure_ledger"))
        ],
        *[
            str(frame.get("observer_frame_id"))
            for frame in _dict_list(read_model.get("observer_frames"))
        ],
    }
    missing_source_text = sorted(
        text for text in required_source_text if text not in content
    )
    if missing_source_text:
        errors.append("source_or_failure_state_not_visible")

    if content != render_evidence_cockpit(read_model):
        errors.append("evidence_cockpit_content_mismatch")

    return {
        "schema_version": EVIDENCE_COCKPIT_VALIDATION_SCHEMA_VERSION,
        "evidence_class": "NEURAL_ATLAS_EVIDENCE_COCKPIT_VALIDATION",
        "claim_classification": (
            "evidence_cockpit_validation_not_measurement_model_or_scientific_evidence"
        ),
        "valid": not errors,
        "errors": sorted(set(errors)),
        "workspace_id": read_model.get("workspace_id"),
        "missing_required_sections": missing_sections,
        "missing_source_or_failure_text": missing_source_text,
        "atlas_field_scene_validation": atlas_field_validation,
        "prohibited_html_substrings": prohibited_html,
        "prohibited_raw_payload_text": prohibited_keys,
        "research_recomputation_performed": False,
        "browser_network_access_required": False,
    }


def _build_workspace_manifest(
    *,
    read_model: dict[str, Any],
    workspace_contract: dict[str, Any],
    package_paths: dict[str, Path],
) -> dict[str, Any]:
    contract_validation = validate_workspace_manifest_contract(workspace_contract)
    if not contract_validation["valid"]:
        raise ValueError(
            "refuse to build workspace manifest from invalid contract: "
            f"{contract_validation['errors']}"
        )
    if set(package_paths) != set(EXPECTED_WORKSPACE_ENTRY_SPECS):
        raise ValueError("workspace manifest package roles do not match contract")

    entries = []
    for role in ("COCKPIT_HTML", "READ_MODEL", "PACKAGE_VALIDATION"):
        spec = EXPECTED_WORKSPACE_ENTRY_SPECS[role]
        path = package_paths[role]
        if path.name != spec["path"]:
            raise ValueError(f"workspace manifest package path mismatch: {role}")
        entries.append(
            {
                "role": role,
                "path": spec["path"],
                "media_type": spec["media_type"],
                "canonical_sha256": _file_sha256(path),
            }
        )

    manifest = {
        "schema_version": WORKSPACE_MANIFEST_SCHEMA_VERSION,
        "workspace_id": read_model.get("workspace_id"),
        "created_at": read_model.get("created_at"),
        "evidence_class": WORKSPACE_MANIFEST_EVIDENCE_CLASS,
        "claim_classification": WORKSPACE_MANIFEST_CLAIM_CLASSIFICATION,
        "scientific_claim_ready": False,
        "authority_state": "VIEW_ONLY",
        "raw_payloads_included": False,
        "browser_network_access_required": False,
        "recursive_artifact_discovery_performed": False,
        "contract_ref": {
            "path": str(WORKSPACE_MANIFEST_CONTRACT_PATH),
            "canonical_sha256": canonical_json_sha256(workspace_contract),
        },
        "entries": entries,
    }
    validation = validate_neural_atlas_workspace_manifest(
        manifest,
        workspace_contract,
    )
    if not validation["valid"]:
        raise ValueError(
            f"refuse to write invalid workspace manifest: {validation['errors']}"
        )
    return manifest


def load_neural_atlas_workspace(
    *,
    manifest_path: Path,
    workspace_contract: dict[str, Any],
    read_model_contract: dict[str, Any],
) -> dict[str, Any]:
    requested_manifest = manifest_path.expanduser()
    if requested_manifest.is_symlink():
        raise ValueError("workspace manifest symlinks are not allowed")
    resolved_manifest = requested_manifest.resolve(strict=True)
    if resolved_manifest.name != "workspace_manifest.json":
        raise ValueError("workspace manifest filename must be workspace_manifest.json")
    if not resolved_manifest.is_file():
        raise ValueError("workspace manifest must be a regular file")

    manifest = load_json_object(resolved_manifest)
    manifest_validation = validate_neural_atlas_workspace_manifest(
        manifest,
        workspace_contract,
    )
    if not manifest_validation["valid"]:
        raise ValueError(
            f"refuse to load invalid workspace manifest: {manifest_validation['errors']}"
        )

    workspace_root = resolved_manifest.parent
    actual_file_set = {path.name for path in workspace_root.iterdir()}
    if actual_file_set != set(PACKAGE_FILE_SET):
        raise ValueError(
            "workspace package file set does not match the manifest contract"
        )

    resolved_entries: dict[str, Path] = {}
    for entry in _dict_list(manifest.get("entries")):
        role = str(entry["role"])
        relative_path = Path(str(entry["path"]))
        candidate = workspace_root / relative_path
        if candidate.is_symlink():
            raise ValueError(f"workspace package symlinks are not allowed: {role}")
        resolved = candidate.resolve(strict=True)
        if resolved.parent != workspace_root or not resolved.is_file():
            raise ValueError(f"workspace package path escapes its root: {role}")
        if _file_sha256(resolved) != entry["canonical_sha256"]:
            raise ValueError(f"workspace package digest mismatch: {role}")
        resolved_entries[role] = resolved

    read_model = load_json_object(resolved_entries["READ_MODEL"])
    read_model_validation = validate_neural_atlas_read_model(
        read_model,
        read_model_contract,
    )
    if not read_model_validation["valid"]:
        raise ValueError(
            f"workspace read model is invalid: {read_model_validation['errors']}"
        )
    if manifest.get("workspace_id") != read_model.get("workspace_id"):
        raise ValueError("workspace manifest and read model IDs do not match")
    if manifest.get("created_at") != read_model.get("created_at"):
        raise ValueError("workspace manifest and read model timestamps do not match")

    html_content = resolved_entries["COCKPIT_HTML"].read_text()
    html_validation = validate_evidence_cockpit_html(
        html_content,
        read_model=read_model,
        contract=read_model_contract,
    )
    if not html_validation["valid"]:
        raise ValueError(
            f"workspace cockpit HTML is invalid: {html_validation['errors']}"
        )

    package_validation = load_json_object(resolved_entries["PACKAGE_VALIDATION"])
    if package_validation.get("schema_version") != (
        "sno.neural_atlas_evidence_cockpit_package_validation.v1"
    ):
        raise ValueError("workspace package validation schema is invalid")
    if package_validation.get("valid") is not True:
        raise ValueError("workspace package validation did not pass")
    if package_validation.get("raw_payloads_packaged") is not False:
        raise ValueError("workspace package reports raw payloads")
    if package_validation.get("research_recomputation_performed") is not False:
        raise ValueError("workspace package reports research recomputation")
    if package_validation.get("file_set") != list(PACKAGE_FILE_SET):
        raise ValueError("workspace package validation file set is invalid")
    if package_validation.get("read_model_validation") != read_model_validation:
        raise ValueError("workspace package read-model validation receipt is stale")
    if package_validation.get("html_validation") != html_validation:
        raise ValueError("workspace package HTML validation receipt is stale")

    return {
        "schema_version": "sno.neural_atlas_workspace_load.v1",
        "evidence_class": "NEURAL_ATLAS_WORKSPACE_LOAD_VALIDATION",
        "claim_classification": (
            "workspace_load_validation_not_measurement_model_or_scientific_evidence"
        ),
        "valid": True,
        "workspace_id": read_model.get("workspace_id"),
        "manifest_path": str(resolved_manifest),
        "manifest": manifest,
        "read_model": read_model,
        "manifest_validation": manifest_validation,
        "package_validation": package_validation,
        "read_model_validation": read_model_validation,
        "html_validation": html_validation,
        "raw_payloads_read": False,
        "recursive_artifact_discovery_performed": False,
        "research_recomputation_performed": False,
        "browser_network_access_required": False,
    }


def write_evidence_cockpit_package(
    *,
    read_model: dict[str, Any],
    contract: dict[str, Any],
    workspace_contract: dict[str, Any],
    output_dir: Path,
    repo_root: Path,
) -> dict[str, Any]:
    workspace_contract_validation = validate_workspace_manifest_contract(
        workspace_contract
    )
    if not workspace_contract_validation["valid"]:
        raise ValueError(
            "refuse to write package with invalid workspace manifest contract: "
            f"{workspace_contract_validation['errors']}"
        )
    resolved_output = output_dir.expanduser().resolve()
    assert_path_outside_repo(resolved_output, repo_root)
    if resolved_output.exists() and any(resolved_output.iterdir()):
        raise ValueError("Evidence Cockpit output directory must be absent or empty")
    resolved_output.mkdir(parents=True, exist_ok=True)

    read_model_validation = validate_neural_atlas_read_model(read_model, contract)
    if not read_model_validation["valid"]:
        raise ValueError(
            f"refuse to write invalid Neural Atlas read model: {read_model_validation['errors']}"
        )
    html_content = render_evidence_cockpit(read_model)
    html_validation = validate_evidence_cockpit_html(
        html_content,
        read_model=read_model,
        contract=contract,
    )
    if not html_validation["valid"]:
        raise ValueError(
            f"refuse to write invalid Evidence Cockpit: {html_validation['errors']}"
        )

    read_model_path = resolved_output / "neural_atlas_read_model.json"
    html_path = resolved_output / "index.html"
    validation_path = resolved_output / "validation.json"
    manifest_path = resolved_output / "workspace_manifest.json"
    write_json_object(read_model_path, read_model)
    html_path.write_text(html_content)
    write_json_object(
        validation_path,
        {
            "schema_version": "sno.neural_atlas_evidence_cockpit_package_validation.v1",
            "evidence_class": "NEURAL_ATLAS_EVIDENCE_COCKPIT_PACKAGE_VALIDATION",
            "claim_classification": (
                "evidence_cockpit_package_validation_not_scientific_evidence"
            ),
            "valid": True,
            "read_model_validation": read_model_validation,
            "html_validation": html_validation,
            "file_set": list(PACKAGE_FILE_SET),
            "raw_payloads_packaged": False,
            "research_recomputation_performed": False,
        },
    )
    manifest = _build_workspace_manifest(
        read_model=read_model,
        workspace_contract=workspace_contract,
        package_paths={
            "COCKPIT_HTML": html_path,
            "READ_MODEL": read_model_path,
            "PACKAGE_VALIDATION": validation_path,
        },
    )
    write_json_object(manifest_path, manifest)
    return {
        "schema_version": "sno.neural_atlas_evidence_cockpit_package_write.v1",
        "output_dir": str(resolved_output),
        "read_model": str(read_model_path),
        "html": str(html_path),
        "validation": str(validation_path),
        "workspace_manifest": str(manifest_path),
        "valid": True,
    }
