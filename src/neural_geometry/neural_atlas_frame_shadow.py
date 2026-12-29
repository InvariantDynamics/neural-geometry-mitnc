from __future__ import annotations

import hashlib
import html
import json
import re
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from neural_geometry.artifact_io import (
    assert_path_outside_repo,
    canonical_json_sha256,
    load_json_object,
    write_json_object,
)
from neural_geometry.neural_atlas_frame_parallax import (
    FRAME_PARALLAX_CSS,
    build_frame_parallax_scene,
    load_frame_parallax_contract,
    render_frame_parallax,
    validate_frame_parallax_scene,
)

CONTRACT_SCHEMA_VERSION = "sno.neural_atlas_frame_shadow_contract.v1"
READ_MODEL_SCHEMA_VERSION = "sno.neural_atlas_frame_shadow_read_model.v1"
READ_MODEL_EVIDENCE_CLASS = "NEURAL_ATLAS_METADATA_ONLY_FRAME_SHADOW_READ_MODEL"
READ_MODEL_CLAIM_CLASSIFICATION = (
    "frame_shadow_read_model_not_measurement_model_or_scientific_evidence"
)
MANIFEST_SCHEMA_VERSION = "sno.neural_atlas_frame_shadow_manifest.v1"
CONTRACT_PATH = Path("protocols/product_contracts/neural_atlas_frame_shadow_v1.json")
FIXTURE_SCHEMA_VERSION = "sno.neural_atlas_frame_shadow_gallery_fixture.v1"
PACKAGE_FILE_SET = (
    "frame_shadow_read_model.json",
    "index.html",
    "manifest.json",
    "validation.json",
)
DIGEST_RE = re.compile(r"^[0-9a-f]{64}$")
CELL_GATE_MAP = {
    "MEASURED_VALID": "PASS",
    "MEASURED_FAILED": "FAIL",
    "ABSTAIN": "ABSTAIN",
    "MISSING": "MISSING",
    "INVALID": "FAIL",
    "NOT_APPLICABLE": "NOT_RUN",
    "BLOCKED": "BLOCKED",
}
REQUIRED_HTML_TEXT = (
    "Neural Atlas",
    "Frame Explorer",
    "Observer Parallax",
    "Independent axes",
    "Aggregate Shadow Map",
    "Local-order lane",
    "Topology lane",
    "No auto-ranked winner",
    "No metric recomputation",
    "Primary and replication remain separate",
    "Table equivalent",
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


def _duplicate_values(values: Iterable[str]) -> list[str]:
    counts = Counter(values)
    return sorted(value for value, count in counts.items() if count > 1)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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


def validate_frame_shadow_contract(contract: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    fixed = {
        "schema_version": CONTRACT_SCHEMA_VERSION,
        "read_model_schema_version": READ_MODEL_SCHEMA_VERSION,
        "read_model_evidence_class": READ_MODEL_EVIDENCE_CLASS,
        "read_model_claim_classification": READ_MODEL_CLAIM_CLASSIFICATION,
        "manifest_schema_version": MANIFEST_SCHEMA_VERSION,
        "scientific_claim_ready": False,
        "authority_state": "VIEW_ONLY",
        "raw_payloads_included": False,
        "browser_network_access": False,
    }
    for field, expected in fixed.items():
        if contract.get(field) != expected:
            errors.append(f"invalid_contract_field:{field}")
    for field in (
        "allowed_cell_states",
        "allowed_comparison_states",
        "allowed_endpoint_families",
        "allowed_frame_roles",
        "allowed_gate_outcomes",
        "allowed_split_roles",
        "package_file_set",
        "prohibited_keys",
        "required_comparison_fields",
        "required_frame_fields",
        "required_metric_cell_fields",
        "required_source_binding_fields",
        "required_top_level_fields",
        "required_topology_cell_fields",
    ):
        values = _string_list(contract.get(field))
        if not values or len(values) != len(set(values)):
            errors.append(f"invalid_or_duplicate_contract_values:{field}")
    if tuple(_string_list(contract.get("package_file_set"))) != PACKAGE_FILE_SET:
        errors.append("invalid_package_file_set")
    if set(_string_list(contract.get("allowed_cell_states"))) != set(CELL_GATE_MAP):
        errors.append("invalid_cell_state_set")
    return {
        "schema_version": "sno.neural_atlas_frame_shadow_contract_validation.v1",
        "valid": not errors,
        "errors": sorted(set(errors)),
        "scientific_claim_ready": False,
    }


def build_frame_shadow_read_model(
    *,
    fixture: dict[str, Any],
    contract: dict[str, Any],
) -> dict[str, Any]:
    contract_validation = validate_frame_shadow_contract(contract)
    if not contract_validation["valid"]:
        raise ValueError(
            f"invalid frame-shadow contract: {contract_validation['errors']}"
        )
    if fixture.get("schema_version") != FIXTURE_SCHEMA_VERSION:
        raise ValueError("frame-shadow adapter requires the v1 gallery fixture")
    frames_input = _dict_list(fixture.get("frames"))
    comparisons_input = _dict_list(fixture.get("comparisons"))
    metric_rows = _dict_list(fixture.get("metric_rows"))
    topology_rows = _dict_list(fixture.get("topology_rows"))
    if len(frames_input) < 2 or not comparisons_input or not metric_rows:
        raise ValueError("frame-shadow fixture is incomplete")

    fixture_id = str(fixture.get("fixture_id"))
    fixture_digest = canonical_json_sha256(fixture)
    subject_id = str(fixture.get("subject_id"))
    split_role = "CONTRACT_ONLY"
    frames: list[dict[str, Any]] = []
    for frame_input in frames_input:
        frame = {
            "observer_frame_id": str(frame_input.get("observer_frame_id")),
            "label": str(frame_input.get("label")),
            "role": str(frame_input.get("role")),
            "subject_id": subject_id,
            "system": "synthetic_frame_shadow_ui_gallery",
            "layer_or_state": "L02",
            "projection": str(frame_input.get("projection")),
            "metric_set": str(frame_input.get("metric_set")),
            "unit_contract": str(frame_input.get("unit_contract")),
            "split_role": split_role,
        }
        frame["canonical_sha256"] = canonical_json_sha256(frame)
        frames.append(frame)
    frame_ids = {str(frame["observer_frame_id"]) for frame in frames}

    comparisons: list[dict[str, Any]] = []
    for comparison_input in comparisons_input:
        frame_a_id = str(comparison_input.get("frame_a_id"))
        frame_b_id = str(comparison_input.get("frame_b_id"))
        if frame_a_id not in frame_ids or frame_b_id not in frame_ids:
            raise ValueError("fixture comparison references an unknown frame")
        comparisons.append(
            {
                "comparison_id": str(comparison_input.get("comparison_id")),
                "frame_a_id": frame_a_id,
                "frame_b_id": frame_b_id,
                "subject_id": subject_id,
                "split_role": split_role,
                "compatibility": str(comparison_input.get("compatibility")),
                "incompatibility_reasons": _string_list(
                    comparison_input.get("incompatibility_reasons")
                ),
                "numeric_deltas_authorized": False,
            }
        )

    evidence_class = str(fixture.get("evidence_class"))
    claim_classification = "ui_fixture_not_research_or_scientific_evidence"
    source_bindings: list[dict[str, Any]] = []
    metric_cells: list[dict[str, Any]] = []
    for row_index, row in enumerate(metric_rows):
        row_frames = row.get("frames")
        if not isinstance(row_frames, dict):
            raise ValueError("metric row frames must be an object")
        for frame_id in sorted(frame_ids):
            values = row_frames.get(frame_id)
            if not isinstance(values, dict):
                raise ValueError("metric row must declare every frame")
            endpoint_id = str(row.get("endpoint_id"))
            cell_id = f"metric_{endpoint_id}_{frame_id}"
            binding_id = f"binding_{cell_id}"
            metric_cells.append(
                {
                    "cell_id": cell_id,
                    "observer_frame_id": frame_id,
                    "layer_or_state": "L02",
                    "family_id": str(row.get("family_id")),
                    "endpoint_id": endpoint_id,
                    "endpoint_family": str(row.get("endpoint_family")),
                    "value": values.get("value"),
                    "interval_lower": values.get("interval_lower"),
                    "interval_upper": values.get("interval_upper"),
                    "interval_level": values.get("interval_level"),
                    "unit": values.get("unit"),
                    "axis_min": values.get("axis_min"),
                    "axis_max": values.get("axis_max"),
                    "gate_outcome": values.get("gate_outcome"),
                    "cell_state": values.get("cell_state"),
                    "source_binding_id": binding_id,
                }
            )
            source_bindings.append(
                {
                    "source_binding_id": binding_id,
                    "view_id": "frames_and_shadows",
                    "mark_id": cell_id,
                    "display_field": "value",
                    "source_artifact_id": fixture_id,
                    "source_artifact_digest": fixture_digest,
                    "source_schema_version": FIXTURE_SCHEMA_VERSION,
                    "source_json_pointer": (
                        f"/metric_rows/{row_index}/frames/{frame_id}/value"
                    ),
                    "observer_frame_id": frame_id,
                    "split_role": split_role,
                    "evidence_class": evidence_class,
                    "claim_classification": claim_classification,
                }
            )

    topology_cells: list[dict[str, Any]] = []
    for row_index, row in enumerate(topology_rows):
        row_frames = row.get("frames")
        if not isinstance(row_frames, dict):
            raise ValueError("topology row frames must be an object")
        for frame_id in sorted(frame_ids):
            values = row_frames.get(frame_id)
            if not isinstance(values, dict):
                raise ValueError("topology row must declare every frame")
            cell_id = f"topology_{row.get('family_id')}_{frame_id}"
            binding_id = f"binding_{cell_id}"
            topology_cells.append(
                {
                    "topology_cell_id": cell_id,
                    "observer_frame_id": frame_id,
                    "layer_or_state": "L02",
                    "family_id": str(row.get("family_id")),
                    "decision": values.get("decision"),
                    "gate_outcome": values.get("gate_outcome"),
                    "cell_state": values.get("cell_state"),
                    "source_binding_id": binding_id,
                }
            )
            source_bindings.append(
                {
                    "source_binding_id": binding_id,
                    "view_id": "shadows_topology_lane",
                    "mark_id": cell_id,
                    "display_field": "decision",
                    "source_artifact_id": fixture_id,
                    "source_artifact_digest": fixture_digest,
                    "source_schema_version": FIXTURE_SCHEMA_VERSION,
                    "source_json_pointer": (
                        f"/topology_rows/{row_index}/frames/{frame_id}/decision"
                    ),
                    "observer_frame_id": frame_id,
                    "split_role": split_role,
                    "evidence_class": evidence_class,
                    "claim_classification": claim_classification,
                }
            )

    read_model = {
        "schema_version": READ_MODEL_SCHEMA_VERSION,
        "workspace_id": "neural_atlas_frame_shadow_gallery_v1",
        "created_at": str(fixture.get("created_at")),
        "subject_ref": {
            "subject_id": subject_id,
            "subject_kind": "SYNTHETIC_UI_FIXTURE",
            "label": "Frame and aggregate-shadow rendering gallery",
        },
        "contract_ref": {
            "contract_id": CONTRACT_SCHEMA_VERSION,
            "path": str(CONTRACT_PATH),
            "canonical_sha256": canonical_json_sha256(contract),
        },
        "source_artifact": {
            "artifact_id": fixture_id,
            "schema_version": FIXTURE_SCHEMA_VERSION,
            "canonical_sha256": fixture_digest,
            "evidence_class": evidence_class,
            "claim_classification": claim_classification,
        },
        "observer_frames": frames,
        "comparisons": comparisons,
        "default_comparison_id": str(fixture.get("default_comparison_id")),
        "metric_cells": metric_cells,
        "topology_cells": topology_cells,
        "source_bindings": source_bindings,
        "evidence_class": READ_MODEL_EVIDENCE_CLASS,
        "claim_classification": READ_MODEL_CLAIM_CLASSIFICATION,
        "scientific_claim_ready": False,
        "authority_state": "VIEW_ONLY",
        "raw_payloads_included": False,
        "research_recomputation_performed": False,
        "limitations": _string_list(fixture.get("limitations")),
    }
    validation = validate_frame_shadow_read_model(
        read_model,
        contract=contract,
        fixture=fixture,
    )
    if not validation["valid"]:
        raise ValueError(f"invalid built frame-shadow read model: {validation['errors']}")
    return read_model


def validate_frame_shadow_read_model(
    read_model: dict[str, Any],
    *,
    contract: dict[str, Any],
    fixture: dict[str, Any] | None = None,
) -> dict[str, Any]:
    errors: list[str] = []
    contract_validation = validate_frame_shadow_contract(contract)
    if not contract_validation["valid"]:
        errors.append("invalid_frame_shadow_contract")
    missing_top = _missing_fields(
        read_model,
        _string_list(contract.get("required_top_level_fields")),
    )
    if missing_top:
        errors.append("missing_required_top_level_fields")
    fixed = {
        "schema_version": READ_MODEL_SCHEMA_VERSION,
        "evidence_class": READ_MODEL_EVIDENCE_CLASS,
        "claim_classification": READ_MODEL_CLAIM_CLASSIFICATION,
        "scientific_claim_ready": False,
        "authority_state": "VIEW_ONLY",
        "raw_payloads_included": False,
        "research_recomputation_performed": False,
    }
    for field, expected in fixed.items():
        if read_model.get(field) != expected:
            errors.append(f"invalid_read_model_boundary:{field}")
    contract_ref = read_model.get("contract_ref")
    if not isinstance(contract_ref, dict):
        errors.append("missing_contract_ref")
    else:
        if contract_ref.get("contract_id") != CONTRACT_SCHEMA_VERSION:
            errors.append("invalid_contract_ref_id")
        if contract_ref.get("path") != str(CONTRACT_PATH):
            errors.append("invalid_contract_ref_path")
        if contract_ref.get("canonical_sha256") != canonical_json_sha256(contract):
            errors.append("invalid_contract_ref_digest")

    source_artifact = read_model.get("source_artifact")
    if not isinstance(source_artifact, dict):
        errors.append("missing_source_artifact")
    elif fixture is not None:
        if source_artifact.get("artifact_id") != fixture.get("fixture_id"):
            errors.append("source_fixture_id_mismatch")
        if source_artifact.get("schema_version") != fixture.get("schema_version"):
            errors.append("source_fixture_schema_mismatch")
        if source_artifact.get("canonical_sha256") != canonical_json_sha256(fixture):
            errors.append("source_fixture_digest_mismatch")

    frames = _dict_list(read_model.get("observer_frames"))
    required_frame = _string_list(contract.get("required_frame_fields"))
    frame_ids = [str(frame.get("observer_frame_id")) for frame in frames]
    frame_by_id = {str(frame.get("observer_frame_id")): frame for frame in frames}
    if len(frames) < 2:
        errors.append("at_least_two_frames_required")
    if _duplicate_values(frame_ids):
        errors.append("duplicate_frame_ids")
    for frame in frames:
        frame_id = str(frame.get("observer_frame_id"))
        if _missing_fields(frame, required_frame):
            errors.append(f"invalid_frame_fields:{frame_id}")
        if frame.get("role") not in set(_string_list(contract.get("allowed_frame_roles"))):
            errors.append(f"invalid_frame_role:{frame_id}")
        if frame.get("split_role") not in set(
            _string_list(contract.get("allowed_split_roles"))
        ):
            errors.append(f"invalid_frame_split:{frame_id}")
        without_digest = {
            key: value for key, value in frame.items() if key != "canonical_sha256"
        }
        if frame.get("canonical_sha256") != canonical_json_sha256(without_digest):
            errors.append(f"frame_digest_mismatch:{frame_id}")

    subject_ref = read_model.get("subject_ref")
    subject_id = subject_ref.get("subject_id") if isinstance(subject_ref, dict) else None
    comparisons = _dict_list(read_model.get("comparisons"))
    required_comparison = _string_list(contract.get("required_comparison_fields"))
    comparison_ids = [str(item.get("comparison_id")) for item in comparisons]
    if _duplicate_values(comparison_ids):
        errors.append("duplicate_comparison_ids")
    for comparison in comparisons:
        comparison_id = str(comparison.get("comparison_id"))
        if _missing_fields(comparison, required_comparison):
            errors.append(f"invalid_comparison_fields:{comparison_id}")
        frame_a = frame_by_id.get(str(comparison.get("frame_a_id")))
        frame_b = frame_by_id.get(str(comparison.get("frame_b_id")))
        if frame_a is None or frame_b is None:
            errors.append(f"comparison_unknown_frame:{comparison_id}")
            continue
        if frame_a is frame_b:
            errors.append(f"comparison_same_frame:{comparison_id}")
        if comparison.get("subject_id") != subject_id:
            errors.append(f"comparison_subject_mismatch:{comparison_id}")
        if frame_a.get("subject_id") != frame_b.get("subject_id"):
            expected_compatibility = "INCOMPATIBLE_SUBJECT"
        elif frame_a.get("unit_contract") != frame_b.get("unit_contract"):
            expected_compatibility = "INCOMPATIBLE_UNITS"
        else:
            expected_compatibility = "COMPATIBLE"
        if comparison.get("compatibility") != expected_compatibility:
            errors.append(f"comparison_compatibility_mismatch:{comparison_id}")
        reasons = _string_list(comparison.get("incompatibility_reasons"))
        if expected_compatibility == "COMPATIBLE" and reasons:
            errors.append(f"compatible_comparison_has_reasons:{comparison_id}")
        if expected_compatibility != "COMPATIBLE" and not reasons:
            errors.append(f"incompatible_comparison_missing_reasons:{comparison_id}")
        if comparison.get("numeric_deltas_authorized") is not False:
            errors.append(f"numeric_delta_authority_present:{comparison_id}")
        if frame_a.get("split_role") != frame_b.get("split_role"):
            errors.append(f"comparison_pools_split_roles:{comparison_id}")
        if comparison.get("split_role") != frame_a.get("split_role"):
            errors.append(f"comparison_split_mismatch:{comparison_id}")
    expected_pairs = {
        tuple(sorted((frame_ids[index], frame_ids[other_index])))
        for index in range(len(frame_ids))
        for other_index in range(index + 1, len(frame_ids))
    }
    actual_pairs = {
        tuple(
            sorted(
                (
                    str(comparison.get("frame_a_id")),
                    str(comparison.get("frame_b_id")),
                )
            )
        )
        for comparison in comparisons
    }
    if actual_pairs != expected_pairs or len(comparisons) != len(expected_pairs):
        errors.append("comparison_pair_coverage_mismatch")
    if read_model.get("default_comparison_id") not in set(comparison_ids):
        errors.append("unknown_default_comparison")

    bindings = _dict_list(read_model.get("source_bindings"))
    required_binding = _string_list(contract.get("required_source_binding_fields"))
    binding_ids = [str(item.get("source_binding_id")) for item in bindings]
    binding_by_id = {str(item.get("source_binding_id")): item for item in bindings}
    if _duplicate_values(binding_ids):
        errors.append("duplicate_source_binding_ids")
    for binding in bindings:
        binding_id = str(binding.get("source_binding_id"))
        if _missing_fields(binding, required_binding):
            errors.append(f"invalid_source_binding_fields:{binding_id}")
        if binding.get("observer_frame_id") not in set(frame_ids):
            errors.append(f"source_binding_unknown_frame:{binding_id}")
        if not str(binding.get("source_json_pointer", "")).startswith("/"):
            errors.append(f"source_binding_invalid_pointer:{binding_id}")
        if isinstance(source_artifact, dict):
            if binding.get("source_artifact_id") != source_artifact.get("artifact_id"):
                errors.append(f"source_binding_artifact_mismatch:{binding_id}")
            if binding.get("source_artifact_digest") != source_artifact.get(
                "canonical_sha256"
            ):
                errors.append(f"source_binding_digest_mismatch:{binding_id}")

    allowed_cells = set(_string_list(contract.get("allowed_cell_states")))
    allowed_gates = set(_string_list(contract.get("allowed_gate_outcomes")))
    allowed_families = set(_string_list(contract.get("allowed_endpoint_families")))
    metric_cells = _dict_list(read_model.get("metric_cells"))
    required_metric = _string_list(contract.get("required_metric_cell_fields"))
    metric_ids = [str(cell.get("cell_id")) for cell in metric_cells]
    if _duplicate_values(metric_ids):
        errors.append("duplicate_metric_cell_ids")
    metric_keys: list[str] = []
    for cell in metric_cells:
        cell_id = str(cell.get("cell_id"))
        if _missing_fields(cell, required_metric):
            errors.append(f"invalid_metric_cell_fields:{cell_id}")
        frame_id = str(cell.get("observer_frame_id"))
        if frame_id not in set(frame_ids):
            errors.append(f"metric_cell_unknown_frame:{cell_id}")
        state = str(cell.get("cell_state"))
        gate = str(cell.get("gate_outcome"))
        if state not in allowed_cells:
            errors.append(f"invalid_metric_cell_state:{cell_id}")
        if gate not in allowed_gates or CELL_GATE_MAP.get(state) != gate:
            errors.append(f"metric_cell_gate_state_mismatch:{cell_id}")
        if cell.get("endpoint_family") not in allowed_families - {"TOPOLOGY"}:
            errors.append(f"invalid_metric_endpoint_family:{cell_id}")
        binding = binding_by_id.get(str(cell.get("source_binding_id")))
        if binding is None or binding.get("mark_id") != cell_id:
            errors.append(f"metric_cell_binding_mismatch:{cell_id}")
        metric_keys.append(
            f"{frame_id}|{cell.get('layer_or_state')}|{cell.get('family_id')}|{cell.get('endpoint_id')}"
        )
        measured = state in {"MEASURED_VALID", "MEASURED_FAILED"}
        numeric_fields = (
            cell.get("value"),
            cell.get("interval_lower"),
            cell.get("interval_upper"),
            cell.get("interval_level"),
            cell.get("axis_min"),
            cell.get("axis_max"),
        )
        if measured:
            if not all(isinstance(value, (int, float)) for value in numeric_fields):
                errors.append(f"measured_metric_missing_numeric_values:{cell_id}")
            else:
                value = float(cell["value"])
                lower = float(cell["interval_lower"])
                upper = float(cell["interval_upper"])
                axis_min = float(cell["axis_min"])
                axis_max = float(cell["axis_max"])
                interval_level = float(cell["interval_level"])
                if not axis_min < axis_max or not lower <= value <= upper:
                    errors.append(f"invalid_metric_interval_or_axis:{cell_id}")
                if not axis_min <= lower <= upper <= axis_max:
                    errors.append(f"metric_interval_outside_axis:{cell_id}")
                if not 0 < interval_level <= 1:
                    errors.append(f"invalid_metric_interval_level:{cell_id}")
        elif any(
            cell.get(field) is not None
            for field in ("value", "interval_lower", "interval_upper", "interval_level")
        ):
            errors.append(f"nonmeasured_metric_contains_value:{cell_id}")
    if _duplicate_values(metric_keys):
        errors.append("duplicate_metric_cell_coordinates")
    metric_groups: dict[tuple[str, str, str], set[str]] = {}
    for cell in metric_cells:
        group_key = (
            str(cell.get("layer_or_state")),
            str(cell.get("family_id")),
            str(cell.get("endpoint_id")),
        )
        metric_groups.setdefault(group_key, set()).add(
            str(cell.get("observer_frame_id"))
        )
    if any(group_frames != set(frame_ids) for group_frames in metric_groups.values()):
        errors.append("metric_cell_frame_coverage_mismatch")

    topology_cells = _dict_list(read_model.get("topology_cells"))
    required_topology = _string_list(contract.get("required_topology_cell_fields"))
    topology_ids = [str(cell.get("topology_cell_id")) for cell in topology_cells]
    if _duplicate_values(topology_ids):
        errors.append("duplicate_topology_cell_ids")
    for cell in topology_cells:
        cell_id = str(cell.get("topology_cell_id"))
        if _missing_fields(cell, required_topology):
            errors.append(f"invalid_topology_cell_fields:{cell_id}")
        state = str(cell.get("cell_state"))
        if CELL_GATE_MAP.get(state) != cell.get("gate_outcome"):
            errors.append(f"topology_cell_gate_state_mismatch:{cell_id}")
        binding = binding_by_id.get(str(cell.get("source_binding_id")))
        if binding is None or binding.get("mark_id") != cell_id:
            errors.append(f"topology_cell_binding_mismatch:{cell_id}")
    topology_groups: dict[tuple[str, str], set[str]] = {}
    for cell in topology_cells:
        group_key = (str(cell.get("layer_or_state")), str(cell.get("family_id")))
        topology_groups.setdefault(group_key, set()).add(
            str(cell.get("observer_frame_id"))
        )
    if any(group_frames != set(frame_ids) for group_frames in topology_groups.values()):
        errors.append("topology_cell_frame_coverage_mismatch")
    bound_ids = {
        str(cell.get("source_binding_id")) for cell in metric_cells + topology_cells
    }
    if bound_ids != set(binding_ids):
        errors.append("source_binding_coverage_mismatch")

    prohibited_paths = _prohibited_key_paths(
        read_model,
        prohibited_keys={key.lower() for key in _string_list(contract.get("prohibited_keys"))},
    )
    if prohibited_paths:
        errors.append("prohibited_raw_payload_keys_present")
    return {
        "schema_version": "sno.neural_atlas_frame_shadow_read_model_validation.v1",
        "valid": not errors,
        "errors": sorted(set(errors)),
        "missing_required_top_level_fields": missing_top,
        "prohibited_key_paths": prohibited_paths,
        "frame_count": len(frames),
        "comparison_count": len(comparisons),
        "metric_cell_count": len(metric_cells),
        "topology_cell_count": len(topology_cells),
        "raw_payloads_read": False,
        "research_recomputation_performed": False,
    }


def _html_text(value: Any) -> str:
    return html.escape("" if value is None else str(value))


def _status_badge(value: Any) -> str:
    state = str(value)
    state_class = state.lower().replace("_", "-")
    return f'<span class="status status-{state_class}">{_html_text(state)}</span>'


def _format_value(value: Any) -> str:
    if isinstance(value, (int, float)):
        return f"{value:.4f}".rstrip("0").rstrip(".")
    return "—"


def _interval_plot(cell: dict[str, Any]) -> str:
    if cell.get("cell_state") not in {"MEASURED_VALID", "MEASURED_FAILED"}:
        return (
            f'<button class="empty-cell inspectable state-{_html_text(str(cell.get("cell_state")).lower())}" '
            f'type="button" data-binding-id="{_html_text(cell.get("source_binding_id"))}">'
            f'{_status_badge(cell.get("cell_state"))}<span>No numeric mark</span></button>'
        )
    axis_min = float(cell["axis_min"])
    axis_span = float(cell["axis_max"]) - axis_min
    lower = 100 * (float(cell["interval_lower"]) - axis_min) / axis_span
    upper = 100 * (float(cell["interval_upper"]) - axis_min) / axis_span
    point = 100 * (float(cell["value"]) - axis_min) / axis_span
    return (
        f'<button class="interval-cell inspectable state-{_html_text(str(cell.get("cell_state")).lower())}" '
        f'type="button" data-binding-id="{_html_text(cell.get("source_binding_id"))}">'
        '<span class="interval-axis" aria-hidden="true">'
        f'<span class="interval-range" style="left:{lower:.3f}%;width:{max(upper - lower, 0):.3f}%"></span>'
        f'<span class="interval-point" style="left:{point:.3f}%"></span></span>'
        f'<span class="interval-value">{_format_value(cell.get("value"))} '
        f'<small>{_html_text(cell.get("unit"))}</small></span>'
        f'{_status_badge(cell.get("gate_outcome"))}</button>'
    )


def _comparison_html(read_model: dict[str, Any], comparison: dict[str, Any]) -> str:
    frame_by_id = {
        str(frame.get("observer_frame_id")): frame
        for frame in _dict_list(read_model.get("observer_frames"))
    }
    frame_a = frame_by_id[str(comparison["frame_a_id"])]
    frame_b = frame_by_id[str(comparison["frame_b_id"])]
    cells = _dict_list(read_model.get("metric_cells"))
    cell_map = {
        (str(cell.get("observer_frame_id")), str(cell.get("endpoint_id"))): cell
        for cell in cells
    }
    topology_map = {
        str(cell.get("observer_frame_id")): cell
        for cell in _dict_list(read_model.get("topology_cells"))
    }
    endpoints: list[str] = []
    for cell in cells:
        endpoint = str(cell.get("endpoint_id"))
        if endpoint not in endpoints:
            endpoints.append(endpoint)
    compatibility = str(comparison.get("compatibility"))
    reason = (
        "Compatible declared subject and unit contract. Numeric deltas remain disabled."
        if compatibility == "COMPATIBLE"
        else " ".join(_string_list(comparison.get("incompatibility_reasons")))
    )
    rows: list[str] = []
    table_rows: list[str] = []
    for endpoint in endpoints:
        cell_a = cell_map[(str(frame_a["observer_frame_id"]), endpoint)]
        cell_b = cell_map[(str(frame_b["observer_frame_id"]), endpoint)]
        rows.append(
            '<div class="comparison-row">'
            f'<div class="endpoint-label"><strong>{_html_text(endpoint)}</strong>'
            f'<span>{_html_text(cell_a.get("endpoint_family"))}</span></div>'
            f'<div>{_interval_plot(cell_a)}</div><div>{_interval_plot(cell_b)}</div>'
            "</div>"
        )
        for side, frame, cell in (("A", frame_a, cell_a), ("B", frame_b, cell_b)):
            interval = (
                f"[{_format_value(cell.get('interval_lower'))}, {_format_value(cell.get('interval_upper'))}]"
                if cell.get("interval_lower") is not None
                else "—"
            )
            table_rows.append(
                f'<tr><td>{side}</td><td>{_html_text(frame.get("label"))}</td>'
                f'<td><code>{_html_text(endpoint)}</code></td>'
                f'<td>{_html_text(cell.get("endpoint_family"))}</td>'
                f'<td>{_format_value(cell.get("value"))}</td>'
                f'<td>{_html_text(interval)}</td><td>{_html_text(cell.get("unit"))}</td>'
                f'<td>{_status_badge(cell.get("cell_state"))}</td>'
                f'<td>{_status_badge(cell.get("gate_outcome"))}</td></tr>'
            )
    topology_a = topology_map[str(frame_a["observer_frame_id"])]
    topology_b = topology_map[str(frame_b["observer_frame_id"])]
    topology_pair = (
        '<section class="panel"><div class="panel-head"><div><h3>Topology lane</h3>'
        '<span>Categorical topology decisions remain separate from interval metrics</span></div></div>'
        '<div class="comparison-grid"><div class="comparison-head">Endpoint</div>'
        f'<div class="comparison-head">A · {_html_text(frame_a.get("label"))}</div>'
        f'<div class="comparison-head">B · {_html_text(frame_b.get("label"))}</div>'
        '<div class="comparison-row"><div class="endpoint-label"><strong>topology decision</strong>'
        '<span>TOPOLOGY</span></div>'
        f'<div><button class="topology-cell inspectable state-{_html_text(str(topology_a.get("cell_state")).lower())}" '
        f'type="button" data-binding-id="{_html_text(topology_a.get("source_binding_id"))}">'
        f'<strong>{_html_text(topology_a.get("decision"))}</strong>{_status_badge(topology_a.get("gate_outcome"))}</button></div>'
        f'<div><button class="topology-cell inspectable state-{_html_text(str(topology_b.get("cell_state")).lower())}" '
        f'type="button" data-binding-id="{_html_text(topology_b.get("source_binding_id"))}">'
        f'<strong>{_html_text(topology_b.get("decision"))}</strong>{_status_badge(topology_b.get("gate_outcome"))}</button></div>'
        "</div></div></section>"
    )
    for side, frame, cell in (("A", frame_a, topology_a), ("B", frame_b, topology_b)):
        table_rows.append(
            f'<tr><td>{side}</td><td>{_html_text(frame.get("label"))}</td>'
            '<td><code>topology decision</code></td><td>TOPOLOGY</td>'
            f'<td>{_html_text(cell.get("decision"))}</td><td>—</td><td>categorical</td>'
            f'<td>{_status_badge(cell.get("cell_state"))}</td>'
            f'<td>{_status_badge(cell.get("gate_outcome"))}</td></tr>'
        )

    def frame_card(side: str, frame: dict[str, Any]) -> str:
        return (
            f'<article class="frame-card"><span class="side-label">Frame {side}</span>'
            f'<h3>{_html_text(frame.get("label"))}</h3>'
            f'{_status_badge(frame.get("role"))}'
            f'<dl><div><dt>ID</dt><dd><code>{_html_text(frame.get("observer_frame_id"))}</code></dd></div>'
            f'<div><dt>Projection</dt><dd>{_html_text(frame.get("projection"))}</dd></div>'
            f'<div><dt>Units</dt><dd><code>{_html_text(frame.get("unit_contract"))}</code></dd></div>'
            f'<div><dt>Split</dt><dd>{_html_text(frame.get("split_role"))}</dd></div></dl></article>'
        )

    return (
        f'<section class="comparison-view" data-comparison-id="{_html_text(comparison.get("comparison_id"))}">'
        f'<div class="compatibility compatibility-{_html_text(compatibility.lower())}">'
        f'<strong>{_html_text(compatibility)}</strong><span>{_html_text(reason)}</span></div>'
        f'<div class="frame-pair">{frame_card("A", frame_a)}{frame_card("B", frame_b)}</div>'
        '<section class="panel"><div class="panel-head"><div><h3>Aligned metric intervals</h3>'
        '<span>Identical declared axes within each endpoint · no delta or winner</span></div></div>'
        f'<div class="comparison-grid"><div class="comparison-head">Endpoint</div>'
        f'<div class="comparison-head">A · {_html_text(frame_a.get("label"))}</div>'
        f'<div class="comparison-head">B · {_html_text(frame_b.get("label"))}</div>'
        f'{"".join(rows)}</div></section>{topology_pair}'
        '<details class="table-equivalent"><summary>Table equivalent · frame comparison</summary>'
        '<div class="table-wrap"><table><thead><tr><th>Side</th><th>Frame</th><th>Endpoint</th>'
        '<th>Lane</th><th>Value</th><th>Interval</th><th>Unit</th><th>Cell state</th>'
        f'<th>Gate</th></tr></thead><tbody>{"".join(table_rows)}</tbody></table></div></details></section>'
    )


def _shadow_map_html(read_model: dict[str, Any]) -> str:
    frames = _dict_list(read_model.get("observer_frames"))
    cells = _dict_list(read_model.get("metric_cells"))
    topology = _dict_list(read_model.get("topology_cells"))
    endpoints: list[str] = []
    for cell in cells:
        endpoint = str(cell.get("endpoint_id"))
        if endpoint not in endpoints:
            endpoints.append(endpoint)
    cell_map = {
        (str(cell.get("observer_frame_id")), str(cell.get("endpoint_id"))): cell
        for cell in cells
    }
    topology_map = {
        str(cell.get("observer_frame_id")): cell for cell in topology
    }
    topology_table_rows = "".join(
        f'<tr><td>{_html_text(cell.get("family_id"))}</td>'
        f'<td>{_html_text(next(frame.get("label") for frame in frames if frame.get("observer_frame_id") == cell.get("observer_frame_id")))}</td>'
        f'<td>{_html_text(cell.get("decision"))}</td>'
        f'<td>{_status_badge(cell.get("cell_state"))}</td>'
        f'<td>{_status_badge(cell.get("gate_outcome"))}</td></tr>'
        for cell in topology
    )
    header = "".join(
        f'<div class="shadow-head"><strong>{_html_text(frame.get("label"))}</strong>'
        f'{_status_badge(frame.get("role"))}</div>'
        for frame in frames
    )
    metric_rows: list[str] = []
    table_rows: list[str] = []
    for endpoint in endpoints:
        first = cell_map[(str(frames[0]["observer_frame_id"]), endpoint)]
        visual_cells: list[str] = []
        for frame in frames:
            cell = cell_map[(str(frame["observer_frame_id"]), endpoint)]
            visual_cells.append(
                f'<button class="shadow-cell inspectable state-{_html_text(str(cell.get("cell_state")).lower())}" '
                f'type="button" data-binding-id="{_html_text(cell.get("source_binding_id"))}">'
                f'<strong>{_format_value(cell.get("value"))}</strong>'
                f'<span>{_html_text(cell.get("unit"))}</span>'
                f'{_status_badge(cell.get("cell_state"))}</button>'
            )
            table_rows.append(
                f'<tr><td>{_html_text(endpoint)}</td><td>{_html_text(cell.get("endpoint_family"))}</td>'
                f'<td>{_html_text(frame.get("label"))}</td><td>{_format_value(cell.get("value"))}</td>'
                f'<td>{_html_text(cell.get("unit"))}</td><td>{_status_badge(cell.get("cell_state"))}</td>'
                f'<td>{_status_badge(cell.get("gate_outcome"))}</td></tr>'
            )
        metric_rows.append(
            f'<div class="shadow-row-label"><strong>{_html_text(endpoint)}</strong>'
            f'<span>{_html_text(first.get("endpoint_family"))}</span></div>'
            + "".join(visual_cells)
        )
    topology_cells = "".join(
        f'<button class="topology-cell inspectable state-{_html_text(str(topology_map[str(frame["observer_frame_id"])].get("cell_state")).lower())}" '
        f'type="button" data-binding-id="{_html_text(topology_map[str(frame["observer_frame_id"])].get("source_binding_id"))}">'
        f'<strong>{_html_text(topology_map[str(frame["observer_frame_id"])].get("decision"))}</strong>'
        f'{_status_badge(topology_map[str(frame["observer_frame_id"])].get("gate_outcome"))}</button>'
        for frame in frames
    )
    return (
        '<section id="shadows-instrument" class="instrument" hidden>'
        '<div class="instrument-title"><div><span class="eyebrow">Aggregate diagnostic instrument</span>'
        '<h2>Aggregate Shadow Map</h2><p>Distance, local order, coverage, and stability remain distinct from topology.</p></div>'
        '<span class="boundary">Aggregate only · no local field</span></div>'
        '<section class="panel"><div class="panel-head"><div><h3>Local-order lane</h3>'
        '<span>Neutral magnitude field with independent status borders</span></div></div>'
        f'<div class="shadow-grid" style="--frame-count:{len(frames)}"><div class="shadow-head">Endpoint</div>'
        f'{header}{"".join(metric_rows)}</div></section>'
        '<section class="panel"><div class="panel-head"><div><h3>Topology lane</h3>'
        '<span>Categorical decisions are not pooled with numeric distortion</span></div></div>'
        f'<div class="topology-grid" style="--frame-count:{len(frames)}"><div class="shadow-head">Topology decision</div>'
        f'{topology_cells}</div></section>'
        '<details class="table-equivalent"><summary>Table equivalent · topology lane</summary>'
        '<div class="table-wrap"><table><thead><tr><th>Family</th><th>Frame</th>'
        '<th>Decision</th><th>Cell state</th><th>Gate</th></tr></thead>'
        f'<tbody>{topology_table_rows}</tbody></table></div></details>'
        '<details class="table-equivalent"><summary>Table equivalent · aggregate Shadow Map</summary>'
        '<div class="table-wrap"><table><thead><tr><th>Endpoint</th><th>Lane</th><th>Frame</th>'
        '<th>Value</th><th>Unit</th><th>Cell state</th><th>Gate</th></tr></thead>'
        f'<tbody>{"".join(table_rows)}</tbody></table></div></details></section>'
    )


def _safe_script_json(payload: dict[str, Any]) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).replace(
        "</", "<\\/"
    )


def _frame_shadow_interaction_model(
    read_model: dict[str, Any], *, parallax_contract: dict[str, Any]
) -> dict[str, Any]:
    def select_fields(item: dict[str, Any], fields: tuple[str, ...]) -> dict[str, Any]:
        return {field: item.get(field) for field in fields}

    return {
        "comparisons": [
            select_fields(
                item,
                ("comparison_id", "frame_a_id", "frame_b_id", "compatibility"),
            )
            for item in _dict_list(read_model.get("comparisons"))
        ],
        "observer_frames": [
            select_fields(
                item,
                ("observer_frame_id", "label", "role", "unit_contract"),
            )
            for item in _dict_list(read_model.get("observer_frames"))
        ],
        "metric_cells": [
            select_fields(
                item,
                (
                    "source_binding_id",
                    "observer_frame_id",
                    "endpoint_id",
                    "cell_state",
                    "gate_outcome",
                    "unit",
                    "value",
                    "axis_min",
                    "axis_max",
                ),
            )
            for item in _dict_list(read_model.get("metric_cells"))
        ],
        "topology_cells": [
            select_fields(
                item,
                (
                    "source_binding_id",
                    "observer_frame_id",
                    "decision",
                    "cell_state",
                    "gate_outcome",
                ),
            )
            for item in _dict_list(read_model.get("topology_cells"))
        ],
        "source_bindings": [
            select_fields(
                item,
                (
                    "source_binding_id",
                    "mark_id",
                    "display_field",
                    "source_artifact_id",
                    "source_artifact_digest",
                    "source_json_pointer",
                    "observer_frame_id",
                    "split_role",
                    "evidence_class",
                    "claim_classification",
                ),
            )
            for item in _dict_list(read_model.get("source_bindings"))
        ],
        "presentation": {
            field: parallax_contract["coordinate_policy"][field]
            for field in ("plane_a_x_range", "plane_b_x_range", "y_start", "y_step")
        },
    }


def render_frame_shadow_instruments(read_model: dict[str, Any]) -> str:
    frames = _dict_list(read_model.get("observer_frames"))
    comparisons = _dict_list(read_model.get("comparisons"))
    default_id = str(read_model.get("default_comparison_id"))
    default_comparison = next(
        item for item in comparisons if item.get("comparison_id") == default_id
    )
    parallax_contract = load_frame_parallax_contract()
    parallax_scene = build_frame_parallax_scene(
        read_model=read_model,
        comparison_id=default_id,
        contract=parallax_contract,
    )
    parallax_html = render_frame_parallax(parallax_scene)
    model_json = _safe_script_json(
        _frame_shadow_interaction_model(
            read_model,
            parallax_contract=parallax_contract,
        )
    )
    frame_options_a = "".join(
        f'<option value="{_html_text(frame.get("observer_frame_id"))}"'
        f'{" selected" if frame.get("observer_frame_id") == default_comparison.get("frame_a_id") else ""}>'
        f'{_html_text(frame.get("label"))}</option>'
        for frame in frames
    )
    frame_options_b = "".join(
        f'<option value="{_html_text(frame.get("observer_frame_id"))}"'
        f'{" selected" if frame.get("observer_frame_id") == default_comparison.get("frame_b_id") else ""}>'
        f'{_html_text(frame.get("label"))}</option>'
        for frame in frames
    )
    comparison_views = "".join(
        _comparison_html(read_model, comparison) for comparison in comparisons
    )
    limitations = "".join(
        f"<li>{_html_text(item)}</li>" for item in _string_list(read_model.get("limitations"))
    )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src data:; base-uri 'none'; form-action 'none'">
<meta name="color-scheme" content="dark"><title>Neural Atlas — Frames and Shadows</title>
<style>
:root{{--bg:#071014;--panel:#0b171c;--panel2:#0e1d23;--line:#20333b;--line2:#35515c;--text:#e6edf0;--muted:#8fa3aa;--cyan:#5dd4d8;--amber:#e9b657;--red:#ff6b64;--gray:#77868b;--mono:ui-monospace,SFMono-Regular,Menlo,monospace;--sans:Inter,ui-sans-serif,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}}
*{{box-sizing:border-box}}body{{margin:0;min-width:1024px;background:var(--bg);color:var(--text);font:13px/1.45 var(--sans)}}button,select{{font:inherit;color:inherit}}button:focus-visible,select:focus-visible{{outline:2px solid #a6f3f2;outline-offset:2px}}code{{font:11px/1.4 var(--mono);color:#bed0d4}}.context{{min-height:66px;display:flex;align-items:center;justify-content:space-between;gap:20px;padding:10px 18px;border-bottom:1px solid var(--line2);background:#091318}}.brand{{display:flex;gap:13px;align-items:center}}.brand-mark{{width:32px;height:32px;border:1px solid var(--cyan);box-shadow:inset 0 0 0 8px #0d2428;transform:rotate(45deg)}}.eyebrow{{color:var(--cyan);text-transform:uppercase;letter-spacing:.13em;font:650 10px/1 var(--mono)}}h1{{margin:4px 0 0;font-size:18px}}.context-state{{display:flex;gap:6px;flex-wrap:wrap;justify-content:end}}.status{{display:inline-flex;align-items:center;min-height:22px;padding:3px 7px;border:1px solid var(--line2);background:#0a1418;font:650 9px/1 var(--mono);letter-spacing:.04em;text-transform:uppercase;white-space:nowrap}}.status-pass,.status-measured-valid,.status-preserving,.status-compatible{{color:var(--cyan);border-color:#28646a;background:#12353a}}.status-fail,.status-measured-failed,.status-invalid,.status-destructive{{color:var(--red);border-color:#773837;background:#3e1d1e}}.status-abstain,.status-control{{color:var(--amber);border-color:#6f572b;background:#382c16}}.status-missing,.status-not-applicable,.status-not-run{{color:#b2bfc3;background:repeating-linear-gradient(135deg,#182328,#182328 5px,#101a1e 5px,#101a1e 10px)}}.status-blocked{{color:#ff8a82;border-style:dashed;background:#24191b}}.shell{{display:grid;grid-template-columns:184px minmax(700px,1fr) 310px;min-height:calc(100vh - 110px)}}.sidebar{{border-right:1px solid var(--line);padding:15px 12px;background:#081216}}.nav-label{{margin:0 8px 8px;color:var(--muted);text-transform:uppercase;letter-spacing:.12em;font:600 10px/1 var(--mono)}}.nav-item{{width:100%;display:flex;justify-content:space-between;padding:9px 10px;border:1px solid transparent;background:transparent;text-align:left;color:var(--muted);cursor:pointer}}.nav-item.active{{color:var(--text);border-color:var(--line2);background:var(--panel2);box-shadow:inset 2px 0 0 var(--cyan)}}.nav-item[disabled]{{opacity:.4;cursor:not-allowed}}.nav-state{{font:600 9px/1 var(--mono);text-transform:uppercase}}main{{min-width:0;padding:18px;background-image:linear-gradient(rgba(53,81,92,.08) 1px,transparent 1px),linear-gradient(90deg,rgba(53,81,92,.07) 1px,transparent 1px);background-size:34px 34px}}.instrument-title{{display:flex;justify-content:space-between;align-items:end;gap:20px;margin-bottom:14px}}.instrument-title h2{{margin:3px 0 2px;font-size:24px}}.instrument-title p{{margin:0;color:var(--muted)}}.boundary{{padding:6px 8px;border-left:2px solid var(--amber);color:var(--amber);font:10px/1.3 var(--mono)}}.selector-bar{{display:grid;grid-template-columns:1fr 1fr auto;gap:8px;align-items:end;padding:10px 12px;margin-bottom:12px;border:1px solid var(--line);background:var(--panel)}}label{{display:grid;gap:5px;color:var(--muted);font:600 9px/1 var(--mono);text-transform:uppercase;letter-spacing:.07em}}select{{min-height:34px;padding:6px 8px;border:1px solid var(--line2);background:#071014}}.selector-note{{color:var(--muted);font:10px/1.35 var(--mono)}}.comparison-view[hidden],.instrument[hidden]{{display:none}}.compatibility{{display:flex;gap:10px;align-items:center;padding:9px 11px;margin-bottom:10px;border:1px solid var(--line2);background:#0b171c}}.compatibility strong{{font:700 10px/1 var(--mono)}}.compatibility span{{color:var(--muted)}}.compatibility-incompatible-units,.compatibility-incompatible-subject,.compatibility-not-comparable-missing{{border-color:#6f572b;background:#251f14}}.frame-pair{{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-bottom:12px}}.frame-card{{padding:12px;border:1px solid var(--line2);background:var(--panel)}}.frame-card h3{{margin:5px 0 8px;font-size:15px}}.side-label{{color:var(--cyan);font:700 9px/1 var(--mono);text-transform:uppercase}}dl{{margin:10px 0 0}}dl div{{display:grid;grid-template-columns:72px 1fr;gap:8px;padding:6px 0;border-top:1px solid var(--line)}}dt{{color:var(--muted);font:600 9px/1 var(--mono);text-transform:uppercase}}dd{{margin:0;overflow-wrap:anywhere}}.panel{{margin-bottom:12px;border:1px solid var(--line);background:rgba(11,23,28,.96)}}.panel-head{{display:flex;justify-content:space-between;min-height:42px;padding:8px 12px;border-bottom:1px solid var(--line)}}.panel-head h3{{margin:0;font-size:13px}}.panel-head span{{color:var(--muted);font-size:11px}}.comparison-grid{{display:grid;grid-template-columns:130px minmax(220px,1fr) minmax(220px,1fr);padding:10px}}.comparison-row{{display:contents}}.comparison-head{{padding:7px 8px;color:var(--muted);font:650 9px/1 var(--mono);text-transform:uppercase}}.comparison-row>div{{padding:7px 8px;border-top:1px solid var(--line)}}.endpoint-label strong,.endpoint-label span{{display:block}}.endpoint-label span{{margin-top:4px;color:var(--muted);font:9px/1 var(--mono)}}.interval-cell,.empty-cell{{width:100%;min-height:48px;display:grid;grid-template-columns:1fr auto;gap:8px;align-items:center;padding:7px 8px;border:1px solid var(--line2);background:#0a1519;text-align:left;cursor:pointer}}.interval-axis{{grid-column:1/-1;display:block;height:8px;position:relative;border-top:1px solid var(--line2)}}.interval-range{{position:absolute;top:-3px;height:5px;background:#3f7b80}}.interval-point{{position:absolute;top:-6px;width:2px;height:12px;background:var(--cyan)}}.state-measured-failed .interval-range,.state-measured-failed .interval-point{{background:var(--red)}}.interval-value{{font:650 12px/1 var(--mono)}}.interval-value small{{color:var(--muted)}}.empty-cell{{grid-template-columns:1fr auto;background:repeating-linear-gradient(135deg,#101a1e,#101a1e 6px,#0b1519 6px,#0b1519 12px)}}.empty-cell span:last-child{{color:var(--muted);font-size:10px}}.table-equivalent{{margin:0 0 12px;border:1px solid var(--line);background:var(--panel)}}summary{{padding:10px 12px;cursor:pointer;font-weight:650}}.table-wrap{{max-width:100%;overflow:auto}}table{{width:100%;border-collapse:collapse}}th{{padding:8px 10px;background:#0d1a1f;color:var(--muted);text-align:left;text-transform:uppercase;letter-spacing:.07em;font:600 9px/1 var(--mono)}}td{{padding:8px 10px;border-top:1px solid var(--line)}}.shadow-grid,.topology-grid{{display:grid;grid-template-columns:145px repeat(var(--frame-count),minmax(150px,1fr));padding:10px}}.shadow-head,.shadow-row-label{{padding:8px;border-bottom:1px solid var(--line)}}.shadow-head strong,.shadow-row-label strong,.shadow-row-label span{{display:block}}.shadow-head .status{{margin-top:5px}}.shadow-row-label span{{margin-top:4px;color:var(--muted);font:9px/1 var(--mono)}}.shadow-cell,.topology-cell{{min-height:72px;padding:8px;border:1px solid var(--line2);background:#102027;text-align:left;cursor:pointer}}.shadow-cell strong,.shadow-cell span{{display:block}}.shadow-cell>span:nth-child(2){{margin:4px 0;color:var(--muted);font:9px/1 var(--mono)}}.shadow-cell.state-measured-failed,.topology-cell.state-measured-failed{{border-color:var(--red);background:#29191b}}.shadow-cell.state-missing,.shadow-cell.state-blocked,.shadow-cell.state-not-applicable,.topology-cell.state-not-applicable{{background:repeating-linear-gradient(135deg,#172227,#172227 6px,#0d171b 6px,#0d171b 12px)}}.topology-cell strong{{display:block;margin-bottom:8px;font:650 10px/1.3 var(--mono)}}.inspector{{padding:16px;border-left:1px solid var(--line);background:#091318;overflow:auto}}.inspector h2{{margin:3px 0 5px;font-size:16px}}.inspector p{{color:var(--muted)}}.inspect-grid div{{padding:8px 0;border-top:1px solid var(--line)}}.inspect-grid dt{{color:var(--muted)}}.inspect-grid dd{{margin-top:4px;font:10px/1.45 var(--mono)}}.limitations{{padding:0;list-style:none}}.limitations li{{padding:7px 0 7px 13px;border-top:1px solid var(--line);color:var(--muted);position:relative}}.limitations li:before{{content:"—";position:absolute;left:0;color:var(--amber)}}footer{{min-height:44px;display:flex;align-items:center;gap:10px;padding:7px 18px;border-top:1px solid var(--line2);background:#0b1317;color:var(--muted);font:10px/1.3 var(--mono)}}footer strong{{color:var(--red)}}footer span:last-child{{margin-left:auto}}@media(max-width:1260px){{.shell{{grid-template-columns:164px minmax(700px,1fr)}}.inspector{{grid-column:1/-1;border-left:0;border-top:1px solid var(--line)}}}}@media print{{:root{{--bg:#fff;--panel:#fff;--panel2:#f5f7f8;--line:#ccd4d7;--line2:#9aa9ae;--text:#101619;--muted:#526067}}body{{min-width:0;background:#fff;color:#101619}}.sidebar,.selector-bar{{display:none}}.shell{{display:block}}main,.inspector,footer{{background:#fff}}.panel,.frame-card,.table-equivalent{{break-inside:avoid;background:#fff}}}}@media(prefers-reduced-motion:reduce){{*{{scroll-behavior:auto!important}}}}
{FRAME_PARALLAX_CSS}
</style></head>
<body data-schema-version="{_html_text(READ_MODEL_SCHEMA_VERSION)}"><header class="context"><div class="brand"><span class="brand-mark" aria-hidden="true"></span><div><span class="eyebrow">Horizon Geometry Lab</span><h1>Neural Atlas · {_html_text(read_model.get("subject_ref", {}).get("label"))}</h1></div></div><div class="context-state">{_status_badge("VIEW_ONLY")}{_status_badge("CONTRACT_ONLY")}<span class="status">No raw payloads</span></div></header>
<div class="shell"><nav class="sidebar" aria-label="Neural Atlas instruments"><p class="nav-label">Instruments</p><button class="nav-item" type="button" disabled><span>Overview</span><span class="nav-state">Increment 1</span></button><button class="nav-item active" type="button" data-instrument="frames"><span>Frames</span><span class="nav-state">Live</span></button><button class="nav-item" type="button" data-instrument="shadows"><span>Shadows</span><span class="nav-state">Live</span></button><button class="nav-item" type="button" disabled><span>Atlas</span><span class="nav-state">Next</span></button><button class="nav-item" type="button" disabled><span>Tomology</span><span class="nav-state">Planned</span></button><button class="nav-item" type="button" disabled><span>Reconstruction</span><span class="nav-state">Planned</span></button></nav>
<main><section id="frames-instrument" class="instrument"><div class="instrument-title"><div><span class="eyebrow">Declared observer-frame comparison</span><h2>Frame Explorer</h2><p>How the same synthetic UI subject appears under two declared frames.</p></div><span class="boundary">No auto-ranked winner · No metric recomputation</span></div><div class="selector-bar"><label for="frame-a">Frame A<select id="frame-a">{frame_options_a}</select></label><label for="frame-b">Frame B<select id="frame-b">{frame_options_b}</select></label><span class="selector-note">Selection changes only the declared view. Incompatible pairs remain visible with deltas disabled.</span></div><div id="comparison-empty" class="compatibility compatibility-not-comparable-missing" hidden><strong>NOT COMPARABLE</strong><span>Select two different frames with a declared comparison.</span></div>{parallax_html}{comparison_views}</section>{_shadow_map_html(read_model)}</main>
<aside class="inspector" aria-live="polite"><span class="eyebrow">Selected aggregate mark</span><h2>Evidence inspector</h2><p>Select an interval, Shadow cell, or topology decision to inspect its immutable binding.</p><dl class="inspect-grid"><div><dt>Mark</dt><dd id="inspect-mark">No mark selected</dd></div><div><dt>Rendered field</dt><dd id="inspect-field">—</dd></div><div><dt>Artifact</dt><dd id="inspect-artifact">—</dd></div><div><dt>Digest</dt><dd id="inspect-digest">—</dd></div><div><dt>JSON pointer</dt><dd id="inspect-pointer">—</dd></div><div><dt>Observer frame</dt><dd id="inspect-frame">—</dd></div><div><dt>Split role</dt><dd id="inspect-split">—</dd></div><div><dt>Evidence class</dt><dd id="inspect-evidence">—</dd></div><div><dt>Claim class</dt><dd id="inspect-claim">—</dd></div></dl><ul class="limitations">{limitations}</ul></aside></div>
<footer><strong>Diagnostic boundary</strong><span>Primary and replication remain separate</span><span>No metric recomputation · No winner selection · No research execution authority</span></footer>
<script>(()=>{{document.addEventListener('DOMContentLoaded',()=>{{const model=JSON.parse(document.getElementById('frame-shadow-data').textContent);const selectA=document.getElementById('frame-a'),selectB=document.getElementById('frame-b');const visual=document.querySelector('.parallax-visual'),stage=visual.querySelector('.parallax-stage');const frameById=Object.fromEntries(model.observer_frames.map(item=>[item.observer_frame_id,item]));const metricByKey=Object.fromEntries(model.metric_cells.map(item=>[item.observer_frame_id+'::'+item.endpoint_id,item]));const xFor=(cell,side)=>{{const range=model.presentation['plane_'+side.toLowerCase()+'_x_range'];if(!['MEASURED_VALID','MEASURED_FAILED'].includes(cell.cell_state))return(range[0]+range[1])/2;return range[0]+((cell.value-cell.axis_min)/(cell.axis_max-cell.axis_min))*(range[1]-range[0])}};const place=(node,x,y,side)=>{{node.querySelector('.parallax-halo').setAttribute('cx',x);node.querySelector('.parallax-halo').setAttribute('cy',y);node.querySelector('.parallax-core').setAttribute('cx',x);node.querySelector('.parallax-core').setAttribute('cy',y);const cross=node.querySelector('.parallax-cross');cross.setAttribute('d',`M${{x-4}} ${{y-4}} L${{x+4}} ${{y+4}} M${{x+4}} ${{y-4}} L${{x-4}} ${{y+4}}`);const labelX=side==='A'?x-12:x+12,anchor=side==='A'?'end':'start';const endpoint=node.querySelector('.parallax-endpoint'),state=node.querySelector('.parallax-state');endpoint.setAttribute('x',labelX);endpoint.setAttribute('y',y-2);endpoint.setAttribute('text-anchor',anchor);state.setAttribute('x',labelX);state.setAttribute('y',y+11);state.setAttribute('text-anchor',anchor)}};const updateParallax=()=>{{const a=selectA.value,b=selectB.value;const match=model.comparisons.find(item=>(item.frame_a_id===a&&item.frame_b_id===b)||(item.frame_a_id===b&&item.frame_b_id===a));visual.hidden=!match;if(!match)return;stage.dataset.comparison=match.comparison_id;for(const side of ['A','B']){{const frame=frameById[side==='A'?a:b];visual.querySelector(`[data-parallax-plane-label="${{side}}"]`).textContent=`FRAME ${{side}} · ${{frame.label}}`;visual.querySelector(`[data-parallax-plane-meta="${{side}}"]`).textContent=`${{frame.role}} · ${{frame.unit_contract}}`}}const selected={{A:a,B:b}};for(const node of visual.querySelectorAll('.parallax-mark')){{const side=node.dataset.side,cell=metricByKey[selected[side]+'::'+node.dataset.endpointId],x=xFor(cell,side),y=Number(node.dataset.y);node.dataset.bindingId=cell.source_binding_id;node.setAttribute('class',`parallax-mark state-${{cell.cell_state.toLowerCase().replace(/_/g,'-')}} gate-${{cell.gate_outcome.toLowerCase().replace(/_/g,'-')}}`);const numeric=['MEASURED_VALID','MEASURED_FAILED'].includes(cell.cell_state);node.setAttribute('aria-label',`${{cell.endpoint_id}}, frame ${{side}}, ${{cell.cell_state}}, ${{numeric?cell.value+' '+cell.unit:'no numeric mark'}}`);node.querySelector('.parallax-state').textContent=cell.cell_state;node.querySelector('.parallax-cross').hidden=numeric;place(node,x,y,side)}}for(const ray of visual.querySelectorAll('.parallax-identity-ray')){{const left=metricByKey[a+'::'+ray.dataset.endpointId],right=metricByKey[b+'::'+ray.dataset.endpointId],y=Number(visual.querySelector(`.parallax-mark[data-side="A"][data-endpoint-id="${{ray.dataset.endpointId}}"]`).dataset.y);ray.setAttribute('d',`M${{xFor(left,'A')}} ${{y}} C520 ${{y}} 680 ${{y}} ${{xFor(right,'B')}} ${{y}}`)}}for(const ray of visual.querySelectorAll('.parallax-aperture-ray')){{const cell=metricByKey[selected[ray.dataset.side]+'::'+ray.dataset.endpointId],mark=visual.querySelector(`.parallax-mark[data-side="${{ray.dataset.side}}"][data-endpoint-id="${{ray.dataset.endpointId}}"]`);ray.setAttribute('d',`M600 585 L${{xFor(cell,ray.dataset.side)}} ${{mark.dataset.y}}`)}}visual.querySelector('[data-parallax-comparison]').textContent=match.comparison_id;visual.querySelector('[data-parallax-compatibility]').textContent=match.compatibility}};selectA.addEventListener('change',updateParallax);selectB.addEventListener('change',updateParallax);updateParallax()}})}})();</script>
<script id="frame-shadow-data" type="application/json">{model_json}</script><script>(()=>{{const model=JSON.parse(document.getElementById('frame-shadow-data').textContent);const comparisons=model.comparisons;const selectA=document.getElementById('frame-a');const selectB=document.getElementById('frame-b');const views=[...document.querySelectorAll('[data-comparison-id]')];const empty=document.getElementById('comparison-empty');const updateComparison=()=>{{const a=selectA.value,b=selectB.value;const match=comparisons.find(item=>(item.frame_a_id===a&&item.frame_b_id===b)||(item.frame_a_id===b&&item.frame_b_id===a));views.forEach(view=>view.hidden=!match||view.dataset.comparisonId!==match.comparison_id);empty.hidden=Boolean(match)}};selectA.addEventListener('change',updateComparison);selectB.addEventListener('change',updateComparison);updateComparison();const nav=[...document.querySelectorAll('[data-instrument]')];const instruments={{frames:document.getElementById('frames-instrument'),shadows:document.getElementById('shadows-instrument')}};nav.forEach(button=>button.addEventListener('click',()=>{{nav.forEach(item=>item.classList.toggle('active',item===button));Object.entries(instruments).forEach(([key,node])=>node.hidden=key!==button.dataset.instrument)}}));const bindingById=Object.fromEntries(model.source_bindings.map(item=>[item.source_binding_id,item]));const metricByBinding=Object.fromEntries(model.metric_cells.map(item=>[item.source_binding_id,item]));const topologyByBinding=Object.fromEntries(model.topology_cells.map(item=>[item.source_binding_id,item]));const setText=(id,value)=>document.getElementById(id).textContent=value??'—';const inspect=bindingId=>{{const binding=bindingById[bindingId];if(!binding)return;const mark=metricByBinding[bindingId]??topologyByBinding[bindingId];setText('inspect-mark',binding.mark_id);setText('inspect-field',mark?.value??mark?.decision??binding.display_field);setText('inspect-artifact',binding.source_artifact_id);setText('inspect-digest',binding.source_artifact_digest);setText('inspect-pointer',binding.source_json_pointer);setText('inspect-frame',binding.observer_frame_id);setText('inspect-split',binding.split_role);setText('inspect-evidence',binding.evidence_class);setText('inspect-claim',binding.claim_classification)}};document.querySelectorAll('[data-binding-id]').forEach(button=>button.addEventListener('click',()=>inspect(button.dataset.bindingId)));document.querySelectorAll('.parallax-mark[data-binding-id]').forEach(mark=>mark.addEventListener('keydown',event=>{{if(event.key==='Enter'||event.key===' '){{event.preventDefault();inspect(mark.dataset.bindingId)}}}}));const firstFailed=model.metric_cells.find(item=>item.cell_state==='MEASURED_FAILED');if(firstFailed)inspect(firstFailed.source_binding_id)}})();</script></body></html>
"""


def validate_frame_shadow_html(
    content: str,
    *,
    read_model: dict[str, Any],
    contract: dict[str, Any],
    fixture: dict[str, Any] | None = None,
) -> dict[str, Any]:
    errors: list[str] = []
    model_validation = validate_frame_shadow_read_model(
        read_model,
        contract=contract,
        fixture=fixture,
    )
    if not model_validation["valid"]:
        errors.append("invalid_frame_shadow_read_model")
    parallax_contract = load_frame_parallax_contract()
    parallax_validations = []
    for comparison in _dict_list(read_model.get("comparisons")):
        scene = build_frame_parallax_scene(
            read_model=read_model,
            comparison_id=str(comparison.get("comparison_id")),
            contract=parallax_contract,
        )
        validation = validate_frame_parallax_scene(
            scene,
            read_model=read_model,
            contract=parallax_contract,
        )
        parallax_validations.append(validation)
    if not parallax_validations or any(
        not validation["valid"] for validation in parallax_validations
    ):
        errors.append("invalid_frame_parallax_scene")
    missing_text = [text for text in REQUIRED_HTML_TEXT if text not in content]
    if missing_text:
        errors.append("missing_required_frame_shadow_sections")
    lower = content.lower()
    prohibited_html = [item for item in PROHIBITED_HTML_SUBSTRINGS if item in lower]
    if prohibited_html:
        errors.append("external_or_unsafe_html_surface_present")
    prohibited_keys = [
        key
        for key in _string_list(contract.get("prohibited_keys"))
        if f'"{key.lower()}"' in lower
    ]
    if prohibited_keys:
        errors.append("prohibited_raw_payload_text_present")
    required_source_text = {
        *[str(frame.get("observer_frame_id")) for frame in _dict_list(read_model.get("observer_frames"))],
        *[str(cell.get("cell_id")) for cell in _dict_list(read_model.get("metric_cells"))],
        *[str(cell.get("topology_cell_id")) for cell in _dict_list(read_model.get("topology_cells"))],
        *[str(item.get("compatibility")) for item in _dict_list(read_model.get("comparisons"))],
    }
    missing_source_text = sorted(item for item in required_source_text if item not in content)
    if missing_source_text:
        errors.append("frame_shadow_source_state_not_visible")
    if content != render_frame_shadow_instruments(read_model):
        errors.append("frame_shadow_html_content_mismatch")
    return {
        "schema_version": "sno.neural_atlas_frame_shadow_html_validation.v1",
        "valid": not errors,
        "errors": sorted(set(errors)),
        "missing_required_text": missing_text,
        "missing_source_text": missing_source_text,
        "frame_parallax_scene_validations": parallax_validations,
        "prohibited_html_substrings": prohibited_html,
        "prohibited_raw_payload_text": prohibited_keys,
        "browser_network_access_required": False,
        "research_recomputation_performed": False,
    }


def _build_manifest(
    *,
    read_model: dict[str, Any],
    contract: dict[str, Any],
    read_model_path: Path,
    html_path: Path,
    validation_path: Path,
) -> dict[str, Any]:
    return {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "workspace_id": read_model.get("workspace_id"),
        "created_at": read_model.get("created_at"),
        "contract_ref": {
            "path": str(CONTRACT_PATH),
            "canonical_sha256": canonical_json_sha256(contract),
        },
        "entries": [
            {
                "path": "frame_shadow_read_model.json",
                "role": "READ_MODEL",
                "sha256": _file_sha256(read_model_path),
            },
            {
                "path": "index.html",
                "role": "INSTRUMENT_HTML",
                "sha256": _file_sha256(html_path),
            },
            {
                "path": "validation.json",
                "role": "PACKAGE_VALIDATION",
                "sha256": _file_sha256(validation_path),
            },
        ],
        "evidence_class": "NEURAL_ATLAS_METADATA_ONLY_FRAME_SHADOW_MANIFEST",
        "claim_classification": "package_manifest_not_scientific_evidence",
        "scientific_claim_ready": False,
        "authority_state": "VIEW_ONLY",
        "raw_payloads_included": False,
        "research_recomputation_performed": False,
    }


def write_frame_shadow_package(
    *,
    read_model: dict[str, Any],
    contract: dict[str, Any],
    fixture: dict[str, Any],
    output_dir: Path,
    repo_root: Path,
) -> dict[str, Any]:
    model_validation = validate_frame_shadow_read_model(
        read_model,
        contract=contract,
        fixture=fixture,
    )
    if not model_validation["valid"]:
        raise ValueError(f"refuse to package invalid read model: {model_validation['errors']}")
    resolved = output_dir.expanduser().resolve()
    assert_path_outside_repo(resolved, repo_root)
    if resolved.exists() and any(resolved.iterdir()):
        raise ValueError("frame-shadow output directory must be absent or empty")
    resolved.mkdir(parents=True, exist_ok=True)
    read_model_path = resolved / "frame_shadow_read_model.json"
    html_path = resolved / "index.html"
    validation_path = resolved / "validation.json"
    manifest_path = resolved / "manifest.json"
    html_content = render_frame_shadow_instruments(read_model)
    html_validation = validate_frame_shadow_html(
        html_content,
        read_model=read_model,
        contract=contract,
        fixture=fixture,
    )
    if not html_validation["valid"]:
        raise ValueError(f"refuse to package invalid HTML: {html_validation['errors']}")
    write_json_object(read_model_path, read_model)
    html_path.write_text(html_content)
    receipt = {
        "schema_version": "sno.neural_atlas_frame_shadow_package_validation.v1",
        "valid": True,
        "read_model_validation": model_validation,
        "html_validation": html_validation,
        "file_set": list(PACKAGE_FILE_SET),
        "raw_payloads_packaged": False,
        "research_recomputation_performed": False,
    }
    write_json_object(validation_path, receipt)
    manifest = _build_manifest(
        read_model=read_model,
        contract=contract,
        read_model_path=read_model_path,
        html_path=html_path,
        validation_path=validation_path,
    )
    write_json_object(manifest_path, manifest)
    return load_frame_shadow_package(
        manifest_path=manifest_path,
        contract=contract,
        fixture=fixture,
    )


def load_frame_shadow_package(
    *,
    manifest_path: Path,
    contract: dict[str, Any],
    fixture: dict[str, Any] | None = None,
) -> dict[str, Any]:
    requested = manifest_path.expanduser()
    if requested.is_symlink():
        raise ValueError("frame-shadow manifest symlinks are not allowed")
    resolved_manifest = requested.resolve(strict=True)
    if resolved_manifest.name != "manifest.json" or not resolved_manifest.is_file():
        raise ValueError("frame-shadow manifest path is invalid")
    root = resolved_manifest.parent
    paths = list(root.iterdir())
    if {path.name for path in paths} != set(PACKAGE_FILE_SET):
        raise ValueError("frame-shadow package file set does not match the contract")
    if any(path.is_symlink() or not path.is_file() for path in paths):
        raise ValueError("frame-shadow package entries must be regular files")
    manifest = load_json_object(resolved_manifest)
    if manifest.get("schema_version") != MANIFEST_SCHEMA_VERSION:
        raise ValueError("frame-shadow manifest schema is invalid")
    fixed = {
        "scientific_claim_ready": False,
        "authority_state": "VIEW_ONLY",
        "raw_payloads_included": False,
        "research_recomputation_performed": False,
    }
    if any(manifest.get(field) != expected for field, expected in fixed.items()):
        raise ValueError("frame-shadow manifest boundary is invalid")
    contract_ref = manifest.get("contract_ref")
    if not isinstance(contract_ref, dict) or contract_ref.get(
        "canonical_sha256"
    ) != canonical_json_sha256(contract):
        raise ValueError("frame-shadow manifest contract binding is invalid")
    entries = _dict_list(manifest.get("entries"))
    expected_roles = {
        "READ_MODEL": "frame_shadow_read_model.json",
        "INSTRUMENT_HTML": "index.html",
        "PACKAGE_VALIDATION": "validation.json",
    }
    roles = [str(item.get("role")) for item in entries]
    entry_paths = [str(item.get("path")) for item in entries]
    if (
        len(entries) != len(expected_roles)
        or _duplicate_values(roles)
        or _duplicate_values(entry_paths)
        or {str(item.get("role")): str(item.get("path")) for item in entries}
        != expected_roles
    ):
        raise ValueError("frame-shadow manifest entries are invalid")
    for entry in entries:
        path = root / str(entry["path"])
        if _file_sha256(path) != entry.get("sha256"):
            raise ValueError(f"frame-shadow package digest mismatch: {entry['role']}")
    read_model = load_json_object(root / "frame_shadow_read_model.json")
    model_validation = validate_frame_shadow_read_model(
        read_model,
        contract=contract,
        fixture=fixture,
    )
    if not model_validation["valid"]:
        raise ValueError(f"frame-shadow read model is invalid: {model_validation['errors']}")
    html_content = (root / "index.html").read_text()
    html_validation = validate_frame_shadow_html(
        html_content,
        read_model=read_model,
        contract=contract,
        fixture=fixture,
    )
    if not html_validation["valid"]:
        raise ValueError(f"frame-shadow HTML is invalid: {html_validation['errors']}")
    receipt = load_json_object(root / "validation.json")
    if (
        receipt.get("schema_version")
        != "sno.neural_atlas_frame_shadow_package_validation.v1"
        or receipt.get("valid") is not True
        or receipt.get("read_model_validation") != model_validation
        or receipt.get("html_validation") != html_validation
        or receipt.get("file_set") != list(PACKAGE_FILE_SET)
        or receipt.get("raw_payloads_packaged") is not False
        or receipt.get("research_recomputation_performed") is not False
    ):
        raise ValueError("frame-shadow package validation receipt is stale or invalid")
    if manifest.get("workspace_id") != read_model.get("workspace_id"):
        raise ValueError("frame-shadow manifest and read model IDs do not match")
    if manifest.get("created_at") != read_model.get("created_at"):
        raise ValueError("frame-shadow manifest and read model timestamps do not match")
    return {
        "schema_version": "sno.neural_atlas_frame_shadow_package_load.v1",
        "valid": True,
        "workspace_id": read_model.get("workspace_id"),
        "manifest_path": str(resolved_manifest),
        "manifest": manifest,
        "read_model": read_model,
        "read_model_validation": model_validation,
        "html_validation": html_validation,
        "raw_payloads_read": False,
        "research_recomputation_performed": False,
        "browser_network_access_required": False,
    }
