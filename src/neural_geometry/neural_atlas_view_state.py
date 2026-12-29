from __future__ import annotations

import html
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from neural_geometry.artifact_io import (
    assert_path_outside_repo,
    canonical_json_sha256,
    load_json_object,
    write_json_object,
)
from neural_geometry.neural_atlas_ui import (
    WORKSPACE_MANIFEST_SCHEMA_VERSION,
    _dict_list,
    _file_sha256,
    _missing_fields,
    _prohibited_key_paths,
    _string_list,
    validate_neural_atlas_read_model,
    validate_neural_atlas_workspace_manifest,
    validate_read_model_contract,
    validate_workspace_manifest_contract,
)

VIEW_STATE_CONTRACT_SCHEMA_VERSION = "sno.neural_atlas_view_state_contract.v1"
VIEW_STATE_SCHEMA_VERSION = "sno.neural_atlas_view_state.v1"
VIEW_STATE_EVIDENCE_CLASS = "NEURAL_ATLAS_METADATA_ONLY_VIEW_STATE"
VIEW_STATE_CLAIM_CLASSIFICATION = (
    "view_state_not_measurement_model_or_scientific_evidence"
)
VIEW_STATE_VALIDATION_SCHEMA_VERSION = "sno.neural_atlas_view_state_validation.v1"
VIEW_STATE_CONTRACT_PATH = Path(
    "protocols/product_contracts/neural_atlas_view_state_v1.json"
)
VIEW_STATE_PACKAGE_FILE_SET = (
    "validation.json",
    "view_state.html",
    "view_state.json",
    "view_state.md",
)
VIEW_STATE_LIMITATIONS = [
    "This export records a metadata-only reviewer view, not raw source payloads.",
    "Reviewer annotations are commentary and are not source evidence.",
    "This export does not establish a measurement, model result, or scientific claim.",
]


def validate_view_state_contract(contract: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    expected = {
        "schema_version": VIEW_STATE_CONTRACT_SCHEMA_VERSION,
        "export_schema_version": VIEW_STATE_SCHEMA_VERSION,
        "export_evidence_class": VIEW_STATE_EVIDENCE_CLASS,
        "export_claim_classification": VIEW_STATE_CLAIM_CLASSIFICATION,
        "scientific_claim_ready": False,
        "authority_state": "VIEW_ONLY",
        "raw_payloads_included": False,
        "reviewer_annotation_classification": (
            "REVIEWER_ANNOTATION_NOT_SOURCE_EVIDENCE"
        ),
    }
    for field, value in expected.items():
        if contract.get(field) != value:
            errors.append(f"invalid_view_state_contract_field:{field}")
    for field in (
        "allowed_export_formats",
        "allowed_filters",
        "allowed_instruments",
        "allowed_sort_directions",
        "allowed_sort_fields",
        "required_reviewer_annotation_fields",
        "required_source_binding_fields",
        "required_top_level_fields",
    ):
        values = _string_list(contract.get(field))
        if not values or len(values) != len(set(values)):
            errors.append(f"invalid_or_duplicate_view_state_contract_values:{field}")
    if set(_string_list(contract.get("allowed_export_formats"))) != {
        "JSON",
        "HTML",
        "MARKDOWN",
    }:
        errors.append("invalid_view_state_export_formats")
    if set(_string_list(contract.get("allowed_filters"))) != {
        "ALL",
        "FAIL",
        "BLOCKED",
        "PASS",
        "ABSTAIN",
    }:
        errors.append("invalid_view_state_filters")
    maximum = contract.get("max_reviewer_annotation_length")
    if not isinstance(maximum, int) or maximum < 1:
        errors.append("invalid_reviewer_annotation_length")
    return {
        "schema_version": "sno.neural_atlas_view_state_contract_validation.v1",
        "valid": not errors,
        "errors": sorted(set(errors)),
        "scientific_claim_ready": False,
    }


def _safe_binding(binding: dict[str, Any], contract: dict[str, Any]) -> dict[str, Any]:
    fields = _string_list(contract.get("required_source_binding_fields"))
    return {field: binding.get(field) for field in fields}


def _visible_cells(read_model: dict[str, Any], filter_state: str) -> list[dict[str, Any]]:
    cells = _dict_list(read_model.get("gate_cells"))
    if filter_state == "ALL":
        return cells
    return [cell for cell in cells if cell.get("gate_outcome") == filter_state]


def _normalise_annotations(
    annotations: Iterable[str | dict[str, Any]] | None,
    *,
    created_at: str,
    contract: dict[str, Any],
) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    maximum = int(contract["max_reviewer_annotation_length"])
    classification = str(contract["reviewer_annotation_classification"])
    for item in annotations or []:
        body = item if isinstance(item, str) else item.get("body")
        if not isinstance(body, str) or not body.strip():
            raise ValueError("reviewer annotations must contain non-empty text")
        body = body.strip()
        if len(body) > maximum:
            raise ValueError("reviewer annotation exceeds the contract limit")
        annotation_created_at = (
            item.get("created_at", created_at) if isinstance(item, dict) else created_at
        )
        if not isinstance(annotation_created_at, str) or not annotation_created_at:
            raise ValueError("reviewer annotation created_at must be a string")
        identity_payload = {
            "body": body,
            "created_at": annotation_created_at,
            "classification": classification,
        }
        result.append(
            {
                "annotation_id": "reviewer_annotation_"
                + canonical_json_sha256(identity_payload)[:20],
                **identity_payload,
            }
        )
    return result


def build_neural_atlas_view_state(
    *,
    read_model: dict[str, Any],
    manifest: dict[str, Any],
    read_model_contract: dict[str, Any],
    workspace_contract: dict[str, Any],
    view_state_contract: dict[str, Any],
    selected_instrument: str = "OVERVIEW",
    selected_binding_id: str | None = None,
    filter_state: str = "ALL",
    reviewer_annotations: Iterable[str | dict[str, Any]] | None = None,
) -> dict[str, Any]:
    validations = (
        validate_read_model_contract(read_model_contract),
        validate_workspace_manifest_contract(workspace_contract),
        validate_view_state_contract(view_state_contract),
        validate_neural_atlas_read_model(read_model, read_model_contract),
        validate_neural_atlas_workspace_manifest(manifest, workspace_contract),
    )
    if any(not validation["valid"] for validation in validations):
        raise ValueError("refuse to build view state from an invalid contract or input")
    if manifest.get("workspace_id") != read_model.get("workspace_id"):
        raise ValueError("workspace manifest and read model IDs do not match")
    if manifest.get("created_at") != read_model.get("created_at"):
        raise ValueError("workspace manifest and read model timestamps do not match")
    if filter_state not in set(_string_list(view_state_contract["allowed_filters"])):
        raise ValueError("view-state filter is not allowed")
    if selected_instrument not in set(
        _string_list(view_state_contract["allowed_instruments"])
    ):
        raise ValueError("view-state instrument is not allowed")

    bindings = _dict_list(read_model.get("source_bindings"))
    binding_by_id = {str(item.get("source_binding_id")): item for item in bindings}
    selected_binding = None
    if selected_binding_id is not None:
        selected_binding = binding_by_id.get(selected_binding_id)
        if selected_binding is None:
            raise ValueError("selected source binding does not exist")

    visible_cells = _visible_cells(read_model, filter_state)
    visible_ids = {str(cell.get("source_binding_id")) for cell in visible_cells}
    visible_bindings = [
        _safe_binding(binding, view_state_contract)
        for binding in bindings
        if str(binding.get("source_binding_id")) in visible_ids
    ]
    all_cells = _dict_list(read_model.get("gate_cells"))
    hidden_cells = [cell for cell in all_cells if cell not in visible_cells]
    gate_by_binding = {
        str(cell.get("source_binding_id")): cell for cell in all_cells
    }
    selected_mark = None
    if selected_binding is not None:
        selected_gate = gate_by_binding.get(selected_binding_id or "")
        selected_mark = {
            "source_binding": _safe_binding(selected_binding, view_state_contract),
            "display_label": (
                selected_gate.get("label")
                if selected_gate is not None
                else selected_binding.get("mark_id")
            ),
            "rendered_value": (
                selected_gate.get("decision_detail")
                if selected_gate is not None
                else selected_binding.get("display_field")
            ),
        }

    payload: dict[str, Any] = {
        "schema_version": VIEW_STATE_SCHEMA_VERSION,
        "created_at": read_model.get("created_at"),
        "contract_ref": {
            "path": str(VIEW_STATE_CONTRACT_PATH),
            "canonical_sha256": canonical_json_sha256(view_state_contract),
        },
        "workspace_ref": {
            "workspace_id": manifest.get("workspace_id"),
            "workspace_manifest_schema_version": manifest.get("schema_version"),
            "workspace_manifest_contract_path": manifest.get("contract_ref", {}).get(
                "path"
            ),
            "workspace_manifest_contract_digest": manifest.get(
                "contract_ref", {}
            ).get("canonical_sha256"),
            "read_model_digest": canonical_json_sha256(read_model),
        },
        "selected_instrument": selected_instrument,
        "selected_mark": selected_mark,
        "filters": {"gate_outcome": filter_state},
        "sort": {"field": "PROTOCOL_ORDER", "direction": "ASC"},
        "visibility_summary": {
            "total_gate_count": len(all_cells),
            "visible_gate_count": len(visible_cells),
            "hidden_gate_count": len(hidden_cells),
            "visible_gate_ids": [str(cell.get("gate_id")) for cell in visible_cells],
            "hidden_failure_count": sum(
                cell.get("gate_outcome") == "FAIL" for cell in hidden_cells
            ),
            "hidden_missing_count": sum(
                cell.get("gate_outcome") == "MISSING" for cell in hidden_cells
            ),
        },
        "visible_source_bindings": visible_bindings,
        "observer_frames": _dict_list(read_model.get("observer_frames")),
        "reviewer_annotations": _normalise_annotations(
            reviewer_annotations,
            created_at=str(read_model.get("created_at")),
            contract=view_state_contract,
        ),
        "export_formats": _string_list(
            view_state_contract.get("allowed_export_formats")
        ),
        "evidence_class": VIEW_STATE_EVIDENCE_CLASS,
        "claim_classification": VIEW_STATE_CLAIM_CLASSIFICATION,
        "scientific_claim_ready": False,
        "authority_state": "VIEW_ONLY",
        "raw_payloads_included": False,
        "research_recomputation_performed": False,
        "limitations": VIEW_STATE_LIMITATIONS,
    }
    payload["view_state_id"] = (
        "neural_atlas_view_state_" + canonical_json_sha256(payload)[:24]
    )
    return payload


def validate_neural_atlas_view_state(
    view_state: dict[str, Any],
    *,
    read_model: dict[str, Any],
    manifest: dict[str, Any],
    read_model_contract: dict[str, Any],
    workspace_contract: dict[str, Any],
    view_state_contract: dict[str, Any],
) -> dict[str, Any]:
    errors: list[str] = []
    contract_validation = validate_view_state_contract(view_state_contract)
    if not contract_validation["valid"]:
        errors.append("invalid_view_state_contract")
    missing = _missing_fields(
        view_state,
        _string_list(view_state_contract.get("required_top_level_fields")),
    )
    if missing:
        errors.append("missing_view_state_fields")
    fixed_fields = {
        "schema_version": VIEW_STATE_SCHEMA_VERSION,
        "evidence_class": VIEW_STATE_EVIDENCE_CLASS,
        "claim_classification": VIEW_STATE_CLAIM_CLASSIFICATION,
        "scientific_claim_ready": False,
        "authority_state": "VIEW_ONLY",
        "raw_payloads_included": False,
        "research_recomputation_performed": False,
    }
    for field, expected in fixed_fields.items():
        if view_state.get(field) != expected:
            errors.append(f"invalid_view_state_boundary:{field}")

    raw_policy = read_model_contract.get("raw_payload_policy")
    prohibited = {
        item.lower()
        for item in _string_list(
            raw_policy.get("prohibited_keys") if isinstance(raw_policy, dict) else []
        )
    }
    prohibited_paths = _prohibited_key_paths(
        view_state, prohibited_keys=prohibited
    )
    if prohibited_paths:
        errors.append("prohibited_raw_payload_keys_present")

    filter_state = (view_state.get("filters") or {}).get("gate_outcome")
    if filter_state not in set(_string_list(view_state_contract.get("allowed_filters"))):
        errors.append("invalid_view_state_filter")
    selected = view_state.get("selected_mark")
    selected_binding_id = None
    if selected is not None:
        if not isinstance(selected, dict) or not isinstance(
            selected.get("source_binding"), dict
        ):
            errors.append("invalid_selected_mark")
        else:
            selected_binding_id = selected["source_binding"].get("source_binding_id")
    annotations = view_state.get("reviewer_annotations")
    annotation_bodies: list[dict[str, Any]] = []
    if not isinstance(annotations, list):
        errors.append("invalid_reviewer_annotations")
    else:
        required_annotation = _string_list(
            view_state_contract.get("required_reviewer_annotation_fields")
        )
        for annotation in annotations:
            if not isinstance(annotation, dict) or _missing_fields(
                annotation, required_annotation
            ):
                errors.append("invalid_reviewer_annotation_fields")
                continue
            if annotation.get("classification") != view_state_contract.get(
                "reviewer_annotation_classification"
            ):
                errors.append("reviewer_annotation_claim_upgrade")
            annotation_bodies.append(
                {
                    "body": annotation.get("body"),
                    "created_at": annotation.get("created_at"),
                }
            )
    if not errors:
        try:
            expected = build_neural_atlas_view_state(
                read_model=read_model,
                manifest=manifest,
                read_model_contract=read_model_contract,
                workspace_contract=workspace_contract,
                view_state_contract=view_state_contract,
                selected_instrument=str(view_state.get("selected_instrument")),
                selected_binding_id=(
                    str(selected_binding_id) if selected_binding_id is not None else None
                ),
                filter_state=str(filter_state),
                reviewer_annotations=annotation_bodies,
            )
        except (KeyError, TypeError, ValueError):
            errors.append("view_state_reconstruction_failed")
        else:
            if view_state != expected:
                errors.append("view_state_content_mismatch")
    return {
        "schema_version": VIEW_STATE_VALIDATION_SCHEMA_VERSION,
        "valid": not errors,
        "errors": sorted(set(errors)),
        "view_state_id": view_state.get("view_state_id"),
        "hidden_failure_count": (view_state.get("visibility_summary") or {}).get(
            "hidden_failure_count"
        ),
        "prohibited_key_paths": prohibited_paths,
        "raw_payloads_read": False,
        "research_recomputation_performed": False,
    }


def render_view_state_markdown(view_state: dict[str, Any]) -> str:
    visibility = view_state["visibility_summary"]
    selected = view_state.get("selected_mark")
    selected_text = "None"
    if isinstance(selected, dict):
        binding = selected["source_binding"]
        selected_text = (
            f"{selected['display_label']} — `{binding['source_binding_id']}` → "
            f"`{binding['source_artifact_id']}{binding['source_json_pointer']}`"
        )
    annotations = view_state["reviewer_annotations"]
    note_lines = (
        [
            "- "
            + str(item["body"])
            .replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
            .replace("[", "&#91;")
            .replace("]", "&#93;")
            + " _(reviewer annotation; not source evidence)_"
            for item in annotations
        ]
        or ["- None"]
    )
    return "\n".join(
        [
            "# Neural Atlas view-state export",
            "",
            f"- View state: `{view_state['view_state_id']}`",
            f"- Workspace: `{view_state['workspace_ref']['workspace_id']}`",
            f"- Instrument: `{view_state['selected_instrument']}`",
            f"- Filter: `{view_state['filters']['gate_outcome']}`",
            f"- Sort: `{view_state['sort']['field']} {view_state['sort']['direction']}`",
            f"- Visible gates: {visibility['visible_gate_count']} of {visibility['total_gate_count']}",
            f"- Hidden failures: **{visibility['hidden_failure_count']}**",
            f"- Hidden missing evidence: **{visibility['hidden_missing_count']}**",
            "- Authority: `VIEW_ONLY`",
            "- Raw payloads included: `false`",
            "",
            "## Selected mark",
            "",
            selected_text,
            "",
            "## Reviewer annotations",
            "",
            *note_lines,
            "",
            "## Limitations",
            "",
            *[f"- {item}" for item in view_state["limitations"]],
            "",
        ]
    )


def render_view_state_html(view_state: dict[str, Any]) -> str:
    markdown = render_view_state_markdown(view_state)
    escaped_lines = "\n".join(html.escape(line) for line in markdown.splitlines())
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Neural Atlas view-state export</title>
<style>body{{max-width:900px;margin:40px auto;padding:0 24px;color:#172126;background:#fff;font:14px/1.55 system-ui,sans-serif}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;font:13px/1.6 ui-monospace,monospace}}@media print{{body{{margin:0;max-width:none}}}}</style></head>
<body><pre>{escaped_lines}</pre></body></html>
"""


def write_neural_atlas_view_state_export(
    *,
    view_state: dict[str, Any],
    read_model: dict[str, Any],
    manifest: dict[str, Any],
    read_model_contract: dict[str, Any],
    workspace_contract: dict[str, Any],
    view_state_contract: dict[str, Any],
    output_dir: Path,
    repo_root: Path,
) -> dict[str, Any]:
    validation = validate_neural_atlas_view_state(
        view_state,
        read_model=read_model,
        manifest=manifest,
        read_model_contract=read_model_contract,
        workspace_contract=workspace_contract,
        view_state_contract=view_state_contract,
    )
    if not validation["valid"]:
        raise ValueError(f"refuse to export invalid view state: {validation['errors']}")
    resolved_output = output_dir.expanduser().resolve()
    assert_path_outside_repo(resolved_output, repo_root)
    if resolved_output.exists() and any(resolved_output.iterdir()):
        raise ValueError("view-state export directory must be absent or empty")
    resolved_output.mkdir(parents=True, exist_ok=True)
    json_path = resolved_output / "view_state.json"
    html_path = resolved_output / "view_state.html"
    markdown_path = resolved_output / "view_state.md"
    receipt_path = resolved_output / "validation.json"
    write_json_object(json_path, view_state)
    html_path.write_text(render_view_state_html(view_state))
    markdown_path.write_text(render_view_state_markdown(view_state))
    receipt = {
        "schema_version": "sno.neural_atlas_view_state_export_validation.v1",
        "valid": True,
        "view_state_validation": validation,
        "file_set": list(VIEW_STATE_PACKAGE_FILE_SET),
        "content_digests": {
            "view_state.json": _file_sha256(json_path),
            "view_state.html": _file_sha256(html_path),
            "view_state.md": _file_sha256(markdown_path),
        },
        "raw_payloads_packaged": False,
        "research_recomputation_performed": False,
    }
    write_json_object(receipt_path, receipt)
    return validate_neural_atlas_view_state_export(
        export_dir=resolved_output,
        read_model=read_model,
        manifest=manifest,
        read_model_contract=read_model_contract,
        workspace_contract=workspace_contract,
        view_state_contract=view_state_contract,
    )


def validate_neural_atlas_view_state_export(
    *,
    export_dir: Path,
    read_model: dict[str, Any],
    manifest: dict[str, Any],
    read_model_contract: dict[str, Any],
    workspace_contract: dict[str, Any],
    view_state_contract: dict[str, Any],
) -> dict[str, Any]:
    root = export_dir.expanduser().resolve(strict=True)
    if not root.is_dir():
        raise ValueError("view-state export must be a directory")
    paths = list(root.iterdir())
    if {path.name for path in paths} != set(VIEW_STATE_PACKAGE_FILE_SET):
        raise ValueError("view-state export file set does not match the contract")
    if any(path.is_symlink() or not path.is_file() for path in paths):
        raise ValueError("view-state export entries must be regular files")
    view_state = load_json_object(root / "view_state.json")
    validation = validate_neural_atlas_view_state(
        view_state,
        read_model=read_model,
        manifest=manifest,
        read_model_contract=read_model_contract,
        workspace_contract=workspace_contract,
        view_state_contract=view_state_contract,
    )
    if not validation["valid"]:
        raise ValueError(f"view-state export is invalid: {validation['errors']}")
    if (root / "view_state.html").read_text() != render_view_state_html(view_state):
        raise ValueError("view-state HTML content mismatch")
    if (root / "view_state.md").read_text() != render_view_state_markdown(view_state):
        raise ValueError("view-state Markdown content mismatch")
    receipt = load_json_object(root / "validation.json")
    expected_digests = {
        name: _file_sha256(root / name)
        for name in ("view_state.json", "view_state.html", "view_state.md")
    }
    if (
        receipt.get("schema_version")
        != "sno.neural_atlas_view_state_export_validation.v1"
        or receipt.get("valid") is not True
        or receipt.get("view_state_validation") != validation
        or receipt.get("file_set") != list(VIEW_STATE_PACKAGE_FILE_SET)
        or receipt.get("content_digests") != expected_digests
        or receipt.get("raw_payloads_packaged") is not False
        or receipt.get("research_recomputation_performed") is not False
    ):
        raise ValueError("view-state export validation receipt is stale or invalid")
    return {
        "schema_version": "sno.neural_atlas_view_state_export_load.v1",
        "valid": True,
        "view_state_id": view_state["view_state_id"],
        "export_dir": str(root),
        "file_set": list(VIEW_STATE_PACKAGE_FILE_SET),
        "hidden_failure_count": view_state["visibility_summary"][
            "hidden_failure_count"
        ],
        "raw_payloads_read": False,
        "research_recomputation_performed": False,
    }
