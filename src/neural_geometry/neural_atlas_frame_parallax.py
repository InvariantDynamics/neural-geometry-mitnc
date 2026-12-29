from __future__ import annotations

import html
import re
from pathlib import Path
from typing import Any, Iterable

from neural_geometry.artifact_io import canonical_json_sha256, load_json_object


FRAME_PARALLAX_CONTRACT_PATH = Path(
    "protocols/product_contracts/neural_atlas_frame_parallax_v1.json"
)
FRAME_PARALLAX_CONTRACT_SCHEMA_VERSION = (
    "sno.neural_atlas_frame_parallax_contract.v1"
)
FRAME_PARALLAX_SCENE_SCHEMA_VERSION = "sno.neural_atlas_frame_parallax_scene.v1"
MEASURED_STATES = {"MEASURED_VALID", "MEASURED_FAILED"}

FRAME_PARALLAX_CSS = """
[hidden]{display:none!important}
.parallax-visual{margin:0 0 12px}.parallax-header{display:flex;align-items:end;justify-content:space-between;gap:20px;margin:14px 0 10px}.parallax-header h3{margin:3px 0 0;font-size:clamp(24px,2.7vw,38px);line-height:.95;letter-spacing:-.035em}.parallax-header p{max-width:650px;margin:8px 0 0;color:var(--muted)}.parallax-boundary{max-width:330px;padding:8px 10px;border-left:2px solid var(--amber);background:#2b2416;color:#d7bd7e;font:9px/1.45 var(--mono);text-transform:uppercase;letter-spacing:.06em}.parallax-stage{position:relative;min-height:520px;overflow:hidden;border:1px solid #31535d;background:#061015;box-shadow:inset 0 0 90px rgba(0,0,0,.5),0 18px 50px rgba(0,0,0,.2)}.parallax-stage:before{content:"";position:absolute;inset:0;z-index:1;pointer-events:none;background:linear-gradient(90deg,rgba(93,212,216,.05),transparent 42%,rgba(233,182,87,.025) 50%,transparent 58%,rgba(255,107,100,.045))}.parallax-svg{display:block;width:100%;height:auto;min-height:520px}.parallax-grid line{stroke:#4a6972;stroke-width:1;stroke-opacity:.09}.parallax-plane{fill:#0a252b;fill-opacity:.42;stroke:#5dd4d8;stroke-width:1.2;stroke-opacity:.42}.parallax-plane.side-b{fill:#27191c;stroke:#ff6b64;stroke-opacity:.32}.parallax-plane-rule{stroke:#5dd4d8;stroke-width:1;stroke-opacity:.16}.parallax-plane-rule.side-b{stroke:#ff6b64}.parallax-plane-label{fill:#a8c1c7;font:650 11px var(--mono);letter-spacing:.08em}.parallax-plane-meta{fill:#64818a;font:600 8px var(--mono);letter-spacing:.06em}.parallax-identity-ray{fill:none;stroke:#9bb8be;stroke-width:1;stroke-opacity:.18;stroke-dasharray:3 7;transition:stroke-opacity .2s,stroke-width .2s}.parallax-aperture-ray{fill:none;stroke:#5dd4d8;stroke-width:1;stroke-opacity:.1}.parallax-aperture-ray.side-b{stroke:#ff6b64}.parallax-mark{cursor:pointer;transform-box:fill-box;transform-origin:center}.parallax-mark:focus{outline:none;filter:url(#parallax-glow)}.parallax-mark:focus~.parallax-identity-ray,.parallax-mark:hover{filter:url(#parallax-glow)}.parallax-halo{fill:none;stroke:#5dd4d8;stroke-width:1;stroke-opacity:.28;animation:parallax-breathe 4s ease-in-out infinite;transform-box:fill-box;transform-origin:center}.parallax-core{fill:#9ef9fb;stroke:#e5ffff;stroke-width:1.2}.parallax-mark.gate-fail .parallax-halo,.parallax-mark.gate-fail .parallax-core{stroke:var(--red)}.parallax-mark.gate-fail .parallax-core{fill:var(--red)}.parallax-mark.gate-blocked .parallax-halo,.parallax-mark.gate-blocked .parallax-core{stroke:var(--amber)}.parallax-mark.gate-blocked .parallax-core{fill:#2f2717}.parallax-mark.state-missing .parallax-core,.parallax-mark.state-abstain .parallax-core,.parallax-mark.state-not-applicable .parallax-core{fill:#15252a;stroke:#899aa0}.parallax-cross{stroke:var(--amber);stroke-width:1}.parallax-endpoint{fill:#d7e7ea;font:650 9px var(--mono)}.parallax-state{fill:#6f8991;font:650 7px var(--mono);letter-spacing:.08em}.parallax-aperture ellipse,.parallax-aperture path{fill:none;stroke:#5dd4d8;stroke-width:1;stroke-opacity:.38;transform-origin:600px 585px}.parallax-aperture ellipse:first-child{animation:parallax-orbit 18s linear infinite}.parallax-aperture-core{fill:#caffff;fill-opacity:.8;filter:url(#parallax-glow)}.parallax-chrome{fill:#5f7b84;font:600 8px var(--mono);letter-spacing:.08em}.parallax-telemetry{display:grid;grid-template-columns:160px repeat(3,minmax(0,1fr));border:1px solid var(--line2);border-top:0;background:linear-gradient(90deg,#0a1a1f,#091318)}.parallax-telemetry>div{min-width:0;padding:11px 13px;border-left:1px solid var(--line)}.parallax-telemetry>div:first-child{border-left:0}.parallax-telemetry span{display:block;color:var(--muted);font:600 8px/1 var(--mono);letter-spacing:.09em;text-transform:uppercase}.parallax-telemetry strong,.parallax-telemetry code{display:block;margin-top:7px;overflow-wrap:anywhere}.parallax-telemetry strong{font:650 12px/1.2 var(--mono)}@keyframes parallax-breathe{0%,100%{transform:scale(.84);opacity:.24}50%{transform:scale(1.08);opacity:.56}}@keyframes parallax-orbit{to{transform:rotate(360deg)}}@media(max-width:1260px){.parallax-stage,.parallax-svg{min-height:480px}.parallax-telemetry{grid-template-columns:135px repeat(3,minmax(0,1fr))}}@media print{.parallax-stage{background:#fff;box-shadow:none}.parallax-telemetry{background:#fff}}@media(prefers-reduced-motion:reduce){.parallax-halo,.parallax-aperture ellipse{animation:none!important}}
.parallax-mark.state-measured-valid .parallax-cross,.parallax-mark.state-measured-failed .parallax-cross{display:none!important}.parallax-mark.state-abstain .parallax-cross,.parallax-mark.state-missing .parallax-cross,.parallax-mark.state-invalid .parallax-cross,.parallax-mark.state-not-applicable .parallax-cross,.parallax-mark.state-blocked .parallax-cross{display:block!important}
"""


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


def _text(value: Any) -> str:
    return html.escape("" if value is None else str(value))


def load_frame_parallax_contract(repo_root: Path | None = None) -> dict[str, Any]:
    root = repo_root or Path(__file__).resolve().parents[2]
    return load_json_object(root / FRAME_PARALLAX_CONTRACT_PATH)


def validate_frame_parallax_contract(contract: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    required = {
        "schema_version",
        "scene_schema_version",
        "visual_role",
        "allowed_cell_states",
        "coordinate_policy",
        "connector_policy",
        "animation_policy",
        "required_scene_fields",
        "required_plane_fields",
        "required_mark_fields",
        "required_connector_fields",
        "ui_authority",
        "raw_payloads_rendered",
        "research_recomputation_performed",
        "scientific_claim_ready",
        "limitations",
    }
    missing = _missing_fields(contract, required)
    if missing:
        errors.append("missing_required_contract_fields")
    if contract.get("schema_version") != FRAME_PARALLAX_CONTRACT_SCHEMA_VERSION:
        errors.append("invalid_frame_parallax_contract_schema_version")
    if contract.get("scene_schema_version") != FRAME_PARALLAX_SCENE_SCHEMA_VERSION:
        errors.append("invalid_frame_parallax_scene_schema_version")
    if contract.get("visual_role") != "OBSERVER_RELATIVE_PRESENTATION":
        errors.append("invalid_frame_parallax_visual_role")
    if set(_string_list(contract.get("allowed_cell_states"))) != {
        "MEASURED_VALID",
        "MEASURED_FAILED",
        "ABSTAIN",
        "MISSING",
        "INVALID",
        "NOT_APPLICABLE",
        "BLOCKED",
    }:
        errors.append("invalid_frame_parallax_cell_states")

    coordinate = contract.get("coordinate_policy")
    if not isinstance(coordinate, dict):
        errors.append("invalid_frame_parallax_coordinate_policy")
    else:
        if coordinate.get("source") != (
            "cell_value_normalized_within_declared_cell_axis"
        ):
            errors.append("invalid_frame_parallax_coordinate_source")
        for field in (
            "cross_frame_distance_claimed",
            "shared_axis_assumed",
            "nonmeasured_value_imputed",
            "persisted_as_research_evidence",
        ):
            if coordinate.get(field) is not False:
                errors.append(f"frame_parallax_{field}_must_be_false")

    connector = contract.get("connector_policy")
    if not isinstance(connector, dict):
        errors.append("invalid_frame_parallax_connector_policy")
    else:
        if connector.get("meaning") != "ENDPOINT_IDENTITY_ONLY":
            errors.append("invalid_frame_parallax_connector_meaning")
        for field in ("cross_frame_delta_claimed", "winner_or_ranking_claimed"):
            if connector.get(field) is not False:
                errors.append(f"frame_parallax_{field}_must_be_false")

    animation = contract.get("animation_policy")
    if not isinstance(animation, dict):
        errors.append("invalid_frame_parallax_animation_policy")
    elif (
        animation.get("cosmetic_only") is not True
        or animation.get("encodes_measurement") is not False
        or animation.get("prefers_reduced_motion_required") is not True
    ):
        errors.append("invalid_frame_parallax_animation_boundary")

    authority = contract.get("ui_authority")
    if not isinstance(authority, dict) or not authority:
        errors.append("invalid_frame_parallax_ui_authority")
    elif any(value is not False for value in authority.values()):
        errors.append("frame_parallax_ui_authority_must_be_false")
    for field in (
        "raw_payloads_rendered",
        "research_recomputation_performed",
        "scientific_claim_ready",
    ):
        if contract.get(field) is not False:
            errors.append(f"frame_parallax_contract_{field}_must_be_false")
    return {
        "schema_version": "sno.neural_atlas_frame_parallax_contract_validation.v1",
        "valid": not errors,
        "errors": sorted(set(errors)),
        "missing_required_fields": missing,
    }


def _comparison(
    read_model: dict[str, Any], comparison_id: str
) -> dict[str, Any]:
    for item in _dict_list(read_model.get("comparisons")):
        if item.get("comparison_id") == comparison_id:
            return item
    raise ValueError("Frame Parallax comparison does not exist")


def _endpoint_sequence(read_model: dict[str, Any]) -> list[str]:
    endpoints: list[str] = []
    for cell in _dict_list(read_model.get("metric_cells")):
        endpoint = str(cell.get("endpoint_id"))
        if endpoint not in endpoints:
            endpoints.append(endpoint)
    return endpoints


def _presentation_x(
    cell: dict[str, Any], *, x_range: list[Any]
) -> tuple[float, bool]:
    start, end = (float(x_range[0]), float(x_range[1]))
    if cell.get("cell_state") not in MEASURED_STATES:
        return round((start + end) / 2, 3), False
    axis_min = float(cell["axis_min"])
    axis_max = float(cell["axis_max"])
    value = float(cell["value"])
    fraction = (value - axis_min) / (axis_max - axis_min)
    return round(start + fraction * (end - start), 3), True


def _scene_components(
    *,
    read_model: dict[str, Any],
    comparison: dict[str, Any],
    contract: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    frame_by_id = {
        str(frame.get("observer_frame_id")): frame
        for frame in _dict_list(read_model.get("observer_frames"))
    }
    frame_a = frame_by_id[str(comparison["frame_a_id"])]
    frame_b = frame_by_id[str(comparison["frame_b_id"])]
    planes = [
        {
            "plane_id": f"parallax_plane::{comparison['comparison_id']}::{side}",
            "side": side,
            "observer_frame_id": frame["observer_frame_id"],
            "label": frame["label"],
            "role": frame["role"],
            "unit_contract": frame["unit_contract"],
            "frame_canonical_sha256": frame["canonical_sha256"],
        }
        for side, frame in (("A", frame_a), ("B", frame_b))
    ]
    cell_map = {
        (str(cell.get("observer_frame_id")), str(cell.get("endpoint_id"))): cell
        for cell in _dict_list(read_model.get("metric_cells"))
    }
    coordinate = contract["coordinate_policy"]
    marks: list[dict[str, Any]] = []
    connectors: list[dict[str, Any]] = []
    for index, endpoint in enumerate(_endpoint_sequence(read_model)):
        pair_marks: list[dict[str, Any]] = []
        for side, frame in (("A", frame_a), ("B", frame_b)):
            cell = cell_map[(str(frame["observer_frame_id"]), endpoint)]
            x, numeric = _presentation_x(
                cell,
                x_range=coordinate[f"plane_{side.lower()}_x_range"],
            )
            mark = {
                "mark_id": f"parallax_mark::{comparison['comparison_id']}::{cell['cell_id']}",
                "cell_id": cell["cell_id"],
                "source_binding_id": cell["source_binding_id"],
                "observer_frame_id": frame["observer_frame_id"],
                "side": side,
                "endpoint_id": endpoint,
                "endpoint_family": cell["endpoint_family"],
                "cell_state": cell["cell_state"],
                "gate_outcome": cell["gate_outcome"],
                "unit": cell["unit"],
                "value": cell["value"],
                "x": x,
                "y": int(coordinate["y_start"]) + index * int(coordinate["y_step"]),
                "numeric_position_rendered": numeric,
            }
            marks.append(mark)
            pair_marks.append(mark)
        connectors.append(
            {
                "connector_id": f"parallax_identity::{comparison['comparison_id']}::{endpoint}",
                "endpoint_id": endpoint,
                "mark_a_id": pair_marks[0]["mark_id"],
                "mark_b_id": pair_marks[1]["mark_id"],
                "meaning": contract["connector_policy"]["meaning"],
                "numeric_delta_computed": False,
            }
        )
    return planes, marks, connectors


def build_frame_parallax_scene(
    *,
    read_model: dict[str, Any],
    comparison_id: str,
    contract: dict[str, Any],
) -> dict[str, Any]:
    contract_validation = validate_frame_parallax_contract(contract)
    if not contract_validation["valid"]:
        raise ValueError(
            f"invalid Frame Parallax contract: {contract_validation['errors']}"
        )
    comparison = _comparison(read_model, comparison_id)
    planes, marks, connectors = _scene_components(
        read_model=read_model,
        comparison=comparison,
        contract=contract,
    )
    scene = {
        "schema_version": contract["scene_schema_version"],
        "scene_id": f"{read_model.get('workspace_id')}::frame_parallax::{comparison_id}",
        "workspace_id": read_model.get("workspace_id"),
        "comparison_id": comparison_id,
        "compatibility": comparison.get("compatibility"),
        "source_read_model_canonical_sha256": canonical_json_sha256(read_model),
        "contract_canonical_sha256": canonical_json_sha256(contract),
        "frame_planes": planes,
        "marks": marks,
        "connectors": connectors,
        "visual_role": contract["visual_role"],
        "evidence_class": contract["scene_evidence_class"],
        "claim_classification": contract["scene_claim_classification"],
        "raw_payloads_rendered": False,
        "research_recomputation_performed": False,
        "scientific_claim_ready": False,
        "ui_authority": contract["ui_authority"],
        "limitations": contract["limitations"],
    }
    validation = validate_frame_parallax_scene(
        scene,
        read_model=read_model,
        contract=contract,
    )
    if not validation["valid"]:
        raise ValueError(f"invalid Frame Parallax scene: {validation['errors']}")
    return scene


def validate_frame_parallax_scene(
    scene: dict[str, Any],
    *,
    read_model: dict[str, Any],
    contract: dict[str, Any],
) -> dict[str, Any]:
    errors: list[str] = []
    contract_validation = validate_frame_parallax_contract(contract)
    if not contract_validation["valid"]:
        errors.append("invalid_frame_parallax_contract")
    missing = _missing_fields(
        scene,
        _string_list(contract.get("required_scene_fields")),
    )
    if missing:
        errors.append("missing_frame_parallax_scene_fields")
    fixed = {
        "schema_version": FRAME_PARALLAX_SCENE_SCHEMA_VERSION,
        "source_read_model_canonical_sha256": canonical_json_sha256(read_model),
        "contract_canonical_sha256": canonical_json_sha256(contract),
        "visual_role": "OBSERVER_RELATIVE_PRESENTATION",
        "raw_payloads_rendered": False,
        "research_recomputation_performed": False,
        "scientific_claim_ready": False,
    }
    for field, expected in fixed.items():
        if scene.get(field) != expected:
            errors.append(f"invalid_frame_parallax_boundary:{field}")
    authority = scene.get("ui_authority")
    if not isinstance(authority, dict) or any(
        value is not False for value in authority.values()
    ):
        errors.append("frame_parallax_scene_authority_must_be_false")
    try:
        comparison = _comparison(read_model, str(scene.get("comparison_id")))
        expected_planes, expected_marks, expected_connectors = _scene_components(
            read_model=read_model,
            comparison=comparison,
            contract=contract,
        )
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        errors.append("frame_parallax_scene_reconstruction_failed")
        expected_planes, expected_marks, expected_connectors = [], [], []
    else:
        if scene.get("compatibility") != comparison.get("compatibility"):
            errors.append("frame_parallax_compatibility_mismatch")
        if scene.get("frame_planes") != expected_planes:
            errors.append("frame_parallax_plane_mismatch")
        if scene.get("marks") != expected_marks:
            errors.append("frame_parallax_mark_binding_or_layout_mismatch")
        if scene.get("connectors") != expected_connectors:
            errors.append("frame_parallax_connector_mismatch")

    required_plane = _string_list(contract.get("required_plane_fields"))
    required_mark = _string_list(contract.get("required_mark_fields"))
    required_connector = _string_list(contract.get("required_connector_fields"))
    if any(
        _missing_fields(item, required_plane)
        for item in _dict_list(scene.get("frame_planes"))
    ):
        errors.append("invalid_frame_parallax_plane_fields")
    if any(
        _missing_fields(item, required_mark)
        for item in _dict_list(scene.get("marks"))
    ):
        errors.append("invalid_frame_parallax_mark_fields")
    if any(
        _missing_fields(item, required_connector)
        for item in _dict_list(scene.get("connectors"))
    ):
        errors.append("invalid_frame_parallax_connector_fields")
    return {
        "schema_version": "sno.neural_atlas_frame_parallax_scene_validation.v1",
        "valid": not errors,
        "errors": sorted(set(errors)),
        "scene_id": scene.get("scene_id"),
        "comparison_id": scene.get("comparison_id"),
        "plane_count": len(_dict_list(scene.get("frame_planes"))),
        "mark_count": len(_dict_list(scene.get("marks"))),
        "connector_count": len(_dict_list(scene.get("connectors"))),
        "research_recomputation_performed": False,
    }


def _node_shape(mark: dict[str, Any]) -> str:
    x = float(mark["x"])
    y = float(mark["y"])
    state = str(mark["cell_state"])
    cross_hidden = "" if state not in MEASURED_STATES else " hidden"
    return (
        f'<circle class="parallax-core" cx="{x:.3f}" cy="{y:.3f}" r="6"/>'
        f'<path class="parallax-cross"{cross_hidden} d="M{x - 4:.3f} {y - 4:.3f} '
        f'L{x + 4:.3f} {y + 4:.3f} M{x + 4:.3f} {y - 4:.3f} '
        f'L{x - 4:.3f} {y + 4:.3f}"/>'
    )


def render_frame_parallax(scene: dict[str, Any]) -> str:
    planes = _dict_list(scene.get("frame_planes"))
    marks = _dict_list(scene.get("marks"))
    connectors = _dict_list(scene.get("connectors"))
    mark_by_id = {str(mark["mark_id"]): mark for mark in marks}
    safe_suffix = re.sub(
        r"[^a-zA-Z0-9_-]", "-", str(scene.get("comparison_id"))
    )
    heading_id = f"parallax-heading-{safe_suffix}"
    filter_id = f"parallax-glow-{safe_suffix}"
    scene_class = f"parallax-scene-{safe_suffix}"
    connector_svg = "".join(
        (
            '<path class="parallax-identity-ray" '
            f'data-endpoint-id="{_text(connector.get("endpoint_id"))}" '
            f'd="M{float(mark_by_id[str(connector["mark_a_id"])]["x"]):.3f} '
            f'{float(mark_by_id[str(connector["mark_a_id"])]["y"]):.3f} '
            f'C520 {float(mark_by_id[str(connector["mark_a_id"])]["y"]):.3f} '
            f'680 {float(mark_by_id[str(connector["mark_b_id"])]["y"]):.3f} '
            f'{float(mark_by_id[str(connector["mark_b_id"])]["x"]):.3f} '
            f'{float(mark_by_id[str(connector["mark_b_id"])]["y"]):.3f}"/>'
        )
        for connector in connectors
    )
    aperture_rays = "".join(
        (
            f'<path class="parallax-aperture-ray side-{str(mark["side"]).lower()}" '
            f'data-side="{_text(mark.get("side"))}" data-endpoint-id="{_text(mark.get("endpoint_id"))}" '
            f'd="M600 585 L{float(mark["x"]):.3f} {float(mark["y"]):.3f}"/>'
        )
        for mark in marks
    )
    mark_svg: list[str] = []
    for mark in marks:
        x = float(mark["x"])
        y = float(mark["y"])
        side = str(mark["side"])
        label_x = x - 12 if side == "A" else x + 12
        anchor = "end" if side == "A" else "start"
        state_class = str(mark["cell_state"]).lower().replace("_", "-")
        gate_class = str(mark["gate_outcome"]).lower().replace("_", "-")
        value_label = (
            f'{mark.get("value")} {mark.get("unit")}'
            if mark.get("numeric_position_rendered")
            else "no numeric mark"
        )
        mark_svg.append(
            f'<g class="parallax-mark state-{_text(state_class)} gate-{_text(gate_class)}" '
            f'role="button" tabindex="0" data-binding-id="{_text(mark.get("source_binding_id"))}" '
            f'data-side="{_text(side)}" data-endpoint-id="{_text(mark.get("endpoint_id"))}" data-y="{y:.3f}" '
            f'aria-label="{_text(mark.get("endpoint_id"))}, frame {side}, '
            f'{_text(mark.get("cell_state"))}, {_text(value_label)}">'
            f'<circle class="parallax-halo" cx="{x:.3f}" cy="{y:.3f}" r="15"/>'
            f'{_node_shape(mark)}'
            f'<text class="parallax-endpoint" x="{label_x:.3f}" y="{y - 2:.3f}" text-anchor="{anchor}">{_text(mark.get("endpoint_id"))}</text>'
            f'<text class="parallax-state" x="{label_x:.3f}" y="{y + 11:.3f}" text-anchor="{anchor}">{_text(mark.get("cell_state"))}</text>'
            "</g>"
        )
    plane_a, plane_b = planes
    return (
        f'<style>.{scene_class} .parallax-mark:focus,.{scene_class} .parallax-mark:hover,'
        f'.{scene_class} .parallax-aperture-core{{filter:url(#{filter_id})}}</style>'
        f'<section class="parallax-visual" aria-labelledby="{_text(heading_id)}">'
        '<div class="parallax-header"><div><span class="eyebrow">Observer-relative visual instrument</span>'
        f'<h3 id="{_text(heading_id)}">Observer Parallax</h3>'
        '<p>The same endpoint identity refracted through two declared observer frames. Select any mark for its immutable evidence binding.</p></div>'
        '<div class="parallax-boundary"><strong>Independent axes</strong><br>'
        'Connector = endpoint identity only · no delta · no winner · no shared latent distance</div></div>'
        f'<div class="parallax-stage {_text(scene_class)}" data-comparison="{_text(scene.get("comparison_id"))}">'
        '<svg class="parallax-svg" viewBox="0 0 1200 650" role="img" '
        'aria-label="Observer Parallax presentation field with two independent frame planes and source-bound endpoint marks">'
        f'<defs><filter id="{_text(filter_id)}" x="-80%" y="-80%" width="260%" height="260%"><feGaussianBlur stdDeviation="5" result="blur"/><feMerge><feMergeNode in="blur"/><feMergeNode in="SourceGraphic"/></feMerge></filter></defs>'
        '<g class="parallax-grid">'
        + "".join(f'<line x1="0" y1="{y}" x2="1200" y2="{y}"/>' for y in range(70, 651, 55))
        + "".join(f'<line x1="{x}" y1="0" x2="{x}" y2="650"/>' for x in range(30, 1200, 55))
        + "</g>"
        '<path class="parallax-plane" d="M82 92 L512 64 L470 535 L118 560 Z"/>'
        '<path class="parallax-plane side-b" d="M688 64 L1118 92 L1082 560 L730 535 Z"/>'
        + "".join(f'<line class="parallax-plane-rule" x1="105" y1="{y}" x2="485" y2="{y}"/>' for y in range(155, 484, 82))
        + "".join(f'<line class="parallax-plane-rule side-b" x1="715" y1="{y}" x2="1095" y2="{y}"/>' for y in range(155, 484, 82))
        + f'<text class="parallax-plane-label" data-parallax-plane-label="A" x="105" y="86">FRAME A · {_text(plane_a.get("label"))}</text>'
        + f'<text class="parallax-plane-meta" data-parallax-plane-meta="A" x="105" y="106">{_text(plane_a.get("role"))} · {_text(plane_a.get("unit_contract"))}</text>'
        + f'<text class="parallax-plane-label" data-parallax-plane-label="B" x="1095" y="86" text-anchor="end">FRAME B · {_text(plane_b.get("label"))}</text>'
        + f'<text class="parallax-plane-meta" data-parallax-plane-meta="B" x="1095" y="106" text-anchor="end">{_text(plane_b.get("role"))} · {_text(plane_b.get("unit_contract"))}</text>'
        + connector_svg
        + aperture_rays
        + "".join(mark_svg)
        + '<g class="parallax-aperture"><ellipse cx="600" cy="585" rx="72" ry="21"/><ellipse cx="600" cy="585" rx="35" ry="49" transform="rotate(-38 600 585)"/><circle class="parallax-aperture-core" cx="600" cy="585" r="7"/></g>'
        '<text class="parallax-chrome" x="600" y="625" text-anchor="middle">DECLARED OBSERVER APERTURE · PRESENTATION FIELD / NOT LATENT SPACE</text>'
        "</svg></div>"
        '<div class="parallax-telemetry"><div><span>Field</span><strong>02 planes</strong></div>'
        f'<div><span>Comparison</span><code data-parallax-comparison>{_text(scene.get("comparison_id"))}</code></div>'
        f'<div><span>Compatibility</span><strong data-parallax-compatibility>{_text(scene.get("compatibility"))}</strong></div>'
        f'<div><span>Source-bound marks</span><strong>{len(marks):02d}</strong></div></div>'
        "</section>"
    )
