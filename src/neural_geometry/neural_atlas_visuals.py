from __future__ import annotations

import html
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from neural_geometry.artifact_io import canonical_json_sha256, load_json_object


ATLAS_FIELD_CONTRACT_PATH = Path(
    "protocols/product_contracts/neural_atlas_atlas_field_v1.json"
)
ATLAS_FIELD_CONTRACT_SCHEMA_VERSION = "sno.neural_atlas_atlas_field_contract.v1"
ATLAS_FIELD_SCENE_SCHEMA_VERSION = "sno.neural_atlas_atlas_field_scene.v1"
ATLAS_FIELD_VALIDATION_SCHEMA_VERSION = (
    "sno.neural_atlas_atlas_field_scene_validation.v1"
)

STRATUM_BY_OUTCOME = {
    "PASS": "SUPPORTED",
    "FAIL": "FRACTURE",
    "BLOCKED": "AUTHORITY_BOUNDARY",
    "ABSTAIN": "UNRESOLVED",
    "MISSING": "UNRESOLVED",
    "NOT_RUN": "UNRESOLVED",
}
STRATUM_LABELS = {
    "SUPPORTED": "Supported signal",
    "FRACTURE": "Observed fracture",
    "AUTHORITY_BOUNDARY": "Authority boundary",
    "UNRESOLVED": "Unresolved field",
}
DEPTH_SEQUENCE = (0.78, 1.0, 0.88, 0.94)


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


def load_atlas_field_contract(repo_root: Path | None = None) -> dict[str, Any]:
    root = repo_root or Path(__file__).resolve().parents[2]
    return load_json_object(root / ATLAS_FIELD_CONTRACT_PATH)


def validate_atlas_field_contract(contract: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    required = {
        "schema_version",
        "scene_schema_version",
        "visual_role",
        "allowed_lenses",
        "allowed_strata",
        "coordinate_policy",
        "animation_policy",
        "required_scene_fields",
        "required_mark_fields",
        "ui_authority",
        "raw_payloads_rendered",
        "research_recomputation_performed",
        "scientific_claim_ready",
        "limitations",
    }
    missing = _missing_fields(contract, required)
    if missing:
        errors.append("missing_required_contract_fields")
    if contract.get("schema_version") != ATLAS_FIELD_CONTRACT_SCHEMA_VERSION:
        errors.append("invalid_atlas_field_contract_schema_version")
    if contract.get("scene_schema_version") != ATLAS_FIELD_SCENE_SCHEMA_VERSION:
        errors.append("invalid_atlas_field_scene_schema_version")
    if contract.get("visual_role") != "PRESENTATION_COORDINATES_ONLY":
        errors.append("atlas_field_must_use_presentation_coordinates_only")
    if set(_string_list(contract.get("allowed_lenses"))) != {
        "STRUCTURE",
        "FRACTURE",
        "PROVENANCE",
    }:
        errors.append("invalid_atlas_field_lens_set")
    if set(_string_list(contract.get("allowed_strata"))) != set(
        STRATUM_LABELS
    ):
        errors.append("invalid_atlas_field_strata")

    coordinates = contract.get("coordinate_policy")
    if not isinstance(coordinates, dict):
        errors.append("invalid_coordinate_policy")
    else:
        if coordinates.get("source") != "deterministic_renderer_layout":
            errors.append("invalid_coordinate_source")
        for field in (
            "latent_coordinates_claimed",
            "semantic_distance_claimed",
            "persisted_as_research_evidence",
        ):
            if coordinates.get(field) is not False:
                errors.append(f"coordinate_policy_{field}_must_be_false")
        y_by_stratum = coordinates.get("y_by_stratum")
        if not isinstance(y_by_stratum, dict) or set(y_by_stratum) != set(
            STRATUM_LABELS
        ):
            errors.append("invalid_stratum_coordinate_map")

    animation = contract.get("animation_policy")
    if not isinstance(animation, dict):
        errors.append("invalid_animation_policy")
    else:
        if animation.get("cosmetic_only") is not True:
            errors.append("animation_must_be_cosmetic_only")
        if animation.get("encodes_measurement") is not False:
            errors.append("animation_must_not_encode_measurement")
        if animation.get("prefers_reduced_motion_required") is not True:
            errors.append("reduced_motion_support_required")

    authority = contract.get("ui_authority")
    if not isinstance(authority, dict) or not authority:
        errors.append("invalid_atlas_field_ui_authority")
    elif any(value is not False for value in authority.values()):
        errors.append("atlas_field_ui_authority_must_be_false")
    for field in (
        "raw_payloads_rendered",
        "research_recomputation_performed",
        "scientific_claim_ready",
    ):
        if contract.get(field) is not False:
            errors.append(f"atlas_field_contract_{field}_must_be_false")

    return {
        "schema_version": "sno.neural_atlas_atlas_field_contract_validation.v1",
        "valid": not errors,
        "errors": sorted(set(errors)),
        "missing_required_fields": missing,
    }


def _stratum_for_outcome(outcome: Any) -> str:
    return STRATUM_BY_OUTCOME.get(str(outcome), "UNRESOLVED")


def _presentation_marks(
    *,
    read_model: dict[str, Any],
    contract: dict[str, Any],
) -> list[dict[str, Any]]:
    cells = _dict_list(read_model.get("gate_cells"))
    grouped: dict[str, list[dict[str, Any]]] = {
        stratum: [] for stratum in _string_list(contract.get("allowed_strata"))
    }
    for cell in cells:
        grouped[_stratum_for_outcome(cell.get("gate_outcome"))].append(cell)

    coordinates = contract["coordinate_policy"]
    x_min, x_max = [int(value) for value in coordinates["x_range"]]
    y_by_stratum = coordinates["y_by_stratum"]
    marks: list[dict[str, Any]] = []
    for stratum in _string_list(contract.get("allowed_strata")):
        stratum_cells = grouped[stratum]
        for index, cell in enumerate(stratum_cells):
            if len(stratum_cells) == 1:
                x = round((x_min + x_max) / 2)
            else:
                x = round(x_min + index * (x_max - x_min) / (len(stratum_cells) - 1))
            marks.append(
                {
                    "mark_id": f"atlas_field::{cell.get('gate_id')}",
                    "gate_id": str(cell.get("gate_id")),
                    "label": str(cell.get("label")),
                    "family_id": str(cell.get("family_id")),
                    "endpoint_id": str(cell.get("endpoint_id")),
                    "source_binding_id": str(cell.get("source_binding_id")),
                    "observer_frame_id": str(cell.get("observer_frame_id")),
                    "artifact_validity": str(cell.get("artifact_validity")),
                    "gate_outcome": str(cell.get("gate_outcome")),
                    "authority_state": str(cell.get("authority_state")),
                    "stratum": stratum,
                    "x": x,
                    "y": int(y_by_stratum[stratum]),
                    "depth": DEPTH_SEQUENCE[index % len(DEPTH_SEQUENCE)],
                }
            )
    return marks


def _scene_strata(
    *, marks: list[dict[str, Any]], contract: dict[str, Any]
) -> list[dict[str, Any]]:
    counts = Counter(str(mark.get("stratum")) for mark in marks)
    y_by_stratum = contract["coordinate_policy"]["y_by_stratum"]
    return [
        {
            "stratum": stratum,
            "label": STRATUM_LABELS[stratum],
            "y": int(y_by_stratum[stratum]),
            "mark_count": counts[stratum],
        }
        for stratum in _string_list(contract.get("allowed_strata"))
    ]


def build_atlas_field_scene(
    *, read_model: dict[str, Any], contract: dict[str, Any]
) -> dict[str, Any]:
    contract_validation = validate_atlas_field_contract(contract)
    if not contract_validation["valid"]:
        raise ValueError(
            f"invalid Atlas Field contract: {contract_validation['errors']}"
        )
    frames = _dict_list(read_model.get("observer_frames"))
    if not frames:
        raise ValueError("Atlas Field requires a declared observer frame")
    frame = frames[0]
    marks = _presentation_marks(read_model=read_model, contract=contract)
    if not marks:
        raise ValueError("Atlas Field requires at least one source-bound gate mark")
    scene = {
        "schema_version": contract["scene_schema_version"],
        "scene_id": f"{read_model.get('workspace_id')}::atlas_field_v1",
        "workspace_id": read_model.get("workspace_id"),
        "source_read_model_canonical_sha256": canonical_json_sha256(read_model),
        "contract_canonical_sha256": canonical_json_sha256(contract),
        "observer_frame_id": frame.get("observer_frame_id"),
        "observer_frame_canonical_sha256": frame.get("canonical_sha256"),
        "visual_role": contract["visual_role"],
        "default_lens": "STRUCTURE",
        "marks": marks,
        "strata": _scene_strata(marks=marks, contract=contract),
        "evidence_class": contract["scene_evidence_class"],
        "claim_classification": contract["scene_claim_classification"],
        "raw_payloads_rendered": False,
        "research_recomputation_performed": False,
        "scientific_claim_ready": False,
        "ui_authority": contract["ui_authority"],
        "limitations": contract["limitations"],
    }
    validation = validate_atlas_field_scene(
        scene, read_model=read_model, contract=contract
    )
    if not validation["valid"]:
        raise ValueError(f"invalid Atlas Field scene: {validation['errors']}")
    return scene


def validate_atlas_field_scene(
    scene: dict[str, Any],
    *,
    read_model: dict[str, Any],
    contract: dict[str, Any],
) -> dict[str, Any]:
    errors: list[str] = []
    required = _string_list(contract.get("required_scene_fields"))
    missing = _missing_fields(scene, required)
    if missing:
        errors.append("missing_required_atlas_field_scene_fields")
    if scene.get("schema_version") != contract.get("scene_schema_version"):
        errors.append("invalid_atlas_field_scene_schema_version")
    if scene.get("workspace_id") != read_model.get("workspace_id"):
        errors.append("atlas_field_workspace_mismatch")
    if scene.get("source_read_model_canonical_sha256") != canonical_json_sha256(
        read_model
    ):
        errors.append("atlas_field_read_model_digest_mismatch")
    if scene.get("contract_canonical_sha256") != canonical_json_sha256(contract):
        errors.append("atlas_field_contract_digest_mismatch")
    frames = _dict_list(read_model.get("observer_frames"))
    frame_by_id = {str(frame.get("observer_frame_id")): frame for frame in frames}
    frame = frame_by_id.get(str(scene.get("observer_frame_id")))
    if frame is None:
        errors.append("atlas_field_unknown_observer_frame")
    elif scene.get("observer_frame_canonical_sha256") != frame.get(
        "canonical_sha256"
    ):
        errors.append("atlas_field_observer_frame_digest_mismatch")
    if scene.get("visual_role") != contract.get("visual_role"):
        errors.append("atlas_field_visual_role_mismatch")
    if scene.get("default_lens") not in set(
        _string_list(contract.get("allowed_lenses"))
    ):
        errors.append("atlas_field_unknown_default_lens")

    marks = _dict_list(scene.get("marks"))
    required_mark_fields = _string_list(contract.get("required_mark_fields"))
    missing_mark_fields = {
        str(mark.get("mark_id")): _missing_fields(mark, required_mark_fields)
        for mark in marks
        if _missing_fields(mark, required_mark_fields)
    }
    if missing_mark_fields:
        errors.append("missing_required_atlas_field_mark_fields")
    mark_ids = [str(mark.get("mark_id")) for mark in marks]
    if len(mark_ids) != len(set(mark_ids)):
        errors.append("duplicate_atlas_field_mark_ids")
    expected_marks = _presentation_marks(read_model=read_model, contract=contract)
    if marks != expected_marks:
        errors.append("atlas_field_mark_binding_or_layout_mismatch")
    expected_strata = _scene_strata(marks=expected_marks, contract=contract)
    if scene.get("strata") != expected_strata:
        errors.append("atlas_field_strata_summary_mismatch")

    binding_ids = {
        str(binding.get("source_binding_id"))
        for binding in _dict_list(read_model.get("source_bindings"))
    }
    if any(str(mark.get("source_binding_id")) not in binding_ids for mark in marks):
        errors.append("atlas_field_unknown_source_binding")
    if scene.get("evidence_class") != contract.get("scene_evidence_class"):
        errors.append("invalid_atlas_field_evidence_class")
    if scene.get("claim_classification") != contract.get(
        "scene_claim_classification"
    ):
        errors.append("invalid_atlas_field_claim_classification")
    if scene.get("limitations") != contract.get("limitations"):
        errors.append("atlas_field_limitations_mismatch")
    if scene.get("ui_authority") != contract.get("ui_authority"):
        errors.append("atlas_field_ui_authority_mismatch")
    for field in (
        "raw_payloads_rendered",
        "research_recomputation_performed",
        "scientific_claim_ready",
    ):
        if scene.get(field) is not False:
            errors.append(f"atlas_field_scene_{field}_must_be_false")

    return {
        "schema_version": ATLAS_FIELD_VALIDATION_SCHEMA_VERSION,
        "evidence_class": "NEURAL_ATLAS_ATLAS_FIELD_SCENE_VALIDATION",
        "claim_classification": (
            "atlas_field_scene_validation_not_measurement_model_or_scientific_evidence"
        ),
        "valid": not errors,
        "errors": sorted(set(errors)),
        "missing_required_fields": missing,
        "missing_mark_fields": missing_mark_fields,
        "mark_count": len(marks),
        "raw_payloads_rendered": False,
        "research_recomputation_performed": False,
        "scientific_claim_ready": False,
    }


def _text(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _mark_shape(mark: dict[str, Any]) -> str:
    outcome = str(mark.get("gate_outcome"))
    if outcome == "FAIL":
        return '<path class="atlas-core" d="M 0 -12 L 12 0 L 0 12 L -12 0 Z"/>'
    if outcome == "BLOCKED":
        return (
            '<rect class="atlas-core" x="-10" y="-10" width="20" height="20"/>'
            '<path class="atlas-cross" d="M -6 -6 L 6 6 M 6 -6 L -6 6"/>'
        )
    if outcome in {"ABSTAIN", "MISSING", "NOT_RUN"}:
        return '<circle class="atlas-core" r="10" stroke-dasharray="4 4"/>'
    return '<circle class="atlas-core" r="10"/>'


def _stratum_paths(scene: dict[str, Any]) -> str:
    paths: list[str] = []
    marks = _dict_list(scene.get("marks"))
    for stratum in _dict_list(scene.get("strata")):
        name = str(stratum.get("stratum"))
        y = int(stratum.get("y", 0))
        members = [mark for mark in marks if mark.get("stratum") == name]
        if not members:
            continue
        points = " ".join(f"{int(mark['x'])},{int(mark['y'])}" for mark in members)
        if len(members) == 1:
            points = f"120,{y} {members[0]['x']},{y} 1080,{y}"
        paths.append(
            f'<polyline class="atlas-stratum-line stratum-{name.lower().replace("_", "-")}" '
            f'points="{_text(points)}"/>'
            f'<text class="atlas-stratum-label" x="34" y="{y + 4}">{_text(stratum.get("label"))}</text>'
        )
    return "".join(paths)


def _presentation_threads(scene: dict[str, Any]) -> str:
    return "".join(
        f'<path class="atlas-thread outcome-{_text(str(mark.get("gate_outcome")).lower())}" '
        f'd="M 600 280 Q {int(mark["x"])} 280 {int(mark["x"])} {int(mark["y"])}"/>'
        for mark in _dict_list(scene.get("marks"))
    )


def _mark_html(mark: dict[str, Any]) -> str:
    outcome = str(mark.get("gate_outcome"))
    stratum_class = str(mark.get("stratum")).lower().replace("_", "-")
    return (
        f'<g class="atlas-mark inspectable outcome-{_text(outcome.lower())} stratum-{_text(stratum_class)}" '
        f'role="button" tabindex="0" data-binding-id="{_text(mark.get("source_binding_id"))}" '
        f'data-outcome="{_text(outcome)}" data-stratum="{_text(mark.get("stratum"))}" '
        f'aria-label="{_text(mark.get("label"))}: {_text(outcome)}" '
        f'transform="translate({int(mark["x"])} {int(mark["y"])}) scale({float(mark["depth"])})">'
        '<circle class="atlas-halo" r="27"/>'
        f'{_mark_shape(mark)}'
        '<path class="atlas-tick" d="M 0 18 L 0 27"/>'
        f'<text class="atlas-endpoint" text-anchor="middle" y="43">{_text(mark.get("endpoint_id"))}</text>'
        f'<text class="atlas-state-label" text-anchor="middle" y="57">{_text(outcome)}</text>'
        "</g>"
    )


def render_atlas_field(scene: dict[str, Any]) -> str:
    counts = Counter(
        str(mark.get("gate_outcome")) for mark in _dict_list(scene.get("marks"))
    )
    marks_html = "".join(_mark_html(mark) for mark in _dict_list(scene.get("marks")))
    limitations = _string_list(scene.get("limitations"))
    return f"""
      <section class="atlas-visual" aria-labelledby="atlas-field-title">
        <header class="atlas-visual-header">
          <div>
            <span class="eyebrow">Visual language prototype · metadata only</span>
            <h2 id="atlas-field-title">Atlas Field</h2>
            <p>An observer-bound evidence topology. Every luminous mark resolves to a pinned source binding.</p>
          </div>
          <div class="atlas-lens-controls" aria-label="Atlas presentation lens">
            <button type="button" data-atlas-lens="STRUCTURE" aria-pressed="true">Structure</button>
            <button type="button" data-atlas-lens="FRACTURE" aria-pressed="false">Fractures</button>
            <button type="button" data-atlas-lens="PROVENANCE" aria-pressed="false">Provenance</button>
          </div>
        </header>
        <div class="atlas-disclaimer" id="atlas-field-disclaimer">
          <strong>Presentation coordinates only.</strong>
          Position, proximity, contours, glow, and motion are not latent geometry or scientific distance.
        </div>
        <div class="atlas-scene-grid">
          <div class="atlas-stage" id="atlas-field" data-lens="STRUCTURE">
            <svg class="atlas-field-svg" viewBox="0 0 1200 600" role="img" aria-labelledby="atlas-svg-title atlas-svg-desc">
              <title id="atlas-svg-title">Source-bound Atlas Field presentation</title>
              <desc id="atlas-svg-desc">A deterministic presentation of supported, failed, blocked, and unresolved gate marks within one declared observer frame.</desc>
              <defs>
                <linearGradient id="atlas-plane-gradient" x1="0" y1="0" x2="1" y2="1">
                  <stop offset="0" stop-color="#0b242b" stop-opacity=".88"/>
                  <stop offset=".55" stop-color="#081419" stop-opacity=".3"/>
                  <stop offset="1" stop-color="#231419" stop-opacity=".7"/>
                </linearGradient>
                <radialGradient id="atlas-aperture-gradient">
                  <stop offset="0" stop-color="#d6ffff" stop-opacity=".9"/>
                  <stop offset=".2" stop-color="#5dd4d8" stop-opacity=".38"/>
                  <stop offset=".62" stop-color="#5dd4d8" stop-opacity=".08"/>
                  <stop offset="1" stop-color="#5dd4d8" stop-opacity="0"/>
                </radialGradient>
                <pattern id="atlas-grid-pattern" width="42" height="42" patternUnits="userSpaceOnUse">
                  <path d="M 42 0 L 0 0 0 42" fill="none" stroke="#5dd4d8" stroke-opacity=".08" stroke-width="1"/>
                </pattern>
                <filter id="atlas-glow" x="-100%" y="-100%" width="300%" height="300%">
                  <feGaussianBlur stdDeviation="4" result="blur"/>
                  <feMerge><feMergeNode in="blur"/><feMergeNode in="SourceGraphic"/></feMerge>
                </filter>
              </defs>
              <rect width="1200" height="600" fill="url(#atlas-plane-gradient)"/>
              <rect width="1200" height="600" fill="url(#atlas-grid-pattern)"/>
              <g class="atlas-depth-planes" aria-hidden="true">
                <path d="M 40 82 L 1160 82 L 1090 530 L 110 530 Z"/>
                <path d="M 114 118 L 1086 118 L 1028 498 L 172 498 Z"/>
              </g>
              <g class="atlas-strata">{_stratum_paths(scene)}</g>
              <g class="atlas-presentation-threads" aria-hidden="true">{_presentation_threads(scene)}</g>
              <g class="atlas-aperture" aria-hidden="true">
                <circle class="atlas-aperture-field" cx="600" cy="280" r="112" fill="url(#atlas-aperture-gradient)"/>
                <ellipse cx="600" cy="280" rx="76" ry="31"/>
                <ellipse cx="600" cy="280" rx="47" ry="83" transform="rotate(52 600 280)"/>
                <circle cx="600" cy="280" r="18"/>
                <path d="M 486 280 L 714 280 M 600 166 L 600 394"/>
              </g>
              <g class="atlas-marks">{marks_html}</g>
              <g class="atlas-scan" aria-hidden="true">
                <line x1="82" y1="0" x2="82" y2="600"/>
                <rect x="82" y="0" width="90" height="600"/>
              </g>
              <text class="atlas-axis-label" x="1118" y="575">PRESENTATION FIELD / NOT LATENT SPACE</text>
            </svg>
            <div class="atlas-stage-chrome atlas-stage-chrome-top">
              <span>Frame aperture</span><code>{_text(scene.get('observer_frame_id'))}</code>
            </div>
            <div class="atlas-stage-chrome atlas-stage-chrome-bottom">
              <span id="atlas-lens-status" role="status" aria-live="polite">Structure lens · all source-bound marks visible</span>
              <span>Scene {_text(scene.get('schema_version'))}</span>
            </div>
          </div>
          <aside class="atlas-telemetry" aria-label="Atlas Field telemetry">
            <div class="atlas-telemetry-head"><span class="eyebrow">Field telemetry</span><strong>{len(_dict_list(scene.get('marks'))):02d} marks</strong></div>
            <dl>
              <div><dt>Supported</dt><dd class="atlas-count-positive">{counts['PASS']:02d}</dd></div>
              <div><dt>Fractures</dt><dd class="atlas-count-negative">{counts['FAIL']:02d}</dd></div>
              <div><dt>Boundaries</dt><dd class="atlas-count-caution">{counts['BLOCKED']:02d}</dd></div>
              <div><dt>Unresolved</dt><dd>{sum(counts[item] for item in ('ABSTAIN', 'MISSING', 'NOT_RUN')):02d}</dd></div>
            </dl>
            <div class="atlas-frame-signature">
              <span>Observer frame</span>
              <code>{_text(scene.get('observer_frame_id'))}</code>
              <span>Frame digest</span>
              <code>{_text(scene.get('observer_frame_canonical_sha256'))}</code>
            </div>
            <div class="atlas-legend" aria-label="Visual state legend">
              <span><i class="atlas-legend-mark pass"></i>supported</span>
              <span><i class="atlas-legend-mark fail"></i>failed</span>
              <span><i class="atlas-legend-mark blocked"></i>blocked</span>
            </div>
            <p>{_text(limitations[0] if limitations else '')}</p>
          </aside>
        </div>
      </section>
    """
