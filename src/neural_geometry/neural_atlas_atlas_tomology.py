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

CONTRACT_SCHEMA_VERSION = "sno.neural_atlas_atlas_tomology_contract.v1"
READ_MODEL_SCHEMA_VERSION = "sno.neural_atlas_atlas_tomology_read_model.v1"
READ_MODEL_EVIDENCE_CLASS = "NEURAL_ATLAS_METADATA_ONLY_ATLAS_TOMOLOGY_READ_MODEL"
READ_MODEL_CLAIM_CLASSIFICATION = (
    "atlas_tomology_read_model_not_measurement_model_or_scientific_evidence"
)
MANIFEST_SCHEMA_VERSION = "sno.neural_atlas_atlas_tomology_manifest.v1"
FIXTURE_SCHEMA_VERSION = "sno.neural_atlas_atlas_tomology_gallery_fixture.v1"
CONTRACT_PATH = Path("protocols/product_contracts/neural_atlas_atlas_tomology_v1.json")
PACKAGE_FILE_SET = (
    "atlas_tomology_read_model.json",
    "index.html",
    "manifest.json",
    "validation.json",
)
DIGEST_RE = re.compile(r"^[0-9a-f]{64}$")
REQUIRED_HTML_TEXT = (
    "Structural Atlas",
    "Tomology Workbench",
    "Layer × family matrix",
    "Layer emergence profile",
    "Contribution-share view",
    "Pattern catalog",
    "Observed transition map",
    "OSTR open registry",
    "Unknown and ambiguity remain first-class",
    "No invented coordinates",
    "No research recomputation",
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
    "discovered mechanism",
    "proves true topology",
    "is a causal transition",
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


def _duplicates(values: Iterable[str]) -> list[str]:
    return sorted(value for value, count in Counter(values).items() if count > 1)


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
                    item, prohibited_keys=prohibited_keys, path=next_path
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


def _resolve_pointer(payload: Any, pointer: str) -> Any:
    if not pointer.startswith("/"):
        raise ValueError("invalid JSON pointer")
    current = payload
    for raw_part in pointer[1:].split("/"):
        part = raw_part.replace("~1", "/").replace("~0", "~")
        if isinstance(current, list):
            current = current[int(part)]
        elif isinstance(current, dict):
            current = current[part]
        else:
            raise ValueError("pointer traverses a scalar")
    return current


def validate_atlas_tomology_contract(contract: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    fixed = {
        "schema_version": CONTRACT_SCHEMA_VERSION,
        "contract_id": CONTRACT_SCHEMA_VERSION,
        "read_model_schema_version": READ_MODEL_SCHEMA_VERSION,
        "read_model_evidence_class": READ_MODEL_EVIDENCE_CLASS,
        "read_model_claim_classification": READ_MODEL_CLAIM_CLASSIFICATION,
        "manifest_schema_version": MANIFEST_SCHEMA_VERSION,
        "authority_state": "VIEW_ONLY",
        "scientific_claim_ready": False,
        "raw_payloads_included": False,
        "browser_network_access": False,
        "research_recomputation_allowed": False,
    }
    for field, expected in fixed.items():
        if contract.get(field) != expected:
            errors.append(f"invalid_contract_field:{field}")
    for field in (
        "allowed_atlas_cell_states",
        "allowed_contribution_keys",
        "allowed_pattern_states",
        "allowed_registry_states",
        "allowed_split_roles",
        "allowed_structural_glyphs",
        "allowed_transition_states",
        "package_file_set",
        "prohibited_claims",
        "prohibited_keys",
        "required_source_binding_fields",
        "required_top_level_fields",
    ):
        values = _string_list(contract.get(field))
        if not values or len(values) != len(set(values)):
            errors.append(f"invalid_or_duplicate_contract_values:{field}")
    if tuple(_string_list(contract.get("package_file_set"))) != PACKAGE_FILE_SET:
        errors.append("invalid_package_file_set")
    if set(_string_list(contract.get("allowed_contribution_keys"))) != {
        "identity",
        "line",
        "cycle",
        "residual",
    }:
        errors.append("invalid_contribution_key_set")
    return {
        "schema_version": "sno.neural_atlas_atlas_tomology_contract_validation.v1",
        "valid": not errors,
        "errors": sorted(set(errors)),
        "scientific_claim_ready": False,
    }


def build_atlas_tomology_read_model(
    *, fixture: dict[str, Any], contract: dict[str, Any]
) -> dict[str, Any]:
    contract_validation = validate_atlas_tomology_contract(contract)
    if not contract_validation["valid"]:
        raise ValueError(f"invalid atlas-tomology contract: {contract_validation['errors']}")
    if fixture.get("schema_version") != FIXTURE_SCHEMA_VERSION:
        raise ValueError("atlas-tomology adapter requires the v1 gallery fixture")

    frame_input = fixture.get("observer_frame")
    if not isinstance(frame_input, dict):
        raise ValueError("fixture observer frame is required")
    observer_frame = dict(frame_input)
    observer_frame["canonical_sha256"] = canonical_json_sha256(observer_frame)
    frame_id = str(observer_frame.get("observer_frame_id"))
    fixture_id = str(fixture.get("fixture_id"))
    fixture_digest = canonical_json_sha256(fixture)
    fixture_evidence = str(fixture.get("evidence_class"))
    fixture_claim = str(fixture.get("claim_classification"))

    source_bindings: list[dict[str, Any]] = []

    def bind(
        *,
        binding_id: str,
        pointer: str,
        rendered_fields: list[str],
    ) -> str:
        source_bindings.append(
            {
                "source_binding_id": binding_id,
                "artifact_id": fixture_id,
                "canonical_sha256": fixture_digest,
                "json_pointer": pointer,
                "observer_frame_id": frame_id,
                "split_role": "CONTRACT_ONLY",
                "evidence_class": fixture_evidence,
                "claim_classification": fixture_claim,
                "rendered_fields": rendered_fields,
            }
        )
        return binding_id

    atlas_cells: list[dict[str, Any]] = []
    for index, raw_cell in enumerate(_dict_list(fixture.get("atlas_cells"))):
        cell = dict(raw_cell)
        cell["source_binding_id"] = bind(
            binding_id=f"binding_{cell.get('cell_id')}",
            pointer=f"/atlas_cells/{index}",
            rendered_fields=[
                "structural_glyph",
                "support_score",
                "interval_lower",
                "interval_upper",
                "contribution_shares",
                "cell_state",
                "ambiguity_reasons",
            ],
        )
        atlas_cells.append(cell)

    annotations: list[dict[str, Any]] = []
    for index, raw_annotation in enumerate(
        _dict_list(fixture.get("emergence_annotations"))
    ):
        annotation = dict(raw_annotation)
        annotation["source_binding_id"] = bind(
            binding_id=f"binding_{annotation.get('annotation_id')}",
            pointer=f"/emergence_annotations/{index}",
            rendered_fields=["layer_index", "annotation_state", "rationale"],
        )
        annotations.append(annotation)

    families = _dict_list(fixture.get("concept_families"))
    family_labels = {
        str(family.get("family_id")): str(family.get("label")) for family in families
    }
    annotation_by_family = {
        str(item.get("family_id")): item for item in annotations
    }
    layer_profiles: list[dict[str, Any]] = []
    for family_id, label in family_labels.items():
        family_cells = sorted(
            (cell for cell in atlas_cells if cell.get("family_id") == family_id),
            key=lambda cell: int(cell.get("layer_index", -1)),
        )
        layer_profiles.append(
            {
                "family_id": family_id,
                "label": label,
                "points": [
                    {
                        "cell_id": cell.get("cell_id"),
                        "layer_index": cell.get("layer_index"),
                        "support_score": cell.get("support_score"),
                        "cell_state": cell.get("cell_state"),
                        "source_binding_id": cell.get("source_binding_id"),
                    }
                    for cell in family_cells
                ],
                "emergence_annotation": annotation_by_family.get(family_id),
            }
        )

    def bind_collection(
        fixture_key: str,
        id_key: str,
        rendered_fields: list[str],
    ) -> list[dict[str, Any]]:
        output: list[dict[str, Any]] = []
        for index, raw_item in enumerate(_dict_list(fixture.get(fixture_key))):
            item = dict(raw_item)
            item["source_binding_id"] = bind(
                binding_id=f"binding_{item.get(id_key)}",
                pointer=f"/{fixture_key}/{index}",
                rendered_fields=rendered_fields,
            )
            output.append(item)
        return output

    patterns = bind_collection(
        "patterns",
        "pattern_id",
        [
            "label",
            "pattern_state",
            "compatibility_label",
            "frequency",
            "ambiguity_count",
            "linked_cell_ids",
        ],
    )
    transitions = bind_collection(
        "transitions",
        "transition_id",
        [
            "family_id",
            "from_layer",
            "to_layer",
            "from_pattern_id",
            "to_pattern_id",
            "count",
            "transition_state",
        ],
    )
    open_registry = bind_collection(
        "open_registry",
        "registry_id",
        [
            "review_state",
            "label",
            "nearest_tested_signatures",
            "residual_magnitude",
            "novelty_reasons",
            "recommended_next_observation",
        ],
    )

    return {
        "schema_version": READ_MODEL_SCHEMA_VERSION,
        "read_model_id": "neural_atlas_atlas_tomology_gallery_read_model_v1",
        "created_at": str(fixture.get("created_at")),
        "evidence_class": READ_MODEL_EVIDENCE_CLASS,
        "claim_classification": READ_MODEL_CLAIM_CLASSIFICATION,
        "authority_state": "VIEW_ONLY",
        "scientific_claim_ready": False,
        "raw_payloads_included": False,
        "research_recomputation_performed": False,
        "contract_ref": {
            "contract_id": CONTRACT_SCHEMA_VERSION,
            "path": str(CONTRACT_PATH),
            "canonical_sha256": canonical_json_sha256(contract),
        },
        "source_fixture_ref": {
            "artifact_id": fixture_id,
            "canonical_sha256": fixture_digest,
            "evidence_class": fixture_evidence,
            "claim_classification": fixture_claim,
        },
        "subject_id": str(fixture.get("subject_id")),
        "observer_frame": observer_frame,
        "layers": fixture.get("layers"),
        "concept_families": families,
        "atlas_cells": atlas_cells,
        "layer_profiles": layer_profiles,
        "patterns": patterns,
        "transitions": transitions,
        "open_registry": open_registry,
        "source_bindings": source_bindings,
        "limitations": _string_list(fixture.get("limitations")),
    }


def validate_atlas_tomology_read_model(
    read_model: dict[str, Any], *, contract: dict[str, Any], fixture: dict[str, Any]
) -> dict[str, Any]:
    errors: list[str] = []
    contract_validation = validate_atlas_tomology_contract(contract)
    if not contract_validation["valid"]:
        errors.append("contract_invalid")
    fixed = {
        "schema_version": READ_MODEL_SCHEMA_VERSION,
        "evidence_class": READ_MODEL_EVIDENCE_CLASS,
        "claim_classification": READ_MODEL_CLAIM_CLASSIFICATION,
        "authority_state": "VIEW_ONLY",
        "scientific_claim_ready": False,
        "raw_payloads_included": False,
        "research_recomputation_performed": False,
    }
    for field, expected in fixed.items():
        if read_model.get(field) != expected:
            errors.append(f"invalid_read_model_field:{field}")
    for field in _string_list(contract.get("required_top_level_fields")):
        if field not in read_model:
            errors.append(f"missing_top_level_field:{field}")

    contract_ref = read_model.get("contract_ref")
    if not isinstance(contract_ref, dict):
        errors.append("missing_contract_ref")
    else:
        if contract_ref.get("canonical_sha256") != canonical_json_sha256(contract):
            errors.append("contract_digest_mismatch")
        if contract_ref.get("path") != str(CONTRACT_PATH):
            errors.append("contract_path_mismatch")
    source_ref = read_model.get("source_fixture_ref")
    fixture_digest = canonical_json_sha256(fixture)
    if not isinstance(source_ref, dict):
        errors.append("missing_source_fixture_ref")
    else:
        if source_ref.get("canonical_sha256") != fixture_digest:
            errors.append("source_fixture_digest_mismatch")
        if source_ref.get("artifact_id") != fixture.get("fixture_id"):
            errors.append("source_fixture_identity_mismatch")

    frame = read_model.get("observer_frame")
    frame_input = fixture.get("observer_frame")
    if not isinstance(frame, dict) or not isinstance(frame_input, dict):
        errors.append("invalid_observer_frame")
        frame_id = ""
    else:
        frame_id = str(frame.get("observer_frame_id"))
        expected_frame = dict(frame_input)
        expected_frame["canonical_sha256"] = canonical_json_sha256(expected_frame)
        if frame != expected_frame:
            errors.append("observer_frame_drift")

    prohibited = set(_string_list(contract.get("prohibited_keys")))
    for path in _prohibited_key_paths(read_model, prohibited_keys=prohibited):
        errors.append(f"prohibited_raw_key:{path}")

    bindings = _dict_list(read_model.get("source_bindings"))
    binding_ids = [str(item.get("source_binding_id")) for item in bindings]
    for duplicate in _duplicates(binding_ids):
        errors.append(f"duplicate_source_binding:{duplicate}")
    binding_by_id = {
        str(item.get("source_binding_id")): item for item in bindings
    }
    required_binding_fields = _string_list(
        contract.get("required_source_binding_fields")
    )
    for binding in bindings:
        binding_id = str(binding.get("source_binding_id"))
        for field in _missing_fields(binding, required_binding_fields):
            errors.append(f"missing_binding_field:{binding_id}:{field}")
        if binding.get("canonical_sha256") != fixture_digest:
            errors.append(f"binding_digest_mismatch:{binding_id}")
        if binding.get("observer_frame_id") != frame_id:
            errors.append(f"binding_frame_mismatch:{binding_id}")
        if binding.get("split_role") != "CONTRACT_ONLY":
            errors.append(f"binding_split_role_invalid:{binding_id}")
        pointer = binding.get("json_pointer")
        if not isinstance(pointer, str):
            errors.append(f"binding_pointer_invalid:{binding_id}")
        else:
            try:
                _resolve_pointer(fixture, pointer)
            except (ValueError, KeyError, IndexError):
                errors.append(f"binding_pointer_unresolved:{binding_id}")

    atlas_cells = _dict_list(read_model.get("atlas_cells"))
    cell_ids = [str(cell.get("cell_id")) for cell in atlas_cells]
    for duplicate in _duplicates(cell_ids):
        errors.append(f"duplicate_atlas_cell:{duplicate}")
    layers = read_model.get("layers")
    layer_values = layers if isinstance(layers, list) else []
    families = _dict_list(read_model.get("concept_families"))
    family_ids = [str(item.get("family_id")) for item in families]
    expected_pairs = {(layer, family) for layer in layer_values for family in family_ids}
    actual_pairs = {
        (cell.get("layer_index"), str(cell.get("family_id"))) for cell in atlas_cells
    }
    if actual_pairs != expected_pairs:
        errors.append("atlas_matrix_coverage_mismatch")

    allowed_states = set(_string_list(contract.get("allowed_atlas_cell_states")))
    allowed_glyphs = set(_string_list(contract.get("allowed_structural_glyphs")))
    contribution_keys = set(_string_list(contract.get("allowed_contribution_keys")))
    measured_states = {"SUPPORTED", "AMBIGUOUS"}
    for cell in atlas_cells:
        cell_id = str(cell.get("cell_id"))
        state = str(cell.get("cell_state"))
        glyph = str(cell.get("structural_glyph"))
        binding_id = str(cell.get("source_binding_id"))
        if state not in allowed_states:
            errors.append(f"atlas_cell_state_invalid:{cell_id}")
        if glyph not in allowed_glyphs:
            errors.append(f"atlas_glyph_invalid:{cell_id}")
        if binding_id not in binding_by_id:
            errors.append(f"atlas_binding_missing:{cell_id}")
        score = cell.get("support_score")
        lower = cell.get("interval_lower")
        upper = cell.get("interval_upper")
        shares = cell.get("contribution_shares")
        if state in measured_states:
            if not all(
                isinstance(value, int | float) and not isinstance(value, bool)
                for value in (score, lower, upper)
            ):
                errors.append(f"atlas_numeric_support_missing:{cell_id}")
            elif not (0 <= float(lower) <= float(score) <= float(upper) <= 1):
                errors.append(f"atlas_interval_invalid:{cell_id}")
            if not isinstance(shares, dict) or set(shares) != contribution_keys:
                errors.append(f"atlas_contributions_invalid:{cell_id}")
            elif not all(
                isinstance(value, int | float) and not isinstance(value, bool)
                for value in shares.values()
            ) or abs(sum(float(value) for value in shares.values()) - 1.0) > 1e-9:
                errors.append(f"atlas_contribution_sum_invalid:{cell_id}")
        elif any(value is not None for value in (score, lower, upper, shares)):
            errors.append(f"atlas_nonmeasured_value_present:{cell_id}")
        if state == "UNKNOWN" and glyph != "UNKNOWN_SIGNATURE":
            errors.append(f"atlas_unknown_glyph_invalid:{cell_id}")
        if state == "FAILED_CONTROL" and glyph != "FAILED_CONTROL_MARK":
            errors.append(f"atlas_failed_control_glyph_invalid:{cell_id}")

    cell_by_id = {str(cell.get("cell_id")): cell for cell in atlas_cells}
    annotations_seen: set[str] = set()
    for profile in _dict_list(read_model.get("layer_profiles")):
        family_id = str(profile.get("family_id"))
        points = _dict_list(profile.get("points"))
        expected = sorted(
            (cell for cell in atlas_cells if cell.get("family_id") == family_id),
            key=lambda cell: int(cell.get("layer_index", -1)),
        )
        expected_points = [
            {
                "cell_id": cell.get("cell_id"),
                "layer_index": cell.get("layer_index"),
                "support_score": cell.get("support_score"),
                "cell_state": cell.get("cell_state"),
                "source_binding_id": cell.get("source_binding_id"),
            }
            for cell in expected
        ]
        if points != expected_points:
            errors.append(f"layer_profile_drift:{family_id}")
        annotation = profile.get("emergence_annotation")
        if not isinstance(annotation, dict):
            errors.append(f"emergence_annotation_missing:{family_id}")
            continue
        annotation_id = str(annotation.get("annotation_id"))
        annotations_seen.add(annotation_id)
        source_cell_id = str(annotation.get("source_cell_id"))
        if source_cell_id not in cell_by_id:
            errors.append(f"emergence_source_cell_missing:{annotation_id}")
        elif cell_by_id[source_cell_id].get("family_id") != family_id:
            errors.append(f"emergence_family_mismatch:{annotation_id}")
        if annotation.get("annotation_state") == "UNKNOWN" and annotation.get(
            "layer_index"
        ) is not None:
            errors.append(f"unknown_emergence_has_layer:{annotation_id}")
        if str(annotation.get("source_binding_id")) not in binding_by_id:
            errors.append(f"emergence_binding_missing:{annotation_id}")
    fixture_annotation_ids = {
        str(item.get("annotation_id"))
        for item in _dict_list(fixture.get("emergence_annotations"))
    }
    if annotations_seen != fixture_annotation_ids:
        errors.append("emergence_annotation_coverage_mismatch")

    patterns = _dict_list(read_model.get("patterns"))
    allowed_pattern_states = set(_string_list(contract.get("allowed_pattern_states")))
    pattern_states: set[str] = set()
    for pattern in patterns:
        pattern_id = str(pattern.get("pattern_id"))
        state = str(pattern.get("pattern_state"))
        pattern_states.add(state)
        if state not in allowed_pattern_states:
            errors.append(f"pattern_state_invalid:{pattern_id}")
        for cell_id in _string_list(pattern.get("linked_cell_ids")):
            if cell_id not in cell_by_id:
                errors.append(f"pattern_cell_link_invalid:{pattern_id}:{cell_id}")
        if str(pattern.get("source_binding_id")) not in binding_by_id:
            errors.append(f"pattern_binding_missing:{pattern_id}")
    for required_state in ("UNKNOWN", "AMBIGUOUS", "NEGATIVE_CONTROL_FAILED"):
        if required_state not in pattern_states:
            errors.append(f"required_pattern_state_missing:{required_state}")

    allowed_transition_states = set(
        _string_list(contract.get("allowed_transition_states"))
    )
    transition_states: set[str] = set()
    for transition in _dict_list(read_model.get("transitions")):
        transition_id = str(transition.get("transition_id"))
        state = str(transition.get("transition_state"))
        transition_states.add(state)
        if state not in allowed_transition_states:
            errors.append(f"transition_state_invalid:{transition_id}")
        if transition.get("family_id") not in family_ids:
            errors.append(f"transition_family_invalid:{transition_id}")
        if not isinstance(transition.get("count"), int) or transition.get("count", 0) < 1:
            errors.append(f"transition_count_invalid:{transition_id}")
        if str(transition.get("source_binding_id")) not in binding_by_id:
            errors.append(f"transition_binding_missing:{transition_id}")
    if "OBSERVED_FAILED_CONTROL" not in transition_states:
        errors.append("negative_transition_missing")

    allowed_registry_states = set(_string_list(contract.get("allowed_registry_states")))
    registry_states: set[str] = set()
    for entry in _dict_list(read_model.get("open_registry")):
        registry_id = str(entry.get("registry_id"))
        state = str(entry.get("review_state"))
        registry_states.add(state)
        if state not in allowed_registry_states:
            errors.append(f"registry_state_invalid:{registry_id}")
        residual = entry.get("residual_magnitude")
        if residual is not None and (
            not isinstance(residual, int | float)
            or isinstance(residual, bool)
            or not 0 <= float(residual) <= 1
        ):
            errors.append(f"registry_residual_invalid:{registry_id}")
        if not entry.get("recommended_next_observation"):
            errors.append(f"registry_next_observation_missing:{registry_id}")
        if str(entry.get("source_binding_id")) not in binding_by_id:
            errors.append(f"registry_binding_missing:{registry_id}")
    if registry_states != allowed_registry_states:
        errors.append("registry_state_coverage_mismatch")

    all_item_bindings = {
        str(item.get("source_binding_id"))
        for item in atlas_cells + patterns + _dict_list(read_model.get("transitions")) + _dict_list(read_model.get("open_registry"))
    } | {
        str(profile.get("emergence_annotation", {}).get("source_binding_id"))
        for profile in _dict_list(read_model.get("layer_profiles"))
        if isinstance(profile.get("emergence_annotation"), dict)
    }
    if all_item_bindings != set(binding_ids):
        errors.append("source_binding_coverage_mismatch")
    if read_model.get("limitations") != fixture.get("limitations"):
        errors.append("limitations_drift")

    return {
        "schema_version": "sno.neural_atlas_atlas_tomology_validation.v1",
        "valid": not errors,
        "errors": sorted(set(errors)),
        "atlas_cell_count": len(atlas_cells),
        "profile_count": len(_dict_list(read_model.get("layer_profiles"))),
        "pattern_count": len(patterns),
        "transition_count": len(_dict_list(read_model.get("transitions"))),
        "registry_count": len(_dict_list(read_model.get("open_registry"))),
        "source_binding_count": len(bindings),
        "scientific_claim_ready": False,
    }


def _escape(value: Any) -> str:
    if value is None:
        return "—"
    return html.escape(str(value))


def _state_badge(state: Any) -> str:
    normalized = str(state).lower()
    return f'<span class="state state-{_escape(normalized)}">{_escape(state)}</span>'


def _share_bar(shares: Any) -> str:
    if not isinstance(shares, dict):
        return '<div class="share-bar unavailable" aria-label="No contribution shares">unknown</div>'
    labels = {"identity": "I", "line": "L", "cycle": "C", "residual": "R"}
    pieces = []
    for key in ("identity", "line", "cycle", "residual"):
        value = float(shares.get(key, 0))
        pieces.append(
            f'<span class="share share-{key}" style="width:{value * 100:.3f}%" '
            f'title="{key} {value:.2f}">{labels[key]}</span>'
        )
    return '<div class="share-bar" aria-label="Contribution shares">' + "".join(pieces) + "</div>"


def render_atlas_tomology_instruments(read_model: dict[str, Any]) -> str:
    layers = read_model.get("layers") if isinstance(read_model.get("layers"), list) else []
    families = _dict_list(read_model.get("concept_families"))
    cells = _dict_list(read_model.get("atlas_cells"))
    cell_by_pair = {
        (str(cell.get("family_id")), cell.get("layer_index")): cell for cell in cells
    }
    glyph_marks = {
        "IDENTITY_BAND": "━",
        "LINE_RIDGE": "╱",
        "CYCLE_LOOP": "○",
        "MIXED_SIGNATURE": "◫",
        "UNKNOWN_SIGNATURE": "?",
        "FAILED_CONTROL_MARK": "×",
        "NO_MARK": "·",
    }

    matrix_header = "".join(f"<th>L{int(layer):02d}</th>" for layer in layers)
    matrix_rows: list[str] = []
    matrix_table_rows: list[str] = []
    for family in families:
        family_id = str(family.get("family_id"))
        label = str(family.get("label"))
        visual_cells: list[str] = []
        table_cells: list[str] = []
        for layer in layers:
            cell = cell_by_pair.get((family_id, layer), {})
            state = str(cell.get("cell_state"))
            score = cell.get("support_score")
            score_text = "—" if score is None else f"{float(score):.2f}"
            glyph = glyph_marks.get(str(cell.get("structural_glyph")), "·")
            visual_cells.append(
                f'<button class="atlas-cell inspectable state-border-{_escape(state.lower())}" '
                f'data-binding-id="{_escape(cell.get("source_binding_id"))}">'
                f'<span class="glyph" aria-hidden="true">{glyph}</span>'
                f'<span class="cell-score">{score_text}</span>{_state_badge(state)}'
                f'{_share_bar(cell.get("contribution_shares"))}</button>'
            )
            table_cells.append(
                f"<td>{_escape(cell.get('structural_glyph'))}<br>{score_text}<br>{_escape(state)}</td>"
            )
        matrix_rows.append(
            f'<div class="matrix-row"><div class="family-label"><strong>{_escape(label)}</strong>'
            f'<small>{_escape(family_id)}</small></div>{"".join(visual_cells)}</div>'
        )
        matrix_table_rows.append(
            f"<tr><th>{_escape(label)}</th>{''.join(table_cells)}</tr>"
        )

    profiles: list[str] = []
    profile_table_rows: list[str] = []
    for profile in _dict_list(read_model.get("layer_profiles")):
        points: list[str] = []
        for point in _dict_list(profile.get("points")):
            score = point.get("support_score")
            height = 8 if score is None else max(8, round(float(score) * 80))
            points.append(
                f'<button class="profile-point inspectable" data-binding-id="{_escape(point.get("source_binding_id"))}">'
                f'<span class="profile-bar state-fill-{_escape(str(point.get("cell_state")).lower())}" '
                f'style="height:{height}px"></span><small>L{int(point.get("layer_index", 0)):02d}</small></button>'
            )
        annotation = profile.get("emergence_annotation")
        annotation = annotation if isinstance(annotation, dict) else {}
        layer = annotation.get("layer_index")
        annotation_text = "unknown" if layer is None else f"L{int(layer):02d}"
        profiles.append(
            f'<article class="profile-card"><header><strong>{_escape(profile.get("label"))}</strong>'
            f'<button class="annotation inspectable" data-binding-id="{_escape(annotation.get("source_binding_id"))}">'
            f'{_escape(annotation.get("annotation_state"))} · {annotation_text}</button></header>'
            f'<div class="profile-points">{"".join(points)}</div><p>{_escape(annotation.get("rationale"))}</p></article>'
        )
        profile_table_rows.append(
            f'<tr><th>{_escape(profile.get("label"))}</th><td>{_escape(annotation.get("annotation_state"))}</td>'
            f'<td>{annotation_text}</td><td>{_escape(annotation.get("rationale"))}</td></tr>'
        )

    contribution_rows = []
    for cell in cells:
        contribution_rows.append(
            f'<button class="contribution-row inspectable" data-binding-id="{_escape(cell.get("source_binding_id"))}">'
            f'<span>{_escape(cell.get("family_id"))} · L{int(cell.get("layer_index", 0)):02d}</span>'
            f'{_share_bar(cell.get("contribution_shares"))}{_state_badge(cell.get("cell_state"))}</button>'
        )

    pattern_cards = []
    pattern_table_rows = []
    for pattern in _dict_list(read_model.get("patterns")):
        pattern_cards.append(
            f'<button class="pattern-card inspectable" data-binding-id="{_escape(pattern.get("source_binding_id"))}">'
            f'<span class="eyebrow">{_escape(pattern.get("pattern_id"))}</span><strong>{_escape(pattern.get("label"))}</strong>'
            f'{_state_badge(pattern.get("pattern_state"))}<span>{_escape(pattern.get("compatibility_label"))}</span>'
            f'<small>frequency {int(pattern.get("frequency", 0))} · ambiguity {int(pattern.get("ambiguity_count", 0))}</small></button>'
        )
        pattern_table_rows.append(
            f'<tr><th>{_escape(pattern.get("pattern_id"))}</th><td>{_escape(pattern.get("pattern_state"))}</td>'
            f'<td>{_escape(pattern.get("compatibility_label"))}</td><td>{int(pattern.get("frequency", 0))}</td>'
            f'<td>{int(pattern.get("ambiguity_count", 0))}</td></tr>'
        )

    transition_rows = []
    for transition in _dict_list(read_model.get("transitions")):
        transition_rows.append(
            f'<button class="transition-row inspectable" data-binding-id="{_escape(transition.get("source_binding_id"))}">'
            f'<span class="transition-family">{_escape(transition.get("family_id"))}</span>'
            f'<span>L{int(transition.get("from_layer", 0)):02d} · {_escape(transition.get("from_pattern_id"))}</span>'
            f'<span class="arrow" aria-hidden="true">→</span>'
            f'<span>L{int(transition.get("to_layer", 0)):02d} · {_escape(transition.get("to_pattern_id"))}</span>'
            f'{_state_badge(transition.get("transition_state"))}</button>'
        )

    registry_rows = []
    registry_table_rows = []
    for entry in _dict_list(read_model.get("open_registry")):
        residual = entry.get("residual_magnitude")
        residual_text = "not observed" if residual is None else f"{float(residual):.2f}"
        registry_rows.append(
            f'<button class="registry-row inspectable" data-binding-id="{_escape(entry.get("source_binding_id"))}">'
            f'<span><strong>{_escape(entry.get("label"))}</strong><small>{_escape(entry.get("registry_id"))}</small></span>'
            f'{_state_badge(entry.get("review_state"))}<span>residual {residual_text}</span>'
            f'<span>{_escape(", ".join(_string_list(entry.get("novelty_reasons"))))}</span></button>'
        )
        registry_table_rows.append(
            f'<tr><th>{_escape(entry.get("registry_id"))}</th><td>{_escape(entry.get("review_state"))}</td>'
            f'<td>{residual_text}</td><td>{_escape(", ".join(_string_list(entry.get("nearest_tested_signatures"))))}</td>'
            f'<td>{_escape(entry.get("recommended_next_observation"))}</td></tr>'
        )

    model_json = json.dumps(read_model, sort_keys=True, separators=(",", ":"))
    safe_model_json = (
        model_json.replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")
    )
    content = f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src data:; base-uri 'none'; form-action 'none'">
<title>Neural Atlas — Structural Atlas and Tomology</title>
<style>
:root{{--bg:#071014;--panel:#0b171c;--panel2:#0e1d23;--line:#233840;--text:#dce8e8;--muted:#81979c;--cyan:#79d7d0;--amber:#d6ad61;--red:#d36f67;--violet:#9c8acb;--blue:#678eb5;--mono:ui-monospace,SFMono-Regular,Menlo,monospace;--sans:Inter,ui-sans-serif,system-ui,sans-serif}}*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--text);font:13px/1.45 var(--sans);min-width:1024px}}button{{font:inherit;color:inherit}}.shell{{display:grid;grid-template-columns:184px minmax(620px,1fr) 300px;min-height:100vh}}aside,.inspector{{background:#081216;border-right:1px solid var(--line);padding:18px}}.inspector{{border-right:0;border-left:1px solid var(--line);overflow-wrap:anywhere}}.brand{{font:700 12px var(--mono);letter-spacing:.12em;color:var(--cyan);margin-bottom:24px}}nav button{{width:100%;background:none;border:0;border-left:2px solid transparent;text-align:left;padding:10px 8px;margin:2px 0;color:var(--muted);cursor:pointer}}nav button.active{{color:var(--text);border-left-color:var(--cyan);background:#102128}}nav small{{float:right;font:9px var(--mono);text-transform:uppercase}}main{{padding:18px;min-width:0}}.context{{display:flex;gap:8px;align-items:center;border-bottom:1px solid var(--line);padding-bottom:12px;margin-bottom:16px}}.chip,.state{{font:700 9px var(--mono);letter-spacing:.06em;text-transform:uppercase;border:1px solid var(--line);padding:3px 6px}}h1{{font-size:20px;margin:0 0 4px}}h2{{font-size:16px;margin:0}}h3{{font-size:13px;margin:0}}p{{color:var(--muted)}}.instrument-header{{display:flex;justify-content:space-between;align-items:flex-start;margin-bottom:14px}}.instrument-header .guard{{font:10px var(--mono);color:var(--amber)}}.panel{{background:var(--panel);border:1px solid var(--line);margin-bottom:12px}}.panel>header{{display:flex;justify-content:space-between;align-items:center;padding:11px 12px;border-bottom:1px solid var(--line)}}.panel-body{{padding:10px}}.matrix-head,.matrix-row{{display:grid;grid-template-columns:180px repeat({len(layers)},minmax(120px,1fr))}}.matrix-head>*,.family-label,.atlas-cell{{border-right:1px solid var(--line);border-bottom:1px solid var(--line);padding:8px}}.matrix-head{{font:10px var(--mono);color:var(--muted)}}.matrix-head>*{{text-align:center}}.family-label{{display:flex;flex-direction:column;justify-content:center}}.family-label small{{font:9px var(--mono);color:var(--muted)}}.atlas-cell{{background:#0d1b20;text-align:left;cursor:pointer;min-height:118px}}.atlas-cell:focus,.inspectable:hover{{outline:1px solid var(--cyan);outline-offset:-2px}}.glyph{{display:inline-grid;place-items:center;width:28px;height:28px;border:1px solid var(--line);font:18px var(--mono);margin-right:8px}}.cell-score{{font:700 16px var(--mono)}}.atlas-cell .state{{float:right}}.share-bar{{display:flex;height:20px;margin-top:10px;border:1px solid #2b4048;overflow:hidden;font:8px var(--mono);color:#071014}}.share{{display:grid;place-items:center;min-width:0}}.share-identity{{background:#718a91}}.share-line{{background:var(--blue)}}.share-cycle{{background:var(--cyan)}}.share-residual{{background:var(--violet)}}.share-bar.unavailable{{display:grid;place-items:center;color:var(--muted);background:repeating-linear-gradient(135deg,#111f24,#111f24 5px,#1a2b31 5px,#1a2b31 10px)}}.state-supported,.state-known_compatible,.state-observed_compatible,.state-explained_by_known_artifact{{color:var(--cyan);border-color:#356a67}}.state-ambiguous,.state-mixed_compatible,.state-observed_ambiguous,.state-still_ambiguous{{color:var(--amber);border-color:#765e31}}.state-unknown,.state-insufficient_evidence,.state-open{{color:#b5a8dc;border-color:#574b79}}.state-failed_control,.state-negative_control_failed,.state-observed_failed_control{{color:var(--red);border-color:#713d38}}.state-retired{{color:var(--muted)}}.state-border-ambiguous{{box-shadow:inset 0 0 0 1px var(--amber)}}.state-border-unknown{{background:repeating-linear-gradient(135deg,#0d1b20,#0d1b20 7px,#16272d 7px,#16272d 14px)}}.state-border-failed_control{{box-shadow:inset 0 0 0 2px var(--red)}}.profiles{{display:grid;grid-template-columns:repeat(3,1fr);gap:8px}}.profile-card{{border:1px solid var(--line);padding:10px;background:var(--panel2)}}.profile-card header{{display:flex;justify-content:space-between;gap:8px}}.annotation{{background:none;border:1px solid var(--line);font:9px var(--mono);cursor:pointer}}.profile-points{{height:112px;display:flex;align-items:flex-end;gap:10px;border-bottom:1px solid var(--line);padding:8px}}.profile-point{{flex:1;height:100%;display:flex;flex-direction:column;justify-content:flex-end;align-items:center;background:none;border:0;cursor:pointer}}.profile-bar{{width:100%;background:var(--cyan);opacity:.8}}.state-fill-ambiguous{{background:var(--amber)}}.state-fill-unknown{{background:repeating-linear-gradient(135deg,#574b79,#574b79 4px,#1a2b31 4px,#1a2b31 8px)}}.state-fill-failed_control{{background:var(--red)}}.contribution-list,.transition-list,.registry-list{{display:grid;gap:5px}}.contribution-row,.transition-row,.registry-row{{display:grid;grid-template-columns:180px 1fr 170px;gap:10px;align-items:center;background:var(--panel2);border:1px solid var(--line);padding:8px;text-align:left;cursor:pointer}}.transition-row{{grid-template-columns:150px 1fr 24px 1fr 170px}}.registry-row{{grid-template-columns:1.3fr 180px 110px 1fr}}.registry-row small{{display:block;color:var(--muted);font:9px var(--mono)}}.pattern-grid{{display:grid;grid-template-columns:repeat(3,1fr);gap:8px}}.pattern-card{{display:flex;flex-direction:column;align-items:flex-start;gap:7px;background:var(--panel2);border:1px solid var(--line);padding:10px;text-align:left;cursor:pointer}}.eyebrow{{font:9px var(--mono);color:var(--muted)}}details{{border-top:1px solid var(--line);padding:8px 10px}}summary{{cursor:pointer;font:10px var(--mono);color:var(--muted)}}table{{width:100%;border-collapse:collapse;margin-top:8px;font-size:11px}}th,td{{border:1px solid var(--line);padding:6px;text-align:left;vertical-align:top}}.inspector h2{{font-size:15px;margin-bottom:4px}}.inspector-grid{{display:grid;gap:0;margin-top:14px}}.inspector-grid div{{display:grid;grid-template-columns:90px 1fr;gap:8px;padding:8px 0;border-top:1px solid var(--line)}}.inspector-grid dt{{font:9px var(--mono);color:var(--muted)}}.inspector-grid dd{{margin:0;font:10px var(--mono)}}.limitations{{margin-top:16px;padding-top:8px;border-top:1px solid var(--line)}}.limitations li{{color:var(--muted);margin-bottom:8px}}[hidden]{{display:none!important}}@media(max-width:1100px){{.shell{{grid-template-columns:150px minmax(574px,1fr) 280px}}.profiles,.pattern-grid{{grid-template-columns:1fr}}.matrix-head,.matrix-row{{grid-template-columns:150px repeat({len(layers)},minmax(105px,1fr))}}}}@media print{{body{{background:white;color:#111;min-width:0}}aside{{display:none}}.shell{{display:block}}main{{padding:0}}.inspector{{border:1px solid #888;margin-top:12px}}.panel,.atlas-cell,.pattern-card,.transition-row,.registry-row{{background:white;border-color:#aaa}}.state,p,.eyebrow{{color:#333}}}}@media(prefers-reduced-motion:reduce){{*{{scroll-behavior:auto!important;transition:none!important}}}}
</style></head><body><div class="shell">
<aside><div class="brand">HORIZON GEOMETRY LAB</div><nav aria-label="Neural Atlas instruments"><button>Overview <small>Increment 1</small></button><button>Frames <small>Live</small></button><button class="nav-item active" data-instrument="atlas">Atlas <small>Live</small></button><button>Shadows <small>Live</small></button><button class="nav-item" data-instrument="tomology">Tomology <small>Live</small></button><button>Reconstruction <small>Next</small></button></nav></aside>
<main><div class="context"><span class="chip">VIEW_ONLY</span><span class="chip">CONTRACT_ONLY</span><span class="chip">NO RAW PAYLOADS</span><span class="chip">NO INVENTED COORDINATES</span></div>
<section class="instrument" id="atlas-instrument"><div class="instrument-header"><div><span class="eyebrow">AGGREGATE STRUCTURAL INSTRUMENT</span><h1>Structural Atlas</h1><p>Which declared candidate structures appear across layers and families?</p></div><span class="guard">No invented coordinates · No optimized winner</span></div>
<section class="panel"><header><div><h2>Layer × family matrix</h2><p>Every glyph is backed by one immutable aggregate fixture binding.</p></div><span class="chip">{len(cells)} CELLS</span></header><div class="panel-body"><div class="matrix-head"><span>Concept family</span>{matrix_header}</div>{''.join(matrix_rows)}</div><details><summary>Table equivalent · Structural Atlas matrix</summary><table><thead><tr><th>Family</th>{matrix_header}</tr></thead><tbody>{''.join(matrix_table_rows)}</tbody></table></details></section>
<section class="panel"><header><div><h2>Layer emergence profile</h2><p>Fixture-declared diagnostic annotations; unknown interrupts emergence.</p></div></header><div class="panel-body profiles">{''.join(profiles)}</div><details><summary>Table equivalent · layer emergence profile</summary><table><thead><tr><th>Family</th><th>Annotation</th><th>Layer</th><th>Rationale</th></tr></thead><tbody>{''.join(profile_table_rows)}</tbody></table></details></section>
<section class="panel"><header><div><h2>Contribution-share view</h2><p>Identity, line, cycle, and residual remain separate.</p></div></header><div class="panel-body contribution-list">{''.join(contribution_rows)}</div><details><summary>Table equivalent · contribution shares</summary><table><thead><tr><th>Cell</th><th>State</th><th>Shares</th></tr></thead><tbody>{''.join(f'<tr><th>{_escape(cell.get("cell_id"))}</th><td>{_escape(cell.get("cell_state"))}</td><td>{_escape(json.dumps(cell.get("contribution_shares"),sort_keys=True))}</td></tr>' for cell in cells)}</tbody></table></details></section></section>
<section class="instrument" id="tomology-instrument" hidden><div class="instrument-header"><div><span class="eyebrow">OPEN-SET METADATA INSTRUMENT</span><h1>Tomology Workbench</h1><p>Observed patterns, adjacency transitions, ambiguity, and unresolved residuals.</p></div><span class="guard">No causal language · No forced closed class</span></div>
<section class="panel"><header><div><h2>Pattern catalog</h2><p>Known compatibility, ambiguity, unknown, and failed controls remain explicit.</p></div></header><div class="panel-body pattern-grid">{''.join(pattern_cards)}</div><details><summary>Table equivalent · pattern catalog</summary><table><thead><tr><th>Pattern</th><th>State</th><th>Compatibility</th><th>Frequency</th><th>Ambiguity</th></tr></thead><tbody>{''.join(pattern_table_rows)}</tbody></table></details></section>
<section class="panel"><header><div><h2>Observed transition map</h2><p>Adjacent-layer observations only; arrows do not imply causality.</p></div></header><div class="panel-body transition-list">{''.join(transition_rows)}</div><details><summary>Table equivalent · observed transitions</summary><table><thead><tr><th>ID</th><th>Family</th><th>From</th><th>To</th><th>State</th></tr></thead><tbody>{''.join(f'<tr><th>{_escape(item.get("transition_id"))}</th><td>{_escape(item.get("family_id"))}</td><td>L{int(item.get("from_layer",0)):02d} {_escape(item.get("from_pattern_id"))}</td><td>L{int(item.get("to_layer",0)):02d} {_escape(item.get("to_pattern_id"))}</td><td>{_escape(item.get("transition_state"))}</td></tr>' for item in _dict_list(read_model.get("transitions")))}</tbody></table></details></section>
<section class="panel"><header><div><h2>OSTR open registry</h2><p>Residual and review status stay open-set; no nearest-class coercion.</p></div></header><div class="panel-body registry-list">{''.join(registry_rows)}</div><details><summary>Table equivalent · OSTR open registry</summary><table><thead><tr><th>Entry</th><th>Review state</th><th>Residual</th><th>Nearest tested signatures</th><th>Next observation</th></tr></thead><tbody>{''.join(registry_table_rows)}</tbody></table></details></section></section>
<footer><p><strong>Unknown and ambiguity remain first-class.</strong> No research recomputation · no execution authority · no scientific claim promotion.</p></footer></main>
<aside class="inspector"><span class="eyebrow">SELECTED DECLARED MARK</span><h2>Evidence inspector</h2><p>Select an Atlas glyph, profile point, pattern, transition, or OSTR entry.</p><dl class="inspector-grid"><div><dt>BINDING</dt><dd id="i-binding">—</dd></div><div><dt>ARTIFACT</dt><dd id="i-artifact">—</dd></div><div><dt>DIGEST</dt><dd id="i-digest">—</dd></div><div><dt>JSON POINTER</dt><dd id="i-pointer">—</dd></div><div><dt>OBSERVER FRAME</dt><dd id="i-frame">—</dd></div><div><dt>SPLIT ROLE</dt><dd id="i-split">—</dd></div><div><dt>EVIDENCE CLASS</dt><dd id="i-evidence">—</dd></div><div><dt>CLAIM CLASS</dt><dd id="i-claim">—</dd></div><div><dt>RENDERED FIELDS</dt><dd id="i-fields">—</dd></div></dl><ul class="limitations">{''.join(f'<li>{_escape(item)}</li>' for item in _string_list(read_model.get("limitations")))}</ul></aside></div>
<script type="application/json" id="read-model">{safe_model_json}</script><script>
const model=JSON.parse(document.getElementById('read-model').textContent);const bindings=new Map(model.source_bindings.map(x=>[x.source_binding_id,x]));
function inspect(id){{const b=bindings.get(id);if(!b)return;const fields={{'i-binding':b.source_binding_id,'i-artifact':b.artifact_id,'i-digest':b.canonical_sha256,'i-pointer':b.json_pointer,'i-frame':b.observer_frame_id,'i-split':b.split_role,'i-evidence':b.evidence_class,'i-claim':b.claim_classification,'i-fields':b.rendered_fields.join(', ')}};for(const [key,value] of Object.entries(fields))document.getElementById(key).textContent=value;}}
document.querySelectorAll('.inspectable').forEach(x=>x.addEventListener('click',()=>inspect(x.dataset.bindingId)));
document.querySelectorAll('button[data-instrument]').forEach(x=>x.addEventListener('click',()=>{{document.querySelectorAll('button[data-instrument]').forEach(b=>b.classList.toggle('active',b===x));document.querySelectorAll('.instrument').forEach(s=>s.hidden=s.id!==x.dataset.instrument+'-instrument');}}));
inspect(model.atlas_cells.find(x=>x.cell_state==='FAILED_CONTROL').source_binding_id);
</script></body></html>'''
    return content.replace(
        '<aside class="inspector">',
        '<aside class="inspector" aria-live="polite">',
        1,
    )


def validate_atlas_tomology_html(
    content: str,
    *,
    read_model: dict[str, Any],
    contract: dict[str, Any],
    fixture: dict[str, Any],
) -> dict[str, Any]:
    errors: list[str] = []
    read_model_validation = validate_atlas_tomology_read_model(
        read_model, contract=contract, fixture=fixture
    )
    if not read_model_validation["valid"]:
        errors.append("read_model_invalid")
    expected = render_atlas_tomology_instruments(read_model)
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
        "schema_version": "sno.neural_atlas_atlas_tomology_html_validation.v1",
        "valid": not errors,
        "errors": sorted(set(errors)),
        "browser_network_access_required": False,
        "scientific_claim_ready": False,
    }


def _validation_receipt(
    *,
    read_model: dict[str, Any],
    content: str,
    contract: dict[str, Any],
    fixture: dict[str, Any],
) -> dict[str, Any]:
    model_validation = validate_atlas_tomology_read_model(
        read_model, contract=contract, fixture=fixture
    )
    html_validation = validate_atlas_tomology_html(
        content,
        read_model=read_model,
        contract=contract,
        fixture=fixture,
    )
    return {
        "schema_version": "sno.neural_atlas_atlas_tomology_package_validation.v1",
        "created_at": read_model.get("created_at"),
        "read_model_id": read_model.get("read_model_id"),
        "read_model_validation": model_validation,
        "html_validation": html_validation,
        "valid": bool(model_validation["valid"] and html_validation["valid"]),
        "scientific_claim_ready": False,
        "authority_state": "VIEW_ONLY",
    }


def write_atlas_tomology_package(
    *,
    repo_root: Path,
    output_dir: Path,
    read_model: dict[str, Any],
    contract: dict[str, Any],
    fixture: dict[str, Any],
) -> dict[str, Any]:
    assert_path_outside_repo(output_dir, repo_root)
    if output_dir.exists():
        if not output_dir.is_dir() or any(output_dir.iterdir()):
            raise ValueError("atlas-tomology output directory must be absent or empty")
    else:
        output_dir.mkdir(parents=True)
    content = render_atlas_tomology_instruments(read_model)
    receipt = _validation_receipt(
        read_model=read_model,
        content=content,
        contract=contract,
        fixture=fixture,
    )
    if not receipt["valid"]:
        raise ValueError("refuse to write invalid atlas-tomology package")
    model_path = output_dir / "atlas_tomology_read_model.json"
    html_path = output_dir / "index.html"
    validation_path = output_dir / "validation.json"
    write_json_object(model_path, read_model)
    html_path.write_text(content)
    write_json_object(validation_path, receipt)
    manifest = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "package_id": "neural_atlas_atlas_tomology_package_v1",
        "created_at": read_model.get("created_at"),
        "read_model_id": read_model.get("read_model_id"),
        "authority_state": "VIEW_ONLY",
        "scientific_claim_ready": False,
        "raw_payloads_included": False,
        "files": [
            {"role": "read_model", "path": model_path.name, "sha256": _file_sha256(model_path)},
            {"role": "html", "path": html_path.name, "sha256": _file_sha256(html_path)},
            {"role": "validation", "path": validation_path.name, "sha256": _file_sha256(validation_path)},
        ],
    }
    write_json_object(output_dir / "manifest.json", manifest)
    return manifest


def load_atlas_tomology_package(
    *,
    report_dir: Path,
    contract: dict[str, Any],
    fixture: dict[str, Any],
) -> dict[str, Any]:
    if not report_dir.is_dir():
        raise ValueError("atlas-tomology package directory is missing")
    names = {path.name for path in report_dir.iterdir()}
    if names != set(PACKAGE_FILE_SET):
        raise ValueError("atlas-tomology package file set mismatch")
    for path in report_dir.iterdir():
        if path.is_symlink() or not path.is_file():
            raise ValueError("atlas-tomology package contains unsafe paths")
    manifest = load_json_object(report_dir / "manifest.json")
    if manifest.get("schema_version") != MANIFEST_SCHEMA_VERSION:
        raise ValueError("atlas-tomology manifest schema mismatch")
    if manifest.get("authority_state") != "VIEW_ONLY" or manifest.get(
        "scientific_claim_ready"
    ) is not False or manifest.get("raw_payloads_included") is not False:
        raise ValueError("atlas-tomology manifest claim boundary drift")
    entries = _dict_list(manifest.get("files"))
    expected_roles = {"read_model", "html", "validation"}
    roles = [str(item.get("role")) for item in entries]
    paths = [str(item.get("path")) for item in entries]
    if len(entries) != 3 or set(roles) != expected_roles or _duplicates(roles):
        raise ValueError("atlas-tomology manifest role set mismatch")
    if set(paths) != set(PACKAGE_FILE_SET) - {"manifest.json"} or _duplicates(paths):
        raise ValueError("atlas-tomology manifest path set mismatch")
    for entry in entries:
        path = report_dir / str(entry.get("path"))
        digest = entry.get("sha256")
        if not isinstance(digest, str) or not DIGEST_RE.fullmatch(digest):
            raise ValueError("atlas-tomology manifest digest invalid")
        if _file_sha256(path) != digest:
            raise ValueError(f"atlas-tomology digest mismatch: {path.name}")

    read_model = load_json_object(report_dir / "atlas_tomology_read_model.json")
    content = (report_dir / "index.html").read_text()
    receipt = load_json_object(report_dir / "validation.json")
    expected_receipt = _validation_receipt(
        read_model=read_model,
        content=content,
        contract=contract,
        fixture=fixture,
    )
    if receipt != expected_receipt or not receipt.get("valid"):
        raise ValueError("atlas-tomology validation receipt is stale or invalid")
    if manifest.get("created_at") != read_model.get("created_at") or manifest.get(
        "read_model_id"
    ) != read_model.get("read_model_id"):
        raise ValueError("atlas-tomology package identity drift")
    return read_model
