"""Descriptive diagnostics over aggregate Inkling-2-Mini module-tap vectors.

This module consumes the aggregate-only ingestion dictionary produced by
``neural_geometry.inkling2_module_tap_capture.load_inkling2_module_tap_package``
and computes deterministic, payload-free diagnostics over the stored formal-v1
vectors at the three module taps (``visit_entry``, ``post_attention``,
``post_mlp``) across the 49 visit states and the 26 opened prompt-roster
groups.

Every diagnostic is descriptive: root-mean-square differences in unnormalized
formal-v1 component units between stored aggregate vectors, computed only over
groups whose endpoint statuses are ``MEASURED_VECTOR``. Abstained and
not-applicable cells are excluded and never imputed. Nothing here is a
convergence theorem, a mechanism claim, or a causal attribution. The module
never imports ``mlx`` or ``omlx``, never loads model weights, and never
persists prompt text, hidden states, logits, or weights.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from neural_geometry import inkling2_observer as observer
from neural_geometry.artifact_io import (
    assert_path_outside_repo,
    canonical_json_sha256,
    write_json_object,
)
from neural_geometry.inkling2_model_catalog import build_inkling2_model_catalog


DIAGNOSTICS_SCHEMA_VERSION = "sno.inkling2_module_tap_diagnostics.v1"
MODULE_TAP_RUNTIME_SCHEMA_VERSION = "sno.inkling2_module_tap_runtime.v1"
VALIDATION_SCHEMA_VERSION = "sno.inkling2_module_tap_diagnostics_validation.v1"

TAP_IDS = ("visit_entry", "post_attention", "post_mlp")
VECTOR_STATUS_MEASURED = "MEASURED_VECTOR"
VECTOR_STATUS_ABSTAINED = "ABSTAINED"
SUB_BLOCK_TRANSITIONS = (
    ("visit_entry_to_post_attention", "visit_entry", "post_attention"),
    ("post_attention_to_post_mlp", "post_attention", "post_mlp"),
    ("visit_entry_to_post_mlp", "visit_entry", "post_mlp"),
)
LOOP_CORE_LAYERS = tuple(range(6, 18))
LOOP_TRANSITION_PAIRS = ((0, 1), (1, 2), (0, 2))
IDENTICAL_PRELUDE_VISIT_INDICES = (6, 18, 30)
VECTOR_DISTANCE = "root_mean_square_over_four_formal_v1_components_without_normalization"
CROSS_TAP_IDENTITY_EXCLUDED_VISITS = (17, 29, 47)
DIAGNOSTIC_ONLY = True
CLAIM_UPGRADE = False
GATE_EFFECT = "none"

COMPUTED_FROM = "module_tap_capture_package_stored_formal_v1_vectors"
SOURCE_BINDING_ID = "binding_module_tap_diagnostics"

GROUP_COUNT = 26
VISIT_STATE_COUNT = 49
LAYER_VISIT_COUNT = 48
TAP_VISIT_COUNT_PER_GROUP = 145
SUB_BLOCK_VISIT_COUNT = 48
SUB_BLOCK_TRANSITION_COUNT = 144
LOOP_PASS_LAYER_COUNT = 12
CROSS_TAP_COMPARED_VISIT_COUNT = LAYER_VISIT_COUNT - len(
    CROSS_TAP_IDENTITY_EXCLUDED_VISITS
)
ATTENTION_KINDS = ("sliding_window", "full_attention")

STATUS_MEASURED = "MEASURED"
STATUS_ABSTAIN = "ABSTAIN_NO_MEASURED_GROUP_PAIR"

IDENTICAL_PRELUDE_NOTE = (
    "Visits 6, 18, and 30 capture the identical prelude state by construction; "
    "this is an observer invariance control."
)

LIMITATIONS = [
    (
        "Module-tap diagnostics are descriptive RMS differences in "
        "unnormalized formal-v1 component units over stored aggregate vectors; "
        "they are not a convergence theorem, a mechanism claim, or a causal "
        "attribution to attention, MLP, experts, or neurons."
    ),
    (
        "Only groups with MEASURED_VECTOR at both endpoints are used; "
        "abstained and not-applicable cells are excluded and never imputed."
    ),
    (
        "The sliding-window width is 1024 tokens and the frozen prompt roster "
        "is much shorter, so sliding-window vs full-attention differences are "
        "architectural, not long-range window effects."
    ),
    (
        "The taps observe residual-stream states around module boundaries, not "
        "individual attention heads, neurons, or router weights."
    ),
    (
        "Attention-kind summary means include only visits where all three "
        "sub-block transitions have full group coverage; partial-coverage "
        "visits are reported separately and excluded from those means."
    ),
]


def _metric_names() -> list[str]:
    return list(observer.FORMAL_V1_METRIC_NAMES)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _validate_tap_package(tap_package: Any) -> list[Mapping[str, Any]]:
    if not isinstance(tap_package, Mapping):
        raise ValueError("tap_package must be a JSON object")
    if tap_package.get("valid") is not True:
        raise ValueError("tap_package must report valid is True")
    for field in ("package_id", "one_shot_run_id", "protocol_id"):
        value = tap_package.get(field)
        if not isinstance(value, str) or not value:
            raise ValueError(f"tap_package.{field} must be a non-empty string")
    payloads = tap_package.get("payloads")
    if not isinstance(payloads, Mapping):
        raise ValueError("tap_package.payloads must be a JSON object")
    rows = payloads.get("rows")
    if not isinstance(rows, list) or len(rows) != GROUP_COUNT:
        raise ValueError(
            f"tap_package.payloads.rows must contain {GROUP_COUNT} group rows"
        )
    seen_group_ids: set[str] = set()
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError("every tap row must be a JSON object")
        group_id = row.get("group_id")
        if not isinstance(group_id, str) or not group_id:
            raise ValueError("every tap row must carry a non-empty string group_id")
        if group_id in seen_group_ids:
            raise ValueError(f"duplicate group_id in tap rows: {group_id}")
        seen_group_ids.add(group_id)
        for count_field in (
            "measured_vector_count",
            "abstained_vector_count",
            "not_applicable_count",
        ):
            value = row.get(count_field)
            if value is None:
                continue
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(
                    f"tap row {group_id} field {count_field} must be a non-negative integer"
                )
        taps = row.get("taps")
        if not isinstance(taps, Mapping):
            raise ValueError(f"tap row {group_id} must contain a taps object")
        for tap_id in TAP_IDS:
            tap = taps.get(tap_id)
            if not isinstance(tap, Mapping):
                raise ValueError(f"tap row {group_id} is missing tap {tap_id}")
            if not isinstance(tap.get("vectors"), Mapping) or not isinstance(
                tap.get("vector_status"), Mapping
            ):
                raise ValueError(
                    f"tap row {group_id} tap {tap_id} must contain vectors and vector_status"
                )
    return list(rows)


def _row_status_values(row: Mapping[str, Any]) -> list[Any]:
    return [
        status
        for tap_id in TAP_IDS
        for status in row["taps"][tap_id]["vector_status"].values()
    ]


def _row_count(row: Mapping[str, Any], field: str) -> int:
    value = row.get(field)
    if isinstance(value, int) and not isinstance(value, bool):
        return int(value)
    statuses = _row_status_values(row)
    if field == "measured_vector_count":
        return sum(1 for status in statuses if status == VECTOR_STATUS_MEASURED)
    if field == "abstained_vector_count":
        return sum(
            1
            for status in statuses
            if isinstance(status, str) and status.startswith("ABSTAIN")
        )
    if field == "not_applicable_count":
        return sum(
            1 for status in statuses if status == "NOT_APPLICABLE_FINAL_READOUT"
        )
    raise ValueError(f"unknown row count field: {field}")


def _validate_catalog(catalog: Any) -> tuple[list[Mapping[str, Any]], list[Mapping[str, Any]]]:
    if not isinstance(catalog, Mapping):
        raise ValueError("catalog must be a JSON object")
    visits = catalog.get("visits")
    layers = catalog.get("layers")
    if not isinstance(visits, list) or len(visits) != VISIT_STATE_COUNT:
        raise ValueError(f"catalog must contain {VISIT_STATE_COUNT} visits")
    if not isinstance(layers, list) or len(layers) != observer.NUM_HIDDEN_LAYERS:
        raise ValueError(
            f"catalog must contain {observer.NUM_HIDDEN_LAYERS} layers"
        )
    if not all(isinstance(item, Mapping) for item in visits):
        raise ValueError("every catalog visit must be a JSON object")
    if not all(isinstance(item, Mapping) for item in layers):
        raise ValueError("every catalog layer must be a JSON object")
    layer_indices: list[int] = []
    for layer in layers:
        layer_index = layer.get("layer_index")
        if not isinstance(layer_index, int) or isinstance(layer_index, bool):
            raise ValueError("every catalog layer must carry an integer layer_index")
        if not isinstance(layer.get("attention_kind"), str):
            raise ValueError("every catalog layer must carry an attention_kind")
        layer_indices.append(layer_index)
    if sorted(layer_indices) != list(range(observer.NUM_HIDDEN_LAYERS)):
        raise ValueError(
            f"catalog layers must cover 0..{observer.NUM_HIDDEN_LAYERS - 1} exactly"
        )
    for visit in visits:
        visit_index = visit.get("visit_index")
        if not isinstance(visit_index, int) or isinstance(visit_index, bool):
            raise ValueError("every catalog visit must carry an integer visit_index")
        if visit_index < observer.FINAL_READOUT_INDEX:
            for field in ("layer_index", "loop_pass", "block", "attention_kind"):
                if field not in visit or visit[field] is None:
                    raise ValueError(
                        f"catalog visit {visit_index} is missing {field}"
                    )
    return visits, layers


def _row_status(row: Mapping[str, Any], tap_id: str, visit_index: int) -> Any:
    return row["taps"][tap_id]["vector_status"].get(str(visit_index))


def _measured_vector(
    row: Mapping[str, Any], tap_id: str, visit_index: int
) -> np.ndarray:
    vector = row["taps"][tap_id]["vectors"].get(str(visit_index))
    expected = len(observer.FORMAL_V1_METRIC_NAMES)
    if not isinstance(vector, (list, tuple)) or len(vector) != expected:
        raise ValueError(
            f"tap row {row.get('group_id')} tap {tap_id} visit {visit_index} "
            f"is MEASURED_VECTOR without a {expected}-number vector"
        )
    if not all(_is_number(component) for component in vector):
        raise ValueError(
            f"tap row {row.get('group_id')} tap {tap_id} visit {visit_index} "
            "contains a non-numeric vector component"
        )
    array = np.asarray([float(component) for component in vector], dtype=np.float64)
    if not bool(np.all(np.isfinite(array))):
        raise ValueError(
            f"tap row {row.get('group_id')} tap {tap_id} visit {visit_index} "
            "contains a non-finite vector component"
        )
    return array


def _transition_fields(
    rows: Sequence[Mapping[str, Any]],
    *,
    from_tap: str,
    from_visit: int,
    to_tap: str,
    to_visit: int,
) -> dict[str, Any]:
    metric_names = _metric_names()
    rmse_values: list[float] = []
    absolute_deltas: list[np.ndarray] = []
    for row in rows:
        if _row_status(row, from_tap, from_visit) != VECTOR_STATUS_MEASURED:
            continue
        if _row_status(row, to_tap, to_visit) != VECTOR_STATUS_MEASURED:
            continue
        from_vector = _measured_vector(row, from_tap, from_visit)
        to_vector = _measured_vector(row, to_tap, to_visit)
        delta = to_vector - from_vector
        rmse_values.append(float(np.sqrt(np.mean(delta**2))))
        absolute_deltas.append(np.abs(delta))

    usable_group_count = len(rmse_values)
    if usable_group_count > 0:
        absolute_matrix = np.vstack(absolute_deltas)
        per_metric_mean = {
            name: float(absolute_matrix[:, index].mean())
            for index, name in enumerate(metric_names)
        }
        per_metric_max = {
            name: float(absolute_matrix[:, index].max())
            for index, name in enumerate(metric_names)
        }
        mean_vector_rmse: float | None = float(np.mean(rmse_values))
        max_vector_rmse: float | None = float(np.max(rmse_values))
    else:
        per_metric_mean = {}
        per_metric_max = {}
        mean_vector_rmse = None
        max_vector_rmse = None

    identical_group_count = sum(1 for value in rmse_values if value == 0.0)
    return {
        "status": STATUS_MEASURED if usable_group_count > 0 else STATUS_ABSTAIN,
        "group_count": len(rows),
        "usable_group_count": usable_group_count,
        "excluded_group_count": len(rows) - usable_group_count,
        "group_vector_rmse": rmse_values,
        "mean_vector_rmse": mean_vector_rmse,
        "max_vector_rmse": max_vector_rmse,
        "per_metric_mean_absolute_delta": per_metric_mean,
        "per_metric_max_absolute_delta": per_metric_max,
        "identical_group_count": identical_group_count,
        "zero_delta": bool(
            usable_group_count > 0 and max_vector_rmse == 0.0
        ),
    }


def _visit_positions(visits: Sequence[Mapping[str, Any]]) -> dict[int, Mapping[str, Any]]:
    by_index: dict[int, Mapping[str, Any]] = {}
    for visit in visits:
        visit_index = visit.get("visit_index")
        if not isinstance(visit_index, int) or isinstance(visit_index, bool):
            raise ValueError("every catalog visit must carry an integer visit_index")
        if visit_index in by_index:
            raise ValueError(f"duplicate catalog visit_index: {visit_index}")
        by_index[visit_index] = visit
    if sorted(by_index) != list(range(VISIT_STATE_COUNT)):
        raise ValueError(
            f"catalog visits must cover 0..{VISIT_STATE_COUNT - 1} exactly"
        )
    return by_index


def _subblock_transitions(
    rows: Sequence[Mapping[str, Any]],
    visits_by_index: Mapping[int, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for visit_index in range(LAYER_VISIT_COUNT):
        visit = visits_by_index[visit_index]
        transitions: list[dict[str, Any]] = []
        for transition_id, from_tap, to_tap in SUB_BLOCK_TRANSITIONS:
            fields = _transition_fields(
                rows,
                from_tap=from_tap,
                from_visit=visit_index,
                to_tap=to_tap,
                to_visit=visit_index,
            )
            transitions.append(
                {
                    "transition_id": transition_id,
                    "from_tap": from_tap,
                    "to_tap": to_tap,
                    "from_visit": visit_index,
                    "to_visit": visit_index,
                    **fields,
                }
            )
        entries.append(
            {
                "visit_index": visit_index,
                "layer_index": int(visit["layer_index"]),
                "loop_pass": int(visit["loop_pass"]),
                "block": str(visit["block"]),
                "attention_kind": str(visit["attention_kind"]),
                "transitions": transitions,
            }
        )
    return entries


def _loop_pass_transitions(
    rows: Sequence[Mapping[str, Any]],
    visits_by_index: Mapping[int, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for layer_index in LOOP_CORE_LAYERS:
        visit_by_pass: dict[str, int] = {}
        for visit_index, visit in visits_by_index.items():
            if visit.get("layer_index") != layer_index:
                continue
            loop_pass = visit.get("loop_pass")
            if not isinstance(loop_pass, int) or isinstance(loop_pass, bool):
                raise ValueError(
                    f"catalog visit {visit_index} must carry an integer loop_pass"
                )
            visit_by_pass[str(loop_pass)] = int(visit_index)
        if sorted(visit_by_pass) != ["0", "1", "2"]:
            raise ValueError(
                f"catalog layer {layer_index} must have loop passes 0, 1, and 2"
            )
        taps: dict[str, list[dict[str, Any]]] = {}
        for tap_id in TAP_IDS:
            transitions: list[dict[str, Any]] = []
            for from_pass, to_pass in LOOP_TRANSITION_PAIRS:
                fields = _transition_fields(
                    rows,
                    from_tap=tap_id,
                    from_visit=visit_by_pass[str(from_pass)],
                    to_tap=tap_id,
                    to_visit=visit_by_pass[str(to_pass)],
                )
                transitions.append(
                    {
                        "from_pass": from_pass,
                        "to_pass": to_pass,
                        "from_visit": visit_by_pass[str(from_pass)],
                        "to_visit": visit_by_pass[str(to_pass)],
                        **fields,
                    }
                )
            taps[tap_id] = transitions
        entries.append(
            {
                "layer_index": layer_index,
                "visit_by_pass": visit_by_pass,
                "taps": taps,
            }
        )
    return entries


def _identical_prelude_check(
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for tap_id in TAP_IDS:
        group_max_absolute_difference: list[float] = []
        for row in rows:
            if not all(
                _row_status(row, tap_id, visit_index) == VECTOR_STATUS_MEASURED
                for visit_index in IDENTICAL_PRELUDE_VISIT_INDICES
            ):
                continue
            vectors = [
                _measured_vector(row, tap_id, visit_index)
                for visit_index in IDENTICAL_PRELUDE_VISIT_INDICES
            ]
            stacked = np.vstack(vectors)
            group_max_absolute_difference.append(
                float(np.max(np.abs(stacked - stacked[0])))
            )
        usable_group_count = len(group_max_absolute_difference)
        max_absolute_difference: float | None = (
            max(group_max_absolute_difference) if group_max_absolute_difference else None
        )
        result[tap_id] = {
            "status": (
                STATUS_MEASURED if usable_group_count > 0 else STATUS_ABSTAIN
            ),
            "visit_indices": list(IDENTICAL_PRELUDE_VISIT_INDICES),
            "group_count": usable_group_count,
            "excluded_group_count": len(rows) - usable_group_count,
            "group_max_absolute_difference": group_max_absolute_difference,
            "max_absolute_difference": max_absolute_difference,
            "identical": bool(
                usable_group_count > 0 and max_absolute_difference == 0.0
            ),
            "note": IDENTICAL_PRELUDE_NOTE,
        }
    return result


def _cross_tap_identity_check(
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    excluded = set(CROSS_TAP_IDENTITY_EXCLUDED_VISITS)
    compared_visits = [visit for visit in range(LAYER_VISIT_COUNT) if visit not in excluded]
    per_visit: list[dict[str, Any]] = []
    any_usable = False
    for visit_index in compared_visits:
        group_max_differences: list[float] = []
        for row in rows:
            if _row_status(row, "post_mlp", visit_index) != VECTOR_STATUS_MEASURED:
                continue
            if (
                _row_status(row, "visit_entry", visit_index + 1)
                != VECTOR_STATUS_MEASURED
            ):
                continue
            from_vector = _measured_vector(row, "post_mlp", visit_index)
            to_vector = _measured_vector(row, "visit_entry", visit_index + 1)
            group_max_differences.append(
                float(np.max(np.abs(to_vector - from_vector)))
            )
        usable_group_count = len(group_max_differences)
        if usable_group_count > 0:
            any_usable = True
        max_absolute_difference: float | None = (
            max(group_max_differences) if group_max_differences else None
        )
        per_visit.append(
            {
                "from_visit": visit_index,
                "to_visit": visit_index + 1,
                "usable_group_count": usable_group_count,
                "max_absolute_difference": max_absolute_difference,
                "identical": bool(
                    usable_group_count > 0 and max_absolute_difference == 0.0
                ),
            }
        )
    numeric_maxima = [
        float(item["max_absolute_difference"])
        for item in per_visit
        if item["max_absolute_difference"] is not None
    ]
    overall_max: float | None = max(numeric_maxima) if numeric_maxima else None
    return {
        "status": STATUS_MEASURED if any_usable else STATUS_ABSTAIN,
        "excluded_visit_indices": list(CROSS_TAP_IDENTITY_EXCLUDED_VISITS),
        "compared_visit_count": len(compared_visits),
        "group_count": len(rows),
        "per_visit": per_visit,
        "max_absolute_difference": overall_max,
        "identical": bool(
            any_usable
            and overall_max is not None
            and overall_max == 0.0
            and all(item["usable_group_count"] > 0 for item in per_visit)
        ),
    }


def _mean_or_none(values: Sequence[float]) -> float | None:
    if not values:
        return None
    return float(sum(values) / len(values))


def _attention_kind_summary(
    subblock_transitions: Sequence[Mapping[str, Any]],
    layers: Sequence[Mapping[str, Any]],
    visits_by_index: Mapping[int, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    summary: list[dict[str, Any]] = []
    for kind in ATTENTION_KINDS:
        layer_indices = sorted(
            int(layer["layer_index"])
            for layer in layers
            if layer.get("attention_kind") == kind
        )
        visit_indices = [
            visit_index
            for visit_index in range(LAYER_VISIT_COUNT)
            if visits_by_index[visit_index].get("attention_kind") == kind
        ]
        visit_set = set(visit_indices)
        by_transition: dict[str, list[float]] = {
            transition_id: [] for transition_id, _from, _to in SUB_BLOCK_TRANSITIONS
        }
        full_coverage_visit_indices: list[int] = []
        partial_coverage_visit_indices: list[int] = []
        for entry in subblock_transitions:
            visit_index = int(entry["visit_index"])
            if visit_index not in visit_set:
                continue
            transitions = entry["transitions"]
            full_coverage = all(
                transition["status"] == STATUS_MEASURED
                and transition["usable_group_count"] == transition["group_count"]
                for transition in transitions
            )
            if full_coverage:
                full_coverage_visit_indices.append(visit_index)
                for transition in transitions:
                    by_transition[str(transition["transition_id"])].append(
                        float(transition["mean_vector_rmse"])
                    )
            else:
                partial_coverage_visit_indices.append(visit_index)
        summary.append(
            {
                "attention_kind": kind,
                "layer_indices": layer_indices,
                "visit_indices": visit_indices,
                "visit_count": len(visit_indices),
                "full_coverage_visit_indices": full_coverage_visit_indices,
                "full_coverage_visit_count": len(full_coverage_visit_indices),
                "partial_coverage_visit_indices": partial_coverage_visit_indices,
                "attention_transition_mean_rmse": _mean_or_none(
                    by_transition["visit_entry_to_post_attention"]
                ),
                "mlp_transition_mean_rmse": _mean_or_none(
                    by_transition["post_attention_to_post_mlp"]
                ),
                "whole_layer_transition_mean_rmse": _mean_or_none(
                    by_transition["visit_entry_to_post_mlp"]
                ),
            }
        )
    return summary


def build_module_tap_diagnostics(
    *,
    tap_package: dict[str, Any],
    catalog: dict[str, Any],
) -> dict[str, Any]:
    """Build deterministic module-tap diagnostics from an ingestion dict."""
    raw_rows = _validate_tap_package(tap_package)
    visits, layers = _validate_catalog(catalog)
    visits_by_index = _visit_positions(visits)
    rows = sorted(raw_rows, key=lambda row: str(row["group_id"]))

    subblock_transitions = _subblock_transitions(rows, visits_by_index)
    loop_pass_transitions = _loop_pass_transitions(rows, visits_by_index)
    identical_prelude_check = _identical_prelude_check(rows)
    cross_tap_identity_check = _cross_tap_identity_check(rows)
    attention_kind_summary = _attention_kind_summary(
        subblock_transitions, layers, visits_by_index
    )

    counts = {
        "tap_count": len(TAP_IDS),
        "group_count": len(rows),
        "visit_state_count": len(visits),
        "tap_visit_count_per_group": TAP_VISIT_COUNT_PER_GROUP,
        "measured_vector_count": sum(
            _row_count(row, "measured_vector_count") for row in rows
        ),
        "abstained_vector_count": sum(
            _row_count(row, "abstained_vector_count") for row in rows
        ),
        "not_applicable_count": sum(
            _row_count(row, "not_applicable_count") for row in rows
        ),
        "subblock_visit_count": len(subblock_transitions),
        "subblock_transition_count": sum(
            len(entry["transitions"]) for entry in subblock_transitions
        ),
        "loop_pass_layer_count": len(loop_pass_transitions),
        "identical_prelude_identical_by_tap": {
            tap_id: bool(identical_prelude_check[tap_id]["identical"])
            for tap_id in TAP_IDS
        },
        "cross_tap_identity_identical": bool(cross_tap_identity_check["identical"]),
    }

    return {
        "schema_version": DIAGNOSTICS_SCHEMA_VERSION,
        "diagnostic_only": DIAGNOSTIC_ONLY,
        "claim_upgrade": CLAIM_UPGRADE,
        "gate_effect": GATE_EFFECT,
        "computed_from": COMPUTED_FROM,
        "metric_names": _metric_names(),
        "vector_distance": VECTOR_DISTANCE,
        "source_package_id": tap_package.get("package_id"),
        "source_one_shot_run_id": tap_package.get("one_shot_run_id"),
        "source_protocol_id": tap_package.get("protocol_id"),
        "source_binding_id": SOURCE_BINDING_ID,
        "group_count": len(rows),
        "visit_state_count": len(visits),
        "tap_ids": list(TAP_IDS),
        "tap_visit_count_per_group": TAP_VISIT_COUNT_PER_GROUP,
        "subblock_transitions": subblock_transitions,
        "loop_pass_transitions": loop_pass_transitions,
        "identical_prelude_check": identical_prelude_check,
        "cross_tap_identity_check": cross_tap_identity_check,
        "attention_kind_summary": attention_kind_summary,
        "counts": counts,
        "limitations": list(LIMITATIONS),
    }


def _non_finite_paths(value: Any, path: str = "$") -> list[str]:
    found: list[str] = []
    if isinstance(value, bool):
        return found
    if isinstance(value, float):
        if not math.isfinite(value):
            found.append(path)
    elif isinstance(value, Mapping):
        for key in sorted(value, key=str):
            found.extend(_non_finite_paths(value[key], f"{path}.{key}"))
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            found.extend(_non_finite_paths(item, f"{path}[{index}]"))
    return found


def _required_transition_field_errors(
    transition: Any, label: str, metric_names: Sequence[str]
) -> list[str]:
    errors: list[str] = []
    if not isinstance(transition, Mapping):
        return [f"{label}:not_object"]
    for field in (
        "status",
        "group_count",
        "usable_group_count",
        "excluded_group_count",
        "group_vector_rmse",
        "mean_vector_rmse",
        "max_vector_rmse",
        "per_metric_mean_absolute_delta",
        "per_metric_max_absolute_delta",
        "identical_group_count",
        "zero_delta",
    ):
        if field not in transition:
            errors.append(f"{label}:missing_{field}")
    status = transition.get("status")
    if status not in (STATUS_MEASURED, STATUS_ABSTAIN):
        errors.append(f"{label}:invalid_status")
    usable = transition.get("usable_group_count")
    excluded = transition.get("excluded_group_count")
    group_count = transition.get("group_count")
    if (
        isinstance(usable, int)
        and not isinstance(usable, bool)
        and isinstance(excluded, int)
        and not isinstance(excluded, bool)
        and isinstance(group_count, int)
        and not isinstance(group_count, bool)
    ):
        if usable + excluded != group_count or group_count != GROUP_COUNT:
            errors.append(f"{label}:group_count_mismatch")
    else:
        errors.append(f"{label}:invalid_group_counts")
    rmse_values = transition.get("group_vector_rmse")
    if not isinstance(rmse_values, list):
        errors.append(f"{label}:invalid_group_vector_rmse")
    elif isinstance(usable, int) and len(rmse_values) != usable:
        errors.append(f"{label}:group_vector_rmse_length_mismatch")
    for key in (
        "per_metric_mean_absolute_delta",
        "per_metric_max_absolute_delta",
    ):
        values = transition.get(key)
        if not isinstance(values, Mapping):
            errors.append(f"{label}:invalid_{key}")
            continue
        if usable:
            if set(values) != set(metric_names):
                errors.append(f"{label}:{key}_metric_mismatch")
        elif values:
            errors.append(f"{label}:{key}_must_be_empty_when_no_usable_group")
    if transition.get("zero_delta") is not (
        isinstance(usable, int)
        and usable > 0
        and transition.get("max_vector_rmse") == 0.0
    ):
        errors.append(f"{label}:zero_delta_inconsistent")
    return errors


def validate_module_tap_diagnostics(
    diagnostics: dict[str, Any],
    *,
    tap_package: dict[str, Any],
    catalog: dict[str, Any],
) -> dict[str, Any]:
    """Validate diagnostics structure, finiteness, and exact regeneration."""
    errors: list[str] = []
    metric_names = _metric_names()

    if not isinstance(diagnostics, Mapping):
        errors.append("diagnostics_not_object")
        return {
            "schema_version": VALIDATION_SCHEMA_VERSION,
            "valid": False,
            "errors": sorted(set(errors)),
            "subblock_visit_count": SUB_BLOCK_VISIT_COUNT,
            "loop_pass_layer_count": LOOP_PASS_LAYER_COUNT,
            "claim_upgrade": CLAIM_UPGRADE,
            "diagnostic_only": DIAGNOSTIC_ONLY,
        }

    expected_top_level = {
        "schema_version": DIAGNOSTICS_SCHEMA_VERSION,
        "diagnostic_only": DIAGNOSTIC_ONLY,
        "claim_upgrade": CLAIM_UPGRADE,
        "gate_effect": GATE_EFFECT,
        "computed_from": COMPUTED_FROM,
        "vector_distance": VECTOR_DISTANCE,
        "source_binding_id": SOURCE_BINDING_ID,
        "group_count": GROUP_COUNT,
        "visit_state_count": VISIT_STATE_COUNT,
        "tap_visit_count_per_group": TAP_VISIT_COUNT_PER_GROUP,
    }
    for field, expected in expected_top_level.items():
        actual = diagnostics.get(field)
        if type(actual) is not type(expected) or actual != expected:
            errors.append(f"invalid_field:{field}")
    if diagnostics.get("metric_names") != metric_names:
        errors.append("metric_names_mismatch")
    if diagnostics.get("tap_ids") != list(TAP_IDS):
        errors.append("tap_ids_mismatch")
    for field, package_field in (
        ("source_package_id", "package_id"),
        ("source_one_shot_run_id", "one_shot_run_id"),
        ("source_protocol_id", "protocol_id"),
    ):
        if diagnostics.get(field) != (
            tap_package.get(package_field) if isinstance(tap_package, Mapping) else None
        ):
            errors.append(f"source_binding_mismatch:{field}")

    # Sub-block transitions.
    subblock = diagnostics.get("subblock_transitions")
    if not isinstance(subblock, list) or len(subblock) != SUB_BLOCK_VISIT_COUNT:
        errors.append("invalid_subblock_transitions")
    else:
        for visit_index, entry in enumerate(subblock):
            label = f"subblock:{visit_index}"
            if not isinstance(entry, Mapping):
                errors.append(f"{label}:not_object")
                continue
            if entry.get("visit_index") != visit_index:
                errors.append(f"{label}:visit_index_mismatch")
            transitions = entry.get("transitions")
            if not isinstance(transitions, list) or len(transitions) != len(
                SUB_BLOCK_TRANSITIONS
            ):
                errors.append(f"{label}:transition_count_mismatch")
                continue
            for position, (transition_id, from_tap, to_tap) in enumerate(
                SUB_BLOCK_TRANSITIONS
            ):
                transition = transitions[position]
                tlabel = f"{label}:{transition_id}"
                if not isinstance(transition, Mapping):
                    errors.append(f"{tlabel}:not_object")
                    continue
                expected_fields = {
                    "transition_id": transition_id,
                    "from_tap": from_tap,
                    "to_tap": to_tap,
                    "from_visit": visit_index,
                    "to_visit": visit_index,
                }
                for field, expected in expected_fields.items():
                    if transition.get(field) != expected:
                        errors.append(f"{tlabel}:{field}_mismatch")
                errors.extend(
                    _required_transition_field_errors(
                        transition, tlabel, metric_names
                    )
                )

    # Loop-pass transitions.
    loop_entries = diagnostics.get("loop_pass_transitions")
    if not isinstance(loop_entries, list) or len(loop_entries) != LOOP_PASS_LAYER_COUNT:
        errors.append("invalid_loop_pass_transitions")
    else:
        for offset, entry in enumerate(loop_entries):
            layer_index = LOOP_CORE_LAYERS[offset]
            label = f"loop_pass:{layer_index}"
            if not isinstance(entry, Mapping):
                errors.append(f"{label}:not_object")
                continue
            if entry.get("layer_index") != layer_index:
                errors.append(f"{label}:layer_index_mismatch")
            visit_by_pass = entry.get("visit_by_pass")
            if not isinstance(visit_by_pass, Mapping) or sorted(visit_by_pass) != [
                "0",
                "1",
                "2",
            ]:
                errors.append(f"{label}:visit_by_pass_mismatch")
                continue
            taps = entry.get("taps")
            if not isinstance(taps, Mapping) or set(taps) != set(TAP_IDS):
                errors.append(f"{label}:taps_mismatch")
                continue
            for tap_id in TAP_IDS:
                transitions = taps.get(tap_id)
                if not isinstance(transitions, list) or len(transitions) != len(
                    LOOP_TRANSITION_PAIRS
                ):
                    errors.append(f"{label}:{tap_id}:transition_count_mismatch")
                    continue
                for position, (from_pass, to_pass) in enumerate(LOOP_TRANSITION_PAIRS):
                    transition = transitions[position]
                    tlabel = f"{label}:{tap_id}:{from_pass}->{to_pass}"
                    if not isinstance(transition, Mapping):
                        errors.append(f"{tlabel}:not_object")
                        continue
                    if (
                        transition.get("from_pass") != from_pass
                        or transition.get("to_pass") != to_pass
                        or transition.get("from_visit")
                        != visit_by_pass.get(str(from_pass))
                        or transition.get("to_visit")
                        != visit_by_pass.get(str(to_pass))
                    ):
                        errors.append(f"{tlabel}:visit_mapping_mismatch")
                    errors.extend(
                        _required_transition_field_errors(
                            transition, tlabel, metric_names
                        )
                    )

    # Identical-prelude check.
    prelude = diagnostics.get("identical_prelude_check")
    if not isinstance(prelude, Mapping) or set(prelude) != set(TAP_IDS):
        errors.append("invalid_identical_prelude_check")
    else:
        for tap_id in TAP_IDS:
            entry = prelude[tap_id]
            label = f"identical_prelude:{tap_id}"
            if not isinstance(entry, Mapping):
                errors.append(f"{label}:not_object")
                continue
            for field in (
                "status",
                "visit_indices",
                "group_count",
                "excluded_group_count",
                "group_max_absolute_difference",
                "max_absolute_difference",
                "identical",
                "note",
            ):
                if field not in entry:
                    errors.append(f"{label}:missing_{field}")
            if entry.get("status") not in (STATUS_MEASURED, STATUS_ABSTAIN):
                errors.append(f"{label}:invalid_status")
            if entry.get("visit_indices") != list(IDENTICAL_PRELUDE_VISIT_INDICES):
                errors.append(f"{label}:visit_indices_mismatch")
            if entry.get("note") != IDENTICAL_PRELUDE_NOTE:
                errors.append(f"{label}:note_mismatch")
            group_count = entry.get("group_count")
            excluded = entry.get("excluded_group_count")
            if (
                not isinstance(group_count, int)
                or isinstance(group_count, bool)
                or not isinstance(excluded, int)
                or isinstance(excluded, bool)
                or group_count + excluded != GROUP_COUNT
            ):
                errors.append(f"{label}:group_count_mismatch")
            values = entry.get("group_max_absolute_difference")
            if not isinstance(values, list) or len(values) != group_count:
                errors.append(f"{label}:group_values_length_mismatch")
            max_difference = entry.get("max_absolute_difference")
            expected_max = max(values) if isinstance(values, list) and values else None
            if max_difference != expected_max:
                errors.append(f"{label}:max_absolute_difference_mismatch")
            if entry.get("identical") is not (
                bool(values) and max_difference == 0.0
            ):
                errors.append(f"{label}:identical_inconsistent")

    # Cross-tap identity check.
    cross = diagnostics.get("cross_tap_identity_check")
    if not isinstance(cross, Mapping):
        errors.append("invalid_cross_tap_identity_check")
    else:
        for field in (
            "status",
            "excluded_visit_indices",
            "compared_visit_count",
            "group_count",
            "per_visit",
            "max_absolute_difference",
            "identical",
        ):
            if field not in cross:
                errors.append(f"cross_tap_identity:missing_{field}")
        if cross.get("status") not in (STATUS_MEASURED, STATUS_ABSTAIN):
            errors.append("cross_tap_identity:invalid_status")
        if cross.get("excluded_visit_indices") != list(
            CROSS_TAP_IDENTITY_EXCLUDED_VISITS
        ):
            errors.append("cross_tap_identity:excluded_visit_indices_mismatch")
        if cross.get("compared_visit_count") != CROSS_TAP_COMPARED_VISIT_COUNT:
            errors.append("cross_tap_identity:compared_visit_count_mismatch")
        if cross.get("group_count") != GROUP_COUNT:
            errors.append("cross_tap_identity:group_count_mismatch")
        per_visit = cross.get("per_visit")
        if (
            not isinstance(per_visit, list)
            or len(per_visit) != CROSS_TAP_COMPARED_VISIT_COUNT
        ):
            errors.append("cross_tap_identity:per_visit_mismatch")
        else:
            excluded = set(CROSS_TAP_IDENTITY_EXCLUDED_VISITS)
            expected_visits = [
                visit for visit in range(LAYER_VISIT_COUNT) if visit not in excluded
            ]
            for position, (item, visit_index) in enumerate(
                zip(per_visit, expected_visits)
            ):
                label = f"cross_tap_identity:{position}"
                if not isinstance(item, Mapping):
                    errors.append(f"{label}:not_object")
                    continue
                if (
                    item.get("from_visit") != visit_index
                    or item.get("to_visit") != visit_index + 1
                ):
                    errors.append(f"{label}:visit_mismatch")
                for field in (
                    "usable_group_count",
                    "max_absolute_difference",
                    "identical",
                ):
                    if field not in item:
                        errors.append(f"{label}:missing_{field}")
                usable = item.get("usable_group_count")
                max_difference = item.get("max_absolute_difference")
                if item.get("identical") is not (
                    isinstance(usable, int)
                    and not isinstance(usable, bool)
                    and usable > 0
                    and max_difference == 0.0
                ):
                    errors.append(f"{label}:identical_inconsistent")

    # Attention-kind summary.
    attention = diagnostics.get("attention_kind_summary")
    if not isinstance(attention, list) or len(attention) != len(ATTENTION_KINDS):
        errors.append("invalid_attention_kind_summary")
    else:
        for position, kind in enumerate(ATTENTION_KINDS):
            entry = attention[position]
            label = f"attention_kind_summary:{kind}"
            if not isinstance(entry, Mapping):
                errors.append(f"{label}:not_object")
                continue
            if entry.get("attention_kind") != kind:
                errors.append(f"{label}:attention_kind_mismatch")
            for field in (
                "attention_kind",
                "layer_indices",
                "visit_indices",
                "visit_count",
                "full_coverage_visit_indices",
                "full_coverage_visit_count",
                "partial_coverage_visit_indices",
                "attention_transition_mean_rmse",
                "mlp_transition_mean_rmse",
                "whole_layer_transition_mean_rmse",
            ):
                if field not in entry:
                    errors.append(f"{label}:missing_{field}")
            visit_indices = entry.get("visit_indices")
            if not isinstance(visit_indices, list) or entry.get(
                "visit_count"
            ) != len(visit_indices):
                errors.append(f"{label}:visit_count_mismatch")

    # Counts.
    counts = diagnostics.get("counts")
    if not isinstance(counts, Mapping):
        errors.append("invalid_counts")
    else:
        for field, expected in (
            ("tap_count", len(TAP_IDS)),
            ("group_count", GROUP_COUNT),
            ("visit_state_count", VISIT_STATE_COUNT),
            ("tap_visit_count_per_group", TAP_VISIT_COUNT_PER_GROUP),
            ("subblock_visit_count", SUB_BLOCK_VISIT_COUNT),
            ("subblock_transition_count", SUB_BLOCK_TRANSITION_COUNT),
            ("loop_pass_layer_count", LOOP_PASS_LAYER_COUNT),
        ):
            if counts.get(field) != expected:
                errors.append(f"counts_mismatch:{field}")
        for field in (
            "measured_vector_count",
            "abstained_vector_count",
            "not_applicable_count",
            "identical_prelude_identical_by_tap",
            "cross_tap_identity_identical",
        ):
            if field not in counts:
                errors.append(f"counts_missing:{field}")
        prelude_by_tap = counts.get("identical_prelude_identical_by_tap")
        if not isinstance(prelude_by_tap, Mapping) or set(prelude_by_tap) != set(
            TAP_IDS
        ):
            errors.append("counts_invalid_identical_prelude_identical_by_tap")
        if not isinstance(counts.get("cross_tap_identity_identical"), bool):
            errors.append("counts_invalid_cross_tap_identity_identical")

    # Limitations.
    limitations = diagnostics.get("limitations")
    if not isinstance(limitations, list):
        errors.append("invalid_limitations")
    else:
        for limitation in LIMITATIONS:
            if limitation not in limitations:
                errors.append("missing_limitation")

    # Finiteness.
    for path in _non_finite_paths(diagnostics):
        errors.append(f"non_finite_value:{path}")

    # Exact regeneration.
    try:
        regenerated = build_module_tap_diagnostics(
            tap_package=tap_package, catalog=catalog
        )
    except Exception as exc:  # noqa: BLE001 - validation must report, not raise
        errors.append(f"regeneration_failed:{type(exc).__name__}")
    else:
        try:
            observed_digest = canonical_json_sha256(dict(diagnostics))
        except (TypeError, ValueError):
            errors.append("diagnostics_not_json_serializable")
        else:
            if observed_digest != canonical_json_sha256(regenerated):
                errors.append("diagnostics_canonical_digest_mismatch")

    return {
        "schema_version": VALIDATION_SCHEMA_VERSION,
        "valid": not errors,
        "errors": sorted(set(errors)),
        "subblock_visit_count": SUB_BLOCK_VISIT_COUNT,
        "loop_pass_layer_count": LOOP_PASS_LAYER_COUNT,
        "claim_upgrade": CLAIM_UPGRADE,
        "diagnostic_only": DIAGNOSTIC_ONLY,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Build and validate descriptive Inkling-2-Mini module-tap "
            "diagnostics from an existing aggregate-only tap capture package "
            "without loading a model or MLX."
        )
    )
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--package-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    repo_root = Path(args.repo_root).expanduser().resolve()
    package_dir = Path(args.package_dir).expanduser().resolve()

    import importlib

    inkling2_module_tap_capture = importlib.import_module(
        "neural_geometry.inkling2_module_tap_capture"
    )

    tap_package = inkling2_module_tap_capture.load_inkling2_module_tap_package(
        package_dir=package_dir,
        repo_root=repo_root,
    )
    catalog = build_inkling2_model_catalog()
    diagnostics = build_module_tap_diagnostics(
        tap_package=tap_package,
        catalog=catalog,
    )
    validation = validate_module_tap_diagnostics(
        diagnostics,
        tap_package=tap_package,
        catalog=catalog,
    )
    if not validation["valid"]:
        raise RuntimeError(
            "module tap diagnostics failed validation: "
            + ", ".join(validation["errors"])
        )

    if args.output is not None:
        output_path = Path(args.output).expanduser().resolve()
        assert_path_outside_repo(output_path, repo_root)
        write_json_object(output_path, diagnostics)
    else:
        print(json.dumps(diagnostics, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
