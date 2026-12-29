"""Descriptive diagnostics over aggregate Inkling-2-Mini module-tap and MoE routing vectors (v2).

This module consumes the aggregate-only ingestion dictionary produced by
``neural_geometry.inkling2_module_tap_capture_v2.load_inkling2_module_tap_package_v2``
and computes deterministic, payload-free diagnostics over the stored formal-v1
state vectors at the three module taps (``visit_entry``, ``post_attention``,
``post_mlp``) across the 49 visit states, plus descriptive summaries over the
final-token top-8-of-128 MoE routing aggregates at visits ``0..47``.

Every diagnostic is descriptive: root-mean-square differences in unnormalized
formal-v1 component units between stored aggregate vectors, computed only over
groups whose endpoint statuses are ``MEASURED_VECTOR``. Abstained and
not-applicable cells are excluded and never imputed. Routing aggregates are
combined across groups by summing selection counts and taking
selection-count-weighted router-weight means; no per-token routing trace exists.
Nothing here is a convergence theorem, a mechanism claim, or a causal
attribution. The module never imports ``mlx`` or ``omlx``, never loads model
weights, and never persists prompt text, hidden states, logits, or weights.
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
from neural_geometry.inkling2_model_catalog import (
    build_inkling2_model_catalog,
    validate_inkling2_model_catalog,
)


DIAGNOSTICS_SCHEMA_VERSION = "sno.inkling2_module_tap_diagnostics.v2"
VALIDATION_SCHEMA_VERSION = "sno.inkling2_module_tap_diagnostics_validation.v2"
ROUTING_DIAGNOSTICS_SCHEMA_VERSION = "sno.inkling2_moe_routing_diagnostics.v1"

STATE_TAP_IDS = ("visit_entry", "post_attention", "post_mlp")
ROUTING_TAP_ID = "moe_routing"
TAP_IDS = ("visit_entry", "post_attention", "post_mlp", "moe_routing")
VECTOR_STATUS_MEASURED = "MEASURED_VECTOR"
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
SLIDING_WINDOW_SIZE = 1024
DIAGNOSTIC_ONLY = True
CLAIM_UPGRADE = False
GATE_EFFECT = "none"

STATUS_MEASURED = "MEASURED"
STATUS_ABSTAIN = "ABSTAIN_NO_MEASURED_GROUP_PAIR"

COMPUTED_FROM = (
    "module_tap_capture_v2_package_stored_formal_v1_vectors_and_routing_"
    "aggregates"
)
SOURCE_BINDING_ID = "binding_module_tap_diagnostics_v2"

VISIT_STATE_COUNT = 49
LAYER_VISIT_COUNT = 48
TAP_VISIT_COUNT_PER_GROUP = 193
STATE_TAP_VISIT_COUNT_PER_GROUP = 145
ROUTING_VISIT_COUNT_PER_GROUP = 48
NOT_APPLICABLE_PER_GROUP = 2
SUB_BLOCK_VISIT_COUNT = 48
SUB_BLOCK_TRANSITION_COUNT = 144
LOOP_PASS_LAYER_COUNT = 12
CROSS_TAP_COMPARED_VISIT_COUNT = LAYER_VISIT_COUNT - len(
    CROSS_TAP_IDENTITY_EXCLUDED_VISITS
)
ATTENTION_KINDS = ("sliding_window", "full_attention")
ROUTING_TOP_K = 8
ROUTING_NUM_EXPERTS = 128
ROUTING_VISIT_COUNT = 48
ROUTING_TOP_EXPERTS_COUNT = 10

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
        "Attention-kind summary means include only visits where all three "
        "sub-block transitions have full group coverage; partial-coverage "
        "visits are reported separately and excluded from those means."
    ),
    (
        "The long-context prompt family exceeds the 1024-token sliding window, "
        "but sliding-window vs full-attention differences remain descriptive "
        "and do not establish a mechanism."
    ),
    (
        "The taps observe residual-stream states and final-token routing "
        "aggregates at module boundaries, not individual attention heads, "
        "neurons, or full router weights."
    ),
]

ROUTING_LIMITATIONS = [
    (
        "MoE routing aggregates describe only the final non-padding token's "
        "top-8-of-128 selection per layer visit; no per-token routing trace "
        "is persisted."
    ),
    (
        "Routing aggregates are descriptive under the frozen long-context "
        "prompt family and are not an expert-mechanism claim."
    ),
]


def _metric_names() -> list[str]:
    return list(observer.FORMAL_V1_METRIC_NAMES)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: Any) -> bool:
    return _is_number(value) and math.isfinite(float(value))


def _is_non_empty_string(value: Any) -> bool:
    return isinstance(value, str) and bool(value)


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------


def _validate_tap_package(tap_package: Any) -> list[Mapping[str, Any]]:
    if not isinstance(tap_package, Mapping):
        raise ValueError("tap_package must be a JSON object")
    if tap_package.get("valid") is not True:
        raise ValueError("tap_package must report valid is True")
    for field in ("package_id", "one_shot_run_id", "protocol_id"):
        value = tap_package.get(field)
        if not _is_non_empty_string(value):
            raise ValueError(f"tap_package.{field} must be a non-empty string")
    payloads = tap_package.get("payloads")
    if not isinstance(payloads, Mapping):
        raise ValueError("tap_package.payloads must be a JSON object")
    rows = payloads.get("rows")
    if not isinstance(rows, list) or not rows:
        raise ValueError(
            "tap_package.payloads.rows must be a non-empty list of group rows"
        )
    seen_group_ids: set[str] = set()
    expected_visit_keys = {
        str(visit) for visit in range(VISIT_STATE_COUNT)
    }
    expected_routing_keys = {
        str(visit) for visit in range(ROUTING_VISIT_COUNT_PER_GROUP)
    }
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError("every tap row must be a JSON object")
        group_id = row.get("group_id")
        if not _is_non_empty_string(group_id):
            raise ValueError("every tap row must carry a non-empty string group_id")
        if group_id in seen_group_ids:
            raise ValueError(f"duplicate group_id in tap rows: {group_id}")
        seen_group_ids.add(str(group_id))
        for field in ("prompt_set_id", "role", "family_component_id"):
            if not _is_non_empty_string(row.get(field)):
                raise ValueError(f"tap row {group_id} field {field} must be a non-empty string")
        if not isinstance(row.get("is_negative_control"), bool):
            raise ValueError(f"tap row {group_id} is_negative_control must be bool")
        prompt_count = row.get("prompt_count")
        if not _is_int(prompt_count) or prompt_count < 1:
            raise ValueError(
                f"tap row {group_id} prompt_count must be a positive integer"
            )
        token_counts = row.get("prompt_token_counts")
        if (
            not isinstance(token_counts, list)
            or len(token_counts) != prompt_count
            or not all(
                _is_int(value) and value > 0 for value in token_counts
            )
        ):
            raise ValueError(
                f"tap row {group_id} prompt_token_counts must contain one "
                "positive integer per prompt"
            )
        active_token_count = row.get("active_token_count")
        min_token_count = row.get("min_prompt_token_count")
        max_token_count = row.get("max_prompt_token_count")
        if (
            not _is_int(active_token_count)
            or active_token_count != sum(int(v) for v in token_counts)
            or not _is_int(min_token_count)
            or min_token_count != min(int(v) for v in token_counts)
            or not _is_int(max_token_count)
            or max_token_count != max(int(v) for v in token_counts)
        ):
            raise ValueError(
                f"tap row {group_id} prompt token count summary drifted"
            )
        for count_field in (
            "measured_vector_count",
            "abstained_vector_count",
            "not_applicable_count",
        ):
            value = row.get(count_field)
            if value is None:
                continue
            if not _is_int(value) or value < 0:
                raise ValueError(
                    f"tap row {group_id} field {count_field} must be a "
                    "non-negative integer"
                )
        taps = row.get("taps")
        if not isinstance(taps, Mapping):
            raise ValueError(f"tap row {group_id} must contain a taps object")
        if set(taps) != set(STATE_TAP_IDS):
            raise ValueError(
                f"tap row {group_id} taps must be exactly "
                f"{list(STATE_TAP_IDS)}"
            )
        for tap_id in STATE_TAP_IDS:
            tap = taps.get(tap_id)
            if not isinstance(tap, Mapping):
                raise ValueError(f"tap row {group_id} is missing tap {tap_id}")
            vectors = tap.get("vectors")
            statuses = tap.get("vector_status")
            if not isinstance(vectors, Mapping) or not isinstance(
                statuses, Mapping
            ):
                raise ValueError(
                    f"tap row {group_id} tap {tap_id} must contain vectors "
                    "and vector_status"
                )
            if set(statuses) != expected_visit_keys:
                raise ValueError(
                    f"tap row {group_id} tap {tap_id} vector_status must "
                    f"cover visits 0..{VISIT_STATE_COUNT - 1}"
                )
            if not expected_visit_keys.issubset(set(vectors)):
                raise ValueError(
                    f"tap row {group_id} tap {tap_id} vectors must cover "
                    f"visits 0..{VISIT_STATE_COUNT - 1}"
                )
        routing = row.get("moe_routing")
        if not isinstance(routing, Mapping):
            raise ValueError(
                f"tap row {group_id} must contain a moe_routing object"
            )
        per_visit = routing.get("per_visit")
        if (
            not isinstance(per_visit, Mapping)
            or set(per_visit) != expected_routing_keys
        ):
            raise ValueError(
                f"tap row {group_id} moe_routing.per_visit must cover visits "
                f"0..{ROUTING_VISIT_COUNT_PER_GROUP - 1}"
            )
    return list(rows)


def _row_status_values(row: Mapping[str, Any]) -> list[Any]:
    return [
        status
        for tap_id in STATE_TAP_IDS
        for status in row["taps"][tap_id]["vector_status"].values()
    ]


def _row_count(row: Mapping[str, Any], field: str) -> int:
    value = row.get(field)
    if _is_int(value):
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


def _validate_catalog(
    catalog: Any,
) -> tuple[list[Mapping[str, Any]], list[Mapping[str, Any]]]:
    if not isinstance(catalog, Mapping):
        raise ValueError("catalog must be a JSON object")
    report = validate_inkling2_model_catalog(catalog)
    if report.get("valid") is not True:
        raise ValueError(
            "catalog failed validation: "
            + ", ".join(str(error) for error in report.get("errors", []))
        )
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
        if not _is_int(layer_index):
            raise ValueError("every catalog layer must carry an integer layer_index")
        if not isinstance(layer.get("attention_kind"), str):
            raise ValueError("every catalog layer must carry an attention_kind")
        layer_indices.append(int(layer_index))
    if sorted(layer_indices) != list(range(observer.NUM_HIDDEN_LAYERS)):
        raise ValueError(
            f"catalog layers must cover 0..{observer.NUM_HIDDEN_LAYERS - 1} "
            "exactly"
        )
    for visit in visits:
        visit_index = visit.get("visit_index")
        if not _is_int(visit_index):
            raise ValueError("every catalog visit must carry an integer visit_index")
        if visit_index < observer.FINAL_READOUT_INDEX:
            for field in ("layer_index", "loop_pass", "block", "attention_kind"):
                if field not in visit or visit[field] is None:
                    raise ValueError(
                        f"catalog visit {visit_index} is missing {field}"
                    )
    return visits, layers


def _visit_positions(
    visits: Sequence[Mapping[str, Any]],
) -> dict[int, Mapping[str, Any]]:
    by_index: dict[int, Mapping[str, Any]] = {}
    for visit in visits:
        visit_index = visit.get("visit_index")
        if not _is_int(visit_index):
            raise ValueError("every catalog visit must carry an integer visit_index")
        if visit_index in by_index:
            raise ValueError(f"duplicate catalog visit_index: {visit_index}")
        by_index[int(visit_index)] = visit
    if sorted(by_index) != list(range(VISIT_STATE_COUNT)):
        raise ValueError(
            f"catalog visits must cover 0..{VISIT_STATE_COUNT - 1} exactly"
        )
    return by_index


# ---------------------------------------------------------------------------
# Vector access and transition statistics
# ---------------------------------------------------------------------------


def _row_status(row: Mapping[str, Any], tap_id: str, visit_index: int) -> Any:
    return row["taps"][tap_id]["vector_status"].get(str(visit_index))


def _measured_vector(
    row: Mapping[str, Any], tap_id: str, visit_index: int
) -> np.ndarray:
    vectors = row["taps"][tap_id]["vectors"]
    if str(visit_index) not in vectors:
        raise ValueError(
            f"tap row {row.get('group_id')} tap {tap_id} visit {visit_index} "
            "is MEASURED_VECTOR without a stored vector"
        )
    vector = vectors[str(visit_index)]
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
        "zero_delta": bool(usable_group_count > 0 and max_vector_rmse == 0.0),
    }


# ---------------------------------------------------------------------------
# Section builders
# ---------------------------------------------------------------------------


def _context_length_summary(
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    per_group: list[dict[str, Any]] = []
    all_counts: list[int] = []
    for row in rows:
        token_counts = [int(value) for value in row["prompt_token_counts"]]
        all_counts.extend(token_counts)
        per_group.append(
            {
                "group_id": str(row["group_id"]),
                "prompt_set_id": str(row.get("prompt_set_id", row["group_id"])),
                "prompt_count": len(token_counts),
                "min_prompt_token_count": int(min(token_counts)),
                "max_prompt_token_count": int(max(token_counts)),
                "active_token_count": int(sum(token_counts)),
                "all_prompts_exceed_sliding_window": bool(
                    all(count > SLIDING_WINDOW_SIZE for count in token_counts)
                ),
            }
        )
    prompt_count = len(all_counts)
    exceeded = sum(1 for count in all_counts if count > SLIDING_WINDOW_SIZE)
    return {
        "sliding_window_size": SLIDING_WINDOW_SIZE,
        "prompt_count": int(prompt_count),
        "min_prompt_token_count": int(min(all_counts)),
        "max_prompt_token_count": int(max(all_counts)),
        "total_active_token_count": int(sum(all_counts)),
        "sliding_window_exceeded_prompt_count": int(exceeded),
        "all_prompts_exceed_sliding_window": bool(
            prompt_count > 0 and exceeded == prompt_count
        ),
        "per_group": per_group,
    }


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
            if not _is_int(loop_pass):
                raise ValueError(
                    f"catalog visit {visit_index} must carry an integer loop_pass"
                )
            visit_by_pass[str(int(loop_pass))] = int(visit_index)
        if sorted(visit_by_pass) != ["0", "1", "2"]:
            raise ValueError(
                f"catalog layer {layer_index} must have loop passes 0, 1, and 2"
            )
        taps: dict[str, list[dict[str, Any]]] = {}
        for tap_id in STATE_TAP_IDS:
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
    for tap_id in STATE_TAP_IDS:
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
            max(group_max_absolute_difference)
            if group_max_absolute_difference
            else None
        )
        result[tap_id] = {
            "status": STATUS_MEASURED if usable_group_count > 0 else STATUS_ABSTAIN,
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
    compared_visits = [
        visit for visit in range(LAYER_VISIT_COUNT) if visit not in excluded
    ]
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


def _routing_entry(
    row: Mapping[str, Any],
    visit_index: int,
    visit: Mapping[str, Any],
) -> Mapping[str, Any]:
    label = f"tap row {row.get('group_id')} moe_routing visit {visit_index}"
    entry = row["moe_routing"]["per_visit"][str(visit_index)]
    if not isinstance(entry, Mapping):
        raise ValueError(f"{label} must be a JSON object")
    if (
        entry.get("visit_index") != visit_index
        or entry.get("layer_index") != int(visit["layer_index"])
        or entry.get("loop_pass") != int(visit["loop_pass"])
    ):
        raise ValueError(f"{label} visit metadata drifted")
    prompt_count = row.get("prompt_count")
    if not _is_int(prompt_count) or prompt_count < 1:
        raise ValueError(
            f"tap row {row.get('group_id')} prompt_count must be a positive integer"
        )
    if entry.get("prompt_count") != prompt_count:
        raise ValueError(f"{label} prompt_count drifted")
    selection_counts = entry.get("selection_counts")
    if (
        not isinstance(selection_counts, list)
        or len(selection_counts) != ROUTING_NUM_EXPERTS
        or not all(
            _is_int(count) and count >= 0 for count in selection_counts
        )
    ):
        raise ValueError(
            f"{label} selection_counts must contain {ROUTING_NUM_EXPERTS} "
            "non-negative integers"
        )
    if sum(int(count) for count in selection_counts) != prompt_count * ROUTING_TOP_K:
        raise ValueError(f"{label} selection_counts total drifted")
    selection_share = entry.get("selection_share")
    if (
        not isinstance(selection_share, list)
        or len(selection_share) != ROUTING_NUM_EXPERTS
        or not all(_is_finite_number(value) for value in selection_share)
    ):
        raise ValueError(
            f"{label} selection_share must contain {ROUTING_NUM_EXPERTS} "
            "finite numbers"
        )
    mean_router_weight = entry.get("mean_router_weight")
    if (
        not isinstance(mean_router_weight, list)
        or len(mean_router_weight) != ROUTING_NUM_EXPERTS
        or not all(
            _is_finite_number(value) and float(value) >= 0.0
            for value in mean_router_weight
        )
    ):
        raise ValueError(
            f"{label} mean_router_weight must contain {ROUTING_NUM_EXPERTS} "
            "non-negative finite numbers"
        )
    for expert_index in range(ROUTING_NUM_EXPERTS):
        count = int(selection_counts[expert_index])
        expected_share = float(count) / float(prompt_count)
        if not math.isclose(
            float(selection_share[expert_index]),
            expected_share,
            rel_tol=1e-9,
            abs_tol=1e-12,
        ):
            raise ValueError(f"{label} selection_share drifted")
        if count == 0 and float(mean_router_weight[expert_index]) != 0.0:
            raise ValueError(f"{label} mean_router_weight must be zero when unselected")
    unique_expert_count = sum(
        1 for count in selection_counts if int(count) > 0
    )
    if entry.get("unique_expert_count") != unique_expert_count:
        raise ValueError(f"{label} unique_expert_count drifted")
    max_share = max(float(value) for value in selection_share)
    if not _is_finite_number(entry.get("max_expert_selection_share")) or not (
        math.isclose(
            float(entry["max_expert_selection_share"]),
            max_share,
            rel_tol=1e-9,
            abs_tol=1e-12,
        )
    ):
        raise ValueError(f"{label} max_expert_selection_share drifted")
    entropy = entry.get("mean_top8_weight_entropy")
    if not _is_finite_number(entropy) or float(entropy) < 0.0:
        raise ValueError(
            f"{label} mean_top8_weight_entropy must be finite and nonnegative"
        )
    return entry


def _routing_summary(
    rows: Sequence[Mapping[str, Any]],
    visits_by_index: Mapping[int, Mapping[str, Any]],
) -> dict[str, Any]:
    prompt_observation_count = sum(int(row["prompt_count"]) for row in rows)
    per_visit: list[dict[str, Any]] = []
    for visit_index in range(ROUTING_VISIT_COUNT_PER_GROUP):
        visit = visits_by_index[visit_index]
        selection_counts = [0] * ROUTING_NUM_EXPERTS
        weighted_weight_sums = [0.0] * ROUTING_NUM_EXPERTS
        entropy_weighted_sum = 0.0
        for row in rows:
            entry = _routing_entry(row, visit_index, visit)
            for expert_index in range(ROUTING_NUM_EXPERTS):
                count = int(entry["selection_counts"][expert_index])
                selection_counts[expert_index] += count
                weighted_weight_sums[expert_index] += (
                    float(entry["mean_router_weight"][expert_index]) * float(count)
                )
            entropy_weighted_sum += float(entry["mean_top8_weight_entropy"]) * float(
                row["prompt_count"]
            )
        if sum(selection_counts) != prompt_observation_count * ROUTING_TOP_K:
            raise ValueError(
                "combined MoE routing selection counts drifted at visit "
                f"{visit_index}"
            )
        selection_share = [
            float(count) / float(prompt_observation_count)
            for count in selection_counts
        ]
        mean_router_weight = [
            (
                weighted_weight_sums[expert_index]
                / float(selection_counts[expert_index])
            )
            if selection_counts[expert_index] > 0
            else 0.0
            for expert_index in range(ROUTING_NUM_EXPERTS)
        ]
        unique_expert_count = sum(
            1 for count in selection_counts if count > 0
        )
        ranked_experts = sorted(
            range(ROUTING_NUM_EXPERTS),
            key=lambda expert_index: (
                -selection_counts[expert_index],
                expert_index,
            ),
        )
        top_experts = [
            {
                "expert_index": int(expert_index),
                "selection_count": int(selection_counts[expert_index]),
                "selection_share": float(selection_share[expert_index]),
                "mean_router_weight": float(mean_router_weight[expert_index]),
            }
            for expert_index in ranked_experts[:ROUTING_TOP_EXPERTS_COUNT]
        ]
        per_visit.append(
            {
                "visit_index": visit_index,
                "layer_index": int(visit["layer_index"]),
                "loop_pass": int(visit["loop_pass"]),
                "block": str(visit["block"]),
                "attention_kind": str(visit["attention_kind"]),
                "prompt_observation_count": int(prompt_observation_count),
                "selection_counts": selection_counts,
                "selection_share": selection_share,
                "mean_router_weight": mean_router_weight,
                "unique_expert_count": int(unique_expert_count),
                "max_expert_selection_share": float(max(selection_share)),
                "mean_top8_weight_entropy": float(
                    entropy_weighted_sum / float(prompt_observation_count)
                ),
                "top_experts": top_experts,
            }
        )
    all_visit_columns = {
        "unique_expert_count_min": int(
            min(entry["unique_expert_count"] for entry in per_visit)
        ),
        "unique_expert_count_max": int(
            max(entry["unique_expert_count"] for entry in per_visit)
        ),
        "mean_top8_weight_entropy_mean": float(
            sum(entry["mean_top8_weight_entropy"] for entry in per_visit)
            / len(per_visit)
        ),
        "max_expert_selection_share_max": float(
            max(entry["max_expert_selection_share"] for entry in per_visit)
        ),
    }
    return {
        "schema_version": ROUTING_DIAGNOSTICS_SCHEMA_VERSION,
        "top_k": ROUTING_TOP_K,
        "num_experts": ROUTING_NUM_EXPERTS,
        "group_count": len(rows),
        "visit_count": ROUTING_VISIT_COUNT,
        "diagnostic_only": DIAGNOSTIC_ONLY,
        "claim_upgrade": CLAIM_UPGRADE,
        "gate_effect": GATE_EFFECT,
        "per_visit": per_visit,
        "all_visit_columns": all_visit_columns,
        "limitations": list(ROUTING_LIMITATIONS),
    }


# ---------------------------------------------------------------------------
# Builder
# ---------------------------------------------------------------------------


def build_module_tap_diagnostics_v2(
    *,
    tap_package: dict[str, Any],
    catalog: dict[str, Any],
) -> dict[str, Any]:
    """Build deterministic module-tap and routing diagnostics from a v2 ingestion dict."""
    raw_rows = _validate_tap_package(tap_package)
    visits, layers = _validate_catalog(catalog)
    visits_by_index = _visit_positions(visits)
    rows = sorted(raw_rows, key=lambda row: str(row["group_id"]))
    group_count = len(rows)

    context_length_summary = _context_length_summary(rows)
    subblock_transitions = _subblock_transitions(rows, visits_by_index)
    loop_pass_transitions = _loop_pass_transitions(rows, visits_by_index)
    identical_prelude_check = _identical_prelude_check(rows)
    cross_tap_identity_check = _cross_tap_identity_check(rows)
    attention_kind_summary = _attention_kind_summary(
        subblock_transitions, layers, visits_by_index
    )
    routing_summary = _routing_summary(rows, visits_by_index)

    prompt_count = sum(int(row["prompt_count"]) for row in rows)
    measured_vector_count = sum(
        _row_count(row, "measured_vector_count") for row in rows
    )
    abstained_vector_count = sum(
        _row_count(row, "abstained_vector_count") for row in rows
    )
    not_applicable_count = sum(
        _row_count(row, "not_applicable_count") for row in rows
    )
    if measured_vector_count + abstained_vector_count != (
        group_count * STATE_TAP_VISIT_COUNT_PER_GROUP
    ):
        raise ValueError(
            "row measured and abstained counts must sum to the state-tap cell "
            f"count per group ({STATE_TAP_VISIT_COUNT_PER_GROUP})"
        )
    if not_applicable_count != group_count * NOT_APPLICABLE_PER_GROUP:
        raise ValueError(
            "row not-applicable counts must sum to the not-applicable cell "
            f"count per group ({NOT_APPLICABLE_PER_GROUP})"
        )

    counts = {
        "state_tap_count": len(STATE_TAP_IDS),
        "routing_tap_count": 1,
        "tap_count": len(TAP_IDS),
        "group_count": group_count,
        "prompt_count": int(prompt_count),
        "visit_state_count": len(visits),
        "measured_vector_count": int(measured_vector_count),
        "abstained_vector_count": int(abstained_vector_count),
        "not_applicable_count": int(not_applicable_count),
        "routing_observation_count": int(
            prompt_count * ROUTING_VISIT_COUNT_PER_GROUP
        ),
        "subblock_visit_count": len(subblock_transitions),
        "subblock_transition_count": sum(
            len(entry["transitions"]) for entry in subblock_transitions
        ),
        "loop_pass_layer_count": len(loop_pass_transitions),
        "identical_prelude_identical_by_tap": {
            tap_id: bool(identical_prelude_check[tap_id]["identical"])
            for tap_id in STATE_TAP_IDS
        },
        "cross_tap_identity_identical": bool(
            cross_tap_identity_check["identical"]
        ),
        "sliding_window_active": bool(
            context_length_summary["all_prompts_exceed_sliding_window"]
        ),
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
        "group_count": group_count,
        "visit_state_count": len(visits),
        "state_tap_ids": list(STATE_TAP_IDS),
        "routing_tap_id": ROUTING_TAP_ID,
        "tap_ids": list(TAP_IDS),
        "tap_visit_count_per_group": TAP_VISIT_COUNT_PER_GROUP,
        "context_length_summary": context_length_summary,
        "subblock_transitions": subblock_transitions,
        "loop_pass_transitions": loop_pass_transitions,
        "identical_prelude_check": identical_prelude_check,
        "cross_tap_identity_check": cross_tap_identity_check,
        "attention_kind_summary": attention_kind_summary,
        "routing_summary": routing_summary,
        "counts": counts,
        "limitations": list(LIMITATIONS),
    }


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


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


def _transition_field_errors(
    transition: Any,
    label: str,
    metric_names: Sequence[str],
    *,
    expected_group_count: int,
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
        _is_int(usable)
        and _is_int(excluded)
        and _is_int(group_count)
    ):
        if (
            usable + excluded != group_count
            or group_count != expected_group_count
        ):
            errors.append(f"{label}:group_count_mismatch")
        if (status == STATUS_MEASURED) != (usable > 0):
            errors.append(f"{label}:status_inconsistent")
    else:
        errors.append(f"{label}:invalid_group_counts")
    rmse_values = transition.get("group_vector_rmse")
    if not isinstance(rmse_values, list):
        errors.append(f"{label}:invalid_group_vector_rmse")
    elif _is_int(usable) and len(rmse_values) != usable:
        errors.append(f"{label}:group_vector_rmse_length_mismatch")
    for key in (
        "per_metric_mean_absolute_delta",
        "per_metric_max_absolute_delta",
    ):
        values = transition.get(key)
        if not isinstance(values, Mapping):
            errors.append(f"{label}:invalid_{key}")
            continue
        if _is_int(usable) and usable > 0:
            if set(values) != set(metric_names):
                errors.append(f"{label}:{key}_metric_mismatch")
        elif values:
            errors.append(f"{label}:{key}_must_be_empty_when_no_usable_group")
    if transition.get("zero_delta") is not (
        _is_int(usable)
        and usable > 0
        and transition.get("max_vector_rmse") == 0.0
    ):
        errors.append(f"{label}:zero_delta_inconsistent")
    return errors


def _routing_summary_errors(
    routing: Any,
    *,
    expected_group_count: int,
    expected_prompt_count: int,
    visits_by_index: Mapping[int, Mapping[str, Any]],
) -> list[str]:
    errors: list[str] = []
    if not isinstance(routing, Mapping):
        return ["routing_summary:not_object"]
    expected_fields = {
        "schema_version": ROUTING_DIAGNOSTICS_SCHEMA_VERSION,
        "top_k": ROUTING_TOP_K,
        "num_experts": ROUTING_NUM_EXPERTS,
        "group_count": expected_group_count,
        "visit_count": ROUTING_VISIT_COUNT,
        "diagnostic_only": DIAGNOSTIC_ONLY,
        "claim_upgrade": CLAIM_UPGRADE,
        "gate_effect": GATE_EFFECT,
    }
    for field, expected in expected_fields.items():
        actual = routing.get(field)
        if type(actual) is not type(expected) or actual != expected:
            errors.append(f"routing_summary:invalid_field:{field}")
    limitations = routing.get("limitations")
    if not isinstance(limitations, list):
        errors.append("routing_summary:invalid_limitations")
    else:
        for limitation in ROUTING_LIMITATIONS:
            if limitation not in limitations:
                errors.append("routing_summary:missing_limitation")
    per_visit = routing.get("per_visit")
    if not isinstance(per_visit, list) or len(per_visit) != ROUTING_VISIT_COUNT:
        errors.append("routing_summary:invalid_per_visit")
        return errors
    for visit_index, entry in enumerate(per_visit):
        label = f"routing_summary:{visit_index}"
        if not isinstance(entry, Mapping):
            errors.append(f"{label}:not_object")
            continue
        visit = visits_by_index.get(visit_index)
        expected_metadata = {
            "visit_index": visit_index,
            "prompt_observation_count": expected_prompt_count,
        }
        if visit is not None:
            expected_metadata.update(
                {
                    "layer_index": int(visit["layer_index"]),
                    "loop_pass": int(visit["loop_pass"]),
                    "block": str(visit["block"]),
                    "attention_kind": str(visit["attention_kind"]),
                }
            )
        for field, expected in expected_metadata.items():
            if entry.get(field) != expected:
                errors.append(f"{label}:{field}_mismatch")
        selection_counts = entry.get("selection_counts")
        selection_share = entry.get("selection_share")
        mean_router_weight = entry.get("mean_router_weight")
        if (
            not isinstance(selection_counts, list)
            or len(selection_counts) != ROUTING_NUM_EXPERTS
            or not all(_is_int(count) and count >= 0 for count in selection_counts)
        ):
            errors.append(f"{label}:invalid_selection_counts")
            selection_counts = None
        elif sum(int(count) for count in selection_counts) != (
            expected_prompt_count * ROUTING_TOP_K
        ):
            errors.append(f"{label}:selection_counts_total_mismatch")
        if (
            not isinstance(selection_share, list)
            or len(selection_share) != ROUTING_NUM_EXPERTS
            or not all(_is_finite_number(value) for value in selection_share)
        ):
            errors.append(f"{label}:invalid_selection_share")
            selection_share = None
        if (
            not isinstance(mean_router_weight, list)
            or len(mean_router_weight) != ROUTING_NUM_EXPERTS
            or not all(
                _is_finite_number(value) and float(value) >= 0.0
                for value in mean_router_weight
            )
        ):
            errors.append(f"{label}:invalid_mean_router_weight")
            mean_router_weight = None
        if selection_counts is not None and selection_share is not None:
            for expert_index in range(ROUTING_NUM_EXPERTS):
                expected_share = float(selection_counts[expert_index]) / float(
                    expected_prompt_count
                )
                if not math.isclose(
                    float(selection_share[expert_index]),
                    expected_share,
                    rel_tol=1e-9,
                    abs_tol=1e-12,
                ):
                    errors.append(f"{label}:selection_share_mismatch")
                    break
        if selection_counts is not None and mean_router_weight is not None:
            for expert_index in range(ROUTING_NUM_EXPERTS):
                if (
                    selection_counts[expert_index] == 0
                    and float(mean_router_weight[expert_index]) != 0.0
                ):
                    errors.append(f"{label}:mean_router_weight_unselected_nonzero")
                    break
        if selection_counts is not None:
            expected_unique = sum(
                1 for count in selection_counts if int(count) > 0
            )
            if entry.get("unique_expert_count") != expected_unique:
                errors.append(f"{label}:unique_expert_count_mismatch")
            if selection_share is not None:
                expected_max_share = max(float(v) for v in selection_share)
                if not _is_finite_number(
                    entry.get("max_expert_selection_share")
                ) or not math.isclose(
                    float(entry["max_expert_selection_share"]),
                    expected_max_share,
                    rel_tol=1e-9,
                    abs_tol=1e-12,
                ):
                    errors.append(f"{label}:max_expert_selection_share_mismatch")
            ranking = sorted(
                range(ROUTING_NUM_EXPERTS),
                key=lambda expert_index: (
                    -int(selection_counts[expert_index]),
                    expert_index,
                ),
            )
            expected_top_indices = ranking[:ROUTING_TOP_EXPERTS_COUNT]
        else:
            expected_top_indices = None
        entropy = entry.get("mean_top8_weight_entropy")
        if not _is_finite_number(entropy) or float(entropy) < 0.0:
            errors.append(f"{label}:invalid_mean_top8_weight_entropy")
        top_experts = entry.get("top_experts")
        if not isinstance(top_experts, list) or len(top_experts) != (
            ROUTING_TOP_EXPERTS_COUNT
        ):
            errors.append(f"{label}:invalid_top_experts")
            continue
        previous_key: tuple[int, int] | None = None
        seen_experts: set[int] = set()
        for position, item in enumerate(top_experts):
            item_label = f"{label}:top_experts:{position}"
            if not isinstance(item, Mapping):
                errors.append(f"{item_label}:not_object")
                continue
            for field in (
                "expert_index",
                "selection_count",
                "selection_share",
                "mean_router_weight",
            ):
                if field not in item:
                    errors.append(f"{item_label}:missing_{field}")
            expert_index = item.get("expert_index")
            if not _is_int(expert_index) or not (
                0 <= expert_index < ROUTING_NUM_EXPERTS
            ):
                errors.append(f"{item_label}:invalid_expert_index")
                continue
            if expert_index in seen_experts:
                errors.append(f"{item_label}:duplicate_expert_index")
            seen_experts.add(int(expert_index))
            selection_count = item.get("selection_count")
            if not _is_int(selection_count) or selection_count < 0:
                errors.append(f"{item_label}:invalid_selection_count")
                continue
            key = (-int(selection_count), int(expert_index))
            if previous_key is not None and key < previous_key:
                errors.append(f"{item_label}:ordering_mismatch")
            previous_key = key
            if selection_counts is not None and int(selection_count) != int(
                selection_counts[expert_index]
            ):
                errors.append(f"{item_label}:selection_count_mismatch")
            if selection_share is not None:
                if not _is_finite_number(item.get("selection_share")) or not (
                    math.isclose(
                        float(item["selection_share"]),
                        float(selection_share[expert_index]),
                        rel_tol=1e-9,
                        abs_tol=1e-12,
                    )
                ):
                    errors.append(f"{item_label}:selection_share_mismatch")
            if mean_router_weight is not None:
                if not _is_finite_number(item.get("mean_router_weight")) or not (
                    math.isclose(
                        float(item["mean_router_weight"]),
                        float(mean_router_weight[expert_index]),
                        rel_tol=1e-9,
                        abs_tol=1e-12,
                    )
                ):
                    errors.append(f"{item_label}:mean_router_weight_mismatch")
        if selection_counts is not None and expected_top_indices is not None:
            observed_indices = [
                item.get("expert_index")
                for item in top_experts
                if isinstance(item, Mapping)
            ]
            if observed_indices != expected_top_indices:
                errors.append(f"{label}:top_experts_indices_mismatch")
    all_visit_columns = routing.get("all_visit_columns")
    if not isinstance(all_visit_columns, Mapping):
        errors.append("routing_summary:invalid_all_visit_columns")
    else:
        for field in (
            "unique_expert_count_min",
            "unique_expert_count_max",
            "mean_top8_weight_entropy_mean",
            "max_expert_selection_share_max",
        ):
            if field not in all_visit_columns:
                errors.append(f"routing_summary:all_visit_columns_missing:{field}")
        if all(
            isinstance(entry, Mapping)
            and _is_int(entry.get("unique_expert_count"))
            and _is_finite_number(entry.get("mean_top8_weight_entropy"))
            and _is_finite_number(entry.get("max_expert_selection_share"))
            for entry in per_visit
        ):
            expected_columns = {
                "unique_expert_count_min": int(
                    min(entry["unique_expert_count"] for entry in per_visit)
                ),
                "unique_expert_count_max": int(
                    max(entry["unique_expert_count"] for entry in per_visit)
                ),
                "mean_top8_weight_entropy_mean": float(
                    sum(
                        float(entry["mean_top8_weight_entropy"])
                        for entry in per_visit
                    )
                    / len(per_visit)
                ),
                "max_expert_selection_share_max": float(
                    max(
                        float(entry["max_expert_selection_share"])
                        for entry in per_visit
                    )
                ),
            }
            for field, expected in expected_columns.items():
                actual = all_visit_columns.get(field)
                if not _is_number(actual) or not math.isclose(
                    float(actual), expected, rel_tol=1e-12, abs_tol=1e-15
                ):
                    errors.append(
                        f"routing_summary:all_visit_columns_mismatch:{field}"
                    )
    return errors


def validate_module_tap_diagnostics_v2(
    diagnostics: dict[str, Any],
    *,
    tap_package: dict[str, Any],
    catalog: dict[str, Any],
) -> dict[str, Any]:
    """Validate diagnostics structure, finiteness, counts, and exact regeneration."""
    errors: list[str] = []
    metric_names = _metric_names()

    try:
        raw_rows = _validate_tap_package(tap_package)
    except ValueError:
        rows: list[Mapping[str, Any]] = []
        errors.append("invalid_tap_package")
    else:
        rows = sorted(raw_rows, key=lambda row: str(row["group_id"]))
    group_count = len(rows)
    prompt_count = sum(int(row["prompt_count"]) for row in rows)

    if not isinstance(diagnostics, Mapping):
        errors.append("diagnostics_not_object")
        return {
            "schema_version": VALIDATION_SCHEMA_VERSION,
            "valid": False,
            "errors": sorted(set(errors)),
            "group_count": group_count,
            "prompt_count": prompt_count,
            "routing_visit_count": ROUTING_VISIT_COUNT,
            "cross_tap_identity_identical": False,
            "claim_upgrade": CLAIM_UPGRADE,
            "diagnostic_only": DIAGNOSTIC_ONLY,
        }

    visits_by_index: dict[int, Mapping[str, Any]] = {}
    try:
        visits, _layers = _validate_catalog(catalog)
        visits_by_index = _visit_positions(visits)
    except ValueError:
        errors.append("invalid_catalog")

    expected_top_level = {
        "schema_version": DIAGNOSTICS_SCHEMA_VERSION,
        "diagnostic_only": DIAGNOSTIC_ONLY,
        "claim_upgrade": CLAIM_UPGRADE,
        "gate_effect": GATE_EFFECT,
        "computed_from": COMPUTED_FROM,
        "vector_distance": VECTOR_DISTANCE,
        "source_binding_id": SOURCE_BINDING_ID,
        "group_count": group_count,
        "visit_state_count": VISIT_STATE_COUNT,
        "routing_tap_id": ROUTING_TAP_ID,
        "tap_visit_count_per_group": TAP_VISIT_COUNT_PER_GROUP,
    }
    for field, expected in expected_top_level.items():
        actual = diagnostics.get(field)
        if type(actual) is not type(expected) or actual != expected:
            errors.append(f"invalid_field:{field}")
    if diagnostics.get("metric_names") != metric_names:
        errors.append("metric_names_mismatch")
    if diagnostics.get("state_tap_ids") != list(STATE_TAP_IDS):
        errors.append("state_tap_ids_mismatch")
    if diagnostics.get("tap_ids") != list(TAP_IDS):
        errors.append("tap_ids_mismatch")
    for field, package_field in (
        ("source_package_id", "package_id"),
        ("source_one_shot_run_id", "one_shot_run_id"),
        ("source_protocol_id", "protocol_id"),
    ):
        if diagnostics.get(field) != (
            tap_package.get(package_field)
            if isinstance(tap_package, Mapping)
            else None
        ):
            errors.append(f"source_binding_mismatch:{field}")

    # Context-length summary.
    context = diagnostics.get("context_length_summary")
    if not isinstance(context, Mapping):
        errors.append("invalid_context_length_summary")
    else:
        for field in (
            "sliding_window_size",
            "prompt_count",
            "min_prompt_token_count",
            "max_prompt_token_count",
            "total_active_token_count",
            "sliding_window_exceeded_prompt_count",
            "all_prompts_exceed_sliding_window",
            "per_group",
        ):
            if field not in context:
                errors.append(f"context_length_summary:missing_{field}")
        if context.get("sliding_window_size") != SLIDING_WINDOW_SIZE:
            errors.append("context_length_summary:sliding_window_size_mismatch")
        if context.get("prompt_count") != prompt_count:
            errors.append("context_length_summary:prompt_count_mismatch")
        exceeded = context.get("sliding_window_exceeded_prompt_count")
        if not _is_int(exceeded):
            errors.append("context_length_summary:invalid_exceeded_count")
        elif context.get("all_prompts_exceed_sliding_window") is not (
            prompt_count > 0 and exceeded == prompt_count
        ):
            errors.append("context_length_summary:all_prompts_flag_inconsistent")
        per_group = context.get("per_group")
        if not isinstance(per_group, list) or len(per_group) != group_count:
            errors.append("context_length_summary:per_group_mismatch")
        else:
            for position, (entry, row) in enumerate(zip(per_group, rows)):
                label = f"context_length_summary:per_group:{position}"
                if not isinstance(entry, Mapping):
                    errors.append(f"{label}:not_object")
                    continue
                for field in (
                    "group_id",
                    "prompt_set_id",
                    "prompt_count",
                    "min_prompt_token_count",
                    "max_prompt_token_count",
                    "active_token_count",
                    "all_prompts_exceed_sliding_window",
                ):
                    if field not in entry:
                        errors.append(f"{label}:missing_{field}")
                if entry.get("group_id") != row.get("group_id"):
                    errors.append(f"{label}:group_id_mismatch")
                if entry.get("prompt_count") != row.get("prompt_count"):
                    errors.append(f"{label}:prompt_count_mismatch")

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
            for field in (
                "layer_index",
                "loop_pass",
                "block",
                "attention_kind",
            ):
                if field not in entry:
                    errors.append(f"{label}:missing_{field}")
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
                    _transition_field_errors(
                        transition,
                        tlabel,
                        metric_names,
                        expected_group_count=group_count,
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
            if not isinstance(taps, Mapping) or set(taps) != set(STATE_TAP_IDS):
                errors.append(f"{label}:taps_mismatch")
                continue
            for tap_id in STATE_TAP_IDS:
                transitions = taps.get(tap_id)
                if not isinstance(transitions, list) or len(transitions) != len(
                    LOOP_TRANSITION_PAIRS
                ):
                    errors.append(f"{label}:{tap_id}:transition_count_mismatch")
                    continue
                for position, (from_pass, to_pass) in enumerate(
                    LOOP_TRANSITION_PAIRS
                ):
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
                        _transition_field_errors(
                            transition,
                            tlabel,
                            metric_names,
                            expected_group_count=group_count,
                        )
                    )

    # Identical-prelude check.
    prelude = diagnostics.get("identical_prelude_check")
    if not isinstance(prelude, Mapping) or set(prelude) != set(STATE_TAP_IDS):
        errors.append("invalid_identical_prelude_check")
    else:
        for tap_id in STATE_TAP_IDS:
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
            if entry.get("visit_indices") != list(
                IDENTICAL_PRELUDE_VISIT_INDICES
            ):
                errors.append(f"{label}:visit_indices_mismatch")
            if entry.get("note") != IDENTICAL_PRELUDE_NOTE:
                errors.append(f"{label}:note_mismatch")
            usable = entry.get("group_count")
            excluded = entry.get("excluded_group_count")
            if (
                not _is_int(usable)
                or not _is_int(excluded)
                or usable + excluded != group_count
            ):
                errors.append(f"{label}:group_count_mismatch")
            values = entry.get("group_max_absolute_difference")
            if not isinstance(values, list) or not _is_int(usable) or len(
                values
            ) != usable:
                errors.append(f"{label}:group_values_length_mismatch")
            max_difference = entry.get("max_absolute_difference")
            expected_max = (
                max(values)
                if isinstance(values, list)
                and values
                and all(_is_number(value) for value in values)
                else None
            )
            if max_difference != expected_max:
                errors.append(f"{label}:max_absolute_difference_mismatch")
            if entry.get("identical") is not (
                isinstance(values, list) and bool(values) and max_difference == 0.0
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
        if cross.get("group_count") != group_count:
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
                    _is_int(usable)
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
            if (
                not isinstance(visit_indices, list)
                or entry.get("visit_count") != len(visit_indices)
            ):
                errors.append(f"{label}:visit_count_mismatch")
            full_indices = entry.get("full_coverage_visit_indices")
            partial_indices = entry.get("partial_coverage_visit_indices")
            if (
                not isinstance(full_indices, list)
                or entry.get("full_coverage_visit_count") != len(full_indices)
                or not isinstance(partial_indices, list)
            ):
                errors.append(f"{label}:coverage_mismatch")
            elif isinstance(visit_indices, list) and sorted(
                list(full_indices) + list(partial_indices)
            ) != sorted(visit_indices):
                errors.append(f"{label}:coverage_partition_mismatch")

    # Routing summary.
    if visits_by_index:
        errors.extend(
            _routing_summary_errors(
                diagnostics.get("routing_summary"),
                expected_group_count=group_count,
                expected_prompt_count=prompt_count,
                visits_by_index=visits_by_index,
            )
        )
    else:
        if not isinstance(diagnostics.get("routing_summary"), Mapping):
            errors.append("invalid_routing_summary")

    # Counts.
    counts = diagnostics.get("counts")
    if not isinstance(counts, Mapping):
        errors.append("invalid_counts")
    else:
        expected_counts = {
            "state_tap_count": len(STATE_TAP_IDS),
            "routing_tap_count": 1,
            "tap_count": len(TAP_IDS),
            "group_count": group_count,
            "prompt_count": prompt_count,
            "visit_state_count": VISIT_STATE_COUNT,
            "routing_observation_count": prompt_count * ROUTING_VISIT_COUNT_PER_GROUP,
            "subblock_visit_count": SUB_BLOCK_VISIT_COUNT,
            "subblock_transition_count": SUB_BLOCK_TRANSITION_COUNT,
            "loop_pass_layer_count": LOOP_PASS_LAYER_COUNT,
        }
        for field, expected in expected_counts.items():
            if counts.get(field) != expected:
                errors.append(f"counts_mismatch:{field}")
        for field in (
            "measured_vector_count",
            "abstained_vector_count",
            "not_applicable_count",
            "identical_prelude_identical_by_tap",
            "cross_tap_identity_identical",
            "sliding_window_active",
        ):
            if field not in counts:
                errors.append(f"counts_missing:{field}")
        measured = counts.get("measured_vector_count")
        abstained = counts.get("abstained_vector_count")
        not_applicable = counts.get("not_applicable_count")
        if (
            not _is_int(measured)
            or not _is_int(abstained)
            or not _is_int(not_applicable)
            or measured + abstained != group_count * STATE_TAP_VISIT_COUNT_PER_GROUP
            or not_applicable != group_count * NOT_APPLICABLE_PER_GROUP
        ):
            errors.append("counts_vector_totals_mismatch")
        prelude_by_tap = counts.get("identical_prelude_identical_by_tap")
        if not isinstance(prelude_by_tap, Mapping) or set(prelude_by_tap) != set(
            STATE_TAP_IDS
        ):
            errors.append("counts_invalid_identical_prelude_identical_by_tap")
        if not isinstance(counts.get("cross_tap_identity_identical"), bool):
            errors.append("counts_invalid_cross_tap_identity_identical")
        if not isinstance(counts.get("sliding_window_active"), bool):
            errors.append("counts_invalid_sliding_window_active")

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
        regenerated = build_module_tap_diagnostics_v2(
            tap_package=tap_package, catalog=catalog
        )
    except Exception as exc:  # noqa: BLE001 - validation must report, not raise
        errors.append(f"regeneration_failed:{type(exc).__name__}")
        regenerated = None
    else:
        try:
            observed_digest = canonical_json_sha256(dict(diagnostics))
        except (TypeError, ValueError):
            errors.append("diagnostics_not_json_serializable")
        else:
            if observed_digest != canonical_json_sha256(regenerated):
                errors.append("diagnostics_canonical_digest_mismatch")

    cross_identical = False
    if isinstance(cross, Mapping):
        cross_identical = bool(cross.get("identical"))

    return {
        "schema_version": VALIDATION_SCHEMA_VERSION,
        "valid": not errors,
        "errors": sorted(set(errors)),
        "group_count": group_count,
        "prompt_count": prompt_count,
        "routing_visit_count": ROUTING_VISIT_COUNT,
        "cross_tap_identity_identical": cross_identical,
        "claim_upgrade": CLAIM_UPGRADE,
        "diagnostic_only": DIAGNOSTIC_ONLY,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Build and validate descriptive Inkling-2-Mini module-tap and MoE "
            "routing diagnostics from an existing aggregate-only v2 tap capture "
            "package without loading a model or MLX."
        )
    )
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--package-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    repo_root = Path(args.repo_root).expanduser().resolve()
    package_dir = Path(args.package_dir).expanduser().resolve()

    from neural_geometry.inkling2_module_tap_capture_v2 import (
        load_inkling2_module_tap_package_v2,
    )

    tap_package = load_inkling2_module_tap_package_v2(
        package_dir=package_dir,
        repo_root=repo_root,
    )
    catalog = build_inkling2_model_catalog()
    diagnostics = build_module_tap_diagnostics_v2(
        tap_package=tap_package,
        catalog=catalog,
    )
    validation = validate_module_tap_diagnostics_v2(
        diagnostics,
        tap_package=tap_package,
        catalog=catalog,
    )
    if not validation["valid"]:
        raise RuntimeError(
            "module tap diagnostics v2 failed validation: "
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
