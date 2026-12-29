from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Iterable, Sequence

from neural_geometry.artifact_io import (
    assert_path_outside_repo,
    canonical_json_sha256,
    load_json_object,
    write_json_object,
)
from neural_geometry.cli_validation import emit_validation_result
from neural_geometry.formal_metrics import (
    formal_calibration_scale,
    formal_projection_shadow,
    validate_formal_metric_protocol,
)
from neural_geometry.known_geometry_analysis_spec import (
    ANALYSIS_SPEC_PATH,
    FORMAL_METRIC_PROTOCOL_PATH,
    KNOWN_GEOMETRY_PROTOCOL_PATH,
    validate_known_geometry_analysis_spec,
)
from neural_geometry.known_geometry_generator import (
    build_generator_validation_report,
    generate_condition_bundle,
    observer_adapter_input,
    validate_generator_validation_report,
)


CALIBRATION_LOCK_SCHEMA_VERSION = "sno.known_geometry_calibration_lock.v1"
CALIBRATION_LOCK_VALIDATION_SCHEMA_VERSION = (
    "sno.known_geometry_calibration_lock_validation.v1"
)
CALIBRATION_LOCK_PACKAGE_MANIFEST_SCHEMA_VERSION = (
    "sno.known_geometry_calibration_lock_package_manifest.v1"
)
CALIBRATION_LOCK_PACKAGE_VALIDATION_SCHEMA_VERSION = (
    "sno.known_geometry_calibration_lock_package_validation.v1"
)
CALIBRATION_LOCK_EVIDENCE_CLASS = "KNOWN_GEOMETRY_CALIBRATION_LOCK"
CALIBRATION_LOCK_CLAIM_CLASSIFICATION = (
    "calibration_only_parameter_lock_not_held_out_measurement_evidence"
)
LOCK_FILENAME = "calibration_lock.json"
MANIFEST_FILENAME = "report_package_manifest.json"
EXPECTED_PACKAGE_FILES = {LOCK_FILENAME, MANIFEST_FILENAME}
POINT_ID_PATTERN = re.compile(r"^p([0-9]{3})$")
EXPECTED_POINT_AXIS_COUNT = 16

PROHIBITED_PERSISTED_FIELDS = {
    "coordinates_2d",
    "distance_matrix",
    "distance_values",
    "expected_distances",
    "expected_pairwise_distances",
    "latent_truth",
    "observed_distances",
    "observed_frame",
    "pairwise_distances",
    "scoring_target",
}


def _iter_field_names(value: object) -> Iterable[str]:
    if isinstance(value, dict):
        for key, child in value.items():
            yield str(key)
            yield from _iter_field_names(child)
    elif isinstance(value, list | tuple):
        for child in value:
            yield from _iter_field_names(child)


def _finite_number(value: object, *, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{field} must be numeric")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"{field} must be finite")
    return numeric


def _canonical_json_value_sha256(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _validate_distance_matrix(value: object, *, field: str) -> list[list[float]]:
    if not isinstance(value, list) or len(value) < 2:
        raise ValueError(f"{field} must be a square matrix with at least two rows")
    count = len(value)
    matrix: list[list[float]] = []
    for row_index, row in enumerate(value):
        if not isinstance(row, list) or len(row) != count:
            raise ValueError(f"{field} must be square")
        numeric_row = [
            _finite_number(item, field=f"{field}[{row_index}][{column_index}]")
            for column_index, item in enumerate(row)
        ]
        if any(item < 0.0 for item in numeric_row):
            raise ValueError(f"{field} must be nonnegative")
        matrix.append(numeric_row)
    for left in range(count):
        if matrix[left][left] != 0.0:
            raise ValueError(f"{field} must have an exact zero diagonal")
        for right in range(left + 1, count):
            if matrix[left][right] != matrix[right][left]:
                raise ValueError(f"{field} must be exactly symmetric")
    return matrix


def _point_axis_indices(point_ids: object, *, axis_count: int) -> list[tuple[str, int]]:
    if not isinstance(point_ids, list) or len(point_ids) < 2:
        raise ValueError("observer point_ids must contain at least two identifiers")
    parsed: list[tuple[str, int]] = []
    for value in point_ids:
        if not isinstance(value, str):
            raise ValueError("observer point_ids must be strings")
        match = POINT_ID_PATTERN.fullmatch(value)
        if match is None:
            raise ValueError(f"unmappable point_id: {value!r}")
        index = int(match.group(1))
        if value != f"p{index:03d}" or index >= axis_count:
            raise ValueError(f"out-of-range or noncanonical point_id: {value!r}")
        parsed.append((value, index))
    if len({point_id for point_id, _ in parsed}) != len(parsed):
        raise ValueError("duplicate point_id")
    return sorted(parsed)


def _observer_output(
    adapter_input: dict[str, Any],
    *,
    expected_axis_count: int,
    distance_round_digits: int,
) -> dict[str, tuple[Any, ...]]:
    if set(adapter_input) != {"observed_frame"}:
        raise ValueError("observer adapter input fields must equal observed_frame only")
    frame = adapter_input["observed_frame"]
    if not isinstance(frame, dict):
        raise ValueError("observed_frame must be an object")
    parsed = _point_axis_indices(frame.get("point_ids"), axis_count=expected_axis_count)
    position_by_id = {
        str(point_id): position for position, point_id in enumerate(frame["point_ids"])
    }
    ordered_ids = [point_id for point_id, _ in parsed]
    representation = frame.get("representation")
    matrix: list[list[float]]
    if representation == "coordinates_2d":
        coordinates = frame.get("coordinates_2d")
        if not isinstance(coordinates, list) or len(coordinates) != len(position_by_id):
            raise ValueError("coordinate count must match point_ids")
        numeric_coordinates: list[list[float]] = []
        for point_index, point in enumerate(coordinates):
            if not isinstance(point, list) or len(point) != 2:
                raise ValueError("coordinates_2d must contain exact two-dimensional points")
            numeric_coordinates.append(
                [
                    _finite_number(value, field=f"coordinates_2d[{point_index}][{axis_index}]")
                    for axis_index, value in enumerate(point)
                ]
            )
        matrix = []
        for left in numeric_coordinates:
            matrix.append(
                [
                    round(math.dist(left, right), distance_round_digits)
                    for right in numeric_coordinates
                ]
            )
        matrix = _validate_distance_matrix(matrix, field="derived_observed_distance_matrix")
    elif representation == "pairwise_distance_matrix":
        matrix = _validate_distance_matrix(
            frame.get("pairwise_distances"),
            field="declared_observed_distance_matrix",
        )
        if len(matrix) != len(position_by_id):
            raise ValueError("distance matrix count must match point_ids")
    else:
        raise ValueError(f"unsupported observed representation: {representation!r}")

    pair_ids: list[str] = []
    observed_values: list[float] = []
    pair_axis_indices: list[tuple[int, int]] = []
    for left_position, left_id in enumerate(ordered_ids):
        for right_id in ordered_ids[left_position + 1 :]:
            left_axis = int(left_id[1:])
            right_axis = int(right_id[1:])
            pair_ids.append(f"{left_id}|{right_id}")
            observed_values.append(
                matrix[position_by_id[left_id]][position_by_id[right_id]]
            )
            pair_axis_indices.append((left_axis, right_axis))
    return {
        "point_ids": tuple(ordered_ids),
        "pair_ids": tuple(pair_ids),
        "pair_axis_indices": tuple(pair_axis_indices),
        "values": tuple(observed_values),
    }


def _scoring_vectors(
    observer_output: dict[str, tuple[Any, ...]],
    scoring_target: dict[str, Any],
) -> tuple[list[float], list[float], dict[str, Any]]:
    expected_matrix = _validate_distance_matrix(
        scoring_target.get("expected_pairwise_distances"),
        field="expected_pairwise_distances",
    )
    pair_axes = observer_output["pair_axis_indices"]
    pair_ids = observer_output["pair_ids"]
    observed = [float(value) for value in observer_output["values"]]
    expected = [expected_matrix[left][right] for left, right in pair_axes]
    support_payload = {
        "pair_ids": list(pair_ids),
        "expected_values": expected,
        "observed_values": observed,
    }
    observer_payload = {
        "point_ids": list(observer_output["point_ids"]),
        "pair_ids": list(pair_ids),
        "observed_values": observed,
    }
    binding = {
        "pair_count": len(pair_ids),
        "observer_output_canonical_sha256": canonical_json_sha256(observer_payload),
        "scoring_support_canonical_sha256": canonical_json_sha256(support_payload),
    }
    return expected, observed, binding


def _condition_map(protocol: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        str(condition["condition_id"]): condition
        for condition in protocol.get("conditions", [])
        if isinstance(condition, dict) and condition.get("condition_id")
    }


def known_geometry_case_vectors(
    *,
    protocol: dict[str, Any],
    analysis_spec: dict[str, Any],
    split_role: str,
    condition_id: str,
    latent_index: int,
) -> tuple[list[float], list[float], dict[str, Any]]:
    bundle = generate_condition_bundle(
        protocol,
        split_role=split_role,
        condition_id=condition_id,
        latent_index=latent_index,
    )
    metric_policy = analysis_spec["observer_and_metric_policy"]
    if metric_policy["expected_distance_matrix_axis_order"] != (
        "p000_through_p015_ascending"
    ):
        raise ValueError("unsupported frozen expected-distance axis order")
    adapter_input = observer_adapter_input(bundle)
    observer = _observer_output(
        adapter_input,
        expected_axis_count=EXPECTED_POINT_AXIS_COUNT,
        distance_round_digits=int(metric_policy["observed_distance_round_digits"]),
    )
    target = bundle["scoring_target"]
    expected, observed, binding = _scoring_vectors(observer, target)
    condition = _condition_map(protocol)[condition_id]
    case_sha256 = binding["scoring_support_canonical_sha256"]
    role_namespace = split_role.lower()
    record = {
        "support_case_id": (
            f"known_geometry_{role_namespace}_case_v1_{case_sha256[:20]}"
        ),
        "support_case_canonical_sha256": case_sha256,
        "split_role": split_role,
        "latent_index": latent_index,
        "latent_instance_id": bundle["latent_instance_id"],
        "condition_id": condition_id,
        "family_id": condition["family_id"],
        "control_role": condition["role"],
        "expected_decision": condition["expected_decision"],
        "support_case_hash_scope": (
            "canonical_pair_ids_expected_values_and_observed_values"
        ),
        "observer_output_hash_scope": (
            "canonical_point_ids_pair_ids_and_observed_values"
        ),
        **binding,
    }
    return expected, observed, record


def _case_vectors(
    *,
    protocol: dict[str, Any],
    analysis_spec: dict[str, Any],
    condition_id: str,
    latent_index: int,
) -> tuple[list[float], list[float], dict[str, Any]]:
    return known_geometry_case_vectors(
        protocol=protocol,
        analysis_spec=analysis_spec,
        split_role="CALIBRATION",
        condition_id=condition_id,
        latent_index=latent_index,
    )


def _support_summary(
    *,
    support_kind: str,
    latent_index: int,
    records: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    binding_payload = {
        "support_kind": support_kind,
        "split_role": "CALIBRATION",
        "latent_index": latent_index,
        "cases": [
            {
                "support_case_id": record["support_case_id"],
                "support_case_canonical_sha256": record[
                    "support_case_canonical_sha256"
                ],
                "condition_id": record["condition_id"],
                "latent_instance_id": record["latent_instance_id"],
                "pair_count": record["pair_count"],
            }
            for record in records
        ],
    }
    digest = canonical_json_sha256(binding_payload)
    return {
        "support_id": f"known_geometry_{support_kind}_v1_{digest[:20]}",
        "canonical_sha256": digest,
        "canonical_sha256_hash_scope": (
            "canonical_support_kind_role_latent_index_and_case_bindings"
        ),
        "split_role": "CALIBRATION",
        "latent_index": latent_index,
        "condition_ids": [record["condition_id"] for record in records],
        "latent_instance_ids": sorted(
            {str(record["latent_instance_id"]) for record in records}
        ),
        "case_count": len(records),
        "pair_count": sum(int(record["pair_count"]) for record in records),
        "case_bindings": [
            {
                "support_case_id": record["support_case_id"],
                "support_case_canonical_sha256": record[
                    "support_case_canonical_sha256"
                ],
                "observer_output_canonical_sha256": record[
                    "observer_output_canonical_sha256"
                ],
                "condition_id": record["condition_id"],
                "latent_instance_id": record["latent_instance_id"],
                "pair_count": record["pair_count"],
            }
            for record in records
        ],
    }


def _candidate_row(
    threshold: float,
    metric_records: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    decisions: list[dict[str, str]] = []
    for record in metric_records:
        if record["control_role"] == "OUT_OF_LIBRARY":
            decision = "ABSTAIN"
        else:
            decision = "PRESERVE" if float(record["PS_v1"]) >= threshold else "REJECT"
        decisions.append(
            {
                "condition_id": str(record["condition_id"]),
                "decision": decision,
            }
        )
    decision_by_condition = {
        decision["condition_id"]: decision["decision"] for decision in decisions
    }
    preserving = [
        record for record in metric_records if record["expected_decision"] == "PRESERVE"
    ]
    rejecting = [
        record for record in metric_records if record["expected_decision"] == "REJECT"
    ]
    out_of_library = [
        record for record in metric_records if record["expected_decision"] == "ABSTAIN"
    ]
    if not preserving or not rejecting or not out_of_library:
        raise ValueError("calibration support is missing a required decision class")
    preserve_recall = sum(
        decision_by_condition[str(record["condition_id"])] == "PRESERVE"
        for record in preserving
    ) / len(preserving)
    reject_recall = sum(
        decision_by_condition[str(record["condition_id"])] == "REJECT"
        for record in rejecting
    ) / len(rejecting)
    abstention_rate = sum(
        decision_by_condition[str(record["condition_id"])] == "ABSTAIN"
        for record in out_of_library
    ) / len(out_of_library)
    hard_constraints = {
        "all_preserving_controls_classified_PRESERVE": all(
            decision_by_condition[str(record["condition_id"])] == "PRESERVE"
            for record in metric_records
            if record["control_role"] == "PRESERVING_CONTROL"
        ),
        "all_destructive_controls_classified_REJECT": all(
            decision_by_condition[str(record["condition_id"])] == "REJECT"
            for record in metric_records
            if record["control_role"] == "DESTRUCTIVE_CONTROL"
        ),
        "all_no_geometry_controls_classified_REJECT": all(
            decision_by_condition[str(record["condition_id"])] == "REJECT"
            for record in metric_records
            if record["control_role"] == "NO_GEOMETRY_CONTROL"
        ),
        "all_out_of_library_conditions_return_ABSTAIN_before_threshold_application": (
            abstention_rate == 1.0
        ),
    }
    return {
        "threshold": threshold,
        "decisions": decisions,
        "preserve_recall": preserve_recall,
        "reject_recall": reject_recall,
        "minimum_class_recall": min(preserve_recall, reject_recall),
        "balanced_accuracy": (preserve_recall + reject_recall) / 2.0,
        "out_of_library_abstention_rate": abstention_rate,
        "hard_constraints": hard_constraints,
        "hard_constraints_passed": all(hard_constraints.values()),
    }


def select_calibration_threshold(
    metric_records: Sequence[dict[str, Any]],
) -> tuple[float, list[dict[str, Any]]]:
    binary_scores = [
        _finite_number(record.get("PS_v1"), field="PS_v1")
        for record in metric_records
        if record.get("expected_decision") in {"PRESERVE", "REJECT"}
    ]
    if not binary_scores:
        raise ValueError("calibration support contains no binary PS_v1 values")
    candidates = sorted({0.0, 1.0, *binary_scores})
    rows = [_candidate_row(threshold, metric_records) for threshold in candidates]
    passing = [row for row in rows if row["hard_constraints_passed"]]
    if not passing:
        raise ValueError("no candidate threshold satisfies the frozen hard constraints")
    selected = max(
        passing,
        key=lambda row: (
            float(row["minimum_class_recall"]),
            float(row["balanced_accuracy"]),
            float(row["threshold"]),
        ),
    )
    selected_threshold = float(selected["threshold"])
    for row in rows:
        row["selected"] = float(row["threshold"]) == selected_threshold
    return selected_threshold, rows


def _validate_upstream(
    *,
    protocol: dict[str, Any],
    formal_metric_protocol: dict[str, Any],
    generator_validation: dict[str, Any],
    analysis_spec: dict[str, Any],
) -> None:
    formal_validation = validate_formal_metric_protocol(formal_metric_protocol)
    if not formal_validation["valid"]:
        raise ValueError("formal metric protocol validation failed")
    generator_result = validate_generator_validation_report(
        generator_validation,
        protocol=protocol,
    )
    if not generator_result["valid"]:
        raise ValueError(
            "generator validation failed: " + ", ".join(generator_result["errors"])
        )
    analysis_result = validate_known_geometry_analysis_spec(
        analysis_spec,
        protocol=protocol,
        formal_metric_protocol=formal_metric_protocol,
        generator_validation=generator_validation,
    )
    if not analysis_result["valid"]:
        raise ValueError(
            "analysis specification validation failed: "
            + ", ".join(analysis_result["errors"])
        )


def build_known_geometry_calibration_lock(
    *,
    protocol: dict[str, Any],
    formal_metric_protocol: dict[str, Any],
    generator_validation: dict[str, Any],
    analysis_spec: dict[str, Any],
) -> dict[str, Any]:
    _validate_upstream(
        protocol=protocol,
        formal_metric_protocol=formal_metric_protocol,
        generator_validation=generator_validation,
        analysis_spec=analysis_spec,
    )
    population = analysis_spec["analysis_population"]
    metric_policy = analysis_spec["observer_and_metric_policy"]
    scale_index = int(population["calibration_scale_latent_index"])
    threshold_index = int(population["calibration_threshold_latent_index"])
    if scale_index == threshold_index:
        raise ValueError("calibration scale and threshold latent supports must be disjoint")
    conditions = _condition_map(protocol)
    condition_ids = sorted(conditions)
    scale_condition_ids = sorted(
        condition_id
        for condition_id, condition in conditions.items()
        if condition["role"] == "PRESERVING_CONTROL"
    )
    if scale_condition_ids != ["cycle_identity", "line_identity"]:
        raise ValueError("calibration scale support must contain exact preserving controls")

    scale_expected: list[float] = []
    scale_observed: list[float] = []
    scale_records: list[dict[str, Any]] = []
    for condition_id in scale_condition_ids:
        expected, observed, record = _case_vectors(
            protocol=protocol,
            analysis_spec=analysis_spec,
            condition_id=condition_id,
            latent_index=scale_index,
        )
        scale_expected.extend(expected)
        scale_observed.extend(observed)
        scale_records.append(record)
    numeric_digits = int(metric_policy["locked_numeric_round_digits"])
    selected_scale = round(
        formal_calibration_scale(scale_expected, scale_observed),
        numeric_digits,
    )
    if selected_scale <= 0.0:
        raise ValueError("rounded calibration scale must remain positive")

    threshold_records: list[dict[str, Any]] = []
    metric_records: list[dict[str, Any]] = []
    for condition_id in condition_ids:
        expected, observed, record = _case_vectors(
            protocol=protocol,
            analysis_spec=analysis_spec,
            condition_id=condition_id,
            latent_index=threshold_index,
        )
        metric = formal_projection_shadow(
            expected,
            observed,
            scale_fit=selected_scale,
        )
        threshold_records.append(record)
        metric_records.append(
            {
                **record,
                "metric_id": "PS_v1",
                "metric_direction": "higher_is_better",
                "PS_v1": round(float(metric["ps"]), numeric_digits),
                "PSE_v1": round(float(metric["pse"]), numeric_digits),
            }
        )
    selected_threshold, candidate_rows = select_calibration_threshold(metric_records)
    selected_threshold = round(selected_threshold, numeric_digits)
    scale_support = _support_summary(
        support_kind="scale_support",
        latent_index=scale_index,
        records=scale_records,
    )
    threshold_support = _support_summary(
        support_kind="threshold_support",
        latent_index=threshold_index,
        records=threshold_records,
    )
    scale_latent_ids = set(scale_support["latent_instance_ids"])
    threshold_latent_ids = set(threshold_support["latent_instance_ids"])
    overlap = sorted(scale_latent_ids.intersection(threshold_latent_ids))
    if overlap:
        raise ValueError("calibration scale and threshold latent instance overlap")
    combined_binding = {
        "scale_support_id": scale_support["support_id"],
        "scale_support_canonical_sha256": scale_support["canonical_sha256"],
        "threshold_support_id": threshold_support["support_id"],
        "threshold_support_canonical_sha256": threshold_support["canonical_sha256"],
        "latent_instance_overlap": overlap,
    }
    combined_sha256 = canonical_json_sha256(combined_binding)
    calibration_support = {
        "support_id": f"known_geometry_calibration_support_v1_{combined_sha256[:20]}",
        "canonical_sha256": combined_sha256,
        "canonical_sha256_hash_scope": (
            "canonical_scale_and_threshold_support_bindings_and_overlap"
        ),
        "scale_support_id": scale_support["support_id"],
        "threshold_support_id": threshold_support["support_id"],
        "scale_threshold_latent_instance_overlap_count": len(overlap),
        "scale_threshold_latent_instance_overlap": overlap,
    }
    candidate_sha256 = _canonical_json_value_sha256(candidate_rows)
    lock_identity = {
        "protocol_canonical_sha256": canonical_json_sha256(protocol),
        "generator_validation_canonical_sha256": canonical_json_sha256(
            generator_validation
        ),
        "analysis_spec_canonical_sha256": canonical_json_sha256(analysis_spec),
        "calibration_support_canonical_sha256": combined_sha256,
        "candidate_objective_table_canonical_sha256": candidate_sha256,
        "selected_PS_v1_scale": selected_scale,
        "selected_PS_v1_threshold": selected_threshold,
    }
    lock_identity_sha256 = canonical_json_sha256(lock_identity)
    return {
        "schema_version": CALIBRATION_LOCK_SCHEMA_VERSION,
        "calibration_lock_id": f"known_geometry_calibration_lock_v1_{lock_identity_sha256[:20]}",
        "evidence_class": CALIBRATION_LOCK_EVIDENCE_CLASS,
        "claim_classification": CALIBRATION_LOCK_CLAIM_CLASSIFICATION,
        "protocol_binding": {
            "protocol_id": protocol["protocol_id"],
            "canonical_sha256": canonical_json_sha256(protocol),
        },
        "formal_metric_binding": {
            "protocol_id": formal_metric_protocol["protocol_id"],
            "canonical_sha256": canonical_json_sha256(formal_metric_protocol),
        },
        "generator_validation_binding": {
            "generator_validation_id": generator_validation["generator_validation_id"],
            "canonical_sha256": canonical_json_sha256(generator_validation),
        },
        "analysis_spec_binding": {
            "analysis_spec_id": analysis_spec["analysis_spec_id"],
            "canonical_sha256": canonical_json_sha256(analysis_spec),
        },
        "metric_lock": {
            "primary_metric_id": "PS_v1",
            "companion_audit_metric_id": "PSE_v1",
            "metric_direction": "higher_is_better",
            "decision_rule_id": analysis_spec["decision_rule"]["rule_id"],
            "selected_PS_v1_scale": selected_scale,
            "selected_PS_v1_threshold": selected_threshold,
            "equality_decision": "PRESERVE",
            "numeric_round_digits": numeric_digits,
        },
        "selected_PS_v1_scale": selected_scale,
        "selected_PS_v1_threshold": selected_threshold,
        "scale_support": scale_support,
        "threshold_support": threshold_support,
        "calibration_support": calibration_support,
        "calibration_metric_records": metric_records,
        "candidate_objective_table": candidate_rows,
        "candidate_objective_table_canonical_sha256": candidate_sha256,
        "candidate_objective_table_hash_scope": "canonical_candidate_objective_table_array",
        "selection_result": {
            "candidate_count": len(candidate_rows),
            "hard_passing_candidate_count": sum(
                bool(row["hard_constraints_passed"]) for row in candidate_rows
            ),
            "selected_threshold": selected_threshold,
            "selection_rules": analysis_spec["tie_break"]["ordered_rules"],
            "hard_constraints": analysis_spec["selection_objective"][
                "required_hard_constraints"
            ],
        },
        "calibration_passed": True,
        "raw_payloads_persisted": False,
        "raw_payload_content_rendered": False,
        "model_inference_used": False,
        "primary_evaluation_executed": False,
        "replication_executed": False,
        "held_out_evaluation_prerequisite_satisfied": True,
        "scientific_claim_ready": False,
        "limitations": [
            "calibration-only parameter lock; not held-out evaluation or replication evidence",
            "PS_v1 measures frame-relative pairwise distance preservation and does not establish topology or mechanism",
            "the lock uses deterministic synthetic known-geometry fixtures and no model inference",
            "primary evaluation and replication remain unexecuted and must not feed back into this lock",
        ],
    }


def validate_known_geometry_calibration_lock(
    lock: dict[str, Any],
    *,
    protocol: dict[str, Any],
    formal_metric_protocol: dict[str, Any],
    generator_validation: dict[str, Any],
    analysis_spec: dict[str, Any],
) -> dict[str, Any]:
    errors: list[str] = []
    expected: dict[str, Any] | None
    try:
        expected = build_known_geometry_calibration_lock(
            protocol=protocol,
            formal_metric_protocol=formal_metric_protocol,
            generator_validation=generator_validation,
            analysis_spec=analysis_spec,
        )
    except (KeyError, TypeError, ValueError) as error:
        expected = None
        errors.append(f"calibration_recomputation_error:{type(error).__name__}:{error}")
    if lock.get("schema_version") != CALIBRATION_LOCK_SCHEMA_VERSION:
        errors.append("invalid_calibration_lock_schema_version")
    if lock.get("evidence_class") != CALIBRATION_LOCK_EVIDENCE_CLASS:
        errors.append("invalid_calibration_lock_evidence_class")
    if lock.get("claim_classification") != CALIBRATION_LOCK_CLAIM_CLASSIFICATION:
        errors.append("invalid_calibration_lock_claim_classification")
    if lock.get("calibration_passed") is not True:
        errors.append("calibration_must_pass_before_lock_creation")
    false_fields = (
        "raw_payloads_persisted",
        "raw_payload_content_rendered",
        "model_inference_used",
        "primary_evaluation_executed",
        "replication_executed",
        "scientific_claim_ready",
    )
    if any(lock.get(field) is not False for field in false_fields):
        errors.append("calibration_lock_scope_or_claim_boundary_violation")
    if lock.get("held_out_evaluation_prerequisite_satisfied") is not True:
        errors.append("held_out_evaluation_prerequisite_not_satisfied")
    prohibited = sorted(
        PROHIBITED_PERSISTED_FIELDS.intersection(_iter_field_names(lock))
    )
    if prohibited:
        errors.append("calibration_lock_contains_raw_payload_fields")
    if expected is not None and canonical_json_sha256(lock) != canonical_json_sha256(expected):
        errors.append("calibration_lock_does_not_match_deterministic_recomputation")
    return {
        "schema_version": CALIBRATION_LOCK_VALIDATION_SCHEMA_VERSION,
        "evidence_class": "KNOWN_GEOMETRY_CALIBRATION_LOCK_SOFTWARE_CHECK",
        "claim_classification": "calibration_lock_validation_not_held_out_evidence",
        "valid": not errors,
        "errors": sorted(set(errors)),
        "calibration_lock_id": lock.get("calibration_lock_id"),
        "calibration_lock_canonical_sha256": canonical_json_sha256(lock),
        "expected_calibration_lock_canonical_sha256": (
            canonical_json_sha256(expected) if expected is not None else None
        ),
        "selected_PS_v1_scale": lock.get("selected_PS_v1_scale"),
        "selected_PS_v1_threshold": lock.get("selected_PS_v1_threshold"),
        "primary_evaluation_executed": False,
        "replication_executed": False,
        "scientific_claim_ready": False,
        "limitations": [
            "recomputes calibration-only values and exact upstream bindings",
            "does not execute or validate held-out primary evaluation, replication, or model geometry",
        ],
    }


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_package_manifest(lock_path: Path, lock: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": CALIBRATION_LOCK_PACKAGE_MANIFEST_SCHEMA_VERSION,
        "evidence_class": CALIBRATION_LOCK_EVIDENCE_CLASS,
        "claim_classification": CALIBRATION_LOCK_CLAIM_CLASSIFICATION,
        "calibration_lock_id": lock["calibration_lock_id"],
        "calibration_lock_canonical_sha256": canonical_json_sha256(lock),
        "analysis_spec_binding": lock["analysis_spec_binding"],
        "calibration_support": lock["calibration_support"],
        "exact_file_set": sorted(EXPECTED_PACKAGE_FILES),
        "files": [{"path": LOCK_FILENAME, "sha256": _sha256_file(lock_path)}],
        "raw_payloads_persisted": False,
        "primary_evaluation_executed": False,
        "replication_executed": False,
        "scientific_claim_ready": False,
    }


def write_known_geometry_calibration_lock_package(
    *,
    protocol: dict[str, Any],
    formal_metric_protocol: dict[str, Any],
    generator_validation: dict[str, Any],
    analysis_spec: dict[str, Any],
    output_dir: Path,
    repo_root: Path,
) -> dict[str, str]:
    declared_output = output_dir.expanduser()
    if declared_output.is_symlink():
        raise ValueError("calibration lock output directory must not be a symlink")
    resolved_output = declared_output.resolve()
    assert_path_outside_repo(resolved_output, repo_root.resolve())
    if resolved_output.exists():
        if not resolved_output.is_dir():
            raise ValueError("calibration lock output path must be a directory")
        if any(resolved_output.iterdir()):
            raise ValueError("calibration lock output directory must be absent or empty")
    else:
        resolved_output.mkdir(parents=True)
    lock = build_known_geometry_calibration_lock(
        protocol=protocol,
        formal_metric_protocol=formal_metric_protocol,
        generator_validation=generator_validation,
        analysis_spec=analysis_spec,
    )
    lock_path = resolved_output / LOCK_FILENAME
    write_json_object(lock_path, lock)
    manifest_path = resolved_output / MANIFEST_FILENAME
    write_json_object(manifest_path, build_package_manifest(lock_path, lock))
    return {
        "report_dir": str(resolved_output),
        "lock": str(lock_path),
        "manifest": str(manifest_path),
    }


def validate_known_geometry_calibration_lock_package(
    report_dir: Path,
    *,
    protocol: dict[str, Any],
    formal_metric_protocol: dict[str, Any],
    generator_validation: dict[str, Any],
    analysis_spec: dict[str, Any],
) -> dict[str, Any]:
    errors: list[str] = []
    declared_dir = report_dir.expanduser()
    resolved_dir = declared_dir.resolve()
    if declared_dir.is_symlink() or not resolved_dir.is_dir():
        errors.append("report_dir_missing_or_symlinked")
    elif any(path.is_symlink() for path in resolved_dir.rglob("*")):
        errors.append("package_contains_symlink")
    actual_files = (
        {path.name for path in resolved_dir.iterdir() if path.is_file()}
        if resolved_dir.is_dir()
        else set()
    )
    actual_dirs = (
        [path for path in resolved_dir.iterdir() if path.is_dir()]
        if resolved_dir.is_dir()
        else []
    )
    if actual_files != EXPECTED_PACKAGE_FILES or actual_dirs:
        errors.append("package_file_set_mismatch")
    lock: dict[str, Any] = {}
    manifest: dict[str, Any] = {}
    if not errors:
        try:
            lock = load_json_object(resolved_dir / LOCK_FILENAME)
            manifest = load_json_object(resolved_dir / MANIFEST_FILENAME)
        except (OSError, ValueError, json.JSONDecodeError) as error:
            errors.append(f"package_json_load_error:{type(error).__name__}")
    lock_validation = (
        validate_known_geometry_calibration_lock(
            lock,
            protocol=protocol,
            formal_metric_protocol=formal_metric_protocol,
            generator_validation=generator_validation,
            analysis_spec=analysis_spec,
        )
        if lock
        else {"valid": False, "errors": ["missing_calibration_lock"]}
    )
    if not lock_validation["valid"]:
        errors.extend(f"lock:{error}" for error in lock_validation["errors"])
    if manifest:
        if manifest.get("schema_version") != CALIBRATION_LOCK_PACKAGE_MANIFEST_SCHEMA_VERSION:
            errors.append("invalid_package_manifest_schema_version")
        if manifest.get("exact_file_set") != sorted(EXPECTED_PACKAGE_FILES):
            errors.append("manifest_exact_file_set_mismatch")
        expected_manifest = build_package_manifest(resolved_dir / LOCK_FILENAME, lock)
        if canonical_json_sha256(manifest) != canonical_json_sha256(expected_manifest):
            errors.append("package_manifest_does_not_match_lock")
    return {
        "schema_version": CALIBRATION_LOCK_PACKAGE_VALIDATION_SCHEMA_VERSION,
        "evidence_class": "KNOWN_GEOMETRY_CALIBRATION_LOCK_PACKAGE_CHECK",
        "claim_classification": "calibration_lock_package_validation_not_held_out_evidence",
        "report_dir": str(resolved_dir),
        "valid": not errors,
        "errors": sorted(set(errors)),
        "calibration_lock_id": lock.get("calibration_lock_id"),
        "calibration_lock_canonical_sha256": (
            canonical_json_sha256(lock) if lock else None
        ),
        "selected_PS_v1_scale": lock.get("selected_PS_v1_scale"),
        "selected_PS_v1_threshold": lock.get("selected_PS_v1_threshold"),
        "primary_evaluation_executed": False,
        "replication_executed": False,
        "scientific_claim_ready": False,
        "limitations": [
            "validates exact files, hashes, deterministic calibration recomputation, and raw-payload exclusion",
            "does not execute held-out primary evaluation, replication, or model geometry",
        ],
    }


def _resolve(repo_root: Path, path: Path) -> Path:
    return path.resolve() if path.is_absolute() else (repo_root / path).resolve()


def _load_inputs(
    *,
    repo_root: Path,
    protocol_path: Path,
    formal_metric_protocol_path: Path,
    analysis_spec_path: Path,
    generator_validation_path: Path | None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    protocol = load_json_object(_resolve(repo_root, protocol_path))
    formal_metric_protocol = load_json_object(
        _resolve(repo_root, formal_metric_protocol_path)
    )
    analysis_spec = load_json_object(_resolve(repo_root, analysis_spec_path))
    generator_validation = (
        build_generator_validation_report(protocol)
        if generator_validation_path is None
        else load_json_object(_resolve(repo_root, generator_validation_path))
    )
    _validate_upstream(
        protocol=protocol,
        formal_metric_protocol=formal_metric_protocol,
        generator_validation=generator_validation,
        analysis_spec=analysis_spec,
    )
    return protocol, formal_metric_protocol, generator_validation, analysis_spec


def _add_input_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--protocol", type=Path, default=KNOWN_GEOMETRY_PROTOCOL_PATH)
    parser.add_argument(
        "--formal-metric-protocol",
        type=Path,
        default=FORMAL_METRIC_PROTOCOL_PATH,
    )
    parser.add_argument("--analysis-spec", type=Path, default=ANALYSIS_SPEC_PATH)
    parser.add_argument(
        "--generator-validation",
        type=Path,
        help="Optional outside-Git Stage 2B report; deterministic regeneration is used when omitted.",
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Build the Stage 2D known-geometry calibration-only parameter lock."
    )
    _add_input_arguments(parser)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    repo_root = args.repo_root.resolve()
    try:
        protocol, formal, generator, analysis = _load_inputs(
            repo_root=repo_root,
            protocol_path=args.protocol,
            formal_metric_protocol_path=args.formal_metric_protocol,
            analysis_spec_path=args.analysis_spec,
            generator_validation_path=args.generator_validation,
        )
        paths = write_known_geometry_calibration_lock_package(
            protocol=protocol,
            formal_metric_protocol=formal,
            generator_validation=generator,
            analysis_spec=analysis,
            output_dir=args.output_dir,
            repo_root=repo_root,
        )
        validation = validate_known_geometry_calibration_lock_package(
            Path(paths["report_dir"]),
            protocol=protocol,
            formal_metric_protocol=formal,
            generator_validation=generator,
            analysis_spec=analysis,
        )
    except (OSError, RuntimeError, TypeError, ValueError, json.JSONDecodeError) as error:
        emit_validation_result(
            {
                "schema_version": "sno.known_geometry_calibration_lock_write.v1",
                "valid": False,
                "errors": [f"calibration_lock_write_error:{type(error).__name__}:{error}"],
                "primary_evaluation_executed": False,
                "replication_executed": False,
                "scientific_claim_ready": False,
            }
        )
        return
    emit_validation_result(
        {
            "schema_version": "sno.known_geometry_calibration_lock_write.v1",
            "valid": validation["valid"],
            "errors": validation["errors"],
            "paths": paths,
            "validation": validation,
            "primary_evaluation_executed": False,
            "replication_executed": False,
            "scientific_claim_ready": False,
        }
    )


def validate_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Validate a Stage 2D known-geometry calibration lock by deterministic "
            "in-memory recomputation or exact package inspection."
        )
    )
    _add_input_arguments(parser)
    parser.add_argument("--report-dir", type=Path)
    args = parser.parse_args(argv)
    repo_root = args.repo_root.resolve()
    try:
        protocol, formal, generator, analysis = _load_inputs(
            repo_root=repo_root,
            protocol_path=args.protocol,
            formal_metric_protocol_path=args.formal_metric_protocol,
            analysis_spec_path=args.analysis_spec,
            generator_validation_path=args.generator_validation,
        )
        if args.report_dir is None:
            lock = build_known_geometry_calibration_lock(
                protocol=protocol,
                formal_metric_protocol=formal,
                generator_validation=generator,
                analysis_spec=analysis,
            )
            validation = validate_known_geometry_calibration_lock(
                lock,
                protocol=protocol,
                formal_metric_protocol=formal,
                generator_validation=generator,
                analysis_spec=analysis,
            )
        else:
            validation = validate_known_geometry_calibration_lock_package(
                args.report_dir,
                protocol=protocol,
                formal_metric_protocol=formal,
                generator_validation=generator,
                analysis_spec=analysis,
            )
    except (OSError, RuntimeError, TypeError, ValueError, json.JSONDecodeError) as error:
        validation = {
            "schema_version": CALIBRATION_LOCK_PACKAGE_VALIDATION_SCHEMA_VERSION,
            "evidence_class": "KNOWN_GEOMETRY_CALIBRATION_LOCK_PACKAGE_CHECK",
            "claim_classification": "calibration_lock_package_validation_not_held_out_evidence",
            "valid": False,
            "errors": [f"calibration_lock_input_error:{type(error).__name__}:{error}"],
            "primary_evaluation_executed": False,
            "replication_executed": False,
            "scientific_claim_ready": False,
        }
    emit_validation_result(validation)


if __name__ == "__main__":
    main()
