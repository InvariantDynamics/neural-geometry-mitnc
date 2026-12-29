from __future__ import annotations

import argparse
import hashlib
import json
import math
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
)
from neural_geometry.known_geometry_calibration_lock import (
    EXPECTED_POINT_AXIS_COUNT,
    PROHIBITED_PERSISTED_FIELDS,
    _observer_output,
    _scoring_vectors,
)
from neural_geometry.known_geometry_generator import (
    GENERATOR_CONFIGURATION,
    GENERATOR_IMPLEMENTATION_ID,
    _family_points,
    _pairwise_euclidean,
    _permuted_distance_matrix,
    _rounded,
    _signed_unit,
    _unit_interval,
    observer_adapter_input,
)
from neural_geometry.known_geometry_v2_development_plan import (
    CHECK_ROLE,
    DEVELOPMENT_ROLE,
    FIT_SCALE_ROLE,
    FIT_THRESHOLD_ROLE,
    REPORT_FILENAME as PLAN_FILENAME,
    build_known_geometry_v2_development_plan,
    validate_known_geometry_v2_development_plan,
    validate_known_geometry_v2_development_plan_package,
)
from neural_geometry.known_geometry_v2_redesign import (
    V1_PROTOCOL_PATH,
    V2_REDESIGN_SPEC_PATH,
)


DEVELOPMENT_RUNNER_PREFLIGHT_SCHEMA_VERSION = (
    "sno.known_geometry_v2_development_runner_preflight.v1"
)
DEVELOPMENT_SUMMARY_SCHEMA_VERSION = (
    "sno.known_geometry_v2_development_sensitivity_summary.v1"
)
DEVELOPMENT_SUMMARY_VALIDATION_SCHEMA_VERSION = (
    "sno.known_geometry_v2_development_sensitivity_summary_validation.v1"
)
DEVELOPMENT_PACKAGE_MANIFEST_SCHEMA_VERSION = (
    "sno.known_geometry_v2_development_sensitivity_package_manifest.v1"
)
DEVELOPMENT_PACKAGE_VALIDATION_SCHEMA_VERSION = (
    "sno.known_geometry_v2_development_sensitivity_package_validation.v1"
)
DEVELOPMENT_RUNNER_IMPLEMENTATION_ID = (
    "known_geometry_v2_development_sensitivity_runner_v1"
)
DEVELOPMENT_EVIDENCE_CLASS = "DEVELOPMENT_ONLY_SYNTHETIC_SENSITIVITY_EVIDENCE"
DEVELOPMENT_CLAIM_CLASSIFICATION = (
    "development_sensitivity_not_calibration_held_out_replication_or_model_evidence"
)
SUMMARY_FILENAME = "development_sensitivity_summary.json"
MANIFEST_FILENAME = "report_package_manifest.json"
EXPECTED_PACKAGE_FILES = {SUMMARY_FILENAME, MANIFEST_FILENAME}
AUTHORIZATION_FLAG = "--authorize-v2-development-sensitivity-execution"
NUMERIC_ROUND_DIGITS = 12
EXPECTED_CONDITION_IDS = (
    "cycle_axis_collapse",
    "cycle_identity",
    "line_identity",
    "line_point_collapse",
    "no_geometry_control",
    "stratified_out_of_recognition_library",
)
SCALE_FIT_CONDITION_IDS = ("cycle_identity", "line_identity")
THRESHOLD_ELIGIBLE_DECISIONS = {"PRESERVE", "REJECT"}

RUNNER_CONFIGURATION: dict[str, Any] = {
    "runner_implementation_id": DEVELOPMENT_RUNNER_IMPLEMENTATION_ID,
    "authorized_input_role": DEVELOPMENT_ROLE,
    "scale_fit_role": FIT_SCALE_ROLE,
    "threshold_fit_role": FIT_THRESHOLD_ROLE,
    "check_role": CHECK_ROLE,
    "condition_ids": list(EXPECTED_CONDITION_IDS),
    "scale_fit_condition_ids": list(SCALE_FIT_CONDITION_IDS),
    "fit_check_execution_order": [FIT_SCALE_ROLE, FIT_THRESHOLD_ROLE, CHECK_ROLE],
    "global_scale_estimator": "sum(d_M*d_F)/sum(d_F^2)",
    "global_threshold_rule": (
        "midpoint_of_maximum_reject_PS_v1_and_minimum_preserve_PS_v1_"
        "when_strictly_separated"
    ),
    "out_of_library_rule": "ABSTAIN_before_threshold_application",
    "condition_or_family_specific_thresholds": "forbidden",
    "check_feedback_into_candidate_fit": "forbidden",
    "numeric_round_digits": NUMERIC_ROUND_DIGITS,
    "authorization_flag": AUTHORIZATION_FLAG,
    "expected_case_count": 1152,
    "expected_pair_observation_count": 106368,
    "persisted_file_set": sorted(EXPECTED_PACKAGE_FILES),
    "raw_payload_persistence": "forbidden",
    "per_case_metric_persistence": "forbidden",
    "failed_check_retry": "forbidden_without_new_preregistered_contract",
    "reserved_v2_split_access": "forbidden",
    "model_inference": "forbidden",
}

PROHIBITED_SUMMARY_FIELDS = PROHIBITED_PERSISTED_FIELDS.union(
    {
        "PSE_v1",
        "PS_v1",
        "case_records",
        "coordinates",
        "development_case_records",
        "development_metric_records",
        "expected_values",
        "metric_records",
        "observed_values",
        "pair_ids",
        "per_case_results",
        "point_ids",
    }
)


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


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _condition_map(protocol: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        str(condition["condition_id"]): condition
        for condition in protocol.get("conditions", [])
        if isinstance(condition, dict) and condition.get("condition_id")
    }


def _plan_role_for_cluster(plan: dict[str, Any], cluster_index: int) -> dict[str, Any]:
    internal_split = plan["development_population"]["internal_split"]
    for role in (internal_split["fit"], internal_split["check"]):
        if cluster_index in role["cluster_indices"]:
            return role
    raise ValueError(f"cluster index is outside the development split: {cluster_index}")


def _semantic_role(cluster_index: int) -> str:
    if cluster_index in range(0, 4):
        return FIT_SCALE_ROLE
    if cluster_index in range(4, 8):
        return FIT_THRESHOLD_ROLE
    if cluster_index in range(8, 16):
        return CHECK_ROLE
    raise ValueError(f"unsupported development cluster index: {cluster_index}")


def _seed_contract(plan: dict[str, Any], cluster_index: int) -> dict[str, int]:
    role = _plan_role_for_cluster(plan, cluster_index)
    position = role["cluster_indices"].index(cluster_index)
    return {
        namespace: int(values[position])
        for namespace, values in role["seed_namespaces"].items()
    }


def _missing_indices(seed: int, count: int, missing_count: int) -> set[int]:
    if missing_count < 0 or missing_count > count - 2:
        raise ValueError("missing-point count must retain at least two points")
    ranked = sorted(
        range(count),
        key=lambda index: (_unit_interval(seed, "missing", index), index),
    )
    return set(ranked[:missing_count])


def _noisy_points(
    points: list[list[float]],
    *,
    seed: int,
    amplitude: float,
) -> list[list[float]]:
    if not math.isfinite(amplitude) or amplitude < 0.0:
        raise ValueError("observation-noise amplitude must be finite and nonnegative")
    return [
        [
            _rounded(
                value
                + amplitude
                * _signed_unit(seed, "noise", point_index, axis_index)
            )
            for axis_index, value in enumerate(point)
        ]
        for point_index, point in enumerate(points)
    ]


def _v2_case_vectors(
    *,
    plan: dict[str, Any],
    protocol: dict[str, Any],
    analysis_spec: dict[str, Any],
    condition_id: str,
    cluster_index: int,
    nuisance_cell: dict[str, Any],
) -> tuple[list[float], list[float], dict[str, Any]]:
    conditions = _condition_map(protocol)
    if condition_id not in conditions or condition_id not in EXPECTED_CONDITION_IDS:
        raise ValueError(f"unsupported development condition: {condition_id}")
    condition = conditions[condition_id]
    seeds = _seed_contract(plan, cluster_index)
    count = int(GENERATOR_CONFIGURATION["point_count"])
    family_id = str(condition["family_id"])
    points, target_topology = _family_points(
        family_id,
        seeds["latent_generation"],
        count,
    )
    point_ids = [f"p{index:03d}" for index in range(count)]
    expected_matrix = _pairwise_euclidean(points)
    missing = _missing_indices(
        seeds["missingness"],
        count,
        int(nuisance_cell["missing_point_count"]),
    )
    noisy = _noisy_points(
        points,
        seed=seeds["observation_noise"],
        amplitude=float(nuisance_cell["observation_noise_amplitude"]),
    )
    retained_ids = [
        point_id for index, point_id in enumerate(point_ids) if index not in missing
    ]
    retained_points = [
        point for index, point in enumerate(noisy) if index not in missing
    ]
    transform_id = str(condition["transform_id"])
    if transform_id in {"identity", "unseen_family_holdout"}:
        frame_core: dict[str, Any] = {
            "schema_version": "sno.known_geometry_observed_frame.v1",
            "representation": "coordinates_2d",
            "point_ids": retained_ids,
            "coordinates_2d": retained_points,
        }
    elif transform_id == "collapse_to_point":
        frame_core = {
            "schema_version": "sno.known_geometry_observed_frame.v1",
            "representation": "coordinates_2d",
            "point_ids": retained_ids,
            "coordinates_2d": [[0.0, 0.0] for _ in retained_ids],
        }
    elif transform_id == "x_axis_projection":
        frame_core = {
            "schema_version": "sno.known_geometry_observed_frame.v1",
            "representation": "coordinates_2d",
            "point_ids": retained_ids,
            "coordinates_2d": [[point[0], 0.0] for point in retained_points],
        }
    elif transform_id == "seeded_distance_permutation":
        frame_core = {
            "schema_version": "sno.known_geometry_observed_frame.v1",
            "representation": "pairwise_distance_matrix",
            "point_ids": retained_ids,
            "pairwise_distances": _permuted_distance_matrix(
                len(retained_ids),
                seeds["control_transform"],
            ),
        }
    else:
        raise ValueError(f"unsupported development transform: {transform_id}")
    observed_frame = {
        "frame_id": f"frame_{canonical_json_sha256(frame_core)[:20]}",
        **frame_core,
    }
    latent_instance_id = (
        f"v2_development_{family_id}_{seeds['latent_generation']}"
    )
    target = {
        "schema_version": "sno.known_geometry_scoring_target.v1",
        "condition_id": condition_id,
        "control_role": condition["role"],
        "expected_decision": condition["expected_decision"],
        "family_id": family_id,
        "latent_instance_id": latent_instance_id,
        "target_topology": target_topology,
        "expected_pairwise_distances": expected_matrix,
    }
    adapter_input = observer_adapter_input({"observed_frame": observed_frame})
    metric_policy = analysis_spec["observer_and_metric_policy"]
    observer = _observer_output(
        adapter_input,
        expected_axis_count=EXPECTED_POINT_AXIS_COUNT,
        distance_round_digits=int(metric_policy["observed_distance_round_digits"]),
    )
    expected, observed, binding = _scoring_vectors(observer, target)
    case_identity = {
        "development_plan_id": plan["development_plan_id"],
        "support_role": _semantic_role(cluster_index),
        "cluster_index": cluster_index,
        "cell_id": nuisance_cell["cell_id"],
        "condition_id": condition_id,
        "seeds": seeds,
        "scoring_support_canonical_sha256": binding[
            "scoring_support_canonical_sha256"
        ],
    }
    case_sha256 = canonical_json_sha256(case_identity)
    record = {
        "support_case_id": f"known_geometry_v2_development_case_v1_{case_sha256[:20]}",
        "support_case_canonical_sha256": case_sha256,
        "support_role": _semantic_role(cluster_index),
        "cluster_index": cluster_index,
        "cell_id": nuisance_cell["cell_id"],
        "condition_id": condition_id,
        "family_id": family_id,
        "control_role": condition["role"],
        "expected_decision": condition["expected_decision"],
        "latent_instance_id": latent_instance_id,
        "pair_count": binding["pair_count"],
        "observer_output_canonical_sha256": binding[
            "observer_output_canonical_sha256"
        ],
        "scoring_support_canonical_sha256": binding[
            "scoring_support_canonical_sha256"
        ],
        "nuisance_configuration_canonical_sha256": canonical_json_sha256(
            {
                "cell_id": nuisance_cell["cell_id"],
                "observation_noise_amplitude": nuisance_cell[
                    "observation_noise_amplitude"
                ],
                "missing_point_count": nuisance_cell["missing_point_count"],
                "observation_noise_seed": seeds["observation_noise"],
                "missingness_seed": seeds["missingness"],
            }
        ),
    }
    return expected, observed, record


def _metric_record(
    *,
    expected: Sequence[float],
    observed: Sequence[float],
    record: dict[str, Any],
    scale: float,
) -> dict[str, Any]:
    metric = formal_projection_shadow(expected, observed, scale_fit=scale)
    ps_value = round(float(metric["ps"]), NUMERIC_ROUND_DIGITS)
    pse_value = round(float(metric["pse"]), NUMERIC_ROUND_DIGITS)
    metric_binding = canonical_json_sha256(
        {
            "support_case_canonical_sha256": record[
                "support_case_canonical_sha256"
            ],
            "global_scale": scale,
            "primary_metric_id": "PS_v1",
            "companion_audit_metric_id": "PSE_v1",
            "primary_metric_value": ps_value,
            "companion_audit_metric_value": pse_value,
        }
    )
    return {
        **record,
        "primary_metric_value": ps_value,
        "companion_audit_metric_value": pse_value,
        "metric_calculation_canonical_sha256": metric_binding,
    }


def _support_digest(
    *,
    support_kind: str,
    records: Sequence[dict[str, Any]],
) -> str:
    bindings = [
        {
            "support_case_id": record["support_case_id"],
            "support_case_canonical_sha256": record[
                "support_case_canonical_sha256"
            ],
            "observer_output_canonical_sha256": record[
                "observer_output_canonical_sha256"
            ],
            "metric_calculation_canonical_sha256": record.get(
                "metric_calculation_canonical_sha256"
            ),
            "support_role": record["support_role"],
            "cluster_index": record["cluster_index"],
            "cell_id": record["cell_id"],
            "condition_id": record["condition_id"],
            "pair_count": record["pair_count"],
        }
        for record in sorted(
            records,
            key=lambda item: (
                str(item["cell_id"]),
                int(item["cluster_index"]),
                str(item["condition_id"]),
            ),
        )
    ]
    return canonical_json_sha256(
        {"support_kind": support_kind, "case_bindings": bindings}
    )


def select_max_margin_midpoint(
    metric_records: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    preserving = [
        _finite_number(record.get("primary_metric_value"), field="primary_metric_value")
        for record in metric_records
        if record.get("expected_decision") == "PRESERVE"
    ]
    rejecting = [
        _finite_number(record.get("primary_metric_value"), field="primary_metric_value")
        for record in metric_records
        if record.get("expected_decision") == "REJECT"
    ]
    if not preserving or not rejecting:
        raise ValueError("max-margin threshold support requires preserve and reject cases")
    minimum_preserve = min(preserving)
    maximum_reject = max(rejecting)
    separation = minimum_preserve - maximum_reject
    if not maximum_reject < minimum_preserve:
        return {
            "strict_separation": False,
            "candidate": None,
            "minimum_preserve_score": minimum_preserve,
            "maximum_reject_score": maximum_reject,
            "class_separation": separation,
            "minimum_two_sided_fit_margin": None,
        }
    candidate = round(
        maximum_reject + separation / 2.0,
        NUMERIC_ROUND_DIGITS,
    )
    if not maximum_reject < candidate < minimum_preserve:
        return {
            "strict_separation": False,
            "candidate": None,
            "minimum_preserve_score": minimum_preserve,
            "maximum_reject_score": maximum_reject,
            "class_separation": separation,
            "minimum_two_sided_fit_margin": None,
        }
    return {
        "strict_separation": True,
        "candidate": candidate,
        "minimum_preserve_score": minimum_preserve,
        "maximum_reject_score": maximum_reject,
        "class_separation": separation,
        "minimum_two_sided_fit_margin": min(
            minimum_preserve - candidate,
            candidate - maximum_reject,
        ),
    }


def _decision(record: dict[str, Any], *, threshold: float) -> str:
    if record["expected_decision"] == "ABSTAIN":
        return "ABSTAIN"
    return (
        "PRESERVE"
        if float(record["primary_metric_value"]) >= threshold
        else "REJECT"
    )


def _v1_replay_diagnostic(metric_records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    binary_scores = {
        float(record["primary_metric_value"])
        for record in metric_records
        if record["expected_decision"] in THRESHOLD_ELIGIBLE_DECISIONS
    }
    candidates = sorted({0.0, 1.0, *binary_scores})
    passing: list[float] = []
    for candidate in candidates:
        if all(
            _decision(record, threshold=candidate) == record["expected_decision"]
            for record in metric_records
        ):
            passing.append(candidate)
    return {
        "ablation_id": "observed_score_candidate_v1_replay",
        "eligibility": "diagnostic_only",
        "candidate_count": len(candidates),
        "exact_decision_candidate_count": len(passing),
        "diagnostic_threshold": max(passing) if passing else None,
        "exact_decisions_passed": bool(passing),
        "promotion_eligible": False,
    }


def _family_scale_diagnostic(
    *,
    scale_cases: Sequence[dict[str, Any]],
    threshold_cases: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for family_id in ("stochastic_cycle", "stochastic_line"):
        family_scale_cases = [
            case
            for case in scale_cases
            if case["record"]["family_id"] == family_id
            and case["record"]["condition_id"] in SCALE_FIT_CONDITION_IDS
        ]
        family_threshold_cases = [
            case
            for case in threshold_cases
            if case["record"]["family_id"] == family_id
        ]
        expected = [
            value for case in family_scale_cases for value in case["expected"]
        ]
        observed = [
            value for case in family_scale_cases for value in case["observed"]
        ]
        scale = round(
            formal_calibration_scale(expected, observed),
            NUMERIC_ROUND_DIGITS,
        )
        records = [
            _metric_record(
                expected=case["expected"],
                observed=case["observed"],
                record=case["record"],
                scale=scale,
            )
            for case in family_threshold_cases
        ]
        threshold = select_max_margin_midpoint(records)
        rows.append(
            {
                "family_id": family_id,
                "diagnostic_scale": scale,
                "strict_class_separation": threshold["strict_separation"],
                "class_separation": threshold["class_separation"],
                "diagnostic_threshold": threshold["candidate"],
            }
        )
    return {
        "ablation_id": "one_scale_per_family",
        "eligibility": "diagnostic_only",
        "family_summaries": rows,
        "promotion_eligible": False,
    }


def summarize_check_cell(
    *,
    cell: dict[str, Any],
    metric_records: Sequence[dict[str, Any]],
    threshold: float,
) -> dict[str, Any]:
    preserving = [
        record for record in metric_records if record["expected_decision"] == "PRESERVE"
    ]
    rejecting = [
        record for record in metric_records if record["expected_decision"] == "REJECT"
    ]
    abstaining = [
        record for record in metric_records if record["expected_decision"] == "ABSTAIN"
    ]
    if not preserving or not rejecting or not abstaining:
        raise ValueError("check cell is missing an expected decision class")
    decisions = [_decision(record, threshold=threshold) for record in metric_records]
    expected = [str(record["expected_decision"]) for record in metric_records]
    matched = sum(actual == target for actual, target in zip(decisions, expected))
    minimum_preserve = min(float(record["primary_metric_value"]) for record in preserving)
    maximum_reject = max(float(record["primary_metric_value"]) for record in rejecting)
    preserve_margin = minimum_preserve - threshold
    reject_margin = threshold - maximum_reject
    family_margins: list[dict[str, Any]] = []
    for family_id in ("stochastic_cycle", "stochastic_line"):
        family_preserving = [
            record
            for record in preserving
            if record["family_id"] == family_id
        ]
        family_rejecting = [
            record for record in rejecting if record["family_id"] == family_id
        ]
        family_margins.append(
            {
                "family_id": family_id,
                "minimum_two_sided_class_margin": min(
                    min(float(record["primary_metric_value"]) for record in family_preserving)
                    - threshold,
                    threshold
                    - max(float(record["primary_metric_value"]) for record in family_rejecting),
                ),
            }
        )
    actual_counts = {
        decision: decisions.count(decision)
        for decision in ("PRESERVE", "REJECT", "ABSTAIN")
    }
    expected_counts = {
        decision: expected.count(decision)
        for decision in ("PRESERVE", "REJECT", "ABSTAIN")
    }
    preserve_recall = actual_counts["PRESERVE"] / len(preserving)
    reject_recall = actual_counts["REJECT"] / len(rejecting)
    return {
        "cell_id": cell["cell_id"],
        "observation_noise_amplitude": cell["observation_noise_amplitude"],
        "missing_point_count": cell["missing_point_count"],
        "check_case_count": len(metric_records),
        "check_pair_observation_count": sum(
            int(record["pair_count"]) for record in metric_records
        ),
        "expected_decision_counts": expected_counts,
        "actual_decision_counts": actual_counts,
        "matched_decision_count": matched,
        "exact_control_decisions_passed": matched == len(metric_records),
        "minimum_preserve_score": minimum_preserve,
        "maximum_reject_score": maximum_reject,
        "preserve_margin": preserve_margin,
        "reject_margin": reject_margin,
        "minimum_two_sided_class_margin": min(preserve_margin, reject_margin),
        "preserve_recall": preserve_recall,
        "reject_recall": reject_recall,
        "balanced_accuracy": (preserve_recall + reject_recall) / 2.0,
        "out_of_library_abstention_rate": (
            actual_counts["ABSTAIN"] / len(abstaining)
        ),
        "family_specific_minimum_margins": family_margins,
    }


def _summary_execution_id(summary: dict[str, Any]) -> str:
    identity = {key: value for key, value in summary.items() if key != "development_execution_id"}
    return "known_geometry_v2_development_execution_v1_" + canonical_json_sha256(
        identity
    )[:20]


def _summary_base(
    *,
    plan: dict[str, Any],
    fit_support_digest: str,
    check_support_digest: str | None,
    global_scale: float,
    global_threshold: float | None,
    cell_summaries: list[dict[str, Any]],
    minimum_margin: float | None,
    exact_decisions: bool,
    diagnostics: list[dict[str, Any]],
    outcome_status: str,
    executed_case_count: int,
    executed_pair_count: int,
) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "schema_version": DEVELOPMENT_SUMMARY_SCHEMA_VERSION,
        "development_execution_id": "",
        "development_plan_binding": {
            "development_plan_id": plan["development_plan_id"],
            "canonical_sha256": canonical_json_sha256(plan),
        },
        "generator_binding": {
            "generator_implementation_id": GENERATOR_IMPLEMENTATION_ID,
            "generator_configuration_canonical_sha256": canonical_json_sha256(
                GENERATOR_CONFIGURATION
            ),
            "runner_implementation_id": DEVELOPMENT_RUNNER_IMPLEMENTATION_ID,
            "runner_configuration_canonical_sha256": canonical_json_sha256(
                RUNNER_CONFIGURATION
            ),
        },
        "fit_support_digest": fit_support_digest,
        "check_support_digest": check_support_digest,
        "global_scale_candidate": global_scale,
        "global_threshold_candidate": global_threshold,
        "nuisance_cell_summaries": cell_summaries,
        "minimum_two_sided_class_margin": minimum_margin,
        "exact_control_decisions_passed": exact_decisions,
        "diagnostic_ablation_summaries": diagnostics,
        "outcome_status": outcome_status,
        "evidence_class": DEVELOPMENT_EVIDENCE_CLASS,
        "claim_classification": DEVELOPMENT_CLAIM_CLASSIFICATION,
        "development_execution_authorized": True,
        "executed_input_role": DEVELOPMENT_ROLE,
        "executed_case_count": executed_case_count,
        "executed_pair_observation_count": executed_pair_count,
        "v1_primary_payloads_read": False,
        "reserved_v2_split_payloads_read": False,
        "v2_calibration_authorized": False,
        "v2_primary_evaluation_authorized": False,
        "v2_replication_authorized": False,
        "model_inference_used": False,
        "raw_payloads_persisted": False,
        "per_case_metric_rows_persisted": False,
        "scientific_claim_ready": False,
        "limitations": [
            "development-only synthetic sensitivity evidence; not calibration, held-out, replication, or model evidence",
            "raw coordinates, observed frames, expected distances, and per-case metric rows are excluded from persistence",
            "a passing development gate authorizes only separate v2 preregistration planning",
        ],
    }
    summary["development_execution_id"] = _summary_execution_id(summary)
    return summary


def execute_development_sensitivity(
    *,
    plan: dict[str, Any],
    redesign_spec: dict[str, Any],
    v1_protocol: dict[str, Any],
    v1_analysis_spec: dict[str, Any],
    formal_metric_protocol: dict[str, Any],
    authorize_v2_development_sensitivity_execution: bool,
) -> dict[str, Any]:
    if authorize_v2_development_sensitivity_execution is not True:
        raise ValueError(
            "V2_REDESIGN_DEVELOPMENT requires explicit execution authorization"
        )
    plan_validation = validate_known_geometry_v2_development_plan(
        plan,
        redesign_spec=redesign_spec,
        v1_protocol=v1_protocol,
        v1_analysis_spec=v1_analysis_spec,
    )
    if not plan_validation["valid"]:
        raise ValueError(
            "development plan validation failed: "
            + ", ".join(plan_validation["errors"])
        )
    formal_validation = validate_formal_metric_protocol(formal_metric_protocol)
    if not formal_validation["valid"]:
        raise ValueError("formal metric protocol validation failed")
    if tuple(plan["development_population"]["condition_ids"]) != EXPECTED_CONDITION_IDS:
        raise ValueError("development condition order drift")

    cells = plan["nuisance_matrix"]["cells"]
    scale_cases: list[dict[str, Any]] = []
    scale_records: list[dict[str, Any]] = []
    scale_expected: list[float] = []
    scale_observed: list[float] = []
    for cell in cells:
        for cluster_index in range(0, 4):
            for condition_id in EXPECTED_CONDITION_IDS:
                expected, observed, record = _v2_case_vectors(
                    plan=plan,
                    protocol=v1_protocol,
                    analysis_spec=v1_analysis_spec,
                    condition_id=condition_id,
                    cluster_index=cluster_index,
                    nuisance_cell=cell,
                )
                scale_cases.append(
                    {"expected": expected, "observed": observed, "record": record}
                )
                scale_records.append(record)
                if condition_id in SCALE_FIT_CONDITION_IDS:
                    scale_expected.extend(expected)
                    scale_observed.extend(observed)
    global_scale = round(
        formal_calibration_scale(scale_expected, scale_observed),
        NUMERIC_ROUND_DIGITS,
    )
    if global_scale <= 0.0:
        raise ValueError("rounded global development scale must remain positive")

    threshold_cases: list[dict[str, Any]] = []
    threshold_records: list[dict[str, Any]] = []
    for cell in cells:
        for cluster_index in range(4, 8):
            for condition_id in EXPECTED_CONDITION_IDS:
                expected, observed, record = _v2_case_vectors(
                    plan=plan,
                    protocol=v1_protocol,
                    analysis_spec=v1_analysis_spec,
                    condition_id=condition_id,
                    cluster_index=cluster_index,
                    nuisance_cell=cell,
                )
                threshold_cases.append(
                    {"expected": expected, "observed": observed, "record": record}
                )
                threshold_records.append(
                    _metric_record(
                        expected=expected,
                        observed=observed,
                        record=record,
                        scale=global_scale,
                    )
                )
    fit_support_digest = canonical_json_sha256(
        {
            "scale_fit_support_digest": _support_digest(
                support_kind=FIT_SCALE_ROLE,
                records=scale_records,
            ),
            "threshold_fit_support_digest": _support_digest(
                support_kind=FIT_THRESHOLD_ROLE,
                records=threshold_records,
            ),
        }
    )
    diagnostics = [
        _v1_replay_diagnostic(threshold_records),
        _family_scale_diagnostic(
            scale_cases=scale_cases,
            threshold_cases=threshold_cases,
        ),
    ]
    threshold_selection = select_max_margin_midpoint(threshold_records)
    fit_case_count = len(scale_records) + len(threshold_records)
    fit_pair_count = sum(
        int(record["pair_count"])
        for record in [*scale_records, *threshold_records]
    )
    if not threshold_selection["strict_separation"]:
        return _summary_base(
            plan=plan,
            fit_support_digest=fit_support_digest,
            check_support_digest=None,
            global_scale=global_scale,
            global_threshold=None,
            cell_summaries=[],
            minimum_margin=None,
            exact_decisions=False,
            diagnostics=diagnostics,
            outcome_status="FAIL_FIT_CLASS_SEPARATION",
            executed_case_count=fit_case_count,
            executed_pair_count=fit_pair_count,
        )
    global_threshold = float(threshold_selection["candidate"])

    check_records: list[dict[str, Any]] = []
    cell_summaries: list[dict[str, Any]] = []
    for cell in cells:
        cell_records: list[dict[str, Any]] = []
        for cluster_index in range(8, 16):
            for condition_id in EXPECTED_CONDITION_IDS:
                expected, observed, record = _v2_case_vectors(
                    plan=plan,
                    protocol=v1_protocol,
                    analysis_spec=v1_analysis_spec,
                    condition_id=condition_id,
                    cluster_index=cluster_index,
                    nuisance_cell=cell,
                )
                metric_record = _metric_record(
                    expected=expected,
                    observed=observed,
                    record=record,
                    scale=global_scale,
                )
                cell_records.append(metric_record)
                check_records.append(metric_record)
        cell_summaries.append(
            summarize_check_cell(
                cell=cell,
                metric_records=cell_records,
                threshold=global_threshold,
            )
        )
    check_support_digest = _support_digest(
        support_kind=CHECK_ROLE,
        records=check_records,
    )
    exact_decisions = all(
        cell["exact_control_decisions_passed"] for cell in cell_summaries
    )
    minimum_margin = min(
        float(cell["minimum_two_sided_class_margin"])
        for cell in cell_summaries
    )
    passed = exact_decisions and minimum_margin > 0.0
    return _summary_base(
        plan=plan,
        fit_support_digest=fit_support_digest,
        check_support_digest=check_support_digest,
        global_scale=global_scale,
        global_threshold=global_threshold,
        cell_summaries=cell_summaries,
        minimum_margin=minimum_margin,
        exact_decisions=exact_decisions,
        diagnostics=diagnostics,
        outcome_status=("PASS_DEVELOPMENT_GATE" if passed else "FAIL_DEVELOPMENT_GATE"),
        executed_case_count=fit_case_count + len(check_records),
        executed_pair_count=(
            fit_pair_count
            + sum(int(record["pair_count"]) for record in check_records)
        ),
    )


def build_development_runner_preflight(
    *,
    plan: dict[str, Any],
    plan_dir: Path | None,
    repo_root: Path,
    redesign_spec: dict[str, Any],
    v1_protocol: dict[str, Any],
    v1_analysis_spec: dict[str, Any],
    formal_metric_protocol: dict[str, Any],
) -> dict[str, Any]:
    errors: list[str] = []
    plan_package_validation: dict[str, Any] | None = None
    if plan_dir is not None:
        plan_package_validation = validate_known_geometry_v2_development_plan_package(
            plan_dir,
            repo_root=repo_root,
            redesign_spec=redesign_spec,
            v1_protocol=v1_protocol,
            v1_analysis_spec=v1_analysis_spec,
        )
        if not plan_package_validation["valid"]:
            errors.extend(
                f"plan_package:{error}"
                for error in plan_package_validation["errors"]
            )
    formal_validation = validate_formal_metric_protocol(formal_metric_protocol)
    if not formal_validation["valid"]:
        errors.append("formal_metric_protocol_validation_failed")
    if plan:
        expected_plan = build_known_geometry_v2_development_plan(
            redesign_spec=redesign_spec,
            v1_protocol=v1_protocol,
            v1_analysis_spec=v1_analysis_spec,
        )
        if canonical_json_sha256(plan) != canonical_json_sha256(expected_plan):
            errors.append("development_plan_builder_mismatch")
        if plan["workload_totals"]["case_count"] != RUNNER_CONFIGURATION[
            "expected_case_count"
        ]:
            errors.append("runner_case_count_binding_mismatch")
        if plan["workload_totals"]["pair_observation_count"] != (
            RUNNER_CONFIGURATION["expected_pair_observation_count"]
        ):
            errors.append("runner_pair_count_binding_mismatch")
        if plan["execution_authorization_gate"]["required_flag"] != (
            AUTHORIZATION_FLAG
        ):
            errors.append("runner_authorization_flag_binding_mismatch")
        if plan["future_execution_artifact_contract"]["exact_file_set"] != sorted(
            EXPECTED_PACKAGE_FILES
        ):
            errors.append("runner_package_file_set_binding_mismatch")
    return {
        "schema_version": DEVELOPMENT_RUNNER_PREFLIGHT_SCHEMA_VERSION,
        "evidence_class": "DEVELOPMENT_RUNNER_SOFTWARE_PREFLIGHT",
        "claim_classification": (
            "runner_preflight_not_development_calibration_or_held_out_evidence"
        ),
        "valid": not errors,
        "errors": sorted(set(errors)),
        "runner_implementation_id": DEVELOPMENT_RUNNER_IMPLEMENTATION_ID,
        "runner_configuration_canonical_sha256": canonical_json_sha256(
            RUNNER_CONFIGURATION
        ),
        "development_plan_id": plan.get("development_plan_id"),
        "development_plan_canonical_sha256": (
            canonical_json_sha256(plan) if plan else None
        ),
        "plan_source": (
            "outside_git_exact_package"
            if plan_dir is not None
            else "deterministic_in_memory_builder"
        ),
        "plan_package_valid": (
            plan_package_validation["valid"]
            if plan_package_validation is not None
            else None
        ),
        "development_runner_ready": not errors,
        "development_execution_authorized": False,
        "execution_requires_explicit_authorization": True,
        "required_authorization_flag": AUTHORIZATION_FLAG,
        "development_payloads_generated": False,
        "development_measurements_executed": False,
        "v1_primary_payloads_read": False,
        "reserved_v2_split_payloads_read": False,
        "v2_calibration_authorized": False,
        "v2_primary_evaluation_authorized": False,
        "v2_replication_authorized": False,
        "model_inference_used": False,
        "scientific_claim_ready": False,
        "next_step": "explicit_user_authorization_for_v2_development_execution",
        "limitations": [
            "preflights the runner, plan binding, and output contract without generating development fixtures",
            "does not select a numeric scale or threshold or read any held-out support",
        ],
    }


def validate_development_summary(
    summary: dict[str, Any],
    *,
    plan: dict[str, Any],
) -> dict[str, Any]:
    errors: list[str] = []
    required_fields = set(
        plan["future_execution_artifact_contract"]["summary_required_fields"]
    )
    if not required_fields.issubset(summary):
        errors.append("development_summary_missing_required_fields")
    if summary.get("schema_version") != DEVELOPMENT_SUMMARY_SCHEMA_VERSION:
        errors.append("invalid_development_summary_schema_version")
    if summary.get("evidence_class") != DEVELOPMENT_EVIDENCE_CLASS:
        errors.append("invalid_development_summary_evidence_class")
    if summary.get("claim_classification") != DEVELOPMENT_CLAIM_CLASSIFICATION:
        errors.append("invalid_development_summary_claim_classification")
    if summary.get("scientific_claim_ready") is not False:
        errors.append("scientific_claim_ready_must_be_false")
    if (
        summary.get("development_execution_authorized") is not True
        or summary.get("executed_input_role") != DEVELOPMENT_ROLE
    ):
        errors.append("development_execution_authorization_receipt_mismatch")
    false_fields = (
        "v1_primary_payloads_read",
        "reserved_v2_split_payloads_read",
        "v2_calibration_authorized",
        "v2_primary_evaluation_authorized",
        "v2_replication_authorized",
        "model_inference_used",
        "raw_payloads_persisted",
        "per_case_metric_rows_persisted",
        "scientific_claim_ready",
    )
    if any(summary.get(field) is not False for field in false_fields):
        errors.append("development_summary_boundary_flag_mismatch")
    if summary.get("development_plan_binding") != {
        "development_plan_id": plan["development_plan_id"],
        "canonical_sha256": canonical_json_sha256(plan),
    }:
        errors.append("development_summary_plan_binding_mismatch")
    generator_binding = summary.get("generator_binding")
    if (
        not isinstance(generator_binding, dict)
        or generator_binding.get("runner_implementation_id")
        != DEVELOPMENT_RUNNER_IMPLEMENTATION_ID
        or generator_binding.get("runner_configuration_canonical_sha256")
        != canonical_json_sha256(RUNNER_CONFIGURATION)
        or generator_binding.get("generator_implementation_id")
        != GENERATOR_IMPLEMENTATION_ID
        or generator_binding.get("generator_configuration_canonical_sha256")
        != canonical_json_sha256(GENERATOR_CONFIGURATION)
    ):
        errors.append("development_summary_generator_binding_mismatch")
    prohibited = sorted(
        PROHIBITED_SUMMARY_FIELDS.intersection(_iter_field_names(summary))
    )
    if prohibited:
        errors.append("development_summary_contains_raw_or_per_case_fields")
    if summary.get("development_execution_id") != _summary_execution_id(summary):
        errors.append("development_execution_id_mismatch")
    try:
        scale = _finite_number(
            summary.get("global_scale_candidate"),
            field="global_scale_candidate",
        )
        if scale <= 0.0:
            errors.append("global_scale_candidate_must_be_positive")
    except ValueError:
        errors.append("invalid_global_scale_candidate")

    outcome = summary.get("outcome_status")
    cells = summary.get("nuisance_cell_summaries")
    if not isinstance(cells, list):
        cells = []
        errors.append("invalid_nuisance_cell_summaries")
    if outcome == "FAIL_FIT_CLASS_SEPARATION":
        if (
            summary.get("global_threshold_candidate") is not None
            or summary.get("check_support_digest") is not None
            or cells
            or summary.get("minimum_two_sided_class_margin") is not None
            or summary.get("exact_control_decisions_passed") is not False
        ):
            errors.append("fit_failure_summary_shape_mismatch")
        try:
            if int(summary.get("executed_case_count", -1)) != 576:
                errors.append("fit_failure_executed_case_count_mismatch")
            if int(summary.get("executed_pair_observation_count", -1)) != 53184:
                errors.append("fit_failure_executed_pair_count_mismatch")
        except (TypeError, ValueError):
            errors.append("fit_failure_execution_count_invalid")
    elif outcome in {"PASS_DEVELOPMENT_GATE", "FAIL_DEVELOPMENT_GATE"}:
        try:
            threshold = _finite_number(
                summary.get("global_threshold_candidate"),
                field="global_threshold_candidate",
            )
            if not 0.0 <= threshold <= 1.0:
                errors.append("global_threshold_candidate_out_of_bounds")
        except ValueError:
            errors.append("invalid_global_threshold_candidate")
        if len(cells) != 12:
            errors.append("development_summary_nuisance_cell_count_mismatch")
        else:
            try:
                expected_cells = plan["nuisance_matrix"]["cells"]
                if [cell.get("cell_id") for cell in cells] != [
                    cell["cell_id"] for cell in expected_cells
                ]:
                    errors.append("development_summary_nuisance_cell_order_mismatch")
                if sum(int(cell.get("check_case_count", 0)) for cell in cells) != 576:
                    errors.append("development_summary_check_case_count_mismatch")
                if (
                    sum(
                        int(cell.get("check_pair_observation_count", 0))
                        for cell in cells
                    )
                    != 53184
                ):
                    errors.append("development_summary_check_pair_count_mismatch")
                exact = all(
                    cell.get("exact_control_decisions_passed") is True
                    for cell in cells
                )
                if summary.get("exact_control_decisions_passed") is not exact:
                    errors.append(
                        "development_summary_exact_decision_aggregate_mismatch"
                    )
                margins = [
                    _finite_number(
                        cell.get("minimum_two_sided_class_margin"),
                        field="minimum_two_sided_class_margin",
                    )
                    for cell in cells
                ]
                if summary.get("minimum_two_sided_class_margin") != min(margins):
                    errors.append("development_summary_minimum_margin_mismatch")
                passed = exact and min(margins) > 0.0
                expected_outcome = (
                    "PASS_DEVELOPMENT_GATE"
                    if passed
                    else "FAIL_DEVELOPMENT_GATE"
                )
                if outcome != expected_outcome:
                    errors.append("development_summary_outcome_mismatch")
            except (KeyError, TypeError, ValueError):
                errors.append("invalid_development_nuisance_cell_summary")
        try:
            if int(summary.get("executed_case_count", -1)) != 1152:
                errors.append("development_summary_executed_case_count_mismatch")
            if int(summary.get("executed_pair_observation_count", -1)) != 106368:
                errors.append("development_summary_executed_pair_count_mismatch")
        except (TypeError, ValueError):
            errors.append("development_summary_execution_count_invalid")
    else:
        errors.append("invalid_development_outcome_status")
    diagnostics = summary.get("diagnostic_ablation_summaries")
    if (
        not isinstance(diagnostics, list)
        or [item.get("ablation_id") for item in diagnostics if isinstance(item, dict)]
        != ["observed_score_candidate_v1_replay", "one_scale_per_family"]
        or any(
            not isinstance(item, dict)
            or item.get("eligibility") != "diagnostic_only"
            or item.get("promotion_eligible") is not False
            for item in diagnostics
        )
    ):
        errors.append("development_diagnostic_ablation_boundary_mismatch")
    return {
        "schema_version": DEVELOPMENT_SUMMARY_VALIDATION_SCHEMA_VERSION,
        "evidence_class": "DEVELOPMENT_SUMMARY_VALIDATION",
        "claim_classification": DEVELOPMENT_CLAIM_CLASSIFICATION,
        "valid": not errors,
        "errors": sorted(set(errors)),
        "development_execution_id": summary.get("development_execution_id"),
        "development_summary_canonical_sha256": canonical_json_sha256(summary),
        "outcome_status": outcome,
        "development_payloads_recomputed": False,
        "v1_primary_payloads_read": False,
        "reserved_v2_split_payloads_read": False,
        "v2_calibration_authorized": False,
        "v2_primary_evaluation_authorized": False,
        "v2_replication_authorized": False,
        "model_inference_used": False,
        "scientific_claim_ready": False,
    }


def build_package_manifest(
    summary_path: Path,
    summary: dict[str, Any],
) -> dict[str, Any]:
    return {
        "schema_version": DEVELOPMENT_PACKAGE_MANIFEST_SCHEMA_VERSION,
        "evidence_class": DEVELOPMENT_EVIDENCE_CLASS,
        "claim_classification": DEVELOPMENT_CLAIM_CLASSIFICATION,
        "development_execution_id": summary["development_execution_id"],
        "development_summary_canonical_sha256": canonical_json_sha256(summary),
        "development_plan_binding": summary["development_plan_binding"],
        "exact_file_set": sorted(EXPECTED_PACKAGE_FILES),
        "files": [{"path": SUMMARY_FILENAME, "sha256": _sha256_file(summary_path)}],
        "outcome_status": summary["outcome_status"],
        "raw_payloads_persisted": False,
        "per_case_metric_rows_persisted": False,
        "v1_primary_payloads_read": False,
        "reserved_v2_split_payloads_read": False,
        "scientific_claim_ready": False,
    }


def _validate_output_dir(*, output_dir: Path, repo_root: Path) -> Path:
    declared_output = output_dir.expanduser()
    if declared_output.is_symlink():
        raise ValueError("development execution output directory must not be a symlink")
    resolved_output = declared_output.resolve()
    assert_path_outside_repo(resolved_output, repo_root.resolve())
    if resolved_output.exists():
        if not resolved_output.is_dir():
            raise ValueError("development execution output path must be a directory")
        if any(resolved_output.iterdir()):
            raise ValueError(
                "development execution output directory must be absent or empty"
            )
    else:
        resolved_output.mkdir(parents=True)
    return resolved_output


def write_development_sensitivity_package(
    *,
    plan: dict[str, Any],
    redesign_spec: dict[str, Any],
    v1_protocol: dict[str, Any],
    v1_analysis_spec: dict[str, Any],
    formal_metric_protocol: dict[str, Any],
    output_dir: Path,
    repo_root: Path,
    authorize_v2_development_sensitivity_execution: bool,
) -> dict[str, str]:
    if authorize_v2_development_sensitivity_execution is not True:
        raise ValueError(
            "V2_REDESIGN_DEVELOPMENT requires explicit execution authorization"
        )
    resolved_output = _validate_output_dir(output_dir=output_dir, repo_root=repo_root)
    summary = execute_development_sensitivity(
        plan=plan,
        redesign_spec=redesign_spec,
        v1_protocol=v1_protocol,
        v1_analysis_spec=v1_analysis_spec,
        formal_metric_protocol=formal_metric_protocol,
        authorize_v2_development_sensitivity_execution=True,
    )
    validation = validate_development_summary(summary, plan=plan)
    if not validation["valid"]:
        raise ValueError(
            "development summary validation failed: "
            + ", ".join(validation["errors"])
        )
    summary_path = resolved_output / SUMMARY_FILENAME
    write_json_object(summary_path, summary)
    manifest_path = resolved_output / MANIFEST_FILENAME
    write_json_object(manifest_path, build_package_manifest(summary_path, summary))
    return {
        "report_dir": str(resolved_output),
        "summary": str(summary_path),
        "manifest": str(manifest_path),
    }


def validate_development_sensitivity_package(
    report_dir: Path,
    *,
    repo_root: Path,
    plan: dict[str, Any],
) -> dict[str, Any]:
    errors: list[str] = []
    declared_dir = report_dir.expanduser()
    resolved_dir = declared_dir.resolve()
    try:
        assert_path_outside_repo(resolved_dir, repo_root.resolve())
    except RuntimeError:
        errors.append("report_dir_must_be_outside_repo")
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
    summary: dict[str, Any] = {}
    manifest: dict[str, Any] = {}
    if not errors:
        try:
            summary = load_json_object(resolved_dir / SUMMARY_FILENAME)
            manifest = load_json_object(resolved_dir / MANIFEST_FILENAME)
        except (OSError, ValueError, json.JSONDecodeError) as error:
            errors.append(f"package_json_load_error:{type(error).__name__}")
    summary_validation = (
        validate_development_summary(summary, plan=plan)
        if summary
        else {"valid": False, "errors": ["missing_development_summary"]}
    )
    if not summary_validation["valid"]:
        errors.extend(f"summary:{error}" for error in summary_validation["errors"])
    if manifest:
        if manifest.get("schema_version") != DEVELOPMENT_PACKAGE_MANIFEST_SCHEMA_VERSION:
            errors.append("invalid_package_manifest_schema_version")
        if manifest.get("exact_file_set") != sorted(EXPECTED_PACKAGE_FILES):
            errors.append("manifest_exact_file_set_mismatch")
        expected_manifest = build_package_manifest(
            resolved_dir / SUMMARY_FILENAME,
            summary,
        )
        if canonical_json_sha256(manifest) != canonical_json_sha256(expected_manifest):
            errors.append("package_manifest_does_not_match_summary")
    return {
        "schema_version": DEVELOPMENT_PACKAGE_VALIDATION_SCHEMA_VERSION,
        "evidence_class": "DEVELOPMENT_SENSITIVITY_PACKAGE_CHECK",
        "claim_classification": DEVELOPMENT_CLAIM_CLASSIFICATION,
        "report_dir": str(resolved_dir),
        "valid": not errors,
        "errors": sorted(set(errors)),
        "development_execution_id": summary.get("development_execution_id"),
        "development_summary_canonical_sha256": (
            canonical_json_sha256(summary) if summary else None
        ),
        "outcome_status": summary.get("outcome_status"),
        "development_payloads_recomputed": False,
        "v1_primary_payloads_read": False,
        "reserved_v2_split_payloads_read": False,
        "v2_calibration_authorized": False,
        "v2_primary_evaluation_authorized": False,
        "v2_replication_authorized": False,
        "model_inference_used": False,
        "scientific_claim_ready": False,
    }


def _resolve(repo_root: Path, path: Path) -> Path:
    return path.resolve() if path.is_absolute() else (repo_root / path).resolve()


def _load_inputs(
    *,
    repo_root: Path,
    plan_dir: Path | None,
    redesign_spec_path: Path,
    v1_protocol_path: Path,
    v1_analysis_spec_path: Path,
    formal_metric_protocol_path: Path,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    redesign = load_json_object(_resolve(repo_root, redesign_spec_path))
    protocol = load_json_object(_resolve(repo_root, v1_protocol_path))
    analysis = load_json_object(_resolve(repo_root, v1_analysis_spec_path))
    formal = load_json_object(_resolve(repo_root, formal_metric_protocol_path))
    plan = (
        build_known_geometry_v2_development_plan(
            redesign_spec=redesign,
            v1_protocol=protocol,
            v1_analysis_spec=analysis,
        )
        if plan_dir is None
        else load_json_object(_resolve(repo_root, plan_dir) / PLAN_FILENAME)
    )
    return (
        plan,
        redesign,
        protocol,
        analysis,
        formal,
    )


def _add_input_arguments(
    parser: argparse.ArgumentParser,
    *,
    plan_dir_required: bool,
) -> None:
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--plan-dir", type=Path, required=plan_dir_required)
    parser.add_argument("--redesign-spec", type=Path, default=V2_REDESIGN_SPEC_PATH)
    parser.add_argument("--v1-protocol", type=Path, default=V1_PROTOCOL_PATH)
    parser.add_argument("--v1-analysis-spec", type=Path, default=ANALYSIS_SPEC_PATH)
    parser.add_argument(
        "--formal-metric-protocol",
        type=Path,
        default=FORMAL_METRIC_PROTOCOL_PATH,
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Execute the explicitly authorized Stage 2F2 V2_REDESIGN_DEVELOPMENT "
            "sensitivity run."
        )
    )
    _add_input_arguments(parser, plan_dir_required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(AUTHORIZATION_FLAG, action="store_true")
    args = parser.parse_args(argv)
    repo_root = args.repo_root.resolve()
    try:
        plan, redesign, protocol, analysis, formal = _load_inputs(
            repo_root=repo_root,
            plan_dir=args.plan_dir,
            redesign_spec_path=args.redesign_spec,
            v1_protocol_path=args.v1_protocol,
            v1_analysis_spec_path=args.v1_analysis_spec,
            formal_metric_protocol_path=args.formal_metric_protocol,
        )
        paths = write_development_sensitivity_package(
            plan=plan,
            redesign_spec=redesign,
            v1_protocol=protocol,
            v1_analysis_spec=analysis,
            formal_metric_protocol=formal,
            output_dir=args.output_dir,
            repo_root=repo_root,
            authorize_v2_development_sensitivity_execution=(
                args.authorize_v2_development_sensitivity_execution
            ),
        )
        validation = validate_development_sensitivity_package(
            Path(paths["report_dir"]),
            repo_root=repo_root,
            plan=plan,
        )
    except (OSError, RuntimeError, TypeError, ValueError, json.JSONDecodeError) as error:
        emit_validation_result(
            {
                "schema_version": "sno.known_geometry_v2_development_execution_write.v1",
                "valid": False,
                "errors": [f"development_execution_error:{type(error).__name__}:{error}"],
                "development_execution_authorized": False,
                "development_payloads_generated": False,
                "development_measurements_executed": False,
                "v1_primary_payloads_read": False,
                "reserved_v2_split_payloads_read": False,
                "scientific_claim_ready": False,
            }
        )
        return
    emit_validation_result(
        {
            "schema_version": "sno.known_geometry_v2_development_execution_write.v1",
            "valid": validation["valid"],
            "errors": validation["errors"],
            "paths": paths,
            "outcome_status": validation["outcome_status"],
            "validation": validation,
            "v1_primary_payloads_read": False,
            "reserved_v2_split_payloads_read": False,
            "scientific_claim_ready": False,
        }
    )


def validate_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Preflight the Stage 2F2 runner without development generation, or "
            "validate an existing digest-and-summary package without recomputation."
        )
    )
    _add_input_arguments(parser, plan_dir_required=False)
    parser.add_argument("--report-dir", type=Path)
    args = parser.parse_args(argv)
    repo_root = args.repo_root.resolve()
    try:
        plan, redesign, protocol, analysis, formal = _load_inputs(
            repo_root=repo_root,
            plan_dir=args.plan_dir,
            redesign_spec_path=args.redesign_spec,
            v1_protocol_path=args.v1_protocol,
            v1_analysis_spec_path=args.v1_analysis_spec,
            formal_metric_protocol_path=args.formal_metric_protocol,
        )
        if args.report_dir is None:
            validation = build_development_runner_preflight(
                plan=plan,
                plan_dir=(
                    _resolve(repo_root, args.plan_dir)
                    if args.plan_dir is not None
                    else None
                ),
                repo_root=repo_root,
                redesign_spec=redesign,
                v1_protocol=protocol,
                v1_analysis_spec=analysis,
                formal_metric_protocol=formal,
            )
        else:
            validation = validate_development_sensitivity_package(
                args.report_dir,
                repo_root=repo_root,
                plan=plan,
            )
    except (OSError, RuntimeError, TypeError, ValueError, json.JSONDecodeError) as error:
        validation = {
            "schema_version": DEVELOPMENT_RUNNER_PREFLIGHT_SCHEMA_VERSION,
            "evidence_class": "DEVELOPMENT_RUNNER_SOFTWARE_PREFLIGHT",
            "claim_classification": (
                "runner_preflight_not_development_calibration_or_held_out_evidence"
            ),
            "valid": False,
            "errors": [f"development_runner_input_error:{type(error).__name__}:{error}"],
            "development_execution_authorized": False,
            "development_payloads_generated": False,
            "development_measurements_executed": False,
            "v1_primary_payloads_read": False,
            "reserved_v2_split_payloads_read": False,
            "scientific_claim_ready": False,
        }
    emit_validation_result(validation)


if __name__ == "__main__":
    main()
