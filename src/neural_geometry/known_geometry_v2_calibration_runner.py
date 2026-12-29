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
    observer_adapter_input,
)
from neural_geometry.known_geometry_v2_development_runner import (
    EXPECTED_CONDITION_IDS,
    NUMERIC_ROUND_DIGITS,
    SCALE_FIT_CONDITION_IDS,
    _metric_record,
    _missing_indices,
    _noisy_points,
    _support_digest,
    select_max_margin_midpoint,
)
from neural_geometry.known_geometry_v2_preregistration import (
    V2_PREREGISTRATION_SPEC_CANONICAL_SHA256,
    V2_PREREGISTRATION_SPEC_ID,
    V2_PREREGISTRATION_SPEC_PATH,
    validate_known_geometry_v2_preregistration_spec,
)
from neural_geometry.known_geometry_v2_redesign import (
    V1_PROTOCOL_PATH,
    V2_REDESIGN_SPEC_PATH,
)


CALIBRATION_RUNNER_PREFLIGHT_SCHEMA_VERSION = (
    "sno.known_geometry_v2_calibration_runner_preflight.v1"
)
CALIBRATION_LOCK_SCHEMA_VERSION = "sno.known_geometry_v2_calibration_lock.v1"
CALIBRATION_LOCK_VALIDATION_SCHEMA_VERSION = (
    "sno.known_geometry_v2_calibration_lock_validation.v1"
)
CALIBRATION_PACKAGE_MANIFEST_SCHEMA_VERSION = (
    "sno.known_geometry_v2_calibration_package_manifest.v1"
)
CALIBRATION_PACKAGE_VALIDATION_SCHEMA_VERSION = (
    "sno.known_geometry_v2_calibration_package_validation.v1"
)
CALIBRATION_RUNNER_IMPLEMENTATION_ID = "known_geometry_v2_calibration_runner_v1"
CALIBRATION_EVIDENCE_CLASS = "KNOWN_GEOMETRY_V2_CALIBRATION_LOCK"
CALIBRATION_CLAIM_CLASSIFICATION = (
    "v2_calibration_only_parameter_lock_not_held_out_replication_or_model_evidence"
)
LOCK_FILENAME = "calibration_lock.json"
MANIFEST_FILENAME = "report_package_manifest.json"
EXPECTED_PACKAGE_FILES = {LOCK_FILENAME, MANIFEST_FILENAME}
AUTHORIZATION_FLAG = "--authorize-v2-calibration-execution"
CALIBRATION_ROLE = "CALIBRATION"
SCALE_FIT_ROLE = "CALIBRATION_SCALE_FIT"
THRESHOLD_FIT_ROLE = "CALIBRATION_THRESHOLD_FIT"
SEED_NAMESPACES = (
    "latent_generation",
    "observation_noise",
    "missingness",
    "control_transform",
)

RUNNER_CONFIGURATION: dict[str, Any] = {
    "runner_implementation_id": CALIBRATION_RUNNER_IMPLEMENTATION_ID,
    "authorized_input_role": CALIBRATION_ROLE,
    "scale_fit_role": SCALE_FIT_ROLE,
    "threshold_fit_role": THRESHOLD_FIT_ROLE,
    "condition_ids": list(EXPECTED_CONDITION_IDS),
    "scale_fit_condition_ids": list(SCALE_FIT_CONDITION_IDS),
    "execution_order": [SCALE_FIT_ROLE, THRESHOLD_FIT_ROLE],
    "global_scale_estimator": "sum(d_M*d_F)/sum(d_F^2)",
    "global_threshold_rule": (
        "midpoint_of_maximum_reject_PS_v1_and_minimum_preserve_PS_v1_"
        "when_strictly_separated"
    ),
    "out_of_library_rule": "ABSTAIN_before_threshold_application",
    "condition_or_family_specific_thresholds": "forbidden",
    "numeric_round_digits": NUMERIC_ROUND_DIGITS,
    "authorization_flag": AUTHORIZATION_FLAG,
    "expected_case_count": 2304,
    "expected_pair_observation_count": 212736,
    "expected_scale_partition_case_count": 1152,
    "expected_scale_eligible_case_count": 384,
    "expected_threshold_partition_case_count": 1152,
    "expected_threshold_eligible_case_count": 960,
    "persisted_file_set": sorted(EXPECTED_PACKAGE_FILES),
    "raw_payload_persistence": "forbidden",
    "per_case_metric_persistence": "forbidden",
    "failure_preservation": "required",
    "failed_calibration_retry": "forbidden_without_new_preregistered_contract",
    "primary_or_replication_access": "forbidden",
    "model_inference": "forbidden",
}

PROHIBITED_LOCK_FIELDS = PROHIBITED_PERSISTED_FIELDS.union(
    {
        "case_records",
        "calibration_case_records",
        "calibration_metric_records",
        "companion_audit_metric_value",
        "coordinates",
        "expected_values",
        "latent_instance_id",
        "metric_calculation_canonical_sha256",
        "metric_records",
        "observed_values",
        "observer_output_canonical_sha256",
        "pair_ids",
        "per_case_results",
        "point_ids",
        "primary_metric_value",
        "scoring_support_canonical_sha256",
        "seeds",
        "support_case_canonical_sha256",
        "support_case_id",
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


def _cluster_indices(contract: dict[str, Any]) -> list[int]:
    first = contract.get("first")
    last = contract.get("last")
    count = contract.get("count")
    if (
        isinstance(first, bool)
        or not isinstance(first, int)
        or isinstance(last, bool)
        or not isinstance(last, int)
        or isinstance(count, bool)
        or not isinstance(count, int)
        or first < 0
        or last < first
        or count != last - first + 1
    ):
        raise ValueError("invalid calibration cluster range")
    return list(range(first, last + 1))


def _support_role(preregistration: dict[str, Any], cluster_index: int) -> str:
    calibration = preregistration["calibration_contract"]
    if cluster_index in _cluster_indices(calibration["scale_fit"]["cluster_index_range"]):
        return SCALE_FIT_ROLE
    if cluster_index in _cluster_indices(
        calibration["threshold_fit"]["cluster_index_range"]
    ):
        return THRESHOLD_FIT_ROLE
    raise ValueError(f"cluster index is outside calibration support: {cluster_index}")


def _seed_contract(
    preregistration: dict[str, Any],
    cluster_index: int,
) -> dict[str, int]:
    support = preregistration["calibration_contract"]["support"]
    support_indices = _cluster_indices(support["cluster_index_range"])
    if cluster_index not in support_indices:
        raise ValueError(f"cluster index is outside calibration support: {cluster_index}")
    position = support_indices.index(cluster_index)
    seeds: dict[str, int] = {}
    for namespace in SEED_NAMESPACES:
        contract = support["seed_namespaces"][namespace]
        values = _cluster_indices(
            {
                "first": int(contract["first"]),
                "last": int(contract["last"]),
                "count": int(contract["count"]),
            }
        )
        if len(values) != len(support_indices):
            raise ValueError("calibration seed namespace count mismatch")
        seeds[namespace] = values[position]
    return seeds


def _nuisance_cells(preregistration: dict[str, Any]) -> list[dict[str, Any]]:
    workload = preregistration["calibration_contract"]["support"]["workload"]
    point_count = int(GENERATOR_CONFIGURATION["point_count"])
    condition_count = len(EXPECTED_CONDITION_IDS)
    cluster_count = 32
    cells: list[dict[str, Any]] = []
    for noise_amplitude in workload["observation_noise_amplitudes"]:
        for missing_point_count in workload["missing_point_counts"]:
            retained = point_count - int(missing_point_count)
            pair_count = retained * (retained - 1) // 2
            cells.append(
                {
                    "cell_id": f"calibration_nuisance_cell_{len(cells):02d}",
                    "observation_noise_amplitude": float(noise_amplitude),
                    "missing_point_count": int(missing_point_count),
                    "input_point_count": point_count,
                    "retained_point_count": retained,
                    "pair_observation_count_per_case": pair_count,
                    "case_count": condition_count * cluster_count,
                    "scale_partition_case_count": condition_count * 16,
                    "threshold_partition_case_count": condition_count * 16,
                    "pair_observation_count": condition_count
                    * cluster_count
                    * pair_count,
                }
            )
    if len(cells) != int(workload["nuisance_cell_count"]):
        raise ValueError("calibration nuisance-cell count drift")
    return cells


def _calibration_case_vectors(
    *,
    preregistration: dict[str, Any],
    protocol: dict[str, Any],
    analysis_spec: dict[str, Any],
    condition_id: str,
    cluster_index: int,
    nuisance_cell: dict[str, Any],
) -> tuple[list[float], list[float], dict[str, Any]]:
    conditions = _condition_map(protocol)
    if condition_id not in conditions or condition_id not in EXPECTED_CONDITION_IDS:
        raise ValueError(f"unsupported calibration condition: {condition_id}")
    condition = conditions[condition_id]
    seeds = _seed_contract(preregistration, cluster_index)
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
        raise ValueError(f"unsupported calibration transform: {transform_id}")
    observed_frame = {
        "frame_id": f"frame_{canonical_json_sha256(frame_core)[:20]}",
        **frame_core,
    }
    latent_instance_id = f"v2_calibration_{family_id}_{seeds['latent_generation']}"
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
    role = _support_role(preregistration, cluster_index)
    case_identity = {
        "preregistration_spec_id": preregistration["preregistration_spec_id"],
        "split_role": CALIBRATION_ROLE,
        "support_role": role,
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
        "support_case_id": f"known_geometry_v2_calibration_case_v1_{case_sha256[:20]}",
        "support_case_canonical_sha256": case_sha256,
        "support_role": role,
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


def _summarize_calibration_cell(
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
        raise ValueError("calibration cell is missing an expected decision class")

    def decision(record: dict[str, Any]) -> str:
        if record["expected_decision"] == "ABSTAIN":
            return "ABSTAIN"
        return (
            "PRESERVE"
            if float(record["primary_metric_value"]) >= threshold
            else "REJECT"
        )

    decisions = [decision(record) for record in metric_records]
    expected = [str(record["expected_decision"]) for record in metric_records]
    matched = sum(actual == target for actual, target in zip(decisions, expected))
    minimum_preserve = min(
        float(record["primary_metric_value"]) for record in preserving
    )
    maximum_reject = max(
        float(record["primary_metric_value"]) for record in rejecting
    )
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
            record
            for record in rejecting
            if record["family_id"] == family_id
        ]
        family_margins.append(
            {
                "family_id": family_id,
                "minimum_two_sided_class_margin": min(
                    min(
                        float(record["primary_metric_value"])
                        for record in family_preserving
                    )
                    - threshold,
                    threshold
                    - max(
                        float(record["primary_metric_value"])
                        for record in family_rejecting
                    ),
                ),
            }
        )
    actual_counts = {
        label: decisions.count(label) for label in ("PRESERVE", "REJECT", "ABSTAIN")
    }
    expected_counts = {
        label: expected.count(label) for label in ("PRESERVE", "REJECT", "ABSTAIN")
    }
    preserve_recall = sum(
        decision(record) == "PRESERVE" for record in preserving
    ) / len(preserving)
    reject_recall = sum(decision(record) == "REJECT" for record in rejecting) / len(
        rejecting
    )
    abstention_rate = sum(
        decision(record) == "ABSTAIN" for record in abstaining
    ) / len(abstaining)
    return {
        "cell_id": cell["cell_id"],
        "observation_noise_amplitude": cell["observation_noise_amplitude"],
        "missing_point_count": cell["missing_point_count"],
        "threshold_fit_case_count": len(metric_records),
        "threshold_fit_pair_observation_count": sum(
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
        "out_of_library_abstention_rate": abstention_rate,
        "family_specific_minimum_margins": family_margins,
    }


def _lock_id(lock: dict[str, Any]) -> str:
    identity = {key: value for key, value in lock.items() if key != "calibration_lock_id"}
    return "known_geometry_v2_calibration_lock_v1_" + canonical_json_sha256(identity)[:20]


def _lock_base(
    *,
    preregistration: dict[str, Any],
    scale_support_digest: str,
    threshold_support_digest: str,
    selected_scale: float,
    selected_threshold: float | None,
    cell_summaries: list[dict[str, Any]],
    minimum_margin: float | None,
    exact_decisions: bool,
    gate_passed: bool,
    outcome_status: str,
) -> dict[str, Any]:
    lock: dict[str, Any] = {
        "schema_version": CALIBRATION_LOCK_SCHEMA_VERSION,
        "calibration_lock_id": "",
        "preregistration_binding": {
            "preregistration_spec_id": preregistration["preregistration_spec_id"],
            "canonical_sha256": canonical_json_sha256(preregistration),
        },
        "generator_binding": {
            "generator_implementation_id": GENERATOR_IMPLEMENTATION_ID,
            "generator_configuration_canonical_sha256": canonical_json_sha256(
                GENERATOR_CONFIGURATION
            ),
            "runner_implementation_id": CALIBRATION_RUNNER_IMPLEMENTATION_ID,
            "runner_configuration_canonical_sha256": canonical_json_sha256(
                RUNNER_CONFIGURATION
            ),
        },
        "selected_PS_v1_scale": selected_scale,
        "selected_PS_v1_threshold": selected_threshold,
        "calibration_scale_support_digest": scale_support_digest,
        "calibration_threshold_support_digest": threshold_support_digest,
        "nuisance_cell_summaries": cell_summaries,
        "minimum_two_sided_class_margin": minimum_margin,
        "exact_expected_decisions_passed": exact_decisions,
        "calibration_gate_passed": gate_passed,
        "outcome_status": outcome_status,
        "evidence_class": CALIBRATION_EVIDENCE_CLASS,
        "claim_classification": CALIBRATION_CLAIM_CLASSIFICATION,
        "calibration_execution_authorized": True,
        "executed_input_role": CALIBRATION_ROLE,
        "executed_case_count": RUNNER_CONFIGURATION["expected_case_count"],
        "executed_pair_observation_count": RUNNER_CONFIGURATION[
            "expected_pair_observation_count"
        ],
        "calibration_payloads_generated": True,
        "calibration_measurements_executed": True,
        "calibration_payloads_read": True,
        "v1_primary_payloads_read": False,
        "primary_payloads_read": False,
        "replication_payloads_read": False,
        "v2_calibration_authorized": True,
        "v2_primary_evaluation_authorized": False,
        "v2_replication_authorized": False,
        "model_inference_used": False,
        "raw_payloads_persisted": False,
        "per_case_metric_rows_persisted": False,
        "scientific_claim_ready": False,
        "failure_preservation_required": True,
        "retry_under_same_preregistration_authorized": False,
        "next_step": (
            "implement_guarded_v2_primary_evaluator_without_execution"
            if gate_passed
            else "preserve_failure_and_stop_without_retry"
        ),
        "limitations": [
            (
                "calibration-only synthetic parameter lock; not held-out, "
                "replication, model, or scientific evidence"
            ),
            (
                "raw coordinates, observed frames, expected distances, and "
                "per-case metric rows are excluded from persistence"
            ),
            (
                "a passing calibration gate authorizes only implementation and "
                "preflight of a guarded v2 primary evaluator"
            ),
        ],
    }
    lock["calibration_lock_id"] = _lock_id(lock)
    return lock


def build_calibration_runner_preflight(
    *,
    preregistration: dict[str, Any],
    redesign_spec: dict[str, Any],
    v1_protocol: dict[str, Any],
    v1_analysis_spec: dict[str, Any],
    formal_metric_protocol: dict[str, Any],
) -> dict[str, Any]:
    errors: list[str] = []
    preregistration_validation = validate_known_geometry_v2_preregistration_spec(
        preregistration,
        redesign_spec=redesign_spec,
        v1_protocol=v1_protocol,
        v1_analysis_spec=v1_analysis_spec,
        formal_metric_protocol=formal_metric_protocol,
    )
    if not preregistration_validation["valid"]:
        errors.extend(
            f"preregistration:{error}"
            for error in preregistration_validation["errors"]
        )
    if canonical_json_sha256(preregistration) != V2_PREREGISTRATION_SPEC_CANONICAL_SHA256:
        errors.append("runner_preregistration_digest_mismatch")
    formal_validation = validate_formal_metric_protocol(formal_metric_protocol)
    if not formal_validation["valid"]:
        errors.append("formal_metric_protocol_validation_failed")
    try:
        calibration = preregistration["calibration_contract"]
        support = calibration["support"]
        scale_indices = _cluster_indices(calibration["scale_fit"]["cluster_index_range"])
        threshold_indices = _cluster_indices(
            calibration["threshold_fit"]["cluster_index_range"]
        )
        if set(scale_indices).intersection(threshold_indices):
            errors.append("calibration_scale_threshold_overlap")
        if scale_indices != list(range(0, 16)):
            errors.append("calibration_scale_partition_mismatch")
        if threshold_indices != list(range(16, 32)):
            errors.append("calibration_threshold_partition_mismatch")
        if tuple(support["condition_ids"]) != EXPECTED_CONDITION_IDS:
            errors.append("calibration_condition_order_mismatch")
        if support["workload"]["case_count"] != RUNNER_CONFIGURATION[
            "expected_case_count"
        ]:
            errors.append("calibration_case_count_binding_mismatch")
        if support["workload"]["pair_observation_count"] != RUNNER_CONFIGURATION[
            "expected_pair_observation_count"
        ]:
            errors.append("calibration_pair_count_binding_mismatch")
        if calibration["scale_fit"]["eligible_case_count"] != RUNNER_CONFIGURATION[
            "expected_scale_eligible_case_count"
        ]:
            errors.append("calibration_scale_eligible_count_mismatch")
        if calibration["threshold_fit"]["eligible_case_count"] != (
            RUNNER_CONFIGURATION["expected_threshold_eligible_case_count"]
        ):
            errors.append("calibration_threshold_eligible_count_mismatch")
        if calibration["execution_authorization"][
            "future_runner_requires_exact_flag"
        ] != AUTHORIZATION_FLAG:
            errors.append("calibration_authorization_flag_binding_mismatch")
        if calibration["execution_authorization"][
            "current_contract_authorizes_execution"
        ] is not False:
            errors.append("preregistration_must_not_authorize_calibration_execution")
        if calibration["lock_requirements"]["exact_file_set"] != sorted(
            EXPECTED_PACKAGE_FILES
        ):
            errors.append("calibration_package_file_set_binding_mismatch")
        cells = _nuisance_cells(preregistration)
        if sum(cell["case_count"] for cell in cells) != RUNNER_CONFIGURATION[
            "expected_case_count"
        ]:
            errors.append("calibration_nuisance_workload_mismatch")
    except (KeyError, TypeError, ValueError) as error:
        errors.append(f"calibration_contract_binding_error:{type(error).__name__}")
    return {
        "schema_version": CALIBRATION_RUNNER_PREFLIGHT_SCHEMA_VERSION,
        "evidence_class": "CALIBRATION_RUNNER_SOFTWARE_PREFLIGHT",
        "claim_classification": (
            "runner_preflight_not_calibration_heldout_replication_or_model_evidence"
        ),
        "valid": not errors,
        "errors": sorted(set(errors)),
        "runner_implementation_id": CALIBRATION_RUNNER_IMPLEMENTATION_ID,
        "runner_configuration_canonical_sha256": canonical_json_sha256(
            RUNNER_CONFIGURATION
        ),
        "preregistration_spec_id": preregistration.get("preregistration_spec_id"),
        "preregistration_spec_canonical_sha256": canonical_json_sha256(
            preregistration
        ),
        "preregistration_valid": preregistration_validation["valid"],
        "calibration_runner_ready": not errors,
        "calibration_execution_authorized": False,
        "execution_requires_explicit_authorization": True,
        "required_authorization_flag": AUTHORIZATION_FLAG,
        "calibration_payloads_generated": False,
        "calibration_measurements_executed": False,
        "calibration_payloads_read": False,
        "v1_primary_payloads_read": False,
        "primary_payloads_read": False,
        "replication_payloads_read": False,
        "v2_calibration_authorized": False,
        "v2_primary_evaluation_authorized": False,
        "v2_replication_authorized": False,
        "model_inference_used": False,
        "scientific_claim_ready": False,
        "next_step": "explicit_user_authorization_for_v2_calibration_execution",
        "limitations": [
            (
                "preflights the frozen calibration implementation and output "
                "contract without generating or reading reserved calibration fixtures"
            ),
            "does not select a numeric scale or threshold or access primary or replication support",
        ],
    }


def execute_v2_calibration(
    *,
    preregistration: dict[str, Any],
    redesign_spec: dict[str, Any],
    v1_protocol: dict[str, Any],
    v1_analysis_spec: dict[str, Any],
    formal_metric_protocol: dict[str, Any],
    authorize_v2_calibration_execution: bool,
) -> dict[str, Any]:
    if authorize_v2_calibration_execution is not True:
        raise ValueError("CALIBRATION requires explicit v2 execution authorization")
    preflight = build_calibration_runner_preflight(
        preregistration=preregistration,
        redesign_spec=redesign_spec,
        v1_protocol=v1_protocol,
        v1_analysis_spec=v1_analysis_spec,
        formal_metric_protocol=formal_metric_protocol,
    )
    if not preflight["valid"]:
        raise ValueError(
            "calibration runner preflight failed: " + ", ".join(preflight["errors"])
        )

    calibration = preregistration["calibration_contract"]
    cells = _nuisance_cells(preregistration)
    scale_records: list[dict[str, Any]] = []
    scale_expected: list[float] = []
    scale_observed: list[float] = []
    for cell in cells:
        for cluster_index in _cluster_indices(
            calibration["scale_fit"]["cluster_index_range"]
        ):
            for condition_id in EXPECTED_CONDITION_IDS:
                expected, observed, record = _calibration_case_vectors(
                    preregistration=preregistration,
                    protocol=v1_protocol,
                    analysis_spec=v1_analysis_spec,
                    condition_id=condition_id,
                    cluster_index=cluster_index,
                    nuisance_cell=cell,
                )
                scale_records.append(record)
                if condition_id in SCALE_FIT_CONDITION_IDS:
                    scale_expected.extend(expected)
                    scale_observed.extend(observed)
    selected_scale = round(
        formal_calibration_scale(scale_expected, scale_observed),
        NUMERIC_ROUND_DIGITS,
    )
    if selected_scale <= 0.0:
        raise ValueError("rounded global calibration scale must remain positive")

    threshold_records: list[dict[str, Any]] = []
    records_by_cell: dict[str, list[dict[str, Any]]] = {
        str(cell["cell_id"]): [] for cell in cells
    }
    for cell in cells:
        for cluster_index in _cluster_indices(
            calibration["threshold_fit"]["cluster_index_range"]
        ):
            for condition_id in EXPECTED_CONDITION_IDS:
                expected, observed, record = _calibration_case_vectors(
                    preregistration=preregistration,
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
                    scale=selected_scale,
                )
                threshold_records.append(metric_record)
                records_by_cell[str(cell["cell_id"])].append(metric_record)

    scale_support_digest = _support_digest(
        support_kind=SCALE_FIT_ROLE,
        records=scale_records,
    )
    threshold_support_digest = _support_digest(
        support_kind=THRESHOLD_FIT_ROLE,
        records=threshold_records,
    )
    threshold_selection = select_max_margin_midpoint(threshold_records)
    if not threshold_selection["strict_separation"]:
        return _lock_base(
            preregistration=preregistration,
            scale_support_digest=scale_support_digest,
            threshold_support_digest=threshold_support_digest,
            selected_scale=selected_scale,
            selected_threshold=None,
            cell_summaries=[],
            minimum_margin=None,
            exact_decisions=False,
            gate_passed=False,
            outcome_status="FAIL_CALIBRATION_CLASS_SEPARATION",
        )
    selected_threshold = float(threshold_selection["candidate"])
    cell_summaries = [
        _summarize_calibration_cell(
            cell=cell,
            metric_records=records_by_cell[str(cell["cell_id"])],
            threshold=selected_threshold,
        )
        for cell in cells
    ]
    exact_decisions = all(
        cell["exact_control_decisions_passed"] for cell in cell_summaries
    )
    minimum_margin = min(
        float(cell["minimum_two_sided_class_margin"])
        for cell in cell_summaries
    )
    exact_abstention = all(
        float(cell["out_of_library_abstention_rate"]) == 1.0
        for cell in cell_summaries
    )
    gate_passed = exact_decisions and minimum_margin > 0.0 and exact_abstention
    return _lock_base(
        preregistration=preregistration,
        scale_support_digest=scale_support_digest,
        threshold_support_digest=threshold_support_digest,
        selected_scale=selected_scale,
        selected_threshold=selected_threshold,
        cell_summaries=cell_summaries,
        minimum_margin=minimum_margin,
        exact_decisions=exact_decisions,
        gate_passed=gate_passed,
        outcome_status=(
            "PASS_CALIBRATION_GATE" if gate_passed else "FAIL_CALIBRATION_GATE"
        ),
    )


def validate_calibration_lock(
    lock: dict[str, Any],
    *,
    preregistration: dict[str, Any],
) -> dict[str, Any]:
    errors: list[str] = []
    required_fields = {
        "schema_version",
        "calibration_lock_id",
        "preregistration_binding",
        "generator_binding",
        "selected_PS_v1_scale",
        "selected_PS_v1_threshold",
        "calibration_scale_support_digest",
        "calibration_threshold_support_digest",
        "nuisance_cell_summaries",
        "minimum_two_sided_class_margin",
        "exact_expected_decisions_passed",
        "calibration_gate_passed",
        "outcome_status",
        "evidence_class",
        "claim_classification",
        "calibration_execution_authorized",
        "executed_input_role",
        "executed_case_count",
        "executed_pair_observation_count",
        "calibration_payloads_generated",
        "calibration_measurements_executed",
        "calibration_payloads_read",
        "primary_payloads_read",
        "replication_payloads_read",
        "raw_payloads_persisted",
        "per_case_metric_rows_persisted",
        "scientific_claim_ready",
    }
    if not required_fields.issubset(lock):
        errors.append("calibration_lock_missing_required_fields")
    if lock.get("schema_version") != CALIBRATION_LOCK_SCHEMA_VERSION:
        errors.append("invalid_calibration_lock_schema_version")
    if lock.get("evidence_class") != CALIBRATION_EVIDENCE_CLASS:
        errors.append("invalid_calibration_lock_evidence_class")
    if lock.get("claim_classification") != CALIBRATION_CLAIM_CLASSIFICATION:
        errors.append("invalid_calibration_lock_claim_classification")
    if lock.get("calibration_lock_id") != _lock_id(lock):
        errors.append("calibration_lock_id_mismatch")
    if lock.get("preregistration_binding") != {
        "preregistration_spec_id": V2_PREREGISTRATION_SPEC_ID,
        "canonical_sha256": V2_PREREGISTRATION_SPEC_CANONICAL_SHA256,
    }:
        errors.append("calibration_lock_preregistration_binding_mismatch")
    generator_binding = lock.get("generator_binding")
    if (
        not isinstance(generator_binding, dict)
        or generator_binding.get("generator_implementation_id")
        != GENERATOR_IMPLEMENTATION_ID
        or generator_binding.get("generator_configuration_canonical_sha256")
        != canonical_json_sha256(GENERATOR_CONFIGURATION)
        or generator_binding.get("runner_implementation_id")
        != CALIBRATION_RUNNER_IMPLEMENTATION_ID
        or generator_binding.get("runner_configuration_canonical_sha256")
        != canonical_json_sha256(RUNNER_CONFIGURATION)
    ):
        errors.append("calibration_lock_generator_binding_mismatch")
    true_fields = (
        "calibration_execution_authorized",
        "calibration_payloads_generated",
        "calibration_measurements_executed",
        "calibration_payloads_read",
        "v2_calibration_authorized",
        "failure_preservation_required",
    )
    if any(lock.get(field) is not True for field in true_fields):
        errors.append("calibration_lock_execution_receipt_mismatch")
    false_fields = (
        "v1_primary_payloads_read",
        "primary_payloads_read",
        "replication_payloads_read",
        "v2_primary_evaluation_authorized",
        "v2_replication_authorized",
        "model_inference_used",
        "raw_payloads_persisted",
        "per_case_metric_rows_persisted",
        "scientific_claim_ready",
        "retry_under_same_preregistration_authorized",
    )
    if any(lock.get(field) is not False for field in false_fields):
        errors.append("calibration_lock_boundary_flag_mismatch")
    if lock.get("executed_input_role") != CALIBRATION_ROLE:
        errors.append("calibration_lock_input_role_mismatch")
    if lock.get("executed_case_count") != RUNNER_CONFIGURATION["expected_case_count"]:
        errors.append("calibration_lock_case_count_mismatch")
    if lock.get("executed_pair_observation_count") != RUNNER_CONFIGURATION[
        "expected_pair_observation_count"
    ]:
        errors.append("calibration_lock_pair_count_mismatch")
    prohibited = sorted(PROHIBITED_LOCK_FIELDS.intersection(_iter_field_names(lock)))
    if prohibited:
        errors.append("calibration_lock_contains_raw_or_per_case_fields")
    for field in (
        "calibration_scale_support_digest",
        "calibration_threshold_support_digest",
    ):
        value = lock.get(field)
        if not isinstance(value, str) or len(value) != 64:
            errors.append(f"invalid_{field}")
    try:
        selected_scale = _finite_number(
            lock.get("selected_PS_v1_scale"), field="selected_PS_v1_scale"
        )
        if selected_scale <= 0.0:
            errors.append("selected_PS_v1_scale_must_be_positive")
    except ValueError:
        errors.append("invalid_selected_PS_v1_scale")

    outcome = lock.get("outcome_status")
    cells = lock.get("nuisance_cell_summaries")
    if not isinstance(cells, list):
        cells = []
        errors.append("invalid_calibration_nuisance_cell_summaries")
    if outcome == "FAIL_CALIBRATION_CLASS_SEPARATION":
        if (
            lock.get("selected_PS_v1_threshold") is not None
            or lock.get("minimum_two_sided_class_margin") is not None
            or cells
            or lock.get("exact_expected_decisions_passed") is not False
            or lock.get("calibration_gate_passed") is not False
        ):
            errors.append("calibration_class_separation_failure_shape_mismatch")
    elif outcome in {"PASS_CALIBRATION_GATE", "FAIL_CALIBRATION_GATE"}:
        try:
            threshold = _finite_number(
                lock.get("selected_PS_v1_threshold"),
                field="selected_PS_v1_threshold",
            )
            if not 0.0 <= threshold <= 1.0:
                errors.append("selected_PS_v1_threshold_out_of_bounds")
        except ValueError:
            errors.append("invalid_selected_PS_v1_threshold")
        expected_cells = _nuisance_cells(preregistration)
        if len(cells) != len(expected_cells):
            errors.append("calibration_lock_nuisance_cell_count_mismatch")
        else:
            try:
                if [cell.get("cell_id") for cell in cells] != [
                    cell["cell_id"] for cell in expected_cells
                ]:
                    errors.append("calibration_lock_nuisance_cell_order_mismatch")
                if sum(int(cell["threshold_fit_case_count"]) for cell in cells) != (
                    RUNNER_CONFIGURATION["expected_threshold_partition_case_count"]
                ):
                    errors.append("calibration_threshold_case_count_mismatch")
                exact = all(
                    cell.get("exact_control_decisions_passed") is True
                    for cell in cells
                )
                abstention = all(
                    float(cell["out_of_library_abstention_rate"]) == 1.0
                    for cell in cells
                )
                margins = [
                    _finite_number(
                        cell["minimum_two_sided_class_margin"],
                        field="minimum_two_sided_class_margin",
                    )
                    for cell in cells
                ]
                minimum_margin = min(margins)
                if lock.get("minimum_two_sided_class_margin") != minimum_margin:
                    errors.append("calibration_lock_minimum_margin_mismatch")
                gate_passed = exact and abstention and minimum_margin > 0.0
                if lock.get("exact_expected_decisions_passed") is not exact:
                    errors.append("calibration_lock_exact_decision_aggregate_mismatch")
                if lock.get("calibration_gate_passed") is not gate_passed:
                    errors.append("calibration_lock_gate_aggregate_mismatch")
                expected_outcome = (
                    "PASS_CALIBRATION_GATE"
                    if gate_passed
                    else "FAIL_CALIBRATION_GATE"
                )
                if outcome != expected_outcome:
                    errors.append("calibration_lock_outcome_mismatch")
            except (KeyError, TypeError, ValueError):
                errors.append("invalid_calibration_nuisance_cell_summary")
    else:
        errors.append("invalid_calibration_outcome_status")
    return {
        "schema_version": CALIBRATION_LOCK_VALIDATION_SCHEMA_VERSION,
        "evidence_class": "CALIBRATION_LOCK_SOFTWARE_VALIDATION",
        "claim_classification": CALIBRATION_CLAIM_CLASSIFICATION,
        "valid": not errors,
        "errors": sorted(set(errors)),
        "calibration_lock_id": lock.get("calibration_lock_id"),
        "calibration_lock_canonical_sha256": canonical_json_sha256(lock),
        "outcome_status": outcome,
        "calibration_payloads_recomputed": False,
        "primary_payloads_read": False,
        "replication_payloads_read": False,
        "v2_primary_evaluation_authorized": False,
        "v2_replication_authorized": False,
        "model_inference_used": False,
        "scientific_claim_ready": False,
    }


def build_package_manifest(lock_path: Path, lock: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": CALIBRATION_PACKAGE_MANIFEST_SCHEMA_VERSION,
        "evidence_class": CALIBRATION_EVIDENCE_CLASS,
        "claim_classification": CALIBRATION_CLAIM_CLASSIFICATION,
        "calibration_lock_id": lock["calibration_lock_id"],
        "calibration_lock_canonical_sha256": canonical_json_sha256(lock),
        "preregistration_binding": lock["preregistration_binding"],
        "exact_file_set": sorted(EXPECTED_PACKAGE_FILES),
        "files": [{"path": LOCK_FILENAME, "sha256": _sha256_file(lock_path)}],
        "outcome_status": lock["outcome_status"],
        "failure_preservation_required": True,
        "raw_payloads_persisted": False,
        "per_case_metric_rows_persisted": False,
        "primary_payloads_read": False,
        "replication_payloads_read": False,
        "scientific_claim_ready": False,
    }


def _validate_output_dir(*, output_dir: Path, repo_root: Path) -> Path:
    declared_output = output_dir.expanduser()
    if declared_output.is_symlink():
        raise ValueError("calibration output directory must not be a symlink")
    resolved_output = declared_output.resolve()
    assert_path_outside_repo(resolved_output, repo_root.resolve())
    if resolved_output.exists():
        if not resolved_output.is_dir():
            raise ValueError("calibration output path must be a directory")
        if any(resolved_output.iterdir()):
            raise ValueError("calibration output directory must be absent or empty")
    else:
        resolved_output.mkdir(parents=True)
    return resolved_output


def write_calibration_package(
    *,
    preregistration: dict[str, Any],
    redesign_spec: dict[str, Any],
    v1_protocol: dict[str, Any],
    v1_analysis_spec: dict[str, Any],
    formal_metric_protocol: dict[str, Any],
    output_dir: Path,
    repo_root: Path,
    authorize_v2_calibration_execution: bool,
) -> dict[str, str]:
    if authorize_v2_calibration_execution is not True:
        raise ValueError("CALIBRATION requires explicit v2 execution authorization")
    resolved_output = _validate_output_dir(output_dir=output_dir, repo_root=repo_root)
    lock = execute_v2_calibration(
        preregistration=preregistration,
        redesign_spec=redesign_spec,
        v1_protocol=v1_protocol,
        v1_analysis_spec=v1_analysis_spec,
        formal_metric_protocol=formal_metric_protocol,
        authorize_v2_calibration_execution=True,
    )
    validation = validate_calibration_lock(lock, preregistration=preregistration)
    if not validation["valid"]:
        raise ValueError(
            "calibration lock validation failed: " + ", ".join(validation["errors"])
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


def validate_calibration_package(
    report_dir: Path,
    *,
    repo_root: Path,
    preregistration: dict[str, Any],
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
    lock: dict[str, Any] = {}
    manifest: dict[str, Any] = {}
    if not errors:
        try:
            lock = load_json_object(resolved_dir / LOCK_FILENAME)
            manifest = load_json_object(resolved_dir / MANIFEST_FILENAME)
        except (OSError, ValueError, json.JSONDecodeError) as error:
            errors.append(f"package_json_load_error:{type(error).__name__}")
    lock_validation = (
        validate_calibration_lock(lock, preregistration=preregistration)
        if lock
        else {"valid": False, "errors": ["missing_calibration_lock"]}
    )
    if not lock_validation["valid"]:
        errors.extend(f"lock:{error}" for error in lock_validation["errors"])
    if manifest:
        if manifest.get("schema_version") != CALIBRATION_PACKAGE_MANIFEST_SCHEMA_VERSION:
            errors.append("invalid_package_manifest_schema_version")
        if manifest.get("exact_file_set") != sorted(EXPECTED_PACKAGE_FILES):
            errors.append("manifest_exact_file_set_mismatch")
        expected_manifest = build_package_manifest(
            resolved_dir / LOCK_FILENAME,
            lock,
        )
        if canonical_json_sha256(manifest) != canonical_json_sha256(expected_manifest):
            errors.append("package_manifest_does_not_match_lock")
    return {
        "schema_version": CALIBRATION_PACKAGE_VALIDATION_SCHEMA_VERSION,
        "evidence_class": "CALIBRATION_PACKAGE_CHECK",
        "claim_classification": CALIBRATION_CLAIM_CLASSIFICATION,
        "report_dir": str(resolved_dir),
        "valid": not errors,
        "errors": sorted(set(errors)),
        "calibration_lock_id": lock.get("calibration_lock_id"),
        "calibration_lock_canonical_sha256": (
            canonical_json_sha256(lock) if lock else None
        ),
        "outcome_status": lock.get("outcome_status"),
        "calibration_payloads_recomputed": False,
        "primary_payloads_read": False,
        "replication_payloads_read": False,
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
    preregistration_path: Path,
    redesign_spec_path: Path,
    v1_protocol_path: Path,
    v1_analysis_spec_path: Path,
    formal_metric_protocol_path: Path,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    return (
        load_json_object(_resolve(repo_root, preregistration_path)),
        load_json_object(_resolve(repo_root, redesign_spec_path)),
        load_json_object(_resolve(repo_root, v1_protocol_path)),
        load_json_object(_resolve(repo_root, v1_analysis_spec_path)),
        load_json_object(_resolve(repo_root, formal_metric_protocol_path)),
    )


def _add_input_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--preregistration",
        type=Path,
        default=V2_PREREGISTRATION_SPEC_PATH,
    )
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
            "Execute the explicitly authorized Stage 2F4 v2 calibration workload."
        )
    )
    _add_input_arguments(parser)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(AUTHORIZATION_FLAG, action="store_true")
    args = parser.parse_args(argv)
    repo_root = args.repo_root.resolve()
    try:
        preregistration, redesign, protocol, analysis, formal = _load_inputs(
            repo_root=repo_root,
            preregistration_path=args.preregistration,
            redesign_spec_path=args.redesign_spec,
            v1_protocol_path=args.v1_protocol,
            v1_analysis_spec_path=args.v1_analysis_spec,
            formal_metric_protocol_path=args.formal_metric_protocol,
        )
        paths = write_calibration_package(
            preregistration=preregistration,
            redesign_spec=redesign,
            v1_protocol=protocol,
            v1_analysis_spec=analysis,
            formal_metric_protocol=formal,
            output_dir=args.output_dir,
            repo_root=repo_root,
            authorize_v2_calibration_execution=args.authorize_v2_calibration_execution,
        )
        validation = validate_calibration_package(
            Path(paths["report_dir"]),
            repo_root=repo_root,
            preregistration=preregistration,
        )
    except (OSError, RuntimeError, TypeError, ValueError, json.JSONDecodeError) as error:
        emit_validation_result(
            {
                "schema_version": "sno.known_geometry_v2_calibration_execution_write.v1",
                "valid": False,
                "errors": [f"calibration_execution_error:{type(error).__name__}:{error}"],
                "calibration_execution_authorized": False,
                "calibration_payloads_generated": False,
                "calibration_measurements_executed": False,
                "calibration_payloads_read": False,
                "primary_payloads_read": False,
                "replication_payloads_read": False,
                "scientific_claim_ready": False,
            }
        )
        return
    emit_validation_result(
        {
            "schema_version": "sno.known_geometry_v2_calibration_execution_write.v1",
            "valid": validation["valid"],
            "errors": validation["errors"],
            "paths": paths,
            "outcome_status": validation["outcome_status"],
            "validation": validation,
            "primary_payloads_read": False,
            "replication_payloads_read": False,
            "scientific_claim_ready": False,
        }
    )


def validate_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Preflight the Stage 2F4 calibration runner without reserved support "
            "access, or validate an existing aggregate package without recomputation."
        )
    )
    _add_input_arguments(parser)
    parser.add_argument("--report-dir", type=Path)
    args = parser.parse_args(argv)
    repo_root = args.repo_root.resolve()
    try:
        preregistration, redesign, protocol, analysis, formal = _load_inputs(
            repo_root=repo_root,
            preregistration_path=args.preregistration,
            redesign_spec_path=args.redesign_spec,
            v1_protocol_path=args.v1_protocol,
            v1_analysis_spec_path=args.v1_analysis_spec,
            formal_metric_protocol_path=args.formal_metric_protocol,
        )
        validation = (
            build_calibration_runner_preflight(
                preregistration=preregistration,
                redesign_spec=redesign,
                v1_protocol=protocol,
                v1_analysis_spec=analysis,
                formal_metric_protocol=formal,
            )
            if args.report_dir is None
            else validate_calibration_package(
                args.report_dir,
                repo_root=repo_root,
                preregistration=preregistration,
            )
        )
    except (OSError, RuntimeError, TypeError, ValueError, json.JSONDecodeError) as error:
        validation = {
            "schema_version": CALIBRATION_RUNNER_PREFLIGHT_SCHEMA_VERSION,
            "evidence_class": "CALIBRATION_RUNNER_SOFTWARE_PREFLIGHT",
            "claim_classification": (
                "runner_preflight_not_calibration_heldout_replication_or_model_evidence"
            ),
            "valid": False,
            "errors": [f"calibration_runner_input_error:{type(error).__name__}:{error}"],
            "calibration_execution_authorized": False,
            "calibration_payloads_generated": False,
            "calibration_measurements_executed": False,
            "calibration_payloads_read": False,
            "primary_payloads_read": False,
            "replication_payloads_read": False,
            "scientific_claim_ready": False,
        }
    emit_validation_result(validation)


if __name__ == "__main__":
    main()
